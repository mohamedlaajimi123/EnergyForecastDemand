"""Data loading, quality checks, hourly aggregation, and Phase 1 EDA."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any
import warnings
import zipfile

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DATASET_ID = 235
TEST_START = pd.Timestamp("2010-06-01")
UCI_ZIP_URL = (
    "https://archive.ics.uci.edu/static/public/235/"
    "individual+household+electric+power+consumption.zip"
)
RAW_COLUMNS = [
    "Date",
    "Time",
    "Global_active_power",
    "Global_reactive_power",
    "Voltage",
    "Global_intensity",
    "Sub_metering_1",
    "Sub_metering_2",
    "Sub_metering_3",
]
MEASURE_COLUMNS = RAW_COLUMNS[2:]
SUB_METER_COLUMNS = ["Sub_metering_1", "Sub_metering_2", "Sub_metering_3"]
METER_OUTPUT_NAMES = {
    "Sub_metering_1": "sub_metering_1_wh",
    "Sub_metering_2": "sub_metering_2_wh",
    "Sub_metering_3": "sub_metering_3_wh",
}
LAG_FEATURES = [
    "lag_1h_kwh",
    "lag_24h_kwh",
    "lag_168h_kwh",
    "rolling_mean_24h_kwh",
    "rolling_std_24h_kwh",
    "rolling_mean_168h_kwh",
]
ROLLING_MIN_PERIODS = {24: 18, 168: 126}


def _read_fallback_zip() -> pd.DataFrame:
    """Download and read the official UCI archive if the repository API fails."""
    from urllib.request import urlopen

    with urlopen(UCI_ZIP_URL, timeout=90) as response:
        archive_bytes = response.read()

    with zipfile.ZipFile(BytesIO(archive_bytes)) as archive:
        matches = [
            member
            for member in archive.namelist()
            if Path(member).name.lower() == "household_power_consumption.txt"
        ]
        if not matches:
            raise FileNotFoundError(
                "The UCI archive did not contain household_power_consumption.txt"
            )
        with archive.open(matches[0]) as source:
            return pd.read_csv(source, sep=";", dtype="string", low_memory=False)


def load_uci_frame() -> tuple[pd.DataFrame, str]:
    """Load UCI dataset 235 through ucimlrepo, falling back to its ZIP archive."""
    try:
        from ucimlrepo import fetch_ucirepo

        dataset = fetch_ucirepo(id=DATASET_ID)
        frame = dataset.data.original
        if frame is None:
            parts = [
                part
                for part in (dataset.data.features, dataset.data.targets)
                if part is not None
            ]
            if not parts:
                raise ValueError("ucimlrepo returned no dataset table")
            frame = pd.concat(parts, axis=1)
        if not set(RAW_COLUMNS).issubset(frame.columns):
            raise ValueError("ucimlrepo returned an unexpected dataset schema")
        return frame.loc[:, RAW_COLUMNS].copy(), "ucimlrepo"
    except Exception as exc:
        warnings.warn(
            f"ucimlrepo loading failed ({exc!r}); trying the official UCI ZIP.",
            RuntimeWarning,
            stacklevel=2,
        )
        frame = _read_fallback_zip()
        if not set(RAW_COLUMNS).issubset(frame.columns):
            raise ValueError("The UCI ZIP returned an unexpected dataset schema")
        return frame.loc[:, RAW_COLUMNS].copy(), "uci_zip_fallback"


def clean_minute_data(
    raw: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Parse minute observations, preserve plausible peaks, and report quality."""
    missing_columns = sorted(set(RAW_COLUMNS) - set(raw.columns))
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {missing_columns}")

    source = raw.loc[:, RAW_COLUMNS].copy()
    question_marks = {
        column: int(
            source[column]
            .astype("string")
            .str.strip()
            .eq("?")
            .fillna(False)
            .sum()
        )
        for column in MEASURE_COLUMNS
    }

    date_text = source["Date"].astype("string").str.strip()
    time_text = source["Time"].astype("string").str.strip()
    timestamps = pd.to_datetime(
        date_text + " " + time_text,
        format="%d/%m/%Y %H:%M:%S",
        errors="coerce",
    )
    invalid_timestamp_rows = int(timestamps.isna().sum())
    valid_timestamp = timestamps.notna()
    minute = pd.DataFrame({"timestamp": timestamps.loc[valid_timestamp]})

    negative_values_replaced: dict[str, int] = {}
    for column in MEASURE_COLUMNS:
        values = pd.to_numeric(
            source.loc[valid_timestamp, column]
            .astype("string")
            .str.strip()
            .replace("?", pd.NA),
            errors="coerce",
        )
        negative = values.lt(0)
        negative_values_replaced[column] = int(negative.sum())
        values = values.mask(negative)
        minute[column] = values.to_numpy()

    duplicate_timestamps = int(minute["timestamp"].duplicated().sum())
    minute = (
        minute.drop_duplicates("timestamp", keep="first")
        .sort_values("timestamp")
        .reset_index(drop=True)
    )

    differences = minute["timestamp"].diff().dropna().dt.total_seconds().div(60)
    missing_minutes = int((differences.sub(1).clip(lower=0)).sum())
    max_gap_minutes = (
        int(differences.max() - 1) if not differences.empty else 0
    )

    outlier_rows = pd.Series(False, index=minute.index)
    outlier_records: list[dict[str, Any]] = []
    training_rows = minute["timestamp"] < TEST_START
    for column in MEASURE_COLUMNS:
        values = minute[column]
        training_values = values.loc[training_rows]
        q1 = training_values.quantile(0.25)
        q3 = training_values.quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        candidates = values.lt(lower) | values.gt(upper)
        outlier_rows |= candidates.fillna(False)
        outlier_records.append(
            {
                "column": column,
                "q1": q1,
                "q3": q3,
                "lower_iqr_fence": lower,
                "upper_iqr_fence": upper,
                "training_rows_used_for_fences": int(training_rows.sum()),
                "candidate_count": int(candidates.loc[training_rows].sum()),
                "candidate_count_all_data": int(candidates.sum()),
                "candidate_values_retained": True,
            }
        )

    minute["iqr_outlier_candidate"] = outlier_rows
    minute["unmetered_energy_wh"] = (
        minute["Global_active_power"] * 1000 / 60
        - minute[SUB_METER_COLUMNS].sum(axis=1, min_count=3)
    )

    missing_records = []
    for column in MEASURE_COLUMNS:
        missing_records.append(
            {
                "column": column,
                "question_mark_count": question_marks[column],
                "missing_after_numeric_parse": int(minute[column].isna().sum()),
                "missing_percent": float(minute[column].isna().mean() * 100),
                "negative_values_replaced": negative_values_replaced[column],
            }
        )

    quality = {
        "raw_rows": int(len(source)),
        "invalid_timestamp_rows": invalid_timestamp_rows,
        "duplicate_timestamps_removed": duplicate_timestamps,
        "clean_minute_rows": int(len(minute)),
        "missing_timestamp_minutes_in_range": missing_minutes,
        "largest_timestamp_gap_minutes": max_gap_minutes,
        "question_mark_values": int(sum(question_marks.values())),
        "negative_values_replaced": int(sum(negative_values_replaced.values())),
        "iqr_candidate_rows_retained": int(outlier_rows.loc[training_rows].sum()),
        "iqr_candidate_rows_retained_all_data": int(outlier_rows.sum()),
    }
    return (
        minute,
        pd.DataFrame(missing_records),
        pd.DataFrame(outlier_records),
        quality,
    )


def compute_unmetered_energy_wh(minute: pd.DataFrame) -> pd.Series:
    """Apply the specified per-minute unmetered-energy equation in Wh."""
    return (
        minute["Global_active_power"] * 1000 / 60
        - minute[SUB_METER_COLUMNS].sum(axis=1, min_count=3)
    )


def resample_hourly(minute: pd.DataFrame) -> pd.DataFrame:
    """Build a continuous hourly index and keep target values only for full hours."""
    if minute.empty:
        raise ValueError("No valid minute observations remain after cleaning")

    indexed = minute.set_index("timestamp").sort_index()
    hourly_index = indexed["Global_active_power"].resample("h").size().index
    result = pd.DataFrame(index=hourly_index)
    result.index.name = "timestamp"

    target_count = indexed["Global_active_power"].resample("h").count()
    result["valid_minute_count"] = target_count.reindex(hourly_index, fill_value=0)
    result["complete_hour"] = result["valid_minute_count"].eq(60)

    target_energy = (
        indexed["Global_active_power"]
        .div(60)
        .resample("h")
        .sum(min_count=1)
    )
    result["energy_kwh"] = target_energy.where(result["complete_hour"])

    mean_columns = {
        "Global_active_power": "global_active_power_mean_kw",
        "Global_reactive_power": "global_reactive_power_mean",
        "Voltage": "voltage_mean",
        "Global_intensity": "global_intensity_mean",
    }
    for source_column, output_column in mean_columns.items():
        counts = indexed[source_column].resample("h").count()
        means = indexed[source_column].resample("h").mean()
        result[output_column] = means.where(counts.eq(60))

    for source_column, output_column in METER_OUTPUT_NAMES.items():
        counts = indexed[source_column].resample("h").count()
        totals = indexed[source_column].resample("h").sum(min_count=1)
        result[output_column] = totals.where(counts.eq(60))

    unmetered_count = indexed["unmetered_energy_wh"].resample("h").count()
    unmetered_total = indexed["unmetered_energy_wh"].resample("h").sum(min_count=1)
    result["unmetered_energy_wh"] = unmetered_total.where(unmetered_count.eq(60))

    outlier_count = indexed["iqr_outlier_candidate"].resample("h").sum()
    result["iqr_outlier_minute_count"] = outlier_count.reindex(
        hourly_index, fill_value=0
    )
    return result


def add_calendar_and_lag_features(hourly: pd.DataFrame) -> pd.DataFrame:
    """Add known calendar inputs and strictly backward-looking load features."""
    result = hourly.copy()
    index = result.index
    result["hour"] = index.hour
    result["day_of_week"] = index.dayofweek
    result["day_of_year"] = index.dayofyear
    result["month"] = index.month
    result["is_weekend"] = (index.dayofweek >= 5).astype("int8")
    result["hour_sin"] = np.sin(2 * np.pi * index.hour / 24)
    result["hour_cos"] = np.cos(2 * np.pi * index.hour / 24)

    previous_energy = result["energy_kwh"].shift(1)
    result["lag_1h_kwh"] = result["energy_kwh"].shift(1)
    result["lag_24h_kwh"] = result["energy_kwh"].shift(24)
    result["lag_168h_kwh"] = result["energy_kwh"].shift(168)
    result["rolling_mean_24h_kwh"] = previous_energy.rolling(
        window=24, min_periods=ROLLING_MIN_PERIODS[24]
    ).mean()
    result["rolling_std_24h_kwh"] = previous_energy.rolling(
        window=24, min_periods=ROLLING_MIN_PERIODS[24]
    ).std()
    result["rolling_mean_168h_kwh"] = previous_energy.rolling(
        window=168, min_periods=ROLLING_MIN_PERIODS[168]
    ).mean()
    result["feature_ready"] = (
        result["energy_kwh"].notna()
        & result[LAG_FEATURES].notna().all(axis=1)
    )
    return result


def feature_missingness_summary(hourly: pd.DataFrame) -> pd.DataFrame:
    """Compare strict full-window feature availability with relaxed windows."""
    target_available = hourly["energy_kwh"].notna()
    previous_energy = hourly["energy_kwh"].shift(1)
    strict_24h = previous_energy.rolling(window=24, min_periods=24)
    strict_168h = previous_energy.rolling(window=168, min_periods=168)
    strict_features = pd.DataFrame(
        {
            "lag_1h_kwh": hourly["energy_kwh"].shift(1),
            "lag_24h_kwh": hourly["energy_kwh"].shift(24),
            "lag_168h_kwh": hourly["energy_kwh"].shift(168),
            "rolling_mean_24h_kwh": strict_24h.mean(),
            "rolling_std_24h_kwh": strict_24h.std(),
            "rolling_mean_168h_kwh": strict_168h.mean(),
        },
        index=hourly.index,
    )
    after_features = hourly[LAG_FEATURES]
    strict_ready_rows = int(
        (target_available & strict_features.notna().all(axis=1)).sum()
    )
    relaxed_ready_rows = int(
        (target_available & after_features.notna().all(axis=1)).sum()
    )
    return pd.DataFrame(
        {
            "feature": LAG_FEATURES,
            "missing_before": [
                int(strict_features.loc[target_available, feature].isna().sum())
                for feature in LAG_FEATURES
            ],
            "missing_after": [
                int(after_features.loc[target_available, feature].isna().sum())
                for feature in LAG_FEATURES
            ],
            "valid_target_rows": int(target_available.sum()),
            "strict_all_features_ready_rows": strict_ready_rows,
            "relaxed_all_features_ready_rows": relaxed_ready_rows,
        }
    )


def forecast_horizon_feature_availability(
    horizon: int = 24,
) -> pd.DataFrame:
    """Describe which lag/rolling inputs can use only pre-origin observations."""
    if horizon < 1:
        raise ValueError("horizon must be a positive integer")

    feature_max_horizon = {
        "lag_1h_kwh": 1,
        "lag_24h_kwh": 24,
        "lag_168h_kwh": 168,
        "rolling_mean_24h_kwh": 1,
        "rolling_std_24h_kwh": 1,
        "rolling_mean_168h_kwh": 1,
    }
    rows = []
    for step in range(1, horizon + 1):
        for feature in LAG_FEATURES:
            max_step = feature_max_horizon[feature]
            rows.append(
                {
                    "horizon": step,
                    "feature": feature,
                    "pre_origin_only": step <= max_step,
                    "availability_rule": (
                        f"valid through horizon {max_step}; later target rows "
                        "would require forecast-period observations"
                    ),
                }
            )
    return pd.DataFrame(rows)


def _daily_energy(hourly: pd.DataFrame) -> pd.DataFrame:
    target = hourly["energy_kwh"]
    daily_count = target.resample("D").count()
    daily_total = target.resample("D").sum(min_count=24)
    daily = pd.DataFrame(
        {
            "complete_hours": daily_count,
            "daily_energy_kwh": daily_total.where(daily_count.eq(24)),
        }
    )
    daily.index.name = "date"
    return daily


def create_eda_figures(
    hourly: pd.DataFrame,
    daily: pd.DataFrame,
    figures_dir: Path,
    minute: pd.DataFrame,
) -> tuple[dict[str, Path], dict[str, str], pd.DataFrame, pd.DataFrame]:
    """Create static PNG figures using only observations before the test period."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    eda_hourly = hourly.loc[hourly.index < TEST_START]
    eda_daily = daily.loc[daily.index < TEST_START]
    eda_minute = minute.loc[minute["timestamp"] < TEST_START]
    eda_missing = pd.DataFrame(
        [
            {
                "column": column,
                "missing_count": int(eda_minute[column].isna().sum()),
                "missing_percent": float(eda_minute[column].isna().mean() * 100),
            }
            for column in MEASURE_COLUMNS
        ]
    )

    fig, ax = plt.subplots(figsize=(10, 5))
    ordered = eda_missing.sort_values("missing_percent", ascending=False)
    ax.bar(ordered["column"], ordered["missing_percent"], color="#4472C4")
    ax.set_ylabel("Missing values (%)")
    ax.set_title("Minute-level missingness after numeric parsing")
    ax.tick_params(axis="x", rotation=35)
    fig.tight_layout()
    paths["missingness"] = figures_dir / "phase1_missingness.png"
    fig.savefig(paths["missingness"], dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(eda_hourly.index, eda_hourly["energy_kwh"], linewidth=0.35, alpha=0.65)
    rolling = eda_hourly["energy_kwh"].rolling(24, min_periods=24).mean()
    ax.plot(eda_hourly.index, rolling, color="#C00000", linewidth=1.0)
    ax.set_ylabel("Hourly energy (kWh)")
    ax.set_title("Hourly household electricity consumption")
    ax.legend(["Complete-hour target", "Trailing 24-hour mean"])
    fig.tight_layout()
    paths["hourly_energy"] = figures_dir / "phase1_hourly_energy.png"
    fig.savefig(paths["hourly_energy"], dpi=160)
    plt.close(fig)

    complete_energy = eda_hourly["energy_kwh"].dropna()
    profile = complete_energy.groupby(complete_energy.index.hour).mean()
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(profile.index, profile.values, marker="o", color="#4472C4")
    ax.set_xticks(range(0, 24, 2))
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Mean hourly energy (kWh)")
    ax.set_title("Mean consumption profile by hour")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    paths["hourly_profile"] = figures_dir / "phase1_mean_hourly_profile.png"
    fig.savefig(paths["hourly_profile"], dpi=160)
    plt.close(fig)

    complete_days = eda_daily["daily_energy_kwh"].dropna()
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(complete_days, bins=40, color="#70AD47", edgecolor="white")
    ax.set_xlabel("Daily energy (kWh)")
    ax.set_ylabel("Complete days")
    ax.set_title("Distribution of complete-day energy")
    fig.tight_layout()
    paths["daily_distribution"] = (
        figures_dir / "phase1_daily_energy_distribution.png"
    )
    fig.savefig(paths["daily_distribution"], dpi=160)
    plt.close(fig)

    meter_columns = [
        "sub_metering_1_wh",
        "sub_metering_2_wh",
        "sub_metering_3_wh",
        "unmetered_energy_wh",
    ]
    labels = ["Sub-meter 1", "Sub-meter 2", "Sub-meter 3", "Unmetered"]
    meter_means = eda_hourly[meter_columns].mean()
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(labels, meter_means.to_numpy(), color=["#4472C4", "#ED7D31", "#A5A5A5", "#70AD47"])
    ax.set_ylabel("Mean hourly energy (Wh)")
    ax.set_title("Mean hourly sub-meter and unmetered energy")
    fig.tight_layout()
    paths["meter_profile"] = figures_dir / "phase1_meter_energy_profile.png"
    fig.savefig(paths["meter_profile"], dpi=160)
    plt.close(fig)

    weekday_weekend = eda_hourly.loc[eda_hourly["energy_kwh"].notna()].copy()
    weekday_weekend["day_type"] = np.where(
        weekday_weekend.index.dayofweek >= 5, "Weekend", "Weekday"
    )
    day_profiles = weekday_weekend.groupby(
        ["day_type", weekday_weekend.index.hour]
    )["energy_kwh"].mean().unstack(0)
    fig, ax = plt.subplots(figsize=(9, 5))
    for label in ("Weekday", "Weekend"):
        if label in day_profiles:
            ax.plot(day_profiles.index, day_profiles[label], marker="o", label=label)
    ax.set_xticks(range(0, 24, 2))
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Mean hourly energy (kWh)")
    ax.set_title("Weekday vs weekend hourly profile (training period)")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    paths["weekday_weekend_profile"] = figures_dir / "phase1_weekday_weekend_profile.png"
    fig.savefig(paths["weekday_weekend_profile"], dpi=160)
    plt.close(fig)

    monthly_hours = eda_hourly.loc[eda_hourly["energy_kwh"].notna()]
    monthly = monthly_hours.groupby(monthly_hours.index.month)["energy_kwh"].mean()
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(monthly.index, monthly.values, marker="o", color="#ED7D31")
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(
        ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    )
    ax.set_xlabel("Calendar month")
    ax.set_ylabel("Mean hourly energy (kWh)")
    ax.set_title("Mean consumption by calendar month (training period)")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    paths["monthly_profile"] = figures_dir / "phase1_monthly_consumption.png"
    fig.savefig(paths["monthly_profile"], dpi=160)
    plt.close(fig)

    correlation_columns = [
        "energy_kwh",
        "global_reactive_power_mean",
        "voltage_mean",
        "global_intensity_mean",
        *meter_columns,
    ]
    correlation_data = eda_hourly[correlation_columns].corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    image = ax.imshow(correlation_data, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(correlation_columns)))
    ax.set_xticklabels(correlation_columns, rotation=45, ha="right")
    ax.set_yticks(range(len(correlation_columns)))
    ax.set_yticklabels(correlation_columns)
    for row in range(len(correlation_columns)):
        for column in range(len(correlation_columns)):
            value = correlation_data.iloc[row, column]
            if pd.notna(value):
                ax.text(column, row, f"{value:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(image, ax=ax, label="Pearson correlation")
    ax.set_title("Hourly-feature correlation (training period)")
    fig.tight_layout()
    paths["correlation_heatmap"] = figures_dir / "phase1_correlation_heatmap.png"
    fig.savefig(paths["correlation_heatmap"], dpi=160)
    plt.close(fig)

    weekday_peak_hour = int(day_profiles["Weekday"].idxmax())
    weekend_peak_hour = int(day_profiles["Weekend"].idxmax())
    highest_month = int(monthly.idxmax())
    lowest_month = int(monthly.idxmin())
    energy_correlations = correlation_data["energy_kwh"].drop("energy_kwh")
    strongest_correlation = energy_correlations.abs().idxmax()
    captions = {
        "missingness": (
            f"This figure uses minute observations before {TEST_START.date()} only. "
            f"Missingness is {eda_missing['missing_percent'].max():.2f}% at most "
            f"({int(eda_missing['missing_count'].max()):,} readings in "
            f"{eda_missing.loc[eda_missing['missing_percent'].idxmax(), 'column']}); "
            "the held-out test period is excluded."
        ),
        "hourly_energy": (
            f"The series shows complete-hour energy before {TEST_START.date()}, "
            "with the red line showing its trailing 24-hour mean. "
            f"The training-period mean is {eda_hourly['energy_kwh'].mean():.3f} kWh/hour."
        ),
        "hourly_profile": (
            "This is the training-period mean energy for each hour of the day. "
            f"Mean use peaks at {int(profile.idxmax()):02d}:00 "
            f"({profile.max():.3f} kWh) and is lowest at {int(profile.idxmin()):02d}:00 "
            f"({profile.min():.3f} kWh); these are descriptive, not test-period results."
        ),
        "daily_distribution": (
            "The histogram summarizes complete-day energy using dates before the test cutoff. "
            f"It contains {len(complete_days):,} days, with median "
            f"{complete_days.median():.2f} kWh and mean {complete_days.mean():.2f} kWh."
        ),
        "meter_profile": (
            "Bars compare mean hourly energy from the three sub-meters with the residual "
            "unmetered energy, using training-period hours only. "
            f"Unmetered mean is {meter_means['unmetered_energy_wh']:.1f} Wh/hour; "
            f"Sub_metering_3 mean is {meter_means['sub_metering_3_wh']:.1f} Wh/hour."
        ),
        "weekday_weekend_profile": (
            "The curves compare mean hourly consumption on weekdays and weekends in the "
            "training period. "
            f"The weekday and weekend peaks occur at {weekday_peak_hour:02d}:00 and "
            f"{weekend_peak_hour:02d}:00 respectively; the test period is excluded."
        ),
        "monthly_profile": (
            "Each point is mean complete-hour energy for that calendar month, pooled across "
            "training years only. "
            f"The highest mean is in month {highest_month} ({monthly.max():.3f} kWh/hour) "
            f"and the lowest in month {lowest_month} ({monthly.min():.3f} kWh/hour)."
        ),
        "correlation_heatmap": (
            "This Pearson heatmap uses hourly features before the test cutoff; blank cells "
            "indicate insufficient paired observations. "
            f"Energy has its strongest absolute correlation with {strongest_correlation} "
            f"(r={energy_correlations[strongest_correlation]:.3f}); correlation is "
            "descriptive and does not establish causation."
        ),
    }
    return paths, captions, eda_hourly, eda_daily


def run_phase1(root: Path | str | None = None) -> dict[str, Any]:
    """Run the Phase 1 pipeline and write processed tables and EDA PNGs."""
    project_root = (
        Path(root).resolve()
        if root is not None
        else Path(__file__).resolve().parents[1]
    )
    processed_dir = project_root / "data" / "processed"
    figures_dir = project_root / "reports" / "figures"
    processed_dir.mkdir(parents=True, exist_ok=True)

    raw, source = load_uci_frame()
    minute, missing, outliers, quality = clean_minute_data(raw)
    hourly = add_calendar_and_lag_features(resample_hourly(minute))
    daily = _daily_energy(hourly)
    feature_missingness = feature_missingness_summary(hourly)
    forecast_availability = forecast_horizon_feature_availability()
    strict_ready = int(
        feature_missingness["strict_all_features_ready_rows"].iloc[0]
    )

    quality.update(
        {
            "source": source,
            "hourly_bins": int(len(hourly)),
            "complete_hours": int(hourly["energy_kwh"].notna().sum()),
            "incomplete_hours": int(hourly["energy_kwh"].isna().sum()),
            "complete_days": int(daily["daily_energy_kwh"].notna().sum()),
            "feature_ready_hours": int(hourly["feature_ready"].sum()),
            "strict_feature_ready_hours": strict_ready,
            "complete_target_rows_lost_strict": int(
                hourly["energy_kwh"].notna().sum() - strict_ready
            ),
            "complete_target_rows_lost_relaxed": int(
                hourly["energy_kwh"].notna().sum()
                - hourly["feature_ready"].sum()
            ),
        }
    )

    pd.DataFrame(
        [{"metric": key, "value": value} for key, value in quality.items()]
    ).to_csv(processed_dir / "quality_summary.csv", index=False)
    missing.to_csv(processed_dir / "missing_values.csv", index=False)
    feature_missingness.to_csv(
        processed_dir / "feature_missingness.csv", index=False
    )
    forecast_availability.to_csv(
        processed_dir / "forecast_horizon_feature_availability.csv", index=False
    )
    outliers.to_csv(processed_dir / "outlier_summary.csv", index=False)
    hourly.to_csv(processed_dir / "hourly_features.csv", index_label="timestamp")
    daily.to_csv(processed_dir / "daily_energy.csv", index_label="date")
    figures, captions, eda_hourly, eda_daily = create_eda_figures(
        hourly, daily, figures_dir, minute
    )
    pd.DataFrame(
        [
            {
                "column": column,
                "missing_count": int(
                    minute.loc[minute["timestamp"] < TEST_START, column].isna().sum()
                ),
                "missing_percent": float(
                    minute.loc[minute["timestamp"] < TEST_START, column].isna().mean()
                    * 100
                ),
            }
            for column in MEASURE_COLUMNS
        ]
    ).to_csv(processed_dir / "eda_training_missing_values.csv", index=False)

    return {
        "source": source,
        "quality": quality,
        "missing_values": missing,
        "outliers": outliers,
        "feature_missingness": feature_missingness,
        "forecast_horizon_feature_availability": forecast_availability,
        "hourly_features": hourly,
        "daily_energy": daily,
        "eda_hourly": eda_hourly,
        "eda_daily": eda_daily,
        "figure_captions": captions,
        "minute_sample": minute[
            ["timestamp", "Global_active_power", *SUB_METER_COLUMNS, "unmetered_energy_wh"]
        ].head(5),
        "figures": figures,
        "processed_dir": processed_dir,
    }

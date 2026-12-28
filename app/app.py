from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gradio as gr
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.forecast import (
    CLUSTER_COLUMN,
    LEVEL_NAMES,
    _energy_levels,
    _numeric_columns,
    _prediction_cluster,
    build_origin_features,
    predict_24h,
)


TEST_START = pd.Timestamp("2010-06-01")
HORIZON = 24
METER_COLUMNS = (
    "forecast_sub_metering_1_wh",
    "forecast_sub_metering_2_wh",
    "forecast_sub_metering_3_wh",
)
METER_LABELS = ("Kitchen", "Laundry", "Water heater / AC")
MODEL_FILES = {
    "forecast": "forecast_models.joblib",
    "classification": "classification_models.joblib",
    "submeter": "submeter_models.joblib",
}


@dataclass
class AppData:
    hourly: pd.DataFrame
    forecast_predictions: pd.DataFrame
    classification_predictions: pd.DataFrame
    submeter_predictions: pd.DataFrame
    day_candidate_labels: pd.DataFrame
    day_average_curves: pd.DataFrame
    day_calendar_shares: pd.DataFrame
    day_model_comparison: pd.DataFrame
    anomaly_labels: pd.DataFrame
    forecast_metrics: pd.DataFrame
    classification_metrics: pd.DataFrame
    submeter_metrics: pd.DataFrame
    forecast_cv_scores: pd.DataFrame
    classification_cv_scores: pd.DataFrame
    submeter_cv_scores: pd.DataFrame
    models: dict[str, dict[str, Any]]
    test_dates: list[str]


def _read_csv(root: Path, filename: str) -> pd.DataFrame:
    path = root / "data" / "processed" / filename
    if not path.is_file():
        raise FileNotFoundError(f"Required processed data is missing: {path}")
    return pd.read_csv(path)


def _parse_dates(frame: pd.DataFrame, columns: tuple[str, ...]) -> pd.DataFrame:
    for column in columns:
        if column in frame:
            frame[column] = pd.to_datetime(frame[column], errors="raise")
    return frame


def build_date_choices(start: pd.Timestamp, end: pd.Timestamp) -> list[str]:
    if end < start:
        return []
    return [
        date.strftime("%Y-%m-%d")
        for date in pd.date_range(start.normalize(), end.normalize(), freq="D")
    ]


def load_app_data(root: Path = ROOT) -> AppData:
    models: dict[str, dict[str, Any]] = {}
    for task, filename in MODEL_FILES.items():
        path = root / "models" / filename
        if not path.is_file():
            raise FileNotFoundError(f"Required saved model is missing: {path}")
        artifact = joblib.load(path)
        if artifact.get("task") != task:
            raise ValueError(f"Unexpected task in saved model bundle: {path}")
        if not artifact.get("variants") or not artifact.get("selected_variants"):
            raise ValueError(f"Saved model bundle has no variants: {path}")
        for variant in artifact["selected_variants"].values():
            if variant not in artifact["variants"]:
                raise ValueError(f"Selected model variant is missing: {variant}")
        models[task] = artifact

    hourly = _parse_dates(
        _read_csv(root, "hourly_features.csv"), ("timestamp",)
    )
    hourly = hourly.set_index("timestamp").sort_index()
    hourly["energy_kwh"] = pd.to_numeric(hourly["energy_kwh"], errors="coerce")

    forecast_predictions = _parse_dates(
        _read_csv(root, "phase3_forecast_test_predictions.csv"),
        ("origin", "timestamp"),
    )
    classification_predictions = _parse_dates(
        _read_csv(root, "phase3_classification_test_predictions.csv"),
        ("origin", "timestamp"),
    )
    submeter_predictions = _parse_dates(
        _read_csv(root, "phase3_submeter_test_predictions.csv"),
        ("origin", "timestamp"),
    )
    day_candidate_labels = _parse_dates(
        _read_csv(root, "day_cluster_candidate_labels.csv"), ("date",)
    )
    day_average_curves = _read_csv(root, "day_cluster_average_curves.csv")
    day_calendar_shares = _read_csv(root, "day_cluster_calendar_shares.csv")
    day_model_comparison = _read_csv(root, "day_cluster_model_comparison.csv")
    anomaly_labels = _parse_dates(
        _read_csv(root, "anomaly_day_labels.csv"), ("date",)
    )

    forecast_metrics = _read_csv(root, "phase3_forecast_metrics.csv")
    classification_metrics = _read_csv(
        root, "phase3_classification_metrics.csv"
    )
    submeter_metrics = _read_csv(root, "phase3_submeter_metrics.csv")
    forecast_cv_scores = _read_csv(root, "phase3_forecast_cv_scores.csv")
    classification_cv_scores = _read_csv(
        root, "phase3_classification_cv_scores.csv"
    )
    submeter_cv_scores = _read_csv(root, "phase3_submeter_cv_scores.csv")

    last_date = hourly.index.max().normalize()
    if pd.isna(last_date) or last_date < TEST_START:
        raise ValueError("Processed hourly data has no post-cutoff test dates")
    test_dates = build_date_choices(TEST_START, last_date)
    return AppData(
        hourly=hourly,
        forecast_predictions=forecast_predictions,
        classification_predictions=classification_predictions,
        submeter_predictions=submeter_predictions,
        day_candidate_labels=day_candidate_labels,
        day_average_curves=day_average_curves,
        day_calendar_shares=day_calendar_shares,
        day_model_comparison=day_model_comparison,
        anomaly_labels=anomaly_labels,
        forecast_metrics=forecast_metrics,
        classification_metrics=classification_metrics,
        submeter_metrics=submeter_metrics,
        forecast_cv_scores=forecast_cv_scores,
        classification_cv_scores=classification_cv_scores,
        submeter_cv_scores=submeter_cv_scores,
        models=models,
        test_dates=test_dates,
    )


def reconcile_submeter_shares(
    forecast_kwh: float, meter_predictions_wh: np.ndarray
) -> tuple[float, np.ndarray, float]:
    meter_values = np.asarray(meter_predictions_wh, dtype=float)
    if meter_values.shape != (3,):
        raise ValueError("Exactly three sub-meter predictions are required")
    if not np.isfinite(forecast_kwh) or not np.isfinite(meter_values).all():
        raise ValueError("Forecast and sub-meter predictions must be finite")

    total_wh = max(float(forecast_kwh), 0.0) * 1000.0
    shares = np.maximum(meter_values, 0.0)
    meter_total = float(shares.sum())
    if meter_total > total_wh and meter_total > 0:
        shares *= total_wh / meter_total
    other_wh = max(total_wh - float(shares.sum()), 0.0)
    return total_wh, shares, other_wh


def _date_hours(hourly: pd.DataFrame, date: str) -> pd.DataFrame:
    start = pd.Timestamp(date).normalize()
    timestamps = pd.date_range(start, periods=HORIZON, freq="h")
    selected = hourly.reindex(timestamps)
    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "actual_energy_kwh": selected["energy_kwh"].to_numpy(dtype=float),
        }
    )


def _rows_for_origin(
    frame: pd.DataFrame, date: str, variant: str
) -> pd.DataFrame:
    origin = pd.Timestamp(date).normalize()
    return frame.loc[
        frame["origin"].eq(origin) & frame["model"].eq(variant)
    ].sort_values("timestamp")


def _selected_variant(
    models: dict[str, dict[str, Any]], task: str, model_name: str
) -> str:
    try:
        return str(models[task]["selected_variants"][model_name])
    except KeyError as error:
        raise ValueError(
            f"No CV-selected {task} model is available for {model_name}"
        ) from error


def _forecast_figure(frame: pd.DataFrame, model_name: str) -> go.Figure:
    figure = go.Figure()
    hours = frame["timestamp"].dt.strftime("%H:%M")
    if frame["actual_energy_kwh"].notna().any():
        figure.add_trace(
            go.Scatter(
                x=hours,
                y=frame["actual_energy_kwh"],
                name="Actual",
                mode="lines+markers",
                connectgaps=False,
                hovertemplate="%{x}<br>Actual: %{y:.2f} kWh<extra></extra>",
            )
        )
    if frame["forecast_energy_kwh"].notna().any():
        if frame["lower_kwh"].notna().any() and frame["upper_kwh"].notna().any():
            figure.add_trace(
                go.Scatter(
                    x=hours,
                    y=frame["lower_kwh"],
                    mode="lines",
                    line={"width": 0},
                    showlegend=False,
                    hoverinfo="skip",
                )
            )
            figure.add_trace(
                go.Scatter(
                    x=hours,
                    y=frame["upper_kwh"],
                    mode="lines",
                    line={"width": 0},
                    fill="tonexty",
                    fillcolor="rgba(31, 119, 180, 0.18)",
                    name="10-90% prediction interval",
                    connectgaps=False,
                    hovertemplate="%{x}<br>Upper bound: %{y:.2f} kWh<extra></extra>",
                )
            )
        figure.add_trace(
            go.Scatter(
                x=hours,
                y=frame["forecast_energy_kwh"],
                name=f"{model_name} forecast",
                mode="lines+markers",
                connectgaps=False,
                hovertemplate="%{x}<br>Forecast: %{y:.2f} kWh<extra></extra>",
            )
        )
    figure.update_layout(
        title="Actual energy and live 24-hour forecast",
        xaxis_title="Hour",
        yaxis_title="Energy (kWh)",
        legend_title="Series",
        hovermode="x unified",
        yaxis_tickformat=".2f",
    )
    return figure


def _features_for_live_model(
    history: pd.DataFrame,
    origin: pd.Timestamp,
    artifact: dict[str, Any],
    entry: dict[str, Any],
) -> pd.DataFrame:
    features = build_origin_features(history, [origin])
    with_cluster = bool(entry["cluster_feature"])
    if with_cluster:
        features[CLUSTER_COLUMN] = _prediction_cluster(
            history, origin, artifact
        )
    return features[_numeric_columns(with_cluster)]


def _live_predictions(
    data: AppData,
    date: str,
    forecast_model: str,
    classification_model: str,
    submeter_model: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    origin = pd.Timestamp(date).normalize()
    history = data.hourly.loc[data.hourly.index < origin].copy()
    if history.empty:
        raise ValueError(f"No historical energy is available before {date}")
    if history.index.max() >= origin:
        raise RuntimeError("Live inference history includes forecast-period data")

    forecast_variant = _selected_variant(
        data.models, "forecast", forecast_model
    )
    forecast = predict_24h(
        history,
        origin,
        data.models["forecast"],
        variant=forecast_variant,
    )
    forecast = _date_hours(data.hourly, date).merge(
        forecast, on="timestamp", how="left", validate="one_to_one"
    )
    forecast["forecast_energy_kwh"] = forecast["forecast_kwh"].clip(lower=0)

    classification_artifact = data.models["classification"]
    classification_variant = _selected_variant(
        data.models, "classification", classification_model
    )
    classification_entry = classification_artifact["variants"][
        classification_variant
    ]
    classification_features = _features_for_live_model(
        history, origin, classification_artifact, classification_entry
    )
    predicted_codes = classification_entry["pipeline"].predict(
        classification_features
    )
    level_names = classification_artifact.get("level_names", LEVEL_NAMES)
    predicted_levels = [level_names[int(code)] for code in predicted_codes]
    thresholds = np.asarray(classification_entry["level_thresholds"])
    actual_values = forecast["actual_energy_kwh"].to_numpy(dtype=float)
    actual_levels = [None] * HORIZON
    valid_actual = np.isfinite(actual_values)
    if valid_actual.any():
        actual_codes = _energy_levels(actual_values[valid_actual], thresholds)
        valid_positions = np.flatnonzero(valid_actual)
        for position, code in zip(valid_positions, actual_codes):
            actual_levels[position] = level_names[int(code)]
    level_table = pd.DataFrame(
        {
            "timestamp": forecast["timestamp"],
            "actual_level": actual_levels,
            "predicted_level": predicted_levels,
        }
    )

    submeter_artifact = data.models["submeter"]
    submeter_variant = _selected_variant(
        data.models, "submeter", submeter_model
    )
    submeter_entry = submeter_artifact["variants"][submeter_variant]
    submeter_features = _features_for_live_model(
        history, origin, submeter_artifact, submeter_entry
    )
    submeter_values = np.asarray(
        submeter_entry["pipeline"].predict(submeter_features), dtype=float
    )
    meter_columns = submeter_artifact["meter_columns"]
    if submeter_values.shape != (HORIZON, len(meter_columns)):
        raise ValueError(
            "Saved sub-meter model returned an unexpected prediction shape"
        )
    submeter_predictions = pd.DataFrame(
        submeter_values,
        columns=[f"forecast_{column}" for column in meter_columns],
    )
    submeter_predictions.insert(0, "timestamp", forecast["timestamp"])
    return forecast, level_table, submeter_predictions


def _forecast_view(
    data: AppData,
    date: str,
    forecast_model: str,
    classification_model: str,
    submeter_model: str,
) -> tuple[str, go.Figure, pd.DataFrame, pd.DataFrame, go.Figure, pd.DataFrame]:
    forecast, class_predictions, meter_predictions = _live_predictions(
        data, date, forecast_model, classification_model, submeter_model
    )
    forecast["lower_kwh"] = forecast["lower_kwh"].clip(lower=0)
    forecast["upper_kwh"] = forecast["upper_kwh"].clip(lower=0)

    actual_count = int(forecast["actual_energy_kwh"].notna().sum())
    clipped_count = int(
        (
            forecast["forecast_kwh"].notna()
            & forecast["forecast_kwh"].lt(0)
        ).sum()
    )
    interval_note = (
        "LightGBM's saved-model 10-90% interval is shown."
        if forecast_model == "lightgbm"
        else "Ridge does not produce an uncertainty interval."
    )
    actual_note = (
        f"Actual readings are unavailable for **{date}**; the live forecast "
        "uses only pre-date history."
        if actual_count == 0
        else f"**{actual_count}/24** actual hourly readings are available."
    )
    clipping_note = (
        f"{clipped_count} negative forecast estimates were set to 0 kWh."
        if clipped_count
        else "No negative forecast estimates needed adjustment."
    )
    forecast_display_name = _readable_model_name(forecast_model)
    status = (
        f"Generated live **{forecast_display_name}** predictions from the saved model; "
        f"{actual_note} {interval_note} {clipping_note}"
    )

    hours = forecast["timestamp"].dt.strftime("%H:%M")
    forecast_table = pd.DataFrame(
        {
            "Hour": hours,
            "Actual kWh": forecast["actual_energy_kwh"],
            "Forecast kWh": forecast["forecast_energy_kwh"],
        }
    )
    if forecast["lower_kwh"].notna().any():
        forecast_table["Lower kWh"] = forecast["lower_kwh"]
        forecast_table["Upper kWh"] = forecast["upper_kwh"]
    forecast_table = forecast_table.round(2)

    class_table = pd.DataFrame(
        {
            "Hour": class_predictions["timestamp"].dt.strftime("%H:%M"),
            "Actual level": class_predictions["actual_level"],
            "Predicted level": class_predictions["predicted_level"],
        }
    )
    allocation_figure = go.Figure()
    allocation_table = pd.DataFrame(
        columns=[
            "Hour",
            "Forecast Wh",
            "Kitchen Wh",
            "Laundry Wh",
            "Water/AC Wh",
            "Other Wh",
        ]
    )
    if not meter_predictions.empty:
        totals = forecast[
            ["timestamp", "forecast_energy_kwh"]
        ]
        meters = meter_predictions[["timestamp", *METER_COLUMNS]]
        combined = totals.merge(meters, on="timestamp", how="inner")
        allocation_rows = []
        for row in combined.itertuples(index=False):
            total_wh, shares, other_wh = reconcile_submeter_shares(
                row.forecast_energy_kwh,
                np.asarray(
                    [
                        row.forecast_sub_metering_1_wh,
                        row.forecast_sub_metering_2_wh,
                        row.forecast_sub_metering_3_wh,
                    ]
                ),
            )
            allocation_rows.append(
                [
                    row.timestamp.strftime("%H:%M"),
                    total_wh,
                    *shares.tolist(),
                    other_wh,
                ]
            )
        allocation_table = pd.DataFrame(
            allocation_rows,
            columns=[
                "Hour",
                "Forecast Wh",
                "Kitchen Wh",
                "Laundry Wh",
                "Water/AC Wh",
                "Other Wh",
            ],
        )
        share_columns = [
            "Kitchen Wh",
            "Laundry Wh",
            "Water/AC Wh",
            "Other Wh",
        ]
        daily_total_wh = float(allocation_table["Forecast Wh"].sum())
        if daily_total_wh > 0:
            daily_shares = (
                allocation_table[share_columns].sum(axis=0)
                / daily_total_wh
                * 100
            )
        else:
            daily_shares = pd.Series(0.0, index=share_columns)
        allocation_table = allocation_table.round(2)
        allocation_figure.add_trace(
            go.Bar(
                x=METER_LABELS + ("Other",),
                y=daily_shares.to_numpy(),
                text=[f"{share:.2f}%" for share in daily_shares],
                textposition="outside",
                hovertemplate="%{x}<br>Daily share: %{y:.2f}%<extra></extra>",
                showlegend=False,
            )
        )
        allocation_figure.update_layout(
            title="Daily forecast energy share by meter",
            xaxis_title="Sub-meter",
            yaxis_title="Share of daily forecast (%)",
            yaxis={"range": [0, 100], "tickformat": ".2f"},
        )

    return (
        status,
        _forecast_figure(forecast, forecast_display_name),
        forecast_table,
        class_table,
        allocation_figure,
        allocation_table,
    )


def _day_type_view(
    data: AppData, date: str, method_label: str
) -> tuple[str, go.Figure, pd.DataFrame, pd.DataFrame]:
    method = "kmeans" if method_label == "K-means" else "hierarchical"
    config_id = f"magnitude_{method}_k2"
    selected_date = pd.Timestamp(date)
    day_rows = data.day_candidate_labels.loc[
        data.day_candidate_labels["date"].eq(selected_date)
        & data.day_candidate_labels["config_id"].eq(config_id)
    ]
    if day_rows.empty:
        status = (
            f"No **{method_label}** day-type label is available for {date}; "
            "the day is incomplete or was not part of the saved analysis."
        )
    else:
        cluster = int(day_rows.iloc[0]["cluster"])
        status = (
            f"Saved {method_label} magnitude-based k=2 result for **{date}**: "
            f"cluster {cluster}. Cluster numbers are descriptive labels, not "
            "weekday/weekend or season names."
        )

    curves = data.day_average_curves.loc[
        data.day_average_curves["config_id"].eq(config_id)
    ]
    cluster_energy = curves.groupby("cluster")["mean_energy_kwh"].sum()
    if len(cluster_energy) != 2:
        raise ValueError(f"Expected two average curves for {config_id}")
    higher_cluster = int(cluster_energy.idxmax())
    lower_cluster = int(cluster_energy.idxmin())
    cluster_names = {
        higher_cluster: "Higher use",
        lower_cluster: "Lower use",
    }
    if not day_rows.empty:
        cluster = int(day_rows.iloc[0]["cluster"])
        status = (
            f"{method_label} day type for **{date}**: "
            f"**{cluster_names[cluster]}**. Names are based on the training "
            "average daily energy."
        )

    figure = go.Figure()
    for cluster, group in curves.groupby("cluster"):
        figure.add_trace(
            go.Scatter(
                x=group["hour"],
                y=group["mean_energy_kwh"],
                mode="lines+markers",
                name=cluster_names[int(cluster)],
            )
        )
    selected_curve = _date_hours(data.hourly, date)
    if selected_curve["actual_energy_kwh"].notna().any():
        figure.add_trace(
            go.Scatter(
                x=selected_curve["timestamp"].dt.hour,
                y=selected_curve["actual_energy_kwh"],
                mode="lines+markers",
                name=f"{date} actual",
                connectgaps=False,
                line={"color": "#c44e52", "width": 3},
            )
        )
    figure.update_layout(
        title=f"Day type averages and {date} actual curve",
        xaxis_title="Hour of day",
        yaxis_title="Average energy (kWh)",
    )
    calendar = data.day_calendar_shares.loc[
        data.day_calendar_shares["config_id"].eq(config_id),
        ["cluster", "dimension", "category", "category_days", "share_percent"],
    ].copy()
    calendar["cluster"] = calendar["cluster"].map(cluster_names)
    calendar = calendar.rename(columns={"cluster": "Day type"}).reset_index(
        drop=True
    )
    comparison = data.day_model_comparison.loc[
        data.day_model_comparison["config_id"].eq(config_id),
        [
            "method",
            "k",
            "silhouette",
            "davies_bouldin",
            "min_cluster_days",
            "max_cluster_days",
            "training_days",
        ],
    ].round(3).reset_index(drop=True)
    return status, figure, calendar, comparison


def _anomaly_view(
    data: AppData, detector_label: str
) -> tuple[str, go.Figure, pd.DataFrame]:
    flag_column = (
        "dbscan_anomaly"
        if detector_label == "DBSCAN"
        else "isolation_forest_anomaly"
    )
    test_days = data.anomaly_labels.loc[
        data.anomaly_labels["period"].eq("post_test_start")
    ].sort_values("date")
    flagged = test_days.loc[test_days[flag_column].astype(bool)].copy()
    flagged["detector"] = detector_label
    status = (
        f"**{len(flagged)}** of **{len(test_days)}** complete post-cutoff days "
        f"are flagged by {detector_label}. These are candidate anomalies, "
        "not verified faults; incomplete days are not classified."
    )
    figure = go.Figure()
    complete_days = test_days.set_index("date").sort_index()
    calendar = pd.date_range(
        complete_days.index.min(), complete_days.index.max(), freq="D"
    )
    daily_energy = complete_days["daily_energy_kwh"].reindex(calendar)
    figure.add_trace(
        go.Scatter(
            x=calendar,
            y=daily_energy,
            name="Complete-day energy",
            mode="lines",
            connectgaps=False,
        )
    )
    figure.add_trace(
        go.Scatter(
            x=flagged["date"],
            y=flagged["daily_energy_kwh"],
            name=f"{detector_label} flagged",
            mode="markers",
            marker={"size": 9, "color": "#c44e52"},
        )
    )
    figure.update_layout(
        title=f"Post-cutoff daily energy and {detector_label} flags",
        xaxis_title="Date",
        yaxis_title="Daily energy (kWh)",
    )
    columns = [
        "date",
        "daily_energy_kwh",
        "dbscan_anomaly",
        "isolation_forest_anomaly",
        "agreement",
    ]
    return status, figure, flagged[columns].reset_index(drop=True)


def _baseline_cv_mean(scores: pd.DataFrame) -> float | None:
    baseline = scores.loc[scores["model"].eq("same_hour_last_week")]
    if baseline.empty:
        return None
    return float(baseline["primary_score"].mean())


def _paired_test_keys(data: AppData) -> pd.DataFrame:
    baseline_source = data.forecast_predictions.loc[
        data.forecast_predictions["model"].eq("lightgbm_without_cluster")
        & data.forecast_predictions["same_hour_last_week_kwh"].notna()
        & data.forecast_predictions["actual_kwh"].notna(),
        ["origin", "timestamp"],
    ]
    return baseline_source.drop_duplicates().reset_index(drop=True)


def _common_keys(
    keys: pd.DataFrame,
    frame: pd.DataFrame,
    variants: list[str],
    required_columns: list[str],
) -> pd.DataFrame:
    common = keys.copy()
    for variant in variants:
        available = frame.loc[
            frame["model"].eq(variant),
            ["origin", "timestamp", *required_columns],
        ].dropna()
        common = common.merge(
            available[["origin", "timestamp"]],
            on=["origin", "timestamp"],
            how="inner",
            validate="one_to_one",
        )
    return common


def _regression_scores(
    actual: pd.Series, predicted: pd.Series
) -> dict[str, float]:
    return {
        "MAE": float(mean_absolute_error(actual, predicted)),
        "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
        "R2": float(r2_score(actual, predicted)),
    }


def _readable_model_name(variant: str) -> str:
    core = variant.removesuffix("_with_cluster").removesuffix(
        "_without_cluster"
    )
    return {
        "ridge": "Ridge",
        "lightgbm": "LightGBM",
        "random_forest": "Random Forest",
    }.get(core, variant)


def _cluster_feature_name(entry: dict[str, Any]) -> str:
    return "Yes" if entry["cluster_feature"] else "No"


def _model_comparison(data: AppData, task_label: str) -> pd.DataFrame:
    keys = _paired_test_keys(data)

    if task_label == "Forecast":
        rows = []
        variants = list(data.models["forecast"]["variants"])
        common = _common_keys(
            keys,
            data.forecast_predictions,
            variants,
            ["actual_kwh", "forecast_kwh"],
        )
        for variant, entry in data.models["forecast"]["variants"].items():
            paired = data.forecast_predictions.loc[
                data.forecast_predictions["model"].eq(variant)
            ].merge(common, on=["origin", "timestamp"], validate="one_to_one")
            scores = _regression_scores(
                paired["actual_kwh"], paired["forecast_kwh"]
            )
            rows.append(
                {
                    "Model": _readable_model_name(variant),
                    "Cluster feature": _cluster_feature_name(entry),
                    "CV MAE (kWh)": entry["cv_primary_score"],
                    "Paired test MAE (kWh)": scores["MAE"],
                    "Paired test RMSE (kWh)": scores["RMSE"],
                    "Paired test R2": scores["R2"],
                    "Paired test rows": len(paired),
                }
            )
        baseline_rows = data.forecast_predictions.loc[
            data.forecast_predictions["model"].eq("lightgbm_without_cluster")
        ].merge(common, on=["origin", "timestamp"], validate="one_to_one")
        baseline_scores = _regression_scores(
            baseline_rows["actual_kwh"],
            baseline_rows["same_hour_last_week_kwh"],
        )
        rows.append(
            {
                "Model": "Same hour last week",
                "Cluster feature": "Not used",
                "CV MAE (kWh)": _baseline_cv_mean(data.forecast_cv_scores),
                "Paired test MAE (kWh)": baseline_scores["MAE"],
                "Paired test RMSE (kWh)": baseline_scores["RMSE"],
                "Paired test R2": baseline_scores["R2"],
                "Paired test rows": len(baseline_rows),
            }
        )
        return pd.DataFrame(rows).round(3)

    if task_label == "Hourly classification":
        rows = []
        variants = list(data.models["classification"]["variants"])
        variants_with_baseline = [*variants, "same_hour_last_week"]
        common = _common_keys(
            keys,
            data.classification_predictions,
            variants_with_baseline,
            ["actual_level", "predicted_level"],
        )
        for variant, entry in data.models["classification"]["variants"].items():
            paired = data.classification_predictions.loc[
                data.classification_predictions["model"].eq(variant)
            ].merge(common, on=["origin", "timestamp"], validate="one_to_one")
            rows.append(
                {
                    "Model": _readable_model_name(variant),
                    "Cluster feature": _cluster_feature_name(entry),
                    "CV macro-F1": entry["cv_primary_score"],
                    "Paired test accuracy": accuracy_score(
                        paired["actual_level"], paired["predicted_level"]
                    ),
                    "Paired test macro-F1": f1_score(
                        paired["actual_level"],
                        paired["predicted_level"],
                        labels=list(LEVEL_NAMES),
                        average="macro",
                        zero_division=0,
                    ),
                    "Paired test rows": len(paired),
                }
            )
        baseline = data.classification_predictions.loc[
            data.classification_predictions["model"].eq(
                "same_hour_last_week"
            )
        ].merge(common, on=["origin", "timestamp"], validate="one_to_one")
        rows.append(
            {
                "Model": "Same hour last week",
                "Cluster feature": "Not used",
                "CV macro-F1": _baseline_cv_mean(
                    data.classification_cv_scores
                ),
                "Paired test accuracy": accuracy_score(
                    baseline["actual_level"], baseline["predicted_level"]
                ),
                "Paired test macro-F1": f1_score(
                    baseline["actual_level"],
                    baseline["predicted_level"],
                    labels=list(LEVEL_NAMES),
                    average="macro",
                    zero_division=0,
                ),
                "Paired test rows": len(baseline),
            }
        )
        return pd.DataFrame(rows).round(3)

    if task_label == "Sub-meter regression":
        rows = []
        variants = list(data.models["submeter"]["variants"])
        for meter_number, meter_label in enumerate(
            ("Kitchen", "Laundry", "Water heater / AC"), start=1
        ):
            actual_column = f"actual_sub_metering_{meter_number}_wh"
            prediction_column = f"forecast_sub_metering_{meter_number}_wh"
            baseline_column = (
                f"same_hour_last_week_sub_metering_{meter_number}_wh"
            )
            common = _common_keys(
                keys,
                data.submeter_predictions,
                variants,
                [actual_column, prediction_column, baseline_column],
            )
            for variant, entry in data.models["submeter"]["variants"].items():
                paired = data.submeter_predictions.loc[
                    data.submeter_predictions["model"].eq(variant)
                ].merge(common, on=["origin", "timestamp"], validate="one_to_one")
                scores = _regression_scores(
                    paired[actual_column], paired[prediction_column]
                )
                rows.append(
                    {
                        "Model": _readable_model_name(variant),
                        "Cluster feature": _cluster_feature_name(entry),
                        "Meter": meter_label,
                        "CV mean MAE (Wh)": entry["cv_primary_score"],
                        "Paired test MAE (Wh)": scores["MAE"],
                        "Paired test RMSE (Wh)": scores["RMSE"],
                        "Paired test R2": scores["R2"],
                        "Paired test rows": len(paired),
                    }
                )
            baseline_source = data.submeter_predictions.loc[
                data.submeter_predictions["model"].eq(variants[0])
            ].merge(common, on=["origin", "timestamp"], validate="one_to_one")
            baseline_scores = _regression_scores(
                baseline_source[actual_column],
                baseline_source[baseline_column],
            )
            rows.append(
                {
                    "Model": "Same hour last week",
                    "Cluster feature": "Not used",
                    "Meter": meter_label,
                    "CV mean MAE (Wh)": _baseline_cv_mean(
                        data.submeter_cv_scores
                    ),
                    "Paired test MAE (Wh)": baseline_scores["MAE"],
                    "Paired test RMSE (Wh)": baseline_scores["RMSE"],
                    "Paired test R2": baseline_scores["R2"],
                    "Paired test rows": len(baseline_source),
                }
            )
        return pd.DataFrame(rows).round(3)

    raise ValueError(f"Unknown comparison task: {task_label}")


def build_app(data: AppData) -> gr.Blocks:
    test_dates = data.test_dates
    default_date = next(
        (
            date
            for date in test_dates
            if not _rows_for_origin(
                data.forecast_predictions,
                date,
                _selected_variant(data.models, "forecast", "lightgbm"),
            ).empty
        ),
        test_dates[0] if test_dates else None,
    )
    model_options = {
        "Forecast": [("Ridge", "ridge"), ("LightGBM", "lightgbm")],
        "Classification": [
            ("Random Forest", "random_forest"),
            ("LightGBM", "lightgbm"),
        ],
        "Sub-meter regression": [
            ("Ridge", "ridge"),
            ("Random Forest", "random_forest"),
        ],
    }
    with gr.Blocks(title="Household Energy Forecast Explorer") as demo:
        gr.Markdown(
            "# Household Energy Forecast Explorer\n"
            "Choose a date and models to see a live 24-hour electricity "
            "forecast, hourly levels, sub-meter shares, day types, unusual "
            "days, and model comparisons. Predictions use only information "
            "available before the chosen date. The app does not train models "
            "or download data."
        )
        with gr.Tab("24-hour forecast"):
            with gr.Row():
                forecast_date = gr.Dropdown(
                    choices=test_dates,
                    value=default_date,
                    label="Test forecast start date",
                )
                forecast_model = gr.Dropdown(
                    choices=model_options["Forecast"],
                    value="lightgbm",
                    label="Forecast model",
                )
                classification_model = gr.Dropdown(
                    choices=model_options["Classification"],
                    value="lightgbm",
                    label="Hourly-level classifier",
                )
                submeter_model = gr.Dropdown(
                    choices=model_options["Sub-meter regression"],
                    value="random_forest",
                    label="Sub-meter regressor",
                )
            forecast_button = gr.Button("Show selected test date", variant="primary")
            forecast_status = gr.Markdown()
            forecast_plot = gr.Plot()
            forecast_table = gr.Dataframe(
                label="Hourly forecast - actual values are explicitly labeled",
                interactive=False,
            )
            class_table = gr.Dataframe(
                label="Hourly level classification - actual vs predicted",
                interactive=False,
            )
            gr.Markdown(
                "Sub-meter model outputs are clipped at zero. If their sum "
                "exceeds the nonnegative forecast total, the three meter "
                "shares are scaled proportionally; **Other** is the remaining "
                "energy. Thus all four nonnegative shares sum to the displayed "
                "forecast allocation total."
            )
            allocation_plot = gr.Plot()
            allocation_table = gr.Dataframe(
                label="Nonnegative forecast allocation (Wh)",
                interactive=False,
            )
            live_inputs = [
                forecast_date,
                forecast_model,
                classification_model,
                submeter_model,
            ]
            live_outputs = [
                forecast_status,
                forecast_plot,
                forecast_table,
                class_table,
                allocation_plot,
                allocation_table,
            ]
            live_fn = lambda date, forecast, classifier, meter: _forecast_view(
                data, date, forecast, classifier, meter
            )
            forecast_button.click(
                fn=live_fn, inputs=live_inputs, outputs=live_outputs
            )
            for component in (
                forecast_date,
                forecast_model,
                classification_model,
                submeter_model,
            ):
                component.change(
                    fn=live_fn, inputs=live_inputs, outputs=live_outputs
                )
            demo.load(
                fn=live_fn, inputs=live_inputs, outputs=live_outputs
            )

        with gr.Tab("Day types"):
            with gr.Row():
                day_date = gr.Dropdown(
                    choices=test_dates,
                    value=default_date,
                    label="Test date",
                )
                day_method = gr.Dropdown(
                    choices=["K-means", "Hierarchical (Ward)"],
                    value="K-means",
                    label="Day-type clustering method",
                )
            day_button = gr.Button("Show day-type analysis")
            day_status = gr.Markdown()
            day_plot = gr.Plot()
            day_shares = gr.Dataframe(
                label="Training cluster calendar composition",
                interactive=False,
            )
            day_metrics = gr.Dataframe(
                label="Training selection metrics",
                interactive=False,
            )
            day_button.click(
                fn=lambda date, method: _day_type_view(data, date, method),
                inputs=[day_date, day_method],
                outputs=[day_status, day_plot, day_shares, day_metrics],
            )

        with gr.Tab("Abnormal days"):
            detector = gr.Dropdown(
                choices=["DBSCAN", "Isolation Forest"],
                value="DBSCAN",
                label="Anomaly detector",
            )
            anomaly_button = gr.Button("Show test-period flags")
            anomaly_status = gr.Markdown()
            anomaly_plot = gr.Plot()
            anomaly_table = gr.Dataframe(
                label="Flagged complete test days - flags are not ground truth",
                interactive=False,
            )
            anomaly_button.click(
                fn=lambda selected: _anomaly_view(data, selected),
                inputs=[detector],
                outputs=[anomaly_status, anomaly_plot, anomaly_table],
            )

        with gr.Tab("Model comparison"):
            comparison_task = gr.Dropdown(
                choices=[
                    "Forecast",
                    "Hourly classification",
                    "Sub-meter regression",
                ],
                value="Forecast",
                label="Supervised task",
            )
            comparison_button = gr.Button("Compare models")
            gr.Markdown(
                "Each model and the baseline use the same test rows where the "
                "baseline is available. CV scores are separate earlier "
                "validation results."
            )
            comparison_table = gr.Dataframe(
                label="Model comparison",
                interactive=False,
                wrap=True,
                column_widths=[
                    "180px",
                    "120px",
                    "125px",
                    "145px",
                    "145px",
                    "120px",
                    "105px",
                    "105px",
                ],
                show_fullscreen_button=True,
            )
            comparison_button.click(
                fn=lambda task: _model_comparison(data, task),
                inputs=[comparison_task],
                outputs=[comparison_table],
            )
    return demo


def main() -> None:
    data = load_app_data()
    demo = build_app(data)
    hosted = bool(os.environ.get("SPACE_ID"))
    demo.launch(
        server_name="0.0.0.0" if hosted else "127.0.0.1",
        server_port=int(os.environ.get("PORT", "7860")),
        share=False,
    )


if __name__ == "__main__":
    main()

"""Leakage-safe supervised forecasting, classification, and sub-meter models."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_fscore_support,
    r2_score,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data_preparation import METER_OUTPUT_NAMES
from src.day_analysis import (
    TEST_START,
    FittedDayClusterer,
    build_complete_daily_curves,
    fit_chosen_day_clustering,
)


HORIZON = 24
CV_SPLITS = 3
RANDOM_STATE = 42
ENERGY_COLUMN = "energy_kwh"
METER_COLUMNS = list(METER_OUTPUT_NAMES.values())
LEVEL_NAMES = ("Low", "Medium", "High", "Peak")
CLUSTER_COLUMN = "previous_day_cluster"
NUMERIC_FEATURES = [
    "horizon",
    "horizon_sin",
    "horizon_cos",
    "target_hour_sin",
    "target_hour_cos",
    "target_weekday_sin",
    "target_weekday_cos",
    "target_dayofyear_sin",
    "target_dayofyear_cos",
    "target_month_sin",
    "target_month_cos",
    "target_is_weekend",
    "history_lag_1h_kwh",
    "history_lag_24h_kwh",
    "history_lag_168h_kwh",
    "history_rolling_mean_24h_kwh",
    "history_rolling_std_24h_kwh",
    "history_rolling_mean_168h_kwh",
    "same_hour_last_week_kwh",
]


def _read_hourly(hourly: pd.DataFrame) -> pd.DataFrame:
    if "timestamp" in hourly.columns:
        hourly = hourly.copy()
        hourly["timestamp"] = pd.to_datetime(hourly["timestamp"], errors="raise")
        hourly = hourly.set_index("timestamp")
    if not isinstance(hourly.index, pd.DatetimeIndex):
        raise TypeError("Hourly input must have a DatetimeIndex or timestamp column")
    if ENERGY_COLUMN not in hourly.columns:
        raise ValueError(f"Hourly input must include {ENERGY_COLUMN}")
    if hourly.index.has_duplicates:
        raise ValueError("Hourly input must not contain duplicate timestamps")
    return hourly.sort_index()


def complete_origin_dates(
    hourly: pd.DataFrame,
    target_columns: Iterable[str] = (ENERGY_COLUMN,),
) -> pd.DatetimeIndex:
    """Return midnight origins whose full target day is observed."""
    data = _read_hourly(hourly)
    missing = sorted(set(target_columns) - set(data.columns))
    if missing:
        raise ValueError(f"Hourly input is missing target columns: {missing}")
    counts = data[list(target_columns)].resample("D").count()
    complete = counts.eq(24).all(axis=1)
    return pd.DatetimeIndex(counts.index[complete], name="origin")


def _value_at(series: pd.Series, timestamp: pd.Timestamp) -> float:
    value = series.get(timestamp, np.nan)
    return float(value) if pd.notna(value) else np.nan


def _rolling_summary(
    energy: pd.Series,
    origin: pd.Timestamp,
    window: int,
    min_periods: int,
) -> tuple[float, float]:
    index = pd.date_range(
        end=origin - pd.Timedelta(hours=1),
        periods=window,
        freq="h",
    )
    values = energy.reindex(index)
    if values.count() < min_periods:
        return np.nan, np.nan
    return float(values.mean()), float(values.std())


def build_origin_features(
    hourly: pd.DataFrame,
    origins: Iterable[pd.Timestamp],
) -> pd.DataFrame:
    """Build 24 rows per origin using only prior energy and known calendar values."""
    data = _read_hourly(hourly)
    energy = data[ENERGY_COLUMN]
    rows: list[dict[str, Any]] = []
    for raw_origin in pd.DatetimeIndex(origins).unique().sort_values():
        origin = raw_origin.normalize()
        history = energy.loc[energy.index < origin]
        lag_1 = _value_at(energy, origin - pd.Timedelta(hours=1))
        lag_24 = _value_at(energy, origin - pd.Timedelta(hours=24))
        lag_168 = _value_at(energy, origin - pd.Timedelta(hours=168))
        rolling_mean_24, rolling_std_24 = _rolling_summary(
            energy, origin, 24, 18
        )
        rolling_mean_168, _ = _rolling_summary(energy, origin, 168, 126)
        if not history.empty and history.index.max() >= origin:
            raise RuntimeError("Origin history unexpectedly includes forecast-period data")

        for horizon in range(1, HORIZON + 1):
            timestamp = origin + pd.Timedelta(hours=horizon - 1)
            last_week_timestamp = timestamp - pd.Timedelta(hours=168)
            if last_week_timestamp >= origin:
                raise RuntimeError("Same-hour-last-week input is not pre-origin")
            weekday = timestamp.dayofweek
            day_of_year = timestamp.dayofyear
            month = timestamp.month
            rows.append(
                {
                    "origin": origin,
                    "horizon": horizon,
                    "timestamp": timestamp,
                    "horizon_sin": np.sin(2 * np.pi * horizon / HORIZON),
                    "horizon_cos": np.cos(2 * np.pi * horizon / HORIZON),
                    "target_hour_sin": np.sin(
                        2 * np.pi * timestamp.hour / 24
                    ),
                    "target_hour_cos": np.cos(
                        2 * np.pi * timestamp.hour / 24
                    ),
                    "target_weekday_sin": np.sin(2 * np.pi * weekday / 7),
                    "target_weekday_cos": np.cos(2 * np.pi * weekday / 7),
                    "target_dayofyear_sin": np.sin(
                        2 * np.pi * day_of_year / 365.25
                    ),
                    "target_dayofyear_cos": np.cos(
                        2 * np.pi * day_of_year / 365.25
                    ),
                    "target_month_sin": np.sin(2 * np.pi * month / 12),
                    "target_month_cos": np.cos(2 * np.pi * month / 12),
                    "target_is_weekend": int(weekday >= 5),
                    "history_lag_1h_kwh": lag_1,
                    "history_lag_24h_kwh": lag_24,
                    "history_lag_168h_kwh": lag_168,
                    "history_rolling_mean_24h_kwh": rolling_mean_24,
                    "history_rolling_std_24h_kwh": rolling_std_24,
                    "history_rolling_mean_168h_kwh": rolling_mean_168,
                    "same_hour_last_week_kwh": _value_at(
                        energy, last_week_timestamp
                    ),
                }
            )
    return pd.DataFrame(rows)


def _daily_curve_cluster_features(
    hourly: pd.DataFrame,
    origins: Iterable[pd.Timestamp],
    train_curves: pd.DataFrame,
    clusterer: FittedDayClusterer,
) -> dict[pd.Timestamp, str]:
    """Label each origin from its prior complete day; incomplete means unknown."""
    data = _read_hourly(hourly)
    curves, _ = build_complete_daily_curves(data)
    train_labels = np.asarray(clusterer.train_labels)
    if len(train_labels) != len(train_curves):
        raise ValueError("Cluster labels and fold training curves are not aligned")

    daily_energy = train_curves.sum(axis=1)
    means = {
        int(label): float(daily_energy.iloc[np.flatnonzero(train_labels == label)].mean())
        for label in np.unique(train_labels)
    }
    ordered_labels = sorted(means, key=lambda label: (means[label], label))
    label_names = {
        label: f"cluster_{rank + 1}"
        for rank, label in enumerate(ordered_labels)
    }
    trained_by_date = {
        date: label_names[int(label)]
        for date, label in zip(train_curves.index, train_labels)
    }

    requested_previous_days = pd.DatetimeIndex(origins).normalize().unique()
    requested_previous_days = requested_previous_days - pd.Timedelta(days=1)
    complete_previous = curves.reindex(requested_previous_days).dropna()
    later_dates = complete_previous.index.difference(train_curves.index)
    predicted_labels: dict[pd.Timestamp, str] = {}
    if len(later_dates):
        labels = clusterer.predict(complete_previous.loc[later_dates])
        predicted_labels = {
            date: label_names[int(label)]
            for date, label in zip(later_dates, labels)
        }

    result = {}
    for origin in pd.DatetimeIndex(origins).normalize().unique():
        previous_day = origin - pd.Timedelta(days=1)
        if previous_day in trained_by_date:
            result[origin] = trained_by_date[previous_day]
        elif previous_day in predicted_labels:
            result[origin] = predicted_labels[previous_day]
        else:
            result[origin] = "unknown"
    return result


def _features_for_origins(
    base_features: pd.DataFrame,
    origins: Iterable[pd.Timestamp],
    cluster_by_origin: dict[pd.Timestamp, str] | None,
    with_cluster: bool,
) -> pd.DataFrame:
    origin_index = pd.DatetimeIndex(origins).normalize()
    selected = base_features.loc[base_features["origin"].isin(origin_index)].copy()
    if with_cluster:
        if cluster_by_origin is None:
            raise ValueError("Cluster features requested without a fitted fold clusterer")
        selected[CLUSTER_COLUMN] = (
            selected["origin"].map(cluster_by_origin).fillna("unknown")
        )
    return selected.reset_index(drop=True)


def _target_values(
    hourly: pd.DataFrame,
    features: pd.DataFrame,
    columns: Iterable[str],
) -> np.ndarray:
    data = _read_hourly(hourly)
    columns = list(columns)
    missing = sorted(set(columns) - set(data.columns))
    if missing:
        raise ValueError(f"Hourly input is missing target columns: {missing}")
    timestamps = pd.DatetimeIndex(features["timestamp"])
    return data.reindex(timestamps)[columns].to_numpy(dtype=float)


def _last_week_meter_values(
    hourly: pd.DataFrame,
    features: pd.DataFrame,
) -> np.ndarray:
    data = _read_hourly(hourly)
    timestamps = pd.DatetimeIndex(features["timestamp"]) - pd.Timedelta(hours=168)
    return data.reindex(timestamps)[METER_COLUMNS].to_numpy(dtype=float)


def _numeric_columns(with_cluster: bool) -> list[str]:
    return list(NUMERIC_FEATURES) + ([CLUSTER_COLUMN] if with_cluster else [])


def _make_pipeline(
    task: str,
    model_name: str,
    parameters: dict[str, Any],
    with_cluster: bool,
) -> Pipeline:
    numeric = list(NUMERIC_FEATURES)
    transformers: list[tuple[str, Any, list[str]]] = [
        (
            "numeric",
            Pipeline(
                [
                    (
                        "imputer",
                        SimpleImputer(
                            strategy="median",
                            keep_empty_features=True,
                        ),
                    ),
                    ("scaler", StandardScaler()),
                ]
            ),
            numeric,
        )
    ]
    if with_cluster:
        transformers.append(
            (
                "cluster",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
                [CLUSTER_COLUMN],
            )
        )
    preprocessor = ColumnTransformer(
        transformers,
        remainder="drop",
        sparse_threshold=0.3,
    )
    preprocessor.set_output(transform="pandas")

    if model_name == "ridge":
        estimator: Any = Ridge(alpha=float(parameters["alpha"]))
    elif model_name == "lightgbm":
        lgbm_parameters = {
            "n_estimators": int(parameters["n_estimators"]),
            "num_leaves": int(parameters.get("num_leaves", 15)),
            "learning_rate": 0.05,
            "max_depth": -1,
            "random_state": RANDOM_STATE,
            "n_jobs": 1,
            "verbosity": -1,
        }
        if task == "classification":
            estimator = LGBMClassifier(
                **lgbm_parameters,
                class_weight="balanced",
            )
        else:
            objective = parameters.get("objective", "regression")
            if objective == "quantile":
                estimator = LGBMRegressor(
                    **lgbm_parameters,
                    objective="quantile",
                    alpha=float(parameters["quantile"]),
                )
            else:
                estimator = LGBMRegressor(
                    **lgbm_parameters,
                    objective="regression",
                )
    elif model_name == "random_forest":
        forest_parameters = {
            "n_estimators": int(parameters["n_estimators"]),
            "max_depth": parameters.get("max_depth"),
            "random_state": RANDOM_STATE,
            "n_jobs": 1,
        }
        if task == "classification":
            estimator = RandomForestClassifier(
                **forest_parameters,
                class_weight="balanced_subsample",
            )
        else:
            estimator = RandomForestRegressor(**forest_parameters)
    else:
        raise ValueError(f"Unknown model: {model_name}")
    return Pipeline(
        [
            ("preprocessor", preprocessor),
            ("estimator", estimator),
        ]
    )


def _candidate_settings(task: str, model_name: str) -> list[dict[str, Any]]:
    if model_name == "ridge":
        return [{"alpha": alpha} for alpha in (1.0, 10.0, 100.0)]
    if model_name == "lightgbm":
        return [
            {"n_estimators": count, "num_leaves": 15}
            for count in (120, 240)
        ]
    if model_name == "random_forest":
        if task == "classification":
            return [
                {"n_estimators": count, "max_depth": depth}
                for count, depth in ((60, 10), (100, 12))
            ]
        return [
            {"n_estimators": count, "max_depth": depth}
            for count, depth in ((60, 8), (100, 10))
        ]
    raise ValueError(f"No candidate settings for {model_name}")


def _level_thresholds(training_energy: np.ndarray) -> np.ndarray:
    finite = training_energy[np.isfinite(training_energy)]
    if not len(finite):
        raise ValueError("No finite training energy values for level thresholds")
    thresholds = np.quantile(finite, [0.25, 0.50, 0.75])
    if np.any(np.diff(thresholds) <= 0):
        raise ValueError("Training energy quantiles do not define four distinct levels")
    return thresholds


def _energy_levels(values: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    return np.searchsorted(thresholds, values, side="right").astype(int)


def _primary_score(
    task: str,
    truth: np.ndarray,
    prediction: np.ndarray,
) -> float:
    if task == "classification":
        return float(
            f1_score(
                truth,
                prediction,
                labels=np.arange(4),
                average="macro",
                zero_division=0,
            )
        )
    errors = np.abs(np.asarray(truth, dtype=float) - np.asarray(prediction, dtype=float))
    if errors.ndim == 1:
        return float(np.mean(errors))
    return float(np.mean(np.mean(errors, axis=0)))


def _fit_fold_clusterer(
    hourly: pd.DataFrame,
    daily_curves: pd.DataFrame,
    configuration: dict[str, Any],
    fold_start: pd.Timestamp,
) -> tuple[pd.DataFrame, FittedDayClusterer]:
    train_curves = daily_curves.loc[daily_curves.index < fold_start]
    if len(train_curves) < max(5, int(configuration["k"])):
        raise ValueError(
            f"Not enough complete training-day curves before {fold_start.date()} "
            "to refit the fold clusterer"
        )
    clusterer = fit_chosen_day_clustering(train_curves, configuration)
    return train_curves, clusterer


def _task_targets(
    hourly: pd.DataFrame,
    features: pd.DataFrame,
    task: str,
) -> np.ndarray:
    columns = (
        [ENERGY_COLUMN]
        if task in ("forecast", "classification")
        else METER_COLUMNS
    )
    return _target_values(hourly, features, columns)


def _cv_select_task(
    task: str,
    hourly: pd.DataFrame,
    base_features: pd.DataFrame,
    origins: pd.DatetimeIndex,
    daily_curves: pd.DataFrame,
    cluster_configuration: dict[str, Any],
    model_names: tuple[str, ...],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, dict[str, Any]]]:
    splitter = TimeSeriesSplit(n_splits=CV_SPLITS)
    rows: list[dict[str, Any]] = []
    threshold_rows: list[dict[str, Any]] = []
    baseline_name = "same_hour_last_week"
    for fold, (train_indices, validation_indices) in enumerate(
        splitter.split(np.arange(len(origins))), start=1
    ):
        train_origins = origins[train_indices]
        validation_origins = origins[validation_indices]
        fold_start = validation_origins[0]
        if train_origins[-1] + pd.Timedelta(hours=23) >= fold_start:
            raise RuntimeError("TimeSeriesSplit fold targets overlap validation origins")

        train_curves, clusterer = _fit_fold_clusterer(
            hourly,
            daily_curves,
            cluster_configuration,
            fold_start,
        )
        cluster_by_origin = _daily_curve_cluster_features(
            hourly,
            np.concatenate([train_origins, validation_origins]),
            train_curves,
            clusterer,
        )
        train_frame = _features_for_origins(
            base_features, train_origins, cluster_by_origin, with_cluster=True
        )
        validation_frame = _features_for_origins(
            base_features, validation_origins, cluster_by_origin, with_cluster=True
        )
        train_y = _task_targets(hourly, train_frame, task)
        validation_y = _task_targets(hourly, validation_frame, task)
        if task == "classification":
            thresholds = _level_thresholds(train_y[:, 0])
            train_targets = _energy_levels(train_y[:, 0], thresholds)
            validation_targets = _energy_levels(validation_y[:, 0], thresholds)
            for number, value in enumerate(thresholds, start=1):
                threshold_rows.append(
                    {
                        "fold": fold,
                        "validation_start": fold_start,
                        "threshold": number,
                        "energy_kwh": value,
                    }
                )
            baseline_values = validation_frame["same_hour_last_week_kwh"].to_numpy()
            baseline_valid = np.isfinite(baseline_values)
            baseline_targets = _energy_levels(
                baseline_values[baseline_valid], thresholds
            )
            rows.append(
                {
                    "task": task,
                    "model": baseline_name,
                    "cluster_feature": False,
                    "setting": "previous-week target mapped to fold thresholds",
                    "fold": fold,
                    "validation_start": fold_start,
                    "primary_score_name": "macro_f1",
                    "primary_score": _primary_score(
                        task,
                        validation_targets[baseline_valid],
                        baseline_targets,
                    ),
                    "observations": int(baseline_valid.sum()),
                }
            )
        else:
            train_targets = train_y[:, 0] if task == "forecast" else train_y
            validation_targets = (
                validation_y[:, 0] if task == "forecast" else validation_y
            )
            baseline_values = (
                validation_frame["same_hour_last_week_kwh"].to_numpy()
                if task == "forecast"
                else _last_week_meter_values(hourly, validation_frame)
            )
            baseline_valid = np.isfinite(baseline_values).all(axis=1) if baseline_values.ndim > 1 else np.isfinite(baseline_values)
            rows.append(
                {
                    "task": task,
                    "model": baseline_name,
                    "cluster_feature": False,
                    "setting": "same hour one week earlier",
                    "fold": fold,
                    "validation_start": fold_start,
                    "primary_score_name": "mean_mae",
                    "primary_score": _primary_score(
                        task,
                        validation_targets[baseline_valid],
                        baseline_values[baseline_valid],
                    ),
                    "observations": int(baseline_valid.sum()),
                }
            )

        for model_name in model_names:
            for with_cluster in (False, True):
                x_train = _features_for_origins(
                    base_features,
                    train_origins,
                    cluster_by_origin if with_cluster else None,
                    with_cluster,
                )
                x_validation = _features_for_origins(
                    base_features,
                    validation_origins,
                    cluster_by_origin if with_cluster else None,
                    with_cluster,
                )
                x_train = x_train[_numeric_columns(with_cluster)]
                x_validation = x_validation[_numeric_columns(with_cluster)]
                for parameters in _candidate_settings(task, model_name):
                    pipeline = _make_pipeline(
                        task, model_name, parameters, with_cluster
                    )
                    pipeline.fit(x_train, train_targets)
                    predictions = pipeline.predict(x_validation)
                    score = _primary_score(
                        task, validation_targets, predictions
                    )
                    rows.append(
                        {
                            "task": task,
                            "model": model_name,
                            "cluster_feature": with_cluster,
                            "setting": json.dumps(parameters, sort_keys=True),
                            "fold": fold,
                            "validation_start": fold_start,
                            "primary_score_name": (
                                "macro_f1"
                                if task == "classification"
                                else "mean_mae"
                            ),
                            "primary_score": score,
                            "observations": len(validation_targets),
                        }
                    )

    scores = pd.DataFrame(rows)
    model_scores = scores.loc[scores["model"].ne(baseline_name)].copy()
    grouped = (
        model_scores.groupby(
            ["task", "model", "cluster_feature", "setting"],
            as_index=False,
        )["primary_score"]
        .mean()
    )
    maximize = task == "classification"
    grouped = grouped.sort_values(
        ["model", "cluster_feature", "primary_score"],
        ascending=[True, True, not maximize],
    )
    selected: dict[str, dict[str, Any]] = {}
    for (model_name, with_cluster), group in grouped.groupby(
        ["model", "cluster_feature"], sort=False
    ):
        row = group.iloc[0]
        selected[f"{model_name}_{'with' if with_cluster else 'without'}_cluster"] = {
            **json.loads(row["setting"]),
            "cv_primary_score": float(row["primary_score"]),
            "cluster_feature": bool(with_cluster),
        }
    return scores, pd.DataFrame(threshold_rows), selected


def _select_overall_variant(
    task: str,
    cv_scores: pd.DataFrame,
    model_name: str,
) -> str:
    rows = cv_scores.loc[
        cv_scores["model"].eq(model_name)
        & cv_scores["task"].eq(task)
    ]
    grouped = (
        rows.groupby(["cluster_feature", "setting"], as_index=False)[
            "primary_score"
        ]
        .mean()
    )
    if grouped.empty:
        raise ValueError(f"No CV scores found for {task}/{model_name}")
    maximize = task == "classification"
    grouped = grouped.sort_values(
        ["cluster_feature", "primary_score"],
        ascending=[True, not maximize],
    )
    best_per_cluster = grouped.groupby("cluster_feature", as_index=False).first()
    best_per_cluster = best_per_cluster.sort_values(
        "primary_score", ascending=not maximize
    )
    best_cluster = bool(best_per_cluster.iloc[0]["cluster_feature"])
    return f"{model_name}_{'with' if best_cluster else 'without'}_cluster"


def _fit_final_variants(
    task: str,
    hourly: pd.DataFrame,
    features: pd.DataFrame,
    train_origins: pd.DatetimeIndex,
    cluster_by_origin: dict[pd.Timestamp, str],
    selected_parameters: dict[str, dict[str, Any]],
    model_names: tuple[str, ...],
) -> dict[str, Any]:
    fitted: dict[str, Any] = {}
    for model_name in model_names:
        for with_cluster in (False, True):
            variant = f"{model_name}_{'with' if with_cluster else 'without'}_cluster"
            parameters = selected_parameters[variant]
            frame = _features_for_origins(
                features,
                train_origins,
                cluster_by_origin if with_cluster else None,
                with_cluster,
            )
            x = frame[_numeric_columns(with_cluster)]
            y = _task_targets(hourly, frame, task)
            if task == "classification":
                thresholds = _level_thresholds(y[:, 0])
                y_fit = _energy_levels(y[:, 0], thresholds)
            else:
                thresholds = None
                y_fit = y[:, 0] if task == "forecast" else y
            parameters_for_fit = {
                key: value
                for key, value in parameters.items()
                if key not in ("cv_primary_score", "cluster_feature")
            }
            model = _make_pipeline(
                task, model_name, parameters_for_fit, with_cluster
            )
            model.fit(x, y_fit)
            entry: dict[str, Any] = {
                "pipeline": model,
                "parameters": parameters_for_fit,
                "cv_primary_score": parameters["cv_primary_score"],
                "cluster_feature": with_cluster,
            }
            if thresholds is not None:
                entry["level_thresholds"] = thresholds

            if task == "forecast" and model_name == "lightgbm":
                quantile_models = {}
                for quantile in (0.1, 0.5, 0.9):
                    quantile_parameters = {
                        **parameters_for_fit,
                        "objective": "quantile",
                        "quantile": quantile,
                    }
                    quantile_model = _make_pipeline(
                        task,
                        model_name,
                        quantile_parameters,
                        with_cluster,
                    )
                    quantile_model.fit(x, y[:, 0])
                    quantile_models[quantile] = quantile_model
                entry["quantile_pipelines"] = quantile_models
            fitted[variant] = entry
    return fitted


def _regression_summary(
    task: str,
    model_name: str,
    cluster_feature: bool,
    truth: np.ndarray,
    prediction: np.ndarray,
) -> dict[str, Any]:
    truth = np.asarray(truth, dtype=float)
    prediction = np.asarray(prediction, dtype=float)
    if truth.ndim == 1:
        truth = truth[:, np.newaxis]
        prediction = prediction[:, np.newaxis]
    per_output = []
    for output_index in range(truth.shape[1]):
        valid = np.isfinite(truth[:, output_index]) & np.isfinite(
            prediction[:, output_index]
        )
        if not valid.any():
            per_output.append((np.nan, np.nan, np.nan, 0))
            continue
        actual = truth[valid, output_index]
        predicted = prediction[valid, output_index]
        per_output.append(
            (
                float(mean_absolute_error(actual, predicted)),
                float(np.sqrt(mean_squared_error(actual, predicted))),
                float(r2_score(actual, predicted)) if len(actual) > 1 else np.nan,
                int(valid.sum()),
            )
        )
    return {
        "task": task,
        "model": model_name,
        "cluster_feature": cluster_feature,
        "observations": min(item[3] for item in per_output),
        "mae": float(np.nanmean([item[0] for item in per_output])),
        "rmse": float(np.nanmean([item[1] for item in per_output])),
        "r2": float(np.nanmean([item[2] for item in per_output])),
    }


def _pinball_loss(
    truth: np.ndarray,
    prediction: np.ndarray,
    quantile: float,
) -> float:
    residual = np.asarray(truth, dtype=float) - np.asarray(prediction, dtype=float)
    return float(np.mean(np.maximum(quantile * residual, (quantile - 1) * residual)))


def _plot_phase3_figures(
    horizon_metrics: pd.DataFrame,
    classification_confusion: pd.DataFrame,
    submeter_metrics: pd.DataFrame,
    quantile_metrics: pd.DataFrame,
    figures_dir: Path,
) -> dict[str, Path]:
    figures_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    fig, ax = plt.subplots(figsize=(11, 5))
    for model, group in horizon_metrics.groupby("model"):
        group = group.sort_values("horizon")
        ax.plot(group["horizon"], group["mae"], marker=".", label=model)
    ax.set_xlabel("Forecast horizon (hour)")
    ax.set_ylabel("MAE (kWh)")
    ax.set_title("Test-set energy forecast error by horizon")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    paths["forecast_horizon_mae"] = figures_dir / "phase3_forecast_horizon_mae.png"
    fig.savefig(paths["forecast_horizon_mae"], dpi=160)
    plt.close(fig)

    selected_confusion = classification_confusion.loc[
        classification_confusion["selected_for_plot"]
    ]
    matrix = selected_confusion.pivot(
        index="actual_level",
        columns="predicted_level",
        values="count",
    ).reindex(index=range(4), columns=range(4), fill_value=0)
    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(matrix.to_numpy(), cmap="Blues")
    for row in range(4):
        for column in range(4):
            ax.text(
                column,
                row,
                str(int(matrix.iloc[row, column])),
                ha="center",
                va="center",
            )
    ax.set_xticks(range(4), LEVEL_NAMES)
    ax.set_yticks(range(4), LEVEL_NAMES)
    ax.set_xlabel("Predicted level")
    ax.set_ylabel("Actual level")
    ax.set_title("Selected test-set hourly-level classifier")
    fig.colorbar(image, ax=ax, label="Hours")
    fig.tight_layout()
    paths["classification_confusion"] = (
        figures_dir / "phase3_classification_confusion_matrix.png"
    )
    fig.savefig(paths["classification_confusion"], dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5))
    pivot = submeter_metrics.pivot(
        index="meter",
        columns="model",
        values="mae",
    )
    pivot.plot(kind="bar", ax=ax)
    ax.set_ylabel("MAE (Wh/hour)")
    ax.set_title("Test-set sub-meter regression MAE")
    ax.tick_params(axis="x", rotation=20)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    paths["submeter_mae"] = figures_dir / "phase3_submeter_mae.png"
    fig.savefig(paths["submeter_mae"], dpi=160)
    plt.close(fig)

    selected_quantiles = quantile_metrics.loc[
        quantile_metrics["cluster_feature"]
    ]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for model, group in selected_quantiles.groupby("model"):
        ax.plot(
            group["quantile"],
            group["pinball_loss"],
            marker="o",
            label=model,
        )
    ax.set_xlabel("Quantile")
    ax.set_ylabel("Pinball loss (kWh)")
    ax.set_title("Test-set LightGBM quantile forecast")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    paths["forecast_quantile_loss"] = (
        figures_dir / "phase3_forecast_quantile_loss.png"
    )
    fig.savefig(paths["forecast_quantile_loss"], dpi=160)
    plt.close(fig)
    return paths


def _prepare_cluster_configuration(processed_dir: Path) -> dict[str, Any]:
    parameters = pd.read_csv(processed_dir / "day_analysis_parameters.csv")
    values = dict(zip(parameters["parameter"], parameters["value"]))
    return {
        "representation": str(values["selected_cluster_representation"]),
        "method": str(values["selected_cluster_method"]),
        "k": int(values["selected_cluster_k"]),
    }


def _fit_cluster_state(
    hourly: pd.DataFrame,
    daily_curves: pd.DataFrame,
    configuration: dict[str, Any],
    fit_before: pd.Timestamp,
) -> tuple[pd.DataFrame, FittedDayClusterer]:
    train_curves = daily_curves.loc[daily_curves.index < fit_before]
    if len(train_curves) < max(5, int(configuration["k"])):
        raise ValueError(f"Too few complete days to fit clusters before {fit_before}")
    return train_curves, fit_chosen_day_clustering(train_curves, configuration)


def run_phase3(root: Path | str | None = None) -> dict[str, Any]:
    """Tune on pre-test folds, fit final models, and evaluate the test set once."""
    project_root = (
        Path(root).resolve()
        if root is not None
        else Path(__file__).resolve().parents[1]
    )
    processed_dir = project_root / "data" / "processed"
    figures_dir = project_root / "reports" / "figures"
    models_dir = project_root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    hourly_path = processed_dir / "hourly_features.csv"
    if not hourly_path.is_file():
        raise FileNotFoundError(
            f"Missing Phase 1 hourly data: {hourly_path}; run Phase 1 first."
        )
    hourly = _read_hourly(
        pd.read_csv(hourly_path, parse_dates=["timestamp"])
    )
    daily_curves, _ = build_complete_daily_curves(hourly)
    cluster_configuration = _prepare_cluster_configuration(processed_dir)

    energy_origins = complete_origin_dates(hourly, (ENERGY_COLUMN,))
    training_origins = energy_origins[energy_origins < TEST_START]
    test_origins = energy_origins[energy_origins >= TEST_START]
    if len(training_origins) < CV_SPLITS + 2 or len(test_origins) == 0:
        raise ValueError("Not enough complete daily origins for training and test")
    base_features = build_origin_features(hourly, energy_origins)
    if not base_features["timestamp"].ge(base_features["origin"]).all():
        raise RuntimeError("Forecast rows contain timestamps before their origins")

    forecast_cv, _, forecast_selected = _cv_select_task(
        "forecast",
        hourly,
        base_features,
        training_origins,
        daily_curves,
        cluster_configuration,
        ("ridge", "lightgbm"),
    )
    classification_cv, classification_thresholds_cv, classification_selected = (
        _cv_select_task(
            "classification",
            hourly,
            base_features,
            training_origins,
            daily_curves,
            cluster_configuration,
            ("random_forest", "lightgbm"),
        )
    )
    meter_origins = complete_origin_dates(hourly, METER_COLUMNS)
    meter_training_origins = meter_origins[meter_origins < TEST_START]
    meter_test_origins = meter_origins[meter_origins >= TEST_START]
    meter_features = build_origin_features(hourly, meter_origins)
    submeter_cv, _, submeter_selected = _cv_select_task(
        "submeter",
        hourly,
        meter_features,
        meter_training_origins,
        daily_curves,
        cluster_configuration,
        ("ridge", "random_forest"),
    )

    train_curves, final_clusterer = _fit_cluster_state(
        hourly,
        daily_curves,
        cluster_configuration,
        TEST_START,
    )
    cluster_by_energy_origin = _daily_curve_cluster_features(
        hourly, energy_origins, train_curves, final_clusterer
    )
    cluster_by_meter_origin = _daily_curve_cluster_features(
        hourly, meter_origins, train_curves, final_clusterer
    )
    forecast_models = _fit_final_variants(
        "forecast",
        hourly,
        base_features,
        training_origins,
        cluster_by_energy_origin,
        forecast_selected,
        ("ridge", "lightgbm"),
    )
    classification_models = _fit_final_variants(
        "classification",
        hourly,
        base_features,
        training_origins,
        cluster_by_energy_origin,
        classification_selected,
        ("random_forest", "lightgbm"),
    )
    submeter_models = _fit_final_variants(
        "submeter",
        hourly,
        meter_features,
        meter_training_origins,
        cluster_by_meter_origin,
        submeter_selected,
        ("ridge", "random_forest"),
    )

    test_forecast_frame = _features_for_origins(
        base_features, test_origins, cluster_by_energy_origin, with_cluster=True
    )
    forecast_truth = _task_targets(hourly, test_forecast_frame, "forecast")[:, 0]
    forecast_baseline = test_forecast_frame["same_hour_last_week_kwh"].to_numpy()
    baseline_valid = np.isfinite(forecast_baseline)
    forecast_metrics = []
    horizon_rows = []
    forecast_predictions = []
    quantile_test_predictions: dict[str, dict[float, np.ndarray]] = {}
    for variant, entry in forecast_models.items():
        with_cluster = bool(entry["cluster_feature"])
        frame = _features_for_origins(
            base_features,
            test_origins,
            cluster_by_energy_origin if with_cluster else None,
            with_cluster,
        )
        x = frame[_numeric_columns(with_cluster)]
        if "quantile_pipelines" in entry:
            quantile_predictions = {
                quantile: pipeline.predict(x)
                for quantile, pipeline in entry["quantile_pipelines"].items()
            }
            prediction = quantile_predictions[0.5]
        else:
            quantile_predictions = {}
            prediction = entry["pipeline"].predict(x)
        model_name = variant.removesuffix(
            "_with_cluster"
        ).removesuffix("_without_cluster")
        summary = _regression_summary(
            "forecast", model_name, with_cluster, forecast_truth, prediction
        )
        summary["variant"] = variant
        summary["cv_primary_score"] = entry["cv_primary_score"]
        common_summary = _regression_summary(
            "forecast",
            model_name,
            with_cluster,
            forecast_truth[baseline_valid],
            prediction[baseline_valid],
        )
        summary["baseline_comparison_observations"] = common_summary[
            "observations"
        ]
        summary["baseline_overlap_mae"] = common_summary["mae"]
        summary["baseline_overlap_rmse"] = common_summary["rmse"]
        summary["baseline_overlap_r2"] = common_summary["r2"]
        forecast_metrics.append(summary)
        for horizon in range(1, HORIZON + 1):
            mask = frame["horizon"].eq(horizon).to_numpy()
            values = _regression_summary(
                "forecast",
                model_name,
                with_cluster,
                forecast_truth[mask],
                prediction[mask],
            )
            common_mask = mask & baseline_valid
            common_values = _regression_summary(
                "forecast",
                model_name,
                with_cluster,
                forecast_truth[common_mask],
                prediction[common_mask],
            )
            horizon_rows.append(
                {
                    "model": variant,
                    "horizon": horizon,
                    "mae": values["mae"],
                    "rmse": values["rmse"],
                    "r2": values["r2"],
                    "observations": values["observations"],
                    "baseline_comparison_observations": common_values[
                        "observations"
                    ],
                    "baseline_overlap_mae": common_values["mae"],
                }
            )
        if quantile_predictions:
            quantile_test_predictions[variant] = quantile_predictions
        for index, row in frame.iterrows():
            prediction_row = {
                "origin": row["origin"],
                "timestamp": row["timestamp"],
                "horizon": int(row["horizon"]),
                "model": variant,
                "actual_kwh": forecast_truth[index],
                "forecast_kwh": prediction[index],
                "same_hour_last_week_kwh": forecast_baseline[index],
                "previous_day_cluster": row.get(
                    CLUSTER_COLUMN, "not_used"
                ),
            }
            if quantile_predictions:
                prediction_row["lower_kwh"] = min(
                    quantile_predictions[0.1][index],
                    quantile_predictions[0.9][index],
                )
                prediction_row["upper_kwh"] = max(
                    quantile_predictions[0.1][index],
                    quantile_predictions[0.9][index],
                )
            else:
                prediction_row["lower_kwh"] = np.nan
                prediction_row["upper_kwh"] = np.nan
            forecast_predictions.append(prediction_row)

    baseline_summary = _regression_summary(
        "forecast",
        "same_hour_last_week",
        False,
        forecast_truth[baseline_valid],
        forecast_baseline[baseline_valid],
    )
    baseline_summary["variant"] = "same_hour_last_week"
    baseline_summary["cv_primary_score"] = np.nan
    baseline_summary["baseline_comparison_observations"] = baseline_summary[
        "observations"
    ]
    baseline_summary["baseline_overlap_mae"] = baseline_summary["mae"]
    baseline_summary["baseline_overlap_rmse"] = baseline_summary["rmse"]
    baseline_summary["baseline_overlap_r2"] = baseline_summary["r2"]
    forecast_metrics.append(baseline_summary)
    for horizon in range(1, HORIZON + 1):
        mask = test_forecast_frame["horizon"].eq(horizon).to_numpy() & baseline_valid
        values = _regression_summary(
            "forecast",
            "same_hour_last_week",
            False,
            forecast_truth[mask],
            forecast_baseline[mask],
        )
        common_values = values
        horizon_rows.append(
            {
                "model": "same_hour_last_week",
                "horizon": horizon,
                "mae": values["mae"],
                "rmse": values["rmse"],
                "r2": values["r2"],
                "observations": values["observations"],
                "baseline_comparison_observations": common_values[
                    "observations"
                ],
                "baseline_overlap_mae": common_values["mae"],
            }
        )

    quantile_rows = []
    for variant, entry in forecast_models.items():
        if "quantile_pipelines" not in entry:
            continue
        with_cluster = bool(entry["cluster_feature"])
        frame = _features_for_origins(
            base_features,
            test_origins,
            cluster_by_energy_origin if with_cluster else None,
            with_cluster,
        )
        predictions = quantile_test_predictions[variant]
        for quantile, values in predictions.items():
            quantile_rows.append(
                {
                    "model": variant,
                    "cluster_feature": with_cluster,
                    "quantile": quantile,
                    "pinball_loss": _pinball_loss(
                        forecast_truth, values, quantile
                    ),
                    "observations": len(values),
                    "interval_coverage_10_90": np.nan,
                    "mean_interval_width_kwh": np.nan,
                }
            )
        lower = np.minimum(predictions[0.1], predictions[0.9])
        upper = np.maximum(predictions[0.1], predictions[0.9])
        for record in quantile_rows[-3:]:
            record["interval_coverage_10_90"] = float(
                np.mean(
                    (forecast_truth >= lower) & (forecast_truth <= upper)
                )
            )
            record["mean_interval_width_kwh"] = float(np.mean(upper - lower))

    classification_test_frame = test_forecast_frame
    classification_truth_energy = forecast_truth
    classification_metrics, classification_per_class, classification_confusion, classification_predictions = _evaluate_classification(
        base_features,
        classification_test_frame,
        classification_truth_energy,
        classification_models,
        cluster_by_energy_origin,
    )
    selected_classifier = _select_test_classifier(classification_cv)
    classification_confusion["selected_for_plot"] = classification_confusion[
        "model"
    ].eq(selected_classifier)

    submeter_test_frame = _features_for_origins(
        meter_features,
        meter_test_origins,
        cluster_by_meter_origin,
        with_cluster=True,
    )
    submeter_truth = _task_targets(hourly, submeter_test_frame, "submeter")
    submeter_baseline = _last_week_meter_values(hourly, submeter_test_frame)
    submeter_metrics, submeter_predictions = _evaluate_submeters(
        hourly,
        meter_features,
        meter_test_origins,
        cluster_by_meter_origin,
        submeter_truth,
        submeter_baseline,
        submeter_models,
    )

    forecast_cv.to_csv(
        processed_dir / "phase3_forecast_cv_scores.csv", index=False
    )
    classification_cv.to_csv(
        processed_dir / "phase3_classification_cv_scores.csv", index=False
    )
    classification_thresholds_cv.to_csv(
        processed_dir / "phase3_classification_cv_thresholds.csv", index=False
    )
    pd.DataFrame(
        [
            {
                "level": LEVEL_NAMES[index],
                "lower_inclusive_kwh": (
                    -np.inf
                    if index == 0
                    else next(iter(classification_models.values()))[
                        "level_thresholds"
                    ][index - 1]
                ),
                "upper_exclusive_kwh": (
                    next(iter(classification_models.values()))[
                        "level_thresholds"
                    ][index]
                    if index < 3
                    else np.inf
                ),
            }
            for index in range(4)
        ]
    ).to_csv(
        processed_dir / "phase3_classification_level_thresholds.csv",
        index=False,
    )
    submeter_cv.to_csv(
        processed_dir / "phase3_submeter_cv_scores.csv", index=False
    )
    pd.DataFrame(forecast_metrics).to_csv(
        processed_dir / "phase3_forecast_metrics.csv", index=False
    )
    pd.DataFrame(horizon_rows).to_csv(
        processed_dir / "phase3_forecast_horizon_metrics.csv", index=False
    )
    pd.DataFrame(quantile_rows).to_csv(
        processed_dir / "phase3_forecast_quantile_metrics.csv", index=False
    )
    classification_metrics.to_csv(
        processed_dir / "phase3_classification_metrics.csv", index=False
    )
    classification_per_class.to_csv(
        processed_dir / "phase3_classification_per_class.csv", index=False
    )
    classification_confusion.to_csv(
        processed_dir / "phase3_classification_confusion_matrix.csv",
        index=False,
    )
    submeter_metrics.to_csv(
        processed_dir / "phase3_submeter_metrics.csv", index=False
    )
    pd.DataFrame(forecast_predictions).to_csv(
        processed_dir / "phase3_forecast_test_predictions.csv", index=False
    )
    classification_predictions.to_csv(
        processed_dir / "phase3_classification_test_predictions.csv",
        index=False,
    )
    submeter_predictions.to_csv(
        processed_dir / "phase3_submeter_test_predictions.csv", index=False
    )
    figure_paths = _plot_phase3_figures(
        pd.DataFrame(horizon_rows),
        classification_confusion,
        submeter_metrics,
        pd.DataFrame(quantile_rows),
        figures_dir,
    )

    selected_forecast = {
        model_name: _select_overall_variant(
            "forecast", forecast_cv, model_name
        )
        for model_name in ("ridge", "lightgbm")
    }
    selected_classification = {
        model_name: _select_overall_variant(
            "classification", classification_cv, model_name
        )
        for model_name in ("random_forest", "lightgbm")
    }
    selected_submeter = {
        model_name: _select_overall_variant(
            "submeter", submeter_cv, model_name
        )
        for model_name in ("ridge", "random_forest")
    }
    model_selection_rows = []
    for task, variants, overall in (
        ("forecast", forecast_selected, selected_forecast),
        ("classification", classification_selected, selected_classification),
        ("submeter", submeter_selected, selected_submeter),
    ):
        for variant, parameters in variants.items():
            model_name = variant.removesuffix(
                "_with_cluster"
            ).removesuffix("_without_cluster")
            model_selection_rows.append(
                {
                    "task": task,
                    "variant": variant,
                    "selected_for_cluster_setting": True,
                    "selected_overall_for_model": overall.get(model_name) == variant,
                    "parameters": json.dumps(
                        {
                            key: value
                            for key, value in parameters.items()
                            if key not in ("cv_primary_score", "cluster_feature")
                        },
                        sort_keys=True,
                    ),
                    "cluster_feature": parameters["cluster_feature"],
                    "cv_primary_score": parameters["cv_primary_score"],
                    "primary_score_name": (
                        "macro_f1" if task == "classification" else "mean_mae"
                    ),
                }
            )
    pd.DataFrame(model_selection_rows).to_csv(
        processed_dir / "phase3_model_selection.csv", index=False
    )
    shared_cluster_state = {
        "cluster_configuration": cluster_configuration,
        "clusterer": final_clusterer,
        "cluster_train_curves": train_curves,
        "cluster_fit_before": TEST_START,
    }
    forecast_artifact = {
        "format_version": 1,
        "task": "forecast",
        "variants": forecast_models,
        "selected_variants": selected_forecast,
        "feature_columns": NUMERIC_FEATURES,
        "cutoff": TEST_START,
        **shared_cluster_state,
    }
    classification_artifact = {
        "format_version": 1,
        "task": "classification",
        "variants": classification_models,
        "selected_variants": selected_classification,
        "level_names": LEVEL_NAMES,
        "cutoff": TEST_START,
        **shared_cluster_state,
    }
    submeter_artifact = {
        "format_version": 1,
        "task": "submeter",
        "variants": submeter_models,
        "selected_variants": selected_submeter,
        "meter_columns": METER_COLUMNS,
        "cutoff": TEST_START,
        **shared_cluster_state,
    }
    model_paths = {
        "forecast": models_dir / "forecast_models.joblib",
        "classification": models_dir / "classification_models.joblib",
        "submeter": models_dir / "submeter_models.joblib",
    }
    for key, artifact in (
        ("forecast", forecast_artifact),
        ("classification", classification_artifact),
        ("submeter", submeter_artifact),
    ):
        joblib.dump(artifact, model_paths[key])

    return {
        "training_origins": training_origins,
        "test_origins": test_origins,
        "meter_training_origins": meter_training_origins,
        "meter_test_origins": meter_test_origins,
        "forecast_cv": forecast_cv,
        "classification_cv": classification_cv,
        "submeter_cv": submeter_cv,
        "forecast_metrics": pd.DataFrame(forecast_metrics),
        "forecast_horizon_metrics": pd.DataFrame(horizon_rows),
        "forecast_quantile_metrics": pd.DataFrame(quantile_rows),
        "classification_metrics": classification_metrics,
        "classification_per_class": classification_per_class,
        "classification_confusion": classification_confusion,
        "submeter_metrics": submeter_metrics,
        "model_paths": model_paths,
        "figure_paths": figure_paths,
        "processed_dir": processed_dir,
    }


def _evaluate_classification(
    base_features: pd.DataFrame,
    test_frame: pd.DataFrame,
    truth_energy: np.ndarray,
    classification_models: dict[str, Any],
    cluster_by_origin: dict[pd.Timestamp, str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    output_rows = []
    per_class_rows = []
    confusion_rows = []
    prediction_rows = []
    baseline_values = test_frame["same_hour_last_week_kwh"].to_numpy()
    baseline_valid = np.isfinite(baseline_values)
    variants = []
    for variant, entry in classification_models.items():
        variants.append((variant, entry))
    for variant, entry in variants:
        with_cluster = bool(entry["cluster_feature"])
        frame = _features_for_origins(
            base_features,
            pd.DatetimeIndex(test_frame["origin"].drop_duplicates()),
            cluster_by_origin if with_cluster else None,
            with_cluster,
        )
        thresholds = entry["level_thresholds"]
        truth = _energy_levels(truth_energy, thresholds)
        x = frame[_numeric_columns(with_cluster)]
        prediction = entry["pipeline"].predict(x).astype(int)
        model_name = variant
        _append_classification_metrics(
            model_name,
            truth,
            prediction,
            output_rows,
            per_class_rows,
            confusion_rows,
        )
        metric_rows = output_rows[-1]
        metric_rows["baseline_overlap_observations"] = int(baseline_valid.sum())
        metric_rows["baseline_overlap_macro_f1"] = float(
            f1_score(
                truth[baseline_valid],
                prediction[baseline_valid],
                labels=np.arange(4),
                average="macro",
                zero_division=0,
            )
        )
        for index, row in frame.iterrows():
            prediction_rows.append(
                {
                    "origin": row["origin"],
                    "timestamp": row["timestamp"],
                    "horizon": int(row["horizon"]),
                    "model": variant,
                    "actual_kwh": truth_energy[index],
                    "actual_level": LEVEL_NAMES[truth[index]],
                    "predicted_level": LEVEL_NAMES[prediction[index]],
                    "previous_day_cluster": row.get(CLUSTER_COLUMN, "not_used"),
                }
            )

    train_thresholds = next(iter(classification_models.values()))[
        "level_thresholds"
    ]
    actual_levels = _energy_levels(truth_energy, train_thresholds)
    baseline_predictions = np.full(len(test_frame), -1, dtype=int)
    baseline_predictions[baseline_valid] = _energy_levels(
        baseline_values[baseline_valid], train_thresholds
    )
    _append_classification_metrics(
        "same_hour_last_week",
        actual_levels[baseline_valid],
        baseline_predictions[baseline_valid],
        output_rows,
        per_class_rows,
        confusion_rows,
    )
    output_rows[-1]["baseline_overlap_observations"] = int(baseline_valid.sum())
    output_rows[-1]["baseline_overlap_macro_f1"] = float(
        f1_score(
            actual_levels[baseline_valid],
            baseline_predictions[baseline_valid],
            labels=np.arange(4),
            average="macro",
            zero_division=0,
        )
    )
    for index, row in test_frame.reset_index(drop=True).iterrows():
        prediction_rows.append(
            {
                "origin": row["origin"],
                "timestamp": row["timestamp"],
                "horizon": int(row["horizon"]),
                "model": "same_hour_last_week",
                "actual_kwh": truth_energy[index],
                "actual_level": LEVEL_NAMES[actual_levels[index]],
                "predicted_level": (
                    LEVEL_NAMES[baseline_predictions[index]]
                    if baseline_predictions[index] >= 0
                    else "unavailable"
                ),
                "previous_day_cluster": row.get(CLUSTER_COLUMN, "not_used"),
            }
        )
    metrics_frame = pd.DataFrame(output_rows)
    per_class_frame = pd.DataFrame(per_class_rows)
    confusion_frame = pd.DataFrame(confusion_rows)
    return (
        metrics_frame,
        per_class_frame,
        confusion_frame,
        pd.DataFrame(prediction_rows),
    )


def _append_classification_metrics(
    model: str,
    truth: np.ndarray,
    prediction: np.ndarray,
    metric_rows: list[dict[str, Any]],
    per_class_rows: list[dict[str, Any]],
    confusion_rows: list[dict[str, Any]],
) -> None:
    labels = np.arange(4)
    metric_rows.append(
        {
            "model": model,
            "observations": int(len(truth)),
            "accuracy": float(accuracy_score(truth, prediction)),
            "macro_f1": float(
                f1_score(
                    truth, prediction, labels=labels, average="macro", zero_division=0
                )
            ),
            "weighted_f1": float(
                f1_score(
                    truth, prediction, labels=labels, average="weighted", zero_division=0
                )
            ),
        }
    )
    precision, recall, f1, support = precision_recall_fscore_support(
        truth, prediction, labels=labels, zero_division=0
    )
    matrix = confusion_matrix(truth, prediction, labels=labels)
    for label in labels:
        per_class_rows.append(
            {
                "model": model,
                "level": LEVEL_NAMES[label],
                "precision": float(precision[label]),
                "recall": float(recall[label]),
                "f1": float(f1[label]),
                "support": int(support[label]),
            }
        )
        for predicted in labels:
            confusion_rows.append(
                {
                    "model": model,
                    "actual_level": int(label),
                    "predicted_level": int(predicted),
                    "count": int(matrix[label, predicted]),
                    "selected_for_plot": False,
                }
            )


def _select_test_classifier(
    cv_scores: pd.DataFrame,
) -> str:
    rows = cv_scores.loc[
        cv_scores["model"].isin(("random_forest", "lightgbm"))
    ]
    means = (
        rows.groupby(
            ["model", "cluster_feature", "setting"],
            as_index=False,
        )["primary_score"]
        .mean()
    )
    if means.empty:
        raise ValueError("No classification CV results to select a plot model")
    means = means.sort_values("primary_score", ascending=False)
    best_per_variant = means.groupby(
        ["model", "cluster_feature"], as_index=False
    ).first()
    best = best_per_variant.sort_values(
        "primary_score", ascending=False
    ).iloc[0]
    return (
        f"{best['model']}_"
        f"{'with' if bool(best['cluster_feature']) else 'without'}_cluster"
    )


def _evaluate_submeters(
    hourly: pd.DataFrame,
    base_features: pd.DataFrame,
    test_origins: pd.DatetimeIndex,
    cluster_by_origin: dict[pd.Timestamp, str],
    truth: np.ndarray,
    baseline: np.ndarray,
    models: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    prediction_rows = []
    for variant, entry in models.items():
        with_cluster = bool(entry["cluster_feature"])
        frame = _features_for_origins(
            base_features,
            test_origins,
            cluster_by_origin if with_cluster else None,
            with_cluster,
        )
        x = frame[_numeric_columns(with_cluster)]
        prediction = entry["pipeline"].predict(x)
        for meter_index, meter in enumerate(METER_COLUMNS):
            valid = np.isfinite(truth[:, meter_index])
            baseline_valid = np.isfinite(baseline[:, meter_index])
            common = valid & baseline_valid
            summary = _regression_summary(
                "submeter",
                variant,
                with_cluster,
                truth[valid, meter_index],
                prediction[valid, meter_index],
            )
            common_summary = _regression_summary(
                "submeter",
                variant,
                with_cluster,
                truth[common, meter_index],
                prediction[common, meter_index],
            )
            rows.append(
                {
                    "model": variant,
                    "meter": meter,
                    "observations": summary["observations"],
                    "mae": summary["mae"],
                    "rmse": summary["rmse"],
                    "r2": summary["r2"],
                    "cv_primary_score": entry["cv_primary_score"],
                    "baseline_comparison_observations": common_summary[
                        "observations"
                    ],
                    "baseline_overlap_mae": common_summary["mae"],
                    "baseline_overlap_rmse": common_summary["rmse"],
                    "baseline_overlap_r2": common_summary["r2"],
                }
            )
        for index, row in frame.iterrows():
            record = {
                "origin": row["origin"],
                "timestamp": row["timestamp"],
                "horizon": int(row["horizon"]),
                "model": variant,
                "previous_day_cluster": row.get(CLUSTER_COLUMN, "not_used"),
            }
            for meter_index, meter in enumerate(METER_COLUMNS):
                record[f"actual_{meter}"] = truth[index, meter_index]
                record[f"forecast_{meter}"] = prediction[index, meter_index]
                record[f"same_hour_last_week_{meter}"] = baseline[index, meter_index]
            prediction_rows.append(record)

    for meter_index, meter in enumerate(METER_COLUMNS):
        valid = np.isfinite(truth[:, meter_index]) & np.isfinite(
            baseline[:, meter_index]
        )
        summary = _regression_summary(
            "submeter",
            "same_hour_last_week",
            False,
            truth[valid, meter_index],
            baseline[valid, meter_index],
        )
        rows.append(
            {
                "model": "same_hour_last_week",
                "meter": meter,
                "observations": summary["observations"],
                "mae": summary["mae"],
                "rmse": summary["rmse"],
                "r2": summary["r2"],
                "cv_primary_score": np.nan,
                "baseline_comparison_observations": summary["observations"],
                "baseline_overlap_mae": summary["mae"],
                "baseline_overlap_rmse": summary["rmse"],
                "baseline_overlap_r2": summary["r2"],
            }
        )
    return pd.DataFrame(rows), pd.DataFrame(prediction_rows)


def _load_forecast_artifact(model: Any) -> tuple[dict[str, Any], str]:
    if isinstance(model, (str, Path)):
        requested = str(model)
        if requested in (
            "ridge",
            "lightgbm",
            "ridge_with_cluster",
            "ridge_without_cluster",
            "lightgbm_with_cluster",
            "lightgbm_without_cluster",
        ):
            model_name = requested
            artifact_path = Path(__file__).resolve().parents[1] / "models" / "forecast_models.joblib"
        else:
            artifact_path = Path(model)
            model_name = "lightgbm"
        if not artifact_path.is_file():
            raise FileNotFoundError(f"Forecast model artifact not found: {artifact_path}")
        artifact = joblib.load(artifact_path)
    elif isinstance(model, dict):
        artifact = model
        model_name = "lightgbm"
    else:
        raise TypeError("model must be a model name, artifact path, or loaded artifact")
    if artifact.get("task") != "forecast":
        raise ValueError("The supplied model artifact is not a forecast artifact")
    if model_name in artifact["selected_variants"]:
        variant = artifact["selected_variants"][model_name]
    elif model_name in artifact["variants"]:
        variant = model_name
    else:
        raise ValueError(f"Unknown forecast model or variant: {model_name}")
    return artifact, variant


def _prediction_cluster(
    history: pd.DataFrame,
    origin: pd.Timestamp,
    artifact: dict[str, Any],
) -> str:
    previous_day = origin.normalize() - pd.Timedelta(days=1)
    times = pd.date_range(previous_day, periods=24, freq="h")
    energy = history[ENERGY_COLUMN].reindex(times)
    if energy.count() != 24 or energy.isna().any():
        return "unknown"
    train_curves = artifact["cluster_train_curves"]
    clusterer = artifact["clusterer"]
    label_names = _cluster_label_names(clusterer, train_curves)
    if previous_day in train_curves.index:
        label = int(clusterer.train_labels[
            train_curves.index.get_loc(previous_day)
        ])
    else:
        curve = pd.DataFrame(
            [energy.to_numpy(dtype=float)],
            index=pd.DatetimeIndex([previous_day]),
            columns=train_curves.columns,
        )
        label = int(clusterer.predict(curve)[0])
    return label_names.get(label, "unknown")


def _cluster_label_names(
    clusterer: FittedDayClusterer,
    train_curves: pd.DataFrame,
) -> dict[int, str]:
    labels = np.asarray(clusterer.train_labels)
    means = {
        int(label): float(
            train_curves.sum(axis=1).iloc[np.flatnonzero(labels == label)].mean()
        )
        for label in np.unique(labels)
    }
    return {
        label: f"cluster_{rank + 1}"
        for rank, label in enumerate(sorted(means, key=lambda key: (means[key], key)))
    }


def predict_24h(
    history: pd.DataFrame,
    date: str | pd.Timestamp,
    model: str | Path | dict[str, Any],
    variant: str | None = None,
) -> pd.DataFrame:
    """Forecast the next 24 hours without reading any post-origin observations."""
    artifact, selected_variant = _load_forecast_artifact(model)
    if variant is not None:
        if variant in artifact["selected_variants"]:
            selected_variant = artifact["selected_variants"][variant]
        elif variant in artifact["variants"]:
            selected_variant = variant
        else:
            raise ValueError(f"Unknown forecast model or variant: {variant}")
    data = _read_hourly(history)
    origin = pd.Timestamp(date).normalize()
    available_history = data.loc[data.index < origin].copy()
    if available_history.empty:
        raise ValueError("History must contain observations before the forecast date")
    base = build_origin_features(available_history, [origin])
    entry = artifact["variants"][selected_variant]
    with_cluster = bool(entry["cluster_feature"])
    if with_cluster:
        cluster_value = _prediction_cluster(available_history, origin, artifact)
        base[CLUSTER_COLUMN] = cluster_value
    x = base[_numeric_columns(with_cluster)]
    quantile_pipelines = entry.get("quantile_pipelines")
    if quantile_pipelines:
        quantile_predictions = {
            quantile: pipeline.predict(x)
            for quantile, pipeline in quantile_pipelines.items()
        }
        forecast = quantile_predictions[0.5]
        lower = np.minimum(quantile_predictions[0.1], quantile_predictions[0.9])
        upper = np.maximum(quantile_predictions[0.1], quantile_predictions[0.9])
    else:
        forecast = entry["pipeline"].predict(x)
        lower = np.full(HORIZON, np.nan)
        upper = np.full(HORIZON, np.nan)
    return pd.DataFrame(
        {
            "timestamp": pd.DatetimeIndex(base["timestamp"]),
            "forecast_kwh": forecast,
            "lower_kwh": lower,
            "upper_kwh": upper,
        }
    )


if __name__ == "__main__":
    results = run_phase3()
    print("Forecast test metrics:")
    print(results["forecast_metrics"].to_string(index=False))
    print("Hourly classification test metrics:")
    print(results["classification_metrics"].to_string(index=False))
    print("Sub-meter test metrics:")
    print(results["submeter_metrics"].to_string(index=False))
    print("Processed results:", results["processed_dir"])

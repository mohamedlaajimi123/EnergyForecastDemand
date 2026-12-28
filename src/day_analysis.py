"""Training-only day-type clustering and abnormal-day analysis."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


TEST_START = pd.Timestamp("2010-06-01")
RANDOM_STATE = 42
DBSCAN_MIN_SAMPLES = 10
DBSCAN_NOISE_TARGET_PERCENT = 5.0
CLUSTER_REPRESENTATIONS = ("magnitude", "shape")
HOUR_COLUMNS = list(range(24))


def build_complete_daily_curves(
    hourly: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return full-day 24-hour curves and a completeness record for every date."""
    if "energy_kwh" not in hourly.columns:
        raise ValueError("Hourly data must include an energy_kwh column")
    if not isinstance(hourly.index, pd.DatetimeIndex):
        raise TypeError("Hourly data must have a DatetimeIndex")

    energy = hourly["energy_kwh"].sort_index()
    valid_hours = energy.resample("D").count()
    day_quality = pd.DataFrame(
        {
            "valid_hours": valid_hours,
            "complete_day": valid_hours.eq(24),
        }
    )
    day_quality.index.name = "date"

    frame = energy.rename("energy_kwh").to_frame()
    frame["date"] = frame.index.normalize()
    frame["hour"] = frame.index.hour
    curves = frame.pivot(index="date", columns="hour", values="energy_kwh")
    curves = curves.reindex(columns=HOUR_COLUMNS)
    complete_dates = day_quality.index[day_quality["complete_day"]]
    curves = curves.loc[curves.index.intersection(complete_dates)].dropna()
    curves.columns.name = "hour"
    curves.index.name = "date"
    return curves, day_quality


def _represent_curves(curves: pd.DataFrame, representation: str) -> np.ndarray:
    values = curves.to_numpy(dtype=float)
    if representation == "magnitude":
        return values
    if representation == "shape":
        daily_totals = values.sum(axis=1, keepdims=True)
        if np.any(~np.isfinite(daily_totals)) or np.any(daily_totals <= 0):
            raise ValueError("Shape-only normalization requires positive daily totals")
        return values / daily_totals
    raise ValueError(f"Unknown curve representation: {representation}")


@dataclass
class FittedDayClusterer:
    """A fold-fitted scaler and clustering model for complete daily curves."""

    representation: str
    method: str
    scaler: StandardScaler
    estimator: Any
    train_scaled: np.ndarray
    train_labels: np.ndarray

    def predict(self, curves: pd.DataFrame) -> np.ndarray:
        values = _represent_curves(curves, self.representation)
        transformed = self.scaler.transform(values)
        if self.method == "kmeans":
            return self.estimator.predict(transformed)
        return _assign_hierarchical_later_days(
            self.train_scaled,
            self.train_labels,
            transformed,
        )


def fit_chosen_day_clustering(
    train_curves: pd.DataFrame,
    configuration: dict[str, Any],
) -> FittedDayClusterer:
    """Refit the chosen scaler and clusterer on one training fold's daily curves."""
    if train_curves.empty or train_curves.shape[1] != 24:
        raise ValueError("Training fold must contain non-empty 24-hour day curves")
    representation = str(configuration["representation"])
    method = str(configuration["method"])
    k = int(configuration["k"])
    train_values = _represent_curves(train_curves, representation)
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_values)

    if method == "kmeans":
        estimator = KMeans(
            n_clusters=k,
            random_state=RANDOM_STATE,
            n_init=20,
        )
    elif method == "hierarchical":
        estimator = AgglomerativeClustering(n_clusters=k, linkage="ward")
    else:
        raise ValueError(f"Unknown clustering method: {method}")
    train_labels = estimator.fit_predict(train_scaled)
    return FittedDayClusterer(
        representation=representation,
        method=method,
        scaler=scaler,
        estimator=estimator,
        train_scaled=train_scaled,
        train_labels=train_labels,
    )


def _cluster_metrics(values: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    unique_labels = np.unique(labels)
    if len(unique_labels) < 2 or len(unique_labels) >= len(values):
        return float("nan"), float("nan")
    return (
        float(silhouette_score(values, labels)),
        float(davies_bouldin_score(values, labels)),
    )


def _fit_cluster_candidates(
    curves: pd.DataFrame,
    train_mask: np.ndarray,
) -> tuple[
    pd.DataFrame,
    dict[str, np.ndarray],
    dict[str, dict[str, Any]],
    dict[str, FittedDayClusterer],
]:
    if train_mask.sum() < 5:
        raise ValueError("At least five complete training days are required")

    rows: list[dict[str, Any]] = []
    labels_by_config: dict[str, np.ndarray] = {}
    configs: dict[str, dict[str, Any]] = {}
    fitted_models: dict[str, FittedDayClusterer] = {}
    train_curves = curves.loc[train_mask]
    later_curves = curves.loc[~train_mask]
    for representation in CLUSTER_REPRESENTATIONS:
        for method in ("kmeans", "hierarchical"):
            for k in (2, 3, 4):
                configuration = {
                    "representation": representation,
                    "method": method,
                    "k": k,
                }
                config_id = f"{representation}_{method}_k{k}"
                fitted = fit_chosen_day_clustering(train_curves, configuration)
                train_labels = fitted.train_labels
                full_labels = np.empty(len(curves), dtype=int)
                full_labels[train_mask] = train_labels
                if len(later_curves):
                    full_labels[~train_mask] = fitted.predict(later_curves)
                labels_by_config[config_id] = full_labels
                configs[config_id] = configuration
                fitted_models[config_id] = fitted

                silhouette, davies_bouldin = _cluster_metrics(
                    fitted.train_scaled, train_labels
                )
                sizes = pd.Series(train_labels).value_counts()
                rows.append(
                    {
                        "config_id": config_id,
                        **configuration,
                        "silhouette": silhouette,
                        "davies_bouldin": davies_bouldin,
                        "min_cluster_days": int(sizes.min()),
                        "max_cluster_days": int(sizes.max()),
                        "smallest_cluster_fraction": float(
                            sizes.min() / len(train_labels)
                        ),
                        "training_days": len(train_labels),
                    }
                )
    metrics = pd.DataFrame(rows)
    if metrics["silhouette"].isna().all():
        raise ValueError("No valid day-type cluster metrics were computed")
    metrics["selected_for_day_clusters_csv"] = False
    chosen_row = metrics.dropna(subset=["silhouette", "davies_bouldin"]).sort_values(
        ["silhouette", "davies_bouldin", "k", "representation", "method"],
        ascending=[False, True, True, True, True],
    ).iloc[0]
    metrics.loc[
        metrics["config_id"].eq(chosen_row["config_id"]),
        "selected_for_day_clusters_csv",
    ] = True
    return metrics, labels_by_config, configs, fitted_models


def _assign_hierarchical_later_days(
    train_values: np.ndarray,
    train_labels: np.ndarray,
    later_values: np.ndarray,
) -> np.ndarray:
    """Assign later days to the nearest standardized training cluster centroid."""
    labels = np.sort(np.unique(train_labels))
    centroids = np.vstack(
        [train_values[train_labels == label].mean(axis=0) for label in labels]
    )
    distances = np.linalg.norm(
        later_values[:, np.newaxis, :] - centroids[np.newaxis, :, :], axis=2
    )
    return labels[distances.argmin(axis=1)]


def _neighbor_distances(
    train_scaled: np.ndarray, min_samples: int
) -> np.ndarray:
    neighbors = NearestNeighbors(n_neighbors=min_samples, metric="euclidean")
    neighbors.fit(train_scaled)
    distances = neighbors.kneighbors(train_scaled, return_distance=True)[0][:, -1]
    return np.sort(distances)


def _tune_dbscan(
    train_scaled: np.ndarray,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    spaces: dict[str, tuple[np.ndarray, PCA | None, int, float]] = {
        "standardized_24h": (train_scaled, None, train_scaled.shape[1], 1.0)
    }
    for variance in (0.90, 0.95):
        pca = PCA(n_components=variance, svd_solver="full", random_state=RANDOM_STATE)
        projected = pca.fit_transform(train_scaled)
        spaces[f"pca_{int(variance * 100)}"] = (
            projected,
            pca,
            int(pca.n_components_),
            float(pca.explained_variance_ratio_.sum()),
        )

    rows = []
    quantiles = (0.90, 0.93, 0.95, 0.97, 0.98, 0.99)
    for space_name, (space, _, component_count, variance_kept) in spaces.items():
        for min_samples in (5, 10, 20):
            neighbor_distances = _neighbor_distances(space, min_samples)
            for quantile in quantiles:
                epsilon = float(np.quantile(neighbor_distances, quantile))
                train_labels = DBSCAN(
                    eps=epsilon,
                    min_samples=min_samples,
                    metric="euclidean",
                ).fit_predict(space)
                noise_count = int(np.sum(train_labels == -1))
                rows.append(
                    {
                        "space": space_name,
                        "min_samples": min_samples,
                        "neighbor_distance_quantile": quantile,
                        "eps": epsilon,
                        "pca_components": component_count,
                        "variance_kept": variance_kept,
                        "clusters_excluding_noise": len(set(train_labels) - {-1}),
                        "noise_days": noise_count,
                        "noise_percent": float(noise_count / len(space) * 100),
                    }
                )
    sweep = pd.DataFrame(rows)
    eligible = sweep.loc[sweep["noise_percent"].between(1, 10)].copy()
    if eligible.empty:
        raise ValueError(
            "DBSCAN sweep found no training-only setting in the requested 1-10% noise range"
        )
    chosen = eligible.assign(
        distance_from_target=(
            eligible["noise_percent"] - DBSCAN_NOISE_TARGET_PERCENT
        ).abs(),
        min_samples_distance=(eligible["min_samples"] - DBSCAN_MIN_SAMPLES).abs(),
        pca_preference=eligible["space"].map(
            {"pca_90": 0, "pca_95": 1, "standardized_24h": 2}
        ),
    ).sort_values(
        [
            "distance_from_target",
            "min_samples_distance",
            "pca_preference",
            "neighbor_distance_quantile",
        ]
    ).iloc[0]
    sweep["selected_setting"] = (
        sweep["space"].eq(chosen["space"])
        & sweep["min_samples"].eq(chosen["min_samples"])
        & sweep["neighbor_distance_quantile"].eq(
            chosen["neighbor_distance_quantile"]
        )
    )
    configuration = {
        "space": str(chosen["space"]),
        "min_samples": int(chosen["min_samples"]),
        "neighbor_distance_quantile": float(
            chosen["neighbor_distance_quantile"]
        ),
        "eps": float(chosen["eps"]),
        "pca_components": int(chosen["pca_components"]),
        "variance_kept": float(chosen["variance_kept"]),
    }
    return sweep, configuration


def _nearest_core_distances(
    core_values: np.ndarray, values: np.ndarray
) -> np.ndarray:
    neighbor = NearestNeighbors(n_neighbors=1, metric="euclidean")
    neighbor.fit(core_values)
    return neighbor.kneighbors(values, return_distance=True)[0][:, 0]


def _fit_anomaly_detectors(
    train_scaled: np.ndarray,
    all_scaled: np.ndarray,
    train_mask: np.ndarray,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    sweep, configuration = _tune_dbscan(train_scaled)
    if configuration["space"] == "standardized_24h":
        dbscan_train_values = train_scaled
        dbscan_all_values = all_scaled
        pca = None
    else:
        pca = PCA(
            n_components=configuration["pca_components"],
            svd_solver="full",
            random_state=RANDOM_STATE,
        )
        dbscan_train_values = pca.fit_transform(train_scaled)
        dbscan_all_values = pca.transform(all_scaled)
    min_samples = configuration["min_samples"]
    epsilon = configuration["eps"]
    dbscan = DBSCAN(eps=epsilon, min_samples=min_samples, metric="euclidean")
    train_dbscan_labels = dbscan.fit_predict(dbscan_train_values)
    core_indices = dbscan.core_sample_indices_
    if len(core_indices) == 0:
        raise ValueError(
            "The selected training-only DBSCAN setting found no core days"
        )
    selected_sweep_row = sweep.loc[sweep["selected_setting"]].iloc[0]
    fitted_noise_count = int(np.sum(train_dbscan_labels == -1))
    if fitted_noise_count != int(selected_sweep_row["noise_days"]):
        raise RuntimeError(
            "Refitted DBSCAN noise count differs from the training-only sweep"
        )

    later_mask = ~train_mask
    core_values = dbscan_train_values[core_indices]
    later_core_distances = _nearest_core_distances(
        core_values, dbscan_all_values[later_mask]
    )
    train_anomaly = train_dbscan_labels == -1
    later_anomaly = later_core_distances > epsilon
    dbscan_anomaly = np.zeros(len(dbscan_all_values), dtype=bool)
    dbscan_anomaly[train_mask] = train_anomaly
    dbscan_anomaly[later_mask] = later_anomaly

    isolation_forest = IsolationForest(
        n_estimators=300,
        contamination="auto",
        random_state=RANDOM_STATE,
    )
    isolation_forest.fit(train_scaled)
    isolation_labels = isolation_forest.predict(all_scaled)
    isolation_anomaly = isolation_labels == -1
    isolation_scores = isolation_forest.decision_function(all_scaled)

    core_distance_all = _nearest_core_distances(core_values, dbscan_all_values)
    selected_min_samples = configuration["min_samples"]
    k_distances = _neighbor_distances(dbscan_train_values, selected_min_samples)
    parameters = {
        "dbscan": dbscan,
        "dbscan_epsilon": epsilon,
        "dbscan_min_samples": min_samples,
        "dbscan_space": configuration["space"],
        "dbscan_pca": pca,
        "dbscan_pca_components": configuration["pca_components"],
        "dbscan_variance_kept": configuration["variance_kept"],
        "dbscan_neighbor_distance_quantile": configuration[
            "neighbor_distance_quantile"
        ],
        "dbscan_noise_target_percent": DBSCAN_NOISE_TARGET_PERCENT,
        "dbscan_training_noise_percent": float(np.mean(train_anomaly) * 100),
        "dbscan_k_distances": k_distances,
        "dbscan_dbscan_train_values": dbscan_train_values,
        "dbscan_dbscan_all_values": dbscan_all_values,
        "dbscan_train_labels": train_dbscan_labels,
        "dbscan_core_values": core_values,
        "dbscan_core_distance": core_distance_all,
        "dbscan_anomaly": dbscan_anomaly,
        "isolation_forest": isolation_forest,
        "isolation_labels": isolation_labels,
        "isolation_anomaly": isolation_anomaly,
        "isolation_scores": isolation_scores,
        "isolation_contamination": "auto",
    }
    return sweep, parameters


def _plot_cluster_selection(
    metrics: pd.DataFrame,
    figures_dir: Path,
) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    styles = {
        ("magnitude", "kmeans"): "o-",
        ("magnitude", "hierarchical"): "s--",
        ("shape", "kmeans"): "^-",
        ("shape", "hierarchical"): "D--",
    }
    for (representation, method), group in metrics.groupby(
        ["representation", "method"]
    ):
        group = group.sort_values("k")
        label = f"{representation}, {method}"
        axes[0].plot(
            group["k"], group["silhouette"], styles[(representation, method)], label=label
        )
        axes[1].plot(
            group["k"],
            group["davies_bouldin"],
            styles[(representation, method)],
            label=label,
        )
    axes[0].set_title("Silhouette by representation (higher is better)")
    axes[1].set_title("Davies-Bouldin by representation (lower is better)")
    for ax in axes:
        ax.set_xlabel("Number of clusters (k)")
        ax.grid(alpha=0.25)
        ax.legend()
    fig.tight_layout()
    path = figures_dir / "phase2_cluster_selection_metrics.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def _plot_cluster_sizes(sizes: pd.DataFrame, figures_dir: Path) -> Path:
    methods = list(sizes["method"].drop_duplicates())
    fig, axes = plt.subplots(1, len(methods), figsize=(5 * len(methods), 4))
    if len(methods) == 1:
        axes = [axes]
    for ax, method in zip(axes, methods):
        rows = sizes.loc[sizes["method"].eq(method)].sort_values("cluster")
        ax.bar(rows["cluster"].astype(str), rows["train_days"], color="#4472C4")
        ax.set_title(f"{method.title()} selected-cluster sizes")
        ax.set_xlabel("Cluster")
        ax.set_ylabel("Training days")
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    path = figures_dir / "phase2_cluster_sizes.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def _plot_cluster_profiles(
    average_curves: pd.DataFrame,
    figures_dir: Path,
) -> Path:
    methods = list(average_curves["method"].drop_duplicates())
    fig, axes = plt.subplots(1, len(methods), figsize=(6 * len(methods), 4.5))
    if len(methods) == 1:
        axes = [axes]
    for ax, method in zip(axes, methods):
        rows = average_curves.loc[average_curves["method"].eq(method)]
        for cluster, curve in rows.groupby("cluster"):
            curve = curve.sort_values("hour")
            count = int(curve["train_days"].iloc[0])
            ax.plot(
                curve["hour"],
                curve["mean_energy_kwh"],
                marker=".",
                label=f"Cluster {cluster} (n={count})",
            )
        ax.set_title(f"{method.title()} training mean daily curves")
        ax.set_xlabel("Hour of day")
        ax.set_ylabel("Mean energy (kWh)")
        ax.set_xticks(range(0, 24, 3))
        ax.grid(alpha=0.25)
        ax.legend()
    fig.tight_layout()
    path = figures_dir / "phase2_cluster_average_curves.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def _plot_candidate_curves(
    average_curves: pd.DataFrame,
    method: str,
    figures_dir: Path,
) -> Path:
    fig, axes = plt.subplots(2, 3, figsize=(15, 9), sharex=True, sharey=True)
    for row, representation in enumerate(CLUSTER_REPRESENTATIONS):
        for column, k in enumerate((2, 3, 4)):
            ax = axes[row, column]
            config_id = f"{representation}_{method}_k{k}"
            rows = average_curves.loc[
                average_curves["config_id"].eq(config_id)
            ]
            for cluster, curve in rows.groupby("cluster"):
                curve = curve.sort_values("hour")
                count = int(curve["train_days"].iloc[0])
                ax.plot(
                    curve["hour"],
                    curve["mean_energy_kwh"],
                    marker=".",
                    label=f"Cluster {cluster} (n={count})",
                )
            ax.set_title(f"{representation}, k={k}")
            ax.set_xticks(range(0, 24, 4))
            ax.grid(alpha=0.25)
            ax.legend(fontsize=7)
    for ax in axes[-1, :]:
        ax.set_xlabel("Hour of day")
    for ax in axes[:, 0]:
        ax.set_ylabel("Mean raw hourly energy (kWh)")
    fig.suptitle(f"{method.title()} candidate curves (training-day memberships)")
    fig.tight_layout()
    path = figures_dir / f"phase2_{method}_candidate_curves.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def _plot_calendar_share_comparison(
    shares: pd.DataFrame,
    figures_dir: Path,
) -> Path:
    dimensions = ("weekday_weekend", "month", "season")
    figure, axes = plt.subplots(1, 3, figsize=(20, 13))
    for ax, dimension in zip(axes, dimensions):
        data = shares.loc[shares["dimension"].eq(dimension)]
        pivot = data.pivot(
            index="cluster_key",
            columns="category",
            values="share_percent",
        ).fillna(0)
        if dimension == "weekday_weekend":
            categories = ["Weekday", "Weekend"]
            colors = ["#4472C4", "#ED7D31"]
        elif dimension == "month":
            categories = [
                "Jan", "Feb", "Mar", "Apr", "May", "Jun",
                "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
            ]
            colors = plt.get_cmap("tab20")(np.linspace(0, 1, len(categories)))
        else:
            categories = ["Winter", "Spring", "Summer", "Autumn"]
            colors = ["#4472C4", "#70AD47", "#ED7D31", "#A5A5A5"]
        y = np.arange(len(pivot))
        left = np.zeros(len(pivot))
        for category, color in zip(categories, colors):
            values = (
                pivot[category].to_numpy()
                if category in pivot.columns
                else np.zeros(len(pivot))
            )
            ax.barh(y, values, left=left, color=color, label=category, height=0.85)
            left += values
        ax.set_yticks(y)
        ax.set_yticklabels(pivot.index, fontsize=6)
        ax.invert_yaxis()
        ax.set_xlim(0, 100)
        ax.set_title(f"Training-day {dimension.replace('_', '/')} shares")
        ax.set_xlabel("Share within cluster (%)")
        ax.grid(axis="x", alpha=0.2)
        ax.legend(fontsize=7, ncol=2, loc="lower right")
    figure.suptitle("Calendar composition for all candidate clusterings")
    figure.tight_layout()
    path = figures_dir / "phase2_cluster_calendar_share_comparison.png"
    figure.savefig(path, dpi=160)
    plt.close(figure)
    return path


def _plot_selected_calendar_shares(
    shares: pd.DataFrame,
    chosen_config_id: str,
    figures_dir: Path,
) -> Path:
    selected = shares.loc[shares["config_id"].eq(chosen_config_id)]
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, dimension in zip(axes, ("weekday_weekend", "month", "season")):
        rows = selected.loc[selected["dimension"].eq(dimension)]
        pivot = rows.pivot(index="cluster", columns="category", values="share_percent")
        if dimension == "weekday_weekend":
            categories = ["Weekday", "Weekend"]
            colors = ["#4472C4", "#ED7D31"]
        elif dimension == "month":
            categories = [
                "Jan", "Feb", "Mar", "Apr", "May", "Jun",
                "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
            ]
            colors = plt.get_cmap("tab20")(np.linspace(0, 1, len(categories)))
        else:
            categories = ["Winter", "Spring", "Summer", "Autumn"]
            colors = ["#4472C4", "#70AD47", "#ED7D31", "#A5A5A5"]
        y = np.arange(len(pivot))
        left = np.zeros(len(pivot))
        for category, color in zip(categories, colors):
            values = (
                pivot[category].to_numpy()
                if category in pivot.columns
                else np.zeros(len(pivot))
            )
            ax.barh(y, values, left=left, color=color, label=category)
            left += values
        ax.set_yticks(y, [f"Cluster {cluster}" for cluster in pivot.index])
        ax.set_xlim(0, 100)
        ax.set_xlabel("Share of cluster (%)")
        ax.set_title(dimension.replace("_", "/"))
        ax.grid(axis="x", alpha=0.2)
        ax.legend(fontsize=7)
    figure.suptitle(f"Selected model calendar shares: {chosen_config_id}")
    figure.tight_layout()
    path = figures_dir / "phase2_cluster_calendar_shares.png"
    figure.savefig(path, dpi=160)
    plt.close(figure)
    return path


def _plot_dbscan_diagnostics(
    k_distances: np.ndarray,
    epsilon: float,
    sweep: pd.DataFrame,
    figures_dir: Path,
) -> tuple[Path, Path]:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(np.arange(1, len(k_distances) + 1), k_distances, color="#4472C4")
    ax.axhline(
        epsilon,
        color="#C00000",
        linestyle="--",
        label=f"selected eps={epsilon:.3f}",
    )
    ax.set_xlabel("Training days sorted by neighbor distance")
    ax.set_ylabel("Neighbor distance (standardized/PCA space)")
    ax.set_title("Training-only DBSCAN distance curve")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    distance_path = figures_dir / "phase2_dbscan_k_distance.png"
    fig.savefig(distance_path, dpi=160)
    plt.close(fig)

    spaces = list(sweep["space"].drop_duplicates())
    fig, axes = plt.subplots(1, len(spaces), figsize=(6 * len(spaces), 4.5))
    for ax, space in zip(axes, spaces):
        rows = sweep.loc[sweep["space"].eq(space)]
        for min_samples, group in rows.groupby("min_samples"):
            group = group.sort_values("neighbor_distance_quantile")
            ax.plot(
                group["neighbor_distance_quantile"] * 100,
                group["noise_percent"],
                marker="o",
                label=f"min_samples={min_samples}",
            )
        selected = rows.loc[rows["selected_setting"]]
        if not selected.empty:
            ax.scatter(
                selected["neighbor_distance_quantile"] * 100,
                selected["noise_percent"],
                marker="*",
                s=180,
                color="black",
                label="selected",
                zorder=5,
            )
        ax.axhspan(1, 10, color="#70AD47", alpha=0.12, label="1-10% target")
        ax.axhline(5, color="#555555", linestyle=":")
        ax.set_title(space)
        ax.set_xlabel("Training neighbor-distance percentile")
        ax.set_ylabel("Training days labeled noise (%)")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7)
    fig.tight_layout()
    sweep_path = figures_dir / "phase2_dbscan_parameter_sweep.png"
    fig.savefig(sweep_path, dpi=160)
    plt.close(fig)
    return distance_path, sweep_path


def _anomaly_comparison(
    dbscan_flags: np.ndarray,
    isolation_flags: np.ndarray,
    dates: pd.DatetimeIndex,
) -> pd.DataFrame:
    periods = {
        "training": np.asarray(dates < TEST_START),
        "post_test_start": np.asarray(dates >= TEST_START),
        "all_complete_days": np.ones(len(dates), dtype=bool),
    }
    rows = []
    for period, mask in periods.items():
        dbscan = dbscan_flags[mask]
        isolation = isolation_flags[mask]
        union = int(np.logical_or(dbscan, isolation).sum())
        intersection = int(np.logical_and(dbscan, isolation).sum())
        rows.append(
            {
                "period": period,
                "complete_days": int(mask.sum()),
                "dbscan_flagged": int(dbscan.sum()),
                "isolation_forest_flagged": int(isolation.sum()),
                "both_flagged": intersection,
                "neither_flagged": int((~dbscan & ~isolation).sum()),
                "disagreement": int((dbscan != isolation).sum()),
                "agreement_percent": float(np.mean(dbscan == isolation) * 100),
                "jaccard_flagged_set": (
                    float(intersection / union) if union else 1.0
                ),
            }
        )
    return pd.DataFrame(rows)


def _describe_clusters(
    curves: pd.DataFrame,
    train_mask: np.ndarray,
    labels_by_config: dict[str, np.ndarray],
    configurations: dict[str, dict[str, Any]],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    size_rows = []
    average_rows = []
    descriptions = []
    for config_id, config_labels in labels_by_config.items():
        configuration = configurations[config_id]
        train_labels = config_labels[train_mask]
        train_curves = curves.iloc[np.flatnonzero(train_mask)]
        for cluster in sorted(np.unique(train_labels)):
            cluster_mask = train_labels == cluster
            cluster_curves = train_curves.iloc[np.flatnonzero(cluster_mask)]
            profile = cluster_curves.mean(axis=0)
            count = len(cluster_curves)
            size_rows.append(
                {
                    "config_id": config_id,
                    **configuration,
                    "cluster": int(cluster),
                    "train_days": count,
                    "assigned_later_days": int(
                        np.sum((config_labels == cluster) & ~train_mask)
                    ),
                    "total_assigned_days": int(np.sum(config_labels == cluster)),
                }
            )
            for hour, value in profile.items():
                average_rows.append(
                    {
                        "config_id": config_id,
                        **configuration,
                        "cluster": int(cluster),
                        "hour": int(hour),
                        "mean_energy_kwh": float(value),
                        "train_days": count,
                    }
                )
            overnight = float(profile.loc[0:5].mean())
            morning = float(profile.loc[6:11].mean())
            afternoon = float(profile.loc[12:17].mean())
            evening = float(profile.loc[18:23].mean())
            day_part = {
                "overnight": overnight,
                "morning": morning,
                "afternoon": afternoon,
                "evening": evening,
            }
            peak_hour = int(profile.idxmax())
            highest_period = max(day_part, key=day_part.get)
            lowest_period = min(day_part, key=day_part.get)
            descriptions.append(
                {
                    "config_id": config_id,
                    **configuration,
                    "cluster": int(cluster),
                    "train_days": count,
                    "mean_daily_energy_kwh": float(cluster_curves.sum(axis=1).mean()),
                    "median_daily_energy_kwh": float(cluster_curves.sum(axis=1).median()),
                    "peak_hour": peak_hour,
                    "peak_hour_mean_kwh": float(profile.loc[peak_hour]),
                    "highest_mean_period": highest_period,
                    "lowest_mean_period": lowest_period,
                    "plain_description": (
                        f"{count} training days; average daily use "
                        f"{cluster_curves.sum(axis=1).mean():.2f} kWh. "
                        f"Highest mean hour is {peak_hour:02d}:00 "
                        f"({profile.loc[peak_hour]:.2f} kWh); "
                        f"{highest_period} has the highest broad-period mean and "
                        f"{lowest_period} the lightest."
                    ),
                }
            )
    return (
        pd.DataFrame(size_rows),
        pd.DataFrame(average_rows),
        pd.DataFrame(descriptions),
    )


def _calendar_share_table(
    curves: pd.DataFrame,
    train_mask: np.ndarray,
    labels_by_config: dict[str, np.ndarray],
    configurations: dict[str, dict[str, Any]],
) -> pd.DataFrame:
    rows = []
    train_dates = curves.index[train_mask]
    for config_id, config_labels in labels_by_config.items():
        configuration = configurations[config_id]
        train_labels = config_labels[train_mask]
        for cluster in sorted(np.unique(train_labels)):
            cluster_dates = train_dates[train_labels == cluster]
            count = len(cluster_dates)
            cluster_key = (
                f"{configuration['representation']}/"
                f"{configuration['method']}/k{configuration['k']}/c{cluster}"
            )
            day_types = np.where(cluster_dates.dayofweek >= 5, "Weekend", "Weekday")
            seasons = {
                12: "Winter", 1: "Winter", 2: "Winter",
                3: "Spring", 4: "Spring", 5: "Spring",
                6: "Summer", 7: "Summer", 8: "Summer",
                9: "Autumn", 10: "Autumn", 11: "Autumn",
            }
            categories = [
                (
                    "weekday_weekend",
                    day_types,
                    ("Weekday", "Weekend"),
                ),
                (
                    "month",
                    np.asarray(
                        [pd.Timestamp(year=2000, month=m, day=1).strftime("%b") for m in cluster_dates.month]
                    ),
                    tuple(pd.Timestamp(year=2000, month=m, day=1).strftime("%b") for m in range(1, 13)),
                ),
                (
                    "season",
                    np.asarray([seasons[m] for m in cluster_dates.month]),
                    ("Winter", "Spring", "Summer", "Autumn"),
                ),
            ]
            for dimension, values, category_names in categories:
                for category in category_names:
                    category_count = int(np.sum(values == category))
                    rows.append(
                        {
                            "config_id": config_id,
                            **configuration,
                            "cluster": int(cluster),
                            "cluster_key": cluster_key,
                            "training_days": count,
                            "dimension": dimension,
                            "category": category,
                            "category_days": category_count,
                            "share_percent": float(category_count / count * 100),
                        }
                    )
    return pd.DataFrame(rows)


def _make_abnormal_examples(
    curves: pd.DataFrame,
    labels: pd.DataFrame,
    training_median_energy: float,
    figures_dir: Path,
) -> tuple[pd.DataFrame, Path | None]:
    anomaly_rows = labels.loc[
        labels["dbscan_anomaly"] | labels["isolation_forest_anomaly"]
    ].copy()
    if anomaly_rows.empty:
        return pd.DataFrame(), None

    anomaly_rows["consensus"] = (
        anomaly_rows["dbscan_anomaly"] & anomaly_rows["isolation_forest_anomaly"]
    )
    selected = []
    for period in ("training", "post_test_start"):
        subset = anomaly_rows.loc[anomaly_rows["period"].eq(period)]
        consensus = subset.loc[subset["consensus"]].sort_values(
            "isolation_forest_score"
        )
        selected.extend(consensus.head(3).index.tolist())
        for method_flag in ("dbscan_anomaly", "isolation_forest_anomaly"):
            disagreement = subset.loc[
                subset[method_flag] & ~subset["consensus"]
            ].sort_values("isolation_forest_score")
            selected.extend(disagreement.head(1).index.tolist())
    selected = list(dict.fromkeys(selected))
    examples = labels.loc[selected].drop(columns=["date"]).copy()
    examples["daily_energy_kwh"] = curves.sum(axis=1).reindex(examples.index)
    examples["energy_vs_training_median"] = np.where(
        examples["daily_energy_kwh"] >= training_median_energy,
        "above or equal to",
        "below",
    )
    example_fields = []
    for date in examples.index:
        profile = curves.loc[date]
        peak_hour = int(profile.idxmax())
        overnight = float(profile.loc[0:5].mean())
        evening = float(profile.loc[17:22].mean())
        example_fields.append(
            {
                "date": date.strftime("%Y-%m-%d"),
                "day_peak_hour": peak_hour,
                "peak_hour_energy_kwh": float(profile.loc[peak_hour]),
                "overnight_mean_kwh": overnight,
                "evening_mean_kwh": evening,
                "plain_description": (
                    f"Daily use was {examples.loc[date, 'daily_energy_kwh']:.2f} kWh, "
                    f"{examples.loc[date, 'energy_vs_training_median']} the training "
                    f"median ({training_median_energy:.2f} kWh). Its largest hour was "
                    f"{peak_hour:02d}:00 ({profile.loc[peak_hour]:.2f} kWh); mean "
                    f"overnight use was {overnight:.2f} kWh/hour versus "
                    f"{evening:.2f} kWh/hour in the evening."
                ),
            }
        )
    details = pd.DataFrame(example_fields).set_index("date")
    examples = examples.copy()
    examples.index = examples.index.strftime("%Y-%m-%d")
    examples = examples.join(details, how="left")
    examples = examples.reset_index(names="date")

    figure_path = None
    if len(selected):
        fig, ax = plt.subplots(figsize=(10, 5))
        for date in examples["date"]:
            profile = curves.loc[pd.Timestamp(date)]
            ax.plot(profile.index, profile.values, marker=".", label=date)
        training_profile = curves.loc[curves.index < TEST_START].mean(axis=0)
        ax.plot(
            training_profile.index,
            training_profile.values,
            color="black",
            linestyle="--",
            linewidth=2,
            label="Training mean day",
        )
        ax.set_title("Example days flagged by DBSCAN and/or Isolation Forest")
        ax.set_xlabel("Hour of day")
        ax.set_ylabel("Energy (kWh)")
        ax.set_xticks(range(0, 24, 3))
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8, ncol=2)
        fig.tight_layout()
        figure_path = figures_dir / "phase2_abnormal_day_examples.png"
        fig.savefig(figure_path, dpi=160)
        plt.close(fig)
        return examples, figure_path
    return examples, figure_path


def _plot_anomaly_comparison(
    comparison: pd.DataFrame,
    figures_dir: Path,
) -> tuple[Path, Path]:
    periods = ["training", "post_test_start"]
    rows = comparison.set_index("period")
    method_counts = ["dbscan_flagged", "isolation_forest_flagged"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(periods))
    width = 0.35
    ax.bar(
        x - width / 2,
        [rows.loc[p, method_counts[0]] for p in periods],
        width,
        label="DBSCAN",
    )
    ax.bar(
        x + width / 2,
        [rows.loc[p, method_counts[1]] for p in periods],
        width,
        label="Isolation Forest",
    )
    ax.set_xticks(x, ["Training", "After 1 June 2010"])
    ax.set_ylabel("Complete days flagged")
    ax.set_title("Anomaly flags by detector and period")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    counts_path = figures_dir / "phase2_anomaly_flag_counts.png"
    fig.savefig(counts_path, dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    categories = (
        "both_flagged",
        "disagreement",
        "neither_flagged",
    )
    width = 0.24
    for offset, category in enumerate(categories):
        ax.bar(
            x + (offset - 1) * width,
            [rows.loc[p, category] for p in periods],
            width,
            label=category.replace("_", " ").title(),
        )
    ax.set_xticks(x, ["Training", "After 1 June 2010"])
    ax.set_ylabel("Complete days")
    ax.set_title("Detector agreement (not a ground-truth score)")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    agreement_path = figures_dir / "phase2_anomaly_agreement.png"
    fig.savefig(agreement_path, dpi=160)
    plt.close(fig)
    return counts_path, agreement_path


def run_phase2(root: Path | str | None = None) -> dict[str, Any]:
    """Fit day types and abnormal-day detectors using training days only."""
    project_root = (
        Path(root).resolve()
        if root is not None
        else Path(__file__).resolve().parents[1]
    )
    processed_dir = project_root / "data" / "processed"
    figures_dir = project_root / "reports" / "figures"
    hourly_path = processed_dir / "hourly_features.csv"
    if not hourly_path.is_file():
        raise FileNotFoundError(
            f"Missing Phase 1 hourly data: {hourly_path}; run Phase 1 first."
        )

    hourly = pd.read_csv(hourly_path, parse_dates=["timestamp"]).set_index("timestamp")
    curves, day_quality = build_complete_daily_curves(hourly)
    train_mask = np.asarray(curves.index < TEST_START)
    if train_mask.sum() < 3:
        raise ValueError("At least three complete pre-test days are required")

    metrics, labels_by_config, configurations, _ = _fit_cluster_candidates(
        curves, train_mask
    )
    chosen_row = metrics.loc[metrics["selected_for_day_clusters_csv"]].iloc[0]
    selected_config_id = str(chosen_row["config_id"])
    selected_configuration = configurations[selected_config_id]
    selected_labels = labels_by_config[selected_config_id]
    date_index = curves.index
    label_frame = pd.DataFrame(
        {
            "date": date_index.strftime("%Y-%m-%d"),
            "period": np.where(train_mask, "training", "post_test_start"),
            "representation": selected_configuration["representation"],
            "method": selected_configuration["method"],
            "k": selected_configuration["k"],
            "cluster": selected_labels,
        },
        index=date_index,
    )

    sizes, average_curves, descriptions = _describe_clusters(
        curves,
        train_mask,
        labels_by_config,
        configurations,
    )
    sizes["selected_for_day_clusters_csv"] = sizes["config_id"].eq(
        selected_config_id
    )
    average_curves["selected_for_day_clusters_csv"] = average_curves[
        "config_id"
    ].eq(selected_config_id)
    descriptions["selected_for_day_clusters_csv"] = descriptions[
        "config_id"
    ].eq(selected_config_id)
    best_by_method = (
        metrics.sort_values(
            ["silhouette", "davies_bouldin", "k"],
            ascending=[False, True, True],
        )
        .groupby(["representation", "method"], as_index=False)
        .first()
    )
    best_by_method["selected_for_day_clusters_csv"] = best_by_method[
        "config_id"
    ].eq(selected_config_id)
    calendar_shares = _calendar_share_table(
        curves,
        train_mask,
        labels_by_config,
        configurations,
    )

    train_curves = curves.loc[train_mask]
    scaler = StandardScaler()
    scaler.fit(train_curves.to_numpy())
    all_scaled = scaler.transform(curves.to_numpy())
    train_scaled = all_scaled[train_mask]
    dbscan_sweep, anomaly_models = _fit_anomaly_detectors(
        train_scaled, all_scaled, train_mask
    )
    candidate_label_frames = []
    for config_id, config_labels in labels_by_config.items():
        config = configurations[config_id]
        candidate_label_frames.append(
            pd.DataFrame(
                {
                    "date": date_index.strftime("%Y-%m-%d"),
                    "period": np.where(train_mask, "training", "post_test_start"),
                    "config_id": config_id,
                    **config,
                    "cluster": config_labels,
                }
            )
        )
    candidate_label_frame = pd.concat(candidate_label_frames, ignore_index=True)
    anomaly_labels = pd.DataFrame(
        {
            "date": date_index.strftime("%Y-%m-%d"),
            "period": np.where(train_mask, "training", "post_test_start"),
            "daily_energy_kwh": curves.sum(axis=1).to_numpy(),
            "selected_cluster_config": selected_config_id,
            "selected_cluster": selected_labels,
            "dbscan_anomaly": anomaly_models["dbscan_anomaly"],
            "isolation_forest_anomaly": anomaly_models["isolation_anomaly"],
            "dbscan_nearest_core_distance": anomaly_models["dbscan_core_distance"],
            "isolation_forest_score": anomaly_models["isolation_scores"],
        },
        index=date_index,
    )
    anomaly_labels["agreement"] = (
        anomaly_labels["dbscan_anomaly"]
        == anomaly_labels["isolation_forest_anomaly"]
    )
    comparison = _anomaly_comparison(
        anomaly_models["dbscan_anomaly"],
        anomaly_models["isolation_anomaly"],
        date_index,
    )

    figures_dir.mkdir(parents=True, exist_ok=True)
    cluster_plot = _plot_cluster_selection(metrics, figures_dir)
    selected_sizes = sizes.loc[sizes["config_id"].eq(selected_config_id)].copy()
    selected_average_curves = average_curves.loc[
        average_curves["config_id"].eq(selected_config_id)
    ].copy()
    sizes_plot = _plot_cluster_sizes(selected_sizes, figures_dir)
    profiles_plot = _plot_cluster_profiles(selected_average_curves, figures_dir)
    kmeans_candidates_plot = _plot_candidate_curves(
        average_curves, "kmeans", figures_dir
    )
    hierarchical_candidates_plot = _plot_candidate_curves(
        average_curves, "hierarchical", figures_dir
    )
    calendar_comparison_plot = _plot_calendar_share_comparison(
        calendar_shares, figures_dir
    )
    selected_calendar_plot = _plot_selected_calendar_shares(
        calendar_shares, selected_config_id, figures_dir
    )
    k_distance_plot, sweep_plot = _plot_dbscan_diagnostics(
        anomaly_models["dbscan_k_distances"],
        anomaly_models["dbscan_epsilon"],
        dbscan_sweep,
        figures_dir,
    )
    counts_plot, agreement_plot = _plot_anomaly_comparison(comparison, figures_dir)

    train_median_energy = float(curves.loc[train_mask].sum(axis=1).median())
    examples, examples_plot_rel = _make_abnormal_examples(
        curves, anomaly_labels, train_median_energy, figures_dir
    )
    examples_plot = examples_plot_rel

    day_quality["period"] = np.where(
        day_quality.index < TEST_START, "training", "post_test_start"
    )
    day_quality.to_csv(processed_dir / "daily_curve_quality.csv", index_label="date")
    label_frame.loc[:, ["date", "cluster"]].to_csv(
        processed_dir / "day_clusters.csv", index=False
    )
    label_frame.reset_index(drop=True).to_csv(
        processed_dir / "day_cluster_method_labels.csv", index=False
    )
    metrics.to_csv(processed_dir / "day_cluster_selection_metrics.csv", index=False)
    best_by_method.to_csv(
        processed_dir / "day_cluster_model_comparison.csv", index=False
    )
    candidate_label_frame.to_csv(
        processed_dir / "day_cluster_candidate_labels.csv", index=False
    )
    sizes.to_csv(processed_dir / "day_cluster_sizes.csv", index=False)
    average_curves.to_csv(
        processed_dir / "day_cluster_average_curves.csv", index=False
    )
    descriptions.to_csv(
        processed_dir / "day_cluster_descriptions.csv", index=False
    )
    calendar_shares.to_csv(
        processed_dir / "day_cluster_calendar_shares.csv", index=False
    )
    dbscan_sweep.to_csv(
        processed_dir / "dbscan_parameter_sweep.csv", index=False
    )
    anomaly_labels.reset_index(drop=True).to_csv(
        processed_dir / "anomaly_day_labels.csv", index=False
    )
    comparison.to_csv(
        processed_dir / "anomaly_detector_comparison.csv", index=False
    )
    examples.to_csv(
        processed_dir / "abnormal_day_examples.csv", index=False
    )
    model_info = pd.DataFrame(
        [
            {"parameter": "test_start", "value": TEST_START.strftime("%Y-%m-%d")},
            {"parameter": "training_complete_days", "value": int(train_mask.sum())},
            {"parameter": "post_test_start_complete_days", "value": int((~train_mask).sum())},
            {"parameter": "hourly_scaler", "value": "StandardScaler, fit on training days"},
            {"parameter": "cluster_candidate_k", "value": "2, 3, 4"},
            {"parameter": "cluster_representations", "value": "magnitude and daily-energy-normalized shape"},
            {"parameter": "selected_cluster_config_id", "value": selected_config_id},
            {"parameter": "selected_cluster_representation", "value": selected_configuration["representation"]},
            {"parameter": "selected_cluster_method", "value": selected_configuration["method"]},
            {"parameter": "selected_cluster_k", "value": selected_configuration["k"]},
            {"parameter": "dbscan_space", "value": anomaly_models["dbscan_space"]},
            {"parameter": "dbscan_eps", "value": anomaly_models["dbscan_epsilon"]},
            {"parameter": "dbscan_min_samples", "value": anomaly_models["dbscan_min_samples"]},
            {"parameter": "dbscan_neighbor_distance_quantile", "value": anomaly_models["dbscan_neighbor_distance_quantile"]},
            {"parameter": "dbscan_training_noise_percent", "value": anomaly_models["dbscan_training_noise_percent"]},
            {"parameter": "dbscan_noise_target_percent", "value": anomaly_models["dbscan_noise_target_percent"]},
            {"parameter": "dbscan_pca_components", "value": anomaly_models["dbscan_pca_components"]},
            {"parameter": "dbscan_variance_kept", "value": anomaly_models["dbscan_variance_kept"]},
            {"parameter": "isolation_forest_contamination", "value": "auto"},
            {"parameter": "isolation_forest_trees", "value": 300},
            {"parameter": "random_state", "value": RANDOM_STATE},
        ]
    )
    model_info.to_csv(processed_dir / "day_analysis_parameters.csv", index=False)

    figure_paths = {
        "cluster_selection": cluster_plot,
        "cluster_sizes": sizes_plot,
        "cluster_average_curves": profiles_plot,
        "kmeans_candidate_curves": kmeans_candidates_plot,
        "hierarchical_candidate_curves": hierarchical_candidates_plot,
        "calendar_share_comparison": calendar_comparison_plot,
        "selected_cluster_calendar_shares": selected_calendar_plot,
        "dbscan_k_distance": k_distance_plot,
        "dbscan_parameter_sweep": sweep_plot,
        "anomaly_flag_counts": counts_plot,
        "anomaly_agreement": agreement_plot,
    }
    if examples_plot is not None:
        figure_paths["abnormal_day_examples"] = examples_plot
    return {
        "curves": curves,
        "day_quality": day_quality,
        "cluster_metrics": metrics,
        "cluster_model_comparison": best_by_method,
        "cluster_labels": label_frame,
        "cluster_candidate_labels": candidate_label_frame,
        "cluster_sizes": sizes,
        "cluster_average_curves": average_curves,
        "cluster_descriptions": descriptions,
        "cluster_calendar_shares": calendar_shares,
        "selected_cluster_configuration": selected_configuration,
        "dbscan_parameter_sweep": dbscan_sweep,
        "anomaly_labels": anomaly_labels,
        "anomaly_comparison": comparison,
        "abnormal_day_examples": examples,
        "parameters": model_info,
        "figure_paths": figure_paths,
        "processed_dir": processed_dir,
    }


if __name__ == "__main__":
    phase2_results = run_phase2()
    print("Selected day-type model:")
    print(phase2_results["cluster_model_comparison"].to_string(index=False))
    print("Anomaly detector comparison:")
    print(phase2_results["anomaly_comparison"].to_string(index=False))
    print("Outputs:", phase2_results["processed_dir"])

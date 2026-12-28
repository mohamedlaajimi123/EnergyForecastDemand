import unittest

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor

from src.day_analysis import build_complete_daily_curves, fit_chosen_day_clustering
from src.forecast import (
    NUMERIC_FEATURES,
    _make_pipeline,
    _daily_curve_cluster_features,
    build_origin_features,
    complete_origin_dates,
    predict_24h,
)


class ForecastTests(unittest.TestCase):
    def test_origin_features_ignore_all_forecast_period_values(self):
        index = pd.date_range("2020-01-01", periods=24 * 20, freq="h")
        energy = np.sin(np.arange(len(index)) / 9) + 2.0
        hourly = pd.DataFrame({"energy_kwh": energy}, index=index)
        origin = pd.Timestamp("2020-01-15")
        changed = hourly.copy()
        changed.loc[changed.index >= origin, "energy_kwh"] = 1_000_000

        original_features = build_origin_features(hourly, [origin])
        changed_features = build_origin_features(changed, [origin])

        pd.testing.assert_frame_equal(original_features, changed_features)
        self.assertEqual(len(original_features), 24)
        self.assertTrue((original_features["timestamp"] >= origin).all())
        self.assertLess(
            original_features["timestamp"].max() - pd.Timedelta(hours=168),
            origin,
        )
        self.assertFalse(
            {
                "global_active_power_mean_kw",
                "global_reactive_power_mean",
                "voltage_mean",
                "global_intensity_mean",
                "sub_metering_1_wh",
                "sub_metering_2_wh",
                "sub_metering_3_wh",
            }.intersection(original_features.columns)
        )

    def test_only_complete_target_days_become_origins(self):
        index = pd.date_range("2020-01-01", periods=24 * 3, freq="h")
        hourly = pd.DataFrame({"energy_kwh": np.arange(len(index))}, index=index)
        hourly.loc[index[30], "energy_kwh"] = np.nan

        origins = complete_origin_dates(hourly)

        self.assertEqual(
            list(origins),
            [pd.Timestamp("2020-01-01"), pd.Timestamp("2020-01-03")],
        )

    def test_incomplete_previous_day_cluster_is_unknown(self):
        index = pd.date_range("2020-01-01", periods=24 * 8, freq="h")
        values = np.concatenate(
            [
                np.linspace(0.5, 2.0, 24) * (1 + day / 10)
                for day in range(8)
            ]
        )
        hourly = pd.DataFrame({"energy_kwh": values}, index=index)
        incomplete_day = pd.Timestamp("2020-01-05")
        hourly.loc[incomplete_day + pd.Timedelta(hours=4), "energy_kwh"] = np.nan
        curves, _ = build_complete_daily_curves(hourly)
        train_curves = curves.loc[curves.index < incomplete_day]
        clusterer = fit_chosen_day_clustering(
            train_curves,
            {"representation": "magnitude", "method": "kmeans", "k": 2},
        )

        labels = _daily_curve_cluster_features(
            hourly,
            [incomplete_day + pd.Timedelta(days=1)],
            train_curves,
            clusterer,
        )

        self.assertEqual(labels[incomplete_day + pd.Timedelta(days=1)], "unknown")

    def test_predict_24h_returns_quantile_band_and_filters_future_history(self):
        index = pd.date_range("2020-01-01", periods=24 * 12, freq="h")
        hourly = pd.DataFrame(
            {"energy_kwh": np.linspace(0.4, 2.0, len(index))},
            index=index,
        )
        origin = pd.Timestamp("2020-01-11")

        def constant(value):
            return DummyRegressor(strategy="constant", constant=value).fit(
                np.zeros((2, 1)), np.array([value, value])
            )

        artifact = {
            "task": "forecast",
            "selected_variants": {"lightgbm": "lightgbm_without_cluster"},
            "variants": {
                "lightgbm_without_cluster": {
                    "cluster_feature": False,
                    "pipeline": constant(2.0),
                    "quantile_pipelines": {
                        0.1: constant(1.0),
                        0.5: constant(2.0),
                        0.9: constant(3.0),
                    },
                }
            },
        }
        original = predict_24h(hourly, origin, artifact)
        changed = hourly.copy()
        changed.loc[changed.index >= origin, "energy_kwh"] = -500_000
        altered = predict_24h(changed, origin, artifact)

        pd.testing.assert_frame_equal(original, altered)
        self.assertEqual(len(original), 24)
        self.assertEqual(
            original.columns.tolist(),
            ["timestamp", "forecast_kwh", "lower_kwh", "upper_kwh"],
        )
        self.assertTrue((original["forecast_kwh"] == 2.0).all())
        self.assertTrue((original["lower_kwh"] == 1.0).all())
        self.assertTrue((original["upper_kwh"] == 3.0).all())

    def test_lightgbm_pipeline_accepts_fold_fitted_cluster_categories(self):
        x = pd.DataFrame(
            np.random.default_rng(42).normal(size=(30, len(NUMERIC_FEATURES))),
            columns=NUMERIC_FEATURES,
        )
        x["previous_day_cluster"] = [
            "cluster_1",
            "cluster_2",
            "unknown",
        ] * 10
        y = np.linspace(0.2, 2.0, len(x))
        model = _make_pipeline(
            "forecast",
            "lightgbm",
            {"n_estimators": 5, "num_leaves": 3},
            with_cluster=True,
        )

        model.fit(x, y)
        prediction = model.predict(x.iloc[:4])

        self.assertEqual(prediction.shape, (4,))


if __name__ == "__main__":
    unittest.main()

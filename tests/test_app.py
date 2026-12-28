import unittest
from dataclasses import replace

import numpy as np
import pandas as pd

from app.app import (
    _anomaly_view,
    _date_hours,
    _day_type_view,
    _forecast_view,
    _live_predictions,
    _model_comparison,
    build_date_choices,
    build_app,
    load_app_data,
    reconcile_submeter_shares,
)


class AppShareTests(unittest.TestCase):
    def test_nonnegative_meter_estimates_are_scaled_to_forecast(self):
        total, shares, other = reconcile_submeter_shares(
            1.0, np.array([800.0, 400.0, 100.0])
        )

        self.assertEqual(total, 1000.0)
        self.assertTrue(np.all(shares >= 0))
        self.assertGreaterEqual(other, 0)
        self.assertAlmostEqual(float(shares.sum()) + other, total)
        self.assertAlmostEqual(float(shares.sum()), total)

    def test_negative_meter_outputs_are_clipped_and_other_fills_remainder(self):
        total, shares, other = reconcile_submeter_shares(
            0.5, np.array([-12.0, 100.0, 125.0])
        )

        np.testing.assert_array_equal(shares, np.array([0.0, 100.0, 125.0]))
        self.assertAlmostEqual(total, 500.0)
        self.assertAlmostEqual(other, 275.0)
        self.assertAlmostEqual(float(shares.sum()) + other, total)

    def test_negative_forecast_is_floored_at_zero_for_share_allocation(self):
        total, shares, other = reconcile_submeter_shares(
            -0.1, np.array([10.0, 20.0, 30.0])
        )

        self.assertEqual(total, 0.0)
        np.testing.assert_array_equal(shares, np.zeros(3))
        self.assertEqual(other, 0.0)

    def test_date_choices_include_missing_calendar_days(self):
        choices = build_date_choices(
            pd.Timestamp("2010-06-01"), pd.Timestamp("2010-06-04")
        )

        self.assertEqual(
            choices,
            ["2010-06-01", "2010-06-02", "2010-06-03", "2010-06-04"],
        )

    def test_actual_hour_frame_keeps_missing_hours_explicit(self):
        index = pd.DatetimeIndex(
            ["2010-06-01 00:00:00", "2010-06-01 02:00:00"]
        )
        hourly = pd.DataFrame(
            {"energy_kwh": [0.3, 0.5]},
            index=index,
        )

        result = _date_hours(hourly, "2010-06-01")

        self.assertEqual(len(result), 24)
        self.assertEqual(result["actual_energy_kwh"].notna().sum(), 2)
        self.assertTrue(pd.isna(result.loc[1, "actual_energy_kwh"]))


class LivePredictionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load_app_data()
        cls.origin = pd.Timestamp("2010-06-01")

    def _saved_rows(self, frame, variant):
        return frame.loc[
            frame["origin"].eq(self.origin) & frame["model"].eq(variant)
        ].sort_values("timestamp")

    def test_live_predictions_match_saved_phase3_test_predictions(self):
        choices = (
            ("ridge", "random_forest", "ridge"),
            ("lightgbm", "lightgbm", "random_forest"),
            ("lightgbm", "random_forest", "ridge"),
            ("ridge", "lightgbm", "random_forest"),
        )
        for forecast_model, classifier_model, meter_model in choices:
            with self.subTest(
                forecast=forecast_model,
                classifier=classifier_model,
                submeter=meter_model,
            ):
                forecast, levels, meters = _live_predictions(
                    self.data,
                    self.origin.strftime("%Y-%m-%d"),
                    forecast_model,
                    classifier_model,
                    meter_model,
                )
                forecast_variant = self.data.models["forecast"][
                    "selected_variants"
                ][forecast_model]
                class_variant = self.data.models["classification"][
                    "selected_variants"
                ][classifier_model]
                meter_variant = self.data.models["submeter"][
                    "selected_variants"
                ][meter_model]
                saved_forecast = self._saved_rows(
                    self.data.forecast_predictions, forecast_variant
                )
                saved_levels = self._saved_rows(
                    self.data.classification_predictions, class_variant
                )
                saved_meters = self._saved_rows(
                    self.data.submeter_predictions, meter_variant
                )

                np.testing.assert_allclose(
                    forecast["forecast_kwh"],
                    saved_forecast["forecast_kwh"],
                    rtol=1e-8,
                    atol=1e-8,
                )
                np.testing.assert_allclose(
                    forecast["lower_kwh"],
                    saved_forecast["lower_kwh"],
                    rtol=1e-8,
                    atol=1e-8,
                    equal_nan=True,
                )
                np.testing.assert_allclose(
                    forecast["upper_kwh"],
                    saved_forecast["upper_kwh"],
                    rtol=1e-8,
                    atol=1e-8,
                    equal_nan=True,
                )
                np.testing.assert_array_equal(
                    levels["predicted_level"],
                    saved_levels["predicted_level"],
                )
                meter_columns = [
                    "forecast_sub_metering_1_wh",
                    "forecast_sub_metering_2_wh",
                    "forecast_sub_metering_3_wh",
                ]
                np.testing.assert_allclose(
                    meters[meter_columns],
                    saved_meters[meter_columns],
                    rtol=1e-8,
                    atol=1e-8,
                )

    def test_future_actual_values_do_not_change_live_predictions(self):
        date = self.origin.strftime("%Y-%m-%d")
        original = _live_predictions(
            self.data, date, "lightgbm", "lightgbm", "random_forest"
        )
        changed_hourly = self.data.hourly.copy()
        future = changed_hourly.index >= self.origin
        numeric_columns = changed_hourly.select_dtypes(
            include=np.number
        ).columns
        changed_hourly.loc[future, numeric_columns] = 9999.0
        changed_data = replace(self.data, hourly=changed_hourly)
        changed = _live_predictions(
            changed_data, date, "lightgbm", "lightgbm", "random_forest"
        )

        np.testing.assert_allclose(
            original[0][["forecast_kwh", "lower_kwh", "upper_kwh"]],
            changed[0][["forecast_kwh", "lower_kwh", "upper_kwh"]],
            equal_nan=True,
        )
        np.testing.assert_array_equal(
            original[1]["predicted_level"], changed[1]["predicted_level"]
        )
        np.testing.assert_allclose(
            original[2].iloc[:, 1:], changed[2].iloc[:, 1:]
        )

    def test_forecast_is_available_when_actuals_are_missing(self):
        date = self.origin.strftime("%Y-%m-%d")
        changed_hourly = self.data.hourly.copy()
        changed_hourly.loc[
            changed_hourly.index >= self.origin, "energy_kwh"
        ] = np.nan
        changed_data = replace(self.data, hourly=changed_hourly)

        status, _, forecast_table, levels, _, shares = _forecast_view(
            changed_data, date, "lightgbm", "lightgbm", "random_forest"
        )

        self.assertIn("Actual readings are unavailable", status)
        self.assertTrue(
            forecast_table["Forecast kWh"].notna().all()
        )
        self.assertTrue(forecast_table["Actual kWh"].isna().all())
        self.assertEqual(len(levels), 24)
        self.assertEqual(len(shares), 24)

    def test_forecast_display_uses_short_hour_labels_and_two_decimals(self):
        status, figure, forecast, levels, share_figure, shares = _forecast_view(
            self.data,
            "2010-06-01",
            "lightgbm",
            "lightgbm",
            "random_forest",
        )

        self.assertIn("**LightGBM**", status)
        self.assertEqual(
            forecast.columns.tolist(),
            ["Hour", "Actual kWh", "Forecast kWh", "Lower kWh", "Upper kWh"],
        )
        self.assertEqual(
            levels.columns.tolist(),
            ["Hour", "Actual level", "Predicted level"],
        )
        self.assertEqual(
            shares.columns.tolist(),
            [
                "Hour",
                "Forecast Wh",
                "Kitchen Wh",
                "Laundry Wh",
                "Water/AC Wh",
                "Other Wh",
            ],
        )
        self.assertTrue(forecast["Hour"].str.fullmatch(r"\d{2}:\d{2}").all())
        self.assertTrue(levels["Hour"].str.fullmatch(r"\d{2}:\d{2}").all())
        self.assertTrue(shares["Hour"].str.fullmatch(r"\d{2}:\d{2}").all())
        self.assertNotIn("Raw model output", forecast.columns)
        for table in (forecast, shares):
            numeric = table.select_dtypes(include=np.number)
            np.testing.assert_allclose(
                numeric.to_numpy(),
                np.round(numeric.to_numpy(), 2),
            )
        self.assertEqual(list(figure.data[0].x), [f"{hour:02d}:00" for hour in range(24)])
        self.assertEqual(
            list(share_figure.data[0].x),
            ["Kitchen", "Laundry", "Water heater / AC", "Other"],
        )
        self.assertAlmostEqual(float(np.sum(share_figure.data[0].y)), 100.0)
        self.assertTrue(
            all(str(value).endswith("%") for value in share_figure.data[0].text)
        )

    def test_ridge_display_name_and_no_interval_columns(self):
        status, _, forecast, _, _, _ = _forecast_view(
            self.data,
            "2010-06-01",
            "ridge",
            "lightgbm",
            "random_forest",
        )

        self.assertIn("**Ridge**", status)
        self.assertEqual(
            forecast.columns.tolist(),
            ["Hour", "Actual kWh", "Forecast kWh"],
        )

    def test_model_comparison_uses_paired_rows_and_readable_rounded_values(self):
        for task in (
            "Forecast",
            "Hourly classification",
            "Sub-meter regression",
        ):
            with self.subTest(task=task):
                result = _model_comparison(self.data, task)
                self.assertEqual(result["Paired test rows"].nunique(), 1)
                self.assertEqual(result["Paired test rows"].iloc[0], 3722)
                self.assertFalse(
                    result["Model"].str.contains("_", regex=False).any()
                )
                numeric = result.select_dtypes(include=np.number)
                np.testing.assert_allclose(
                    numeric.to_numpy(),
                    np.round(numeric.to_numpy(), 3),
                )

    def test_day_type_chart_names_clusters_and_overlays_selected_curve(self):
        status, figure, calendar, _ = _day_type_view(
            self.data, "2010-06-01", "K-means"
        )

        self.assertTrue(
            "Higher use" in status or "Lower use" in status
        )
        self.assertIn("Higher use", [trace.name for trace in figure.data])
        self.assertIn("Lower use", [trace.name for trace in figure.data])
        self.assertIn("2010-06-01 actual", [trace.name for trace in figure.data])
        self.assertEqual(set(calendar["Day type"]), {"Higher use", "Lower use"})

    def test_anomaly_chart_leaves_gaps_for_missing_days(self):
        _, figure, _ = _anomaly_view(self.data, "DBSCAN")
        energy_trace = figure.data[0]

        self.assertFalse(energy_trace.connectgaps)
        self.assertTrue(np.isnan(np.asarray(energy_trace.y, dtype=float)).any())

    def test_intro_and_model_dropdowns_use_plain_readable_names(self):
        config = build_app(self.data).get_config_file()
        components = config["components"]
        intro = next(
            component["props"]["value"]
            for component in components
            if component["type"] == "markdown"
            and "Choose a date and models" in component["props"].get("value", "")
        )
        self.assertNotIn("Phase 3", intro)
        self.assertNotIn("bundles", intro.lower())
        self.assertIn("live 24-hour", intro)

        dropdowns = {
            component["props"].get("label"): component["props"].get("choices")
            for component in components
            if component["type"] == "dropdown"
        }
        self.assertEqual(
            dropdowns["Forecast model"],
            [("Ridge", "ridge"), ("LightGBM", "lightgbm")],
        )
        self.assertEqual(
            dropdowns["Hourly-level classifier"],
            [
                ("Random Forest", "random_forest"),
                ("LightGBM", "lightgbm"),
            ],
        )
        comparison = next(
            component
            for component in components
            if component["type"] == "dataframe"
            and component["props"].get("label") == "Model comparison"
        )
        self.assertTrue(comparison["props"]["wrap"])
        self.assertTrue(comparison["props"]["show_fullscreen_button"])


if __name__ == "__main__":
    unittest.main()

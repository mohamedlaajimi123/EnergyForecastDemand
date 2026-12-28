import unittest

import numpy as np
import pandas as pd

from src.data_preparation import (
    add_calendar_and_lag_features,
    clean_minute_data,
    compute_unmetered_energy_wh,
    feature_missingness_summary,
    forecast_horizon_feature_availability,
    resample_hourly,
)


def make_raw_frame(timestamps):
    return pd.DataFrame(
        {
            "Date": timestamps.strftime("%d/%m/%Y"),
            "Time": timestamps.strftime("%H:%M:%S"),
            "Global_active_power": ["1.0"] * len(timestamps),
            "Global_reactive_power": ["0.2"] * len(timestamps),
            "Voltage": ["230.0"] * len(timestamps),
            "Global_intensity": ["4.0"] * len(timestamps),
            "Sub_metering_1": ["0.1"] * len(timestamps),
            "Sub_metering_2": ["0.2"] * len(timestamps),
            "Sub_metering_3": ["0.3"] * len(timestamps),
        }
    )


class DataPreparationTests(unittest.TestCase):
    def test_unmetered_energy_uses_required_per_minute_equation(self):
        minute = pd.DataFrame(
            {
                "Global_active_power": [1.2],
                "Sub_metering_1": [2.0],
                "Sub_metering_2": [3.0],
                "Sub_metering_3": [4.0],
            }
        )

        result = compute_unmetered_energy_wh(minute)

        self.assertAlmostEqual(result.iloc[0], 11.0)

    def test_incomplete_hours_have_no_hourly_target(self):
        timestamps = pd.date_range("2020-01-01 00:00", periods=61, freq="min")
        raw = make_raw_frame(timestamps)
        minute, _, _, _ = clean_minute_data(raw)

        hourly = resample_hourly(minute)

        self.assertEqual(hourly.iloc[0]["energy_kwh"], 1.0)
        self.assertTrue(np.isnan(hourly.iloc[1]["energy_kwh"]))
        self.assertEqual(hourly.iloc[1]["valid_minute_count"], 1)

    def test_question_marks_and_missing_timestamp_minutes_are_reported(self):
        timestamps = pd.date_range("2020-01-01 00:00", periods=61, freq="min")
        timestamps = timestamps.delete(30)
        raw = make_raw_frame(timestamps)
        raw.loc[5, "Global_active_power"] = "?"

        minute, missing, _, quality = clean_minute_data(raw)

        self.assertEqual(quality["question_mark_values"], 1)
        self.assertEqual(quality["missing_timestamp_minutes_in_range"], 1)
        self.assertEqual(
            missing.loc[
                missing["column"].eq("Global_active_power"),
                "question_mark_count",
            ].iloc[0],
            1,
        )
        self.assertTrue(minute["Global_active_power"].isna().any())

    def test_lags_and_rolling_values_use_only_prior_hours(self):
        index = pd.date_range("2020-01-01", periods=200, freq="h")
        hourly = pd.DataFrame({"energy_kwh": np.arange(200, dtype=float)}, index=index)

        featured = add_calendar_and_lag_features(hourly)

        self.assertEqual(featured.loc[index[24], "lag_1h_kwh"], 23.0)
        self.assertEqual(featured.loc[index[24], "lag_24h_kwh"], 0.0)
        self.assertEqual(featured.loc[index[24], "rolling_mean_24h_kwh"], 11.5)
        self.assertTrue(featured.loc[index[168], "feature_ready"])

    def test_relaxed_rolling_windows_recover_rows_without_future_values(self):
        index = pd.date_range("2020-01-01", periods=320, freq="h")
        energy = np.arange(320, dtype=float)
        energy[80:90] = np.nan
        hourly = pd.DataFrame({"energy_kwh": energy}, index=index)

        featured = add_calendar_and_lag_features(hourly)
        summary = feature_missingness_summary(featured)

        self.assertGreater(
            summary["relaxed_all_features_ready_rows"].iloc[0],
            summary["strict_all_features_ready_rows"].iloc[0],
        )
        self.assertGreater(
            summary.loc[
                summary["feature"].eq("rolling_mean_168h_kwh"), "missing_before"
            ].iloc[0],
            summary.loc[
                summary["feature"].eq("rolling_mean_168h_kwh"), "missing_after"
            ].iloc[0],
        )

    def test_forecast_horizons_exclude_features_that_need_forecast_targets(self):
        availability = forecast_horizon_feature_availability()

        self.assertEqual(len(availability), 24 * 6)
        by_feature = availability.pivot(
            index="horizon", columns="feature", values="pre_origin_only"
        )
        self.assertEqual(by_feature["lag_1h_kwh"].sum(), 1)
        self.assertTrue(by_feature["lag_24h_kwh"].all())
        self.assertTrue(by_feature["lag_168h_kwh"].all())
        for feature in (
            "rolling_mean_24h_kwh",
            "rolling_std_24h_kwh",
            "rolling_mean_168h_kwh",
        ):
            self.assertEqual(by_feature[feature].sum(), 1)


if __name__ == "__main__":
    unittest.main()

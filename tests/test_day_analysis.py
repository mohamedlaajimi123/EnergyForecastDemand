import unittest

import numpy as np
import pandas as pd

from src.day_analysis import (
    _assign_hierarchical_later_days,
    build_complete_daily_curves,
    fit_chosen_day_clustering,
)


class DayAnalysisTests(unittest.TestCase):
    def test_incomplete_days_are_reported_but_excluded_from_curves(self):
        index = pd.date_range("2020-01-01", periods=72, freq="h")
        energy = np.ones(72)
        energy[30] = np.nan
        hourly = pd.DataFrame({"energy_kwh": energy}, index=index)

        curves, quality = build_complete_daily_curves(hourly)

        self.assertEqual(len(curves), 2)
        self.assertEqual(list(curves.columns), list(range(24)))
        self.assertEqual(int(quality["complete_day"].sum()), 2)
        self.assertEqual(int(quality.loc["2020-01-02", "valid_hours"]), 23)

    def test_hierarchical_later_assignment_uses_training_centroids(self):
        train_values = np.array([[0.0, 0.1], [0.1, 0.0], [5.0, 5.1], [5.1, 5.0]])
        train_labels = np.array([0, 0, 1, 1])
        later_values = np.array([[0.2, 0.2], [4.9, 5.2]])

        assigned = _assign_hierarchical_later_days(
            train_values, train_labels, later_values
        )

        np.testing.assert_array_equal(assigned, np.array([0, 1]))

    def test_chosen_clusterer_refits_its_scaler_on_the_supplied_fold_only(self):
        rng = np.random.default_rng(42)
        first_shape = np.ones(24)
        first_shape[[7, 8]] += 2
        second_shape = np.ones(24)
        second_shape[[18, 19]] += 2
        profiles = []
        for day in range(20):
            base = first_shape if day % 2 == 0 else second_shape
            profiles.append(base * (1 + rng.normal(0, 0.02, 24)))
        train_curves = pd.DataFrame(
            profiles,
            index=pd.date_range("2010-03-01", periods=20, freq="D"),
            columns=range(24),
        )
        later_curves = pd.DataFrame(
            [first_shape * 10, second_shape * 10],
            index=pd.date_range("2010-04-01", periods=2, freq="D"),
            columns=range(24),
        )
        normalized_train = train_curves.to_numpy() / train_curves.to_numpy().sum(
            axis=1, keepdims=True
        )

        model = fit_chosen_day_clustering(
            train_curves,
            {"representation": "shape", "method": "kmeans", "k": 2},
        )
        mean_before_prediction = model.scaler.mean_.copy()
        predicted = model.predict(later_curves)

        self.assertEqual(len(predicted), 2)
        np.testing.assert_allclose(model.scaler.mean_, normalized_train.mean(axis=0))
        np.testing.assert_array_equal(model.scaler.mean_, mean_before_prediction)


if __name__ == "__main__":
    unittest.main()

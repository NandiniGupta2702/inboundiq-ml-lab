"""Verify rolling-origin time-series forecasts and horizon handling."""

import unittest

import numpy as np
import pandas as pd

from src.models.dc_inbound_time_series import (
    TIME_SERIES_CANDIDATES, predict_time_series_candidates,
)


class DCInboundTimeSeriesTests(unittest.TestCase):
    @staticmethod
    def example_frame():
        target = pd.Timestamp("2024-03-12")
        rows = []
        for stage in ("planning", "dock"):
            for horizon in (1, 7):
                rows.append({
                    "dc_id": 1,
                    "category_id": 2,
                    "forecast_date": target,
                    "prediction_at": target - pd.Timedelta(days=horizon) + pd.Timedelta(hours=18),
                    "forecast_horizon": horizon,
                    "stage": stage,
                })
        return pd.DataFrame(rows)

    @staticmethod
    def daily_actuals():
        dates = pd.date_range("2024-01-01", "2024-03-20", freq="D")
        values = 80 + dates.dayofweek * 5 + np.arange(len(dates)) * .2
        return pd.DataFrame({
            "dc_id": 1, "category_id": 2, "calendar_date": dates, "received_cases": values,
            "available_at": dates + pd.Timedelta(days=1),
        })

    def test_seasonal_naive_uses_last_available_same_weekday_and_ignores_future_actuals(self):
        examples = self.example_frame()
        actuals = self.daily_actuals()
        series = actuals.set_index("calendar_date").received_cases
        for horizon, prior_date in ((1, pd.Timestamp("2024-03-05")), (7, pd.Timestamp("2024-02-27"))):
            rows = examples.loc[examples.forecast_horizon.eq(horizon)]
            original = predict_time_series_candidates(rows, actuals, ("SeasonalNaive",))["SeasonalNaive"]
            safe_date = pd.Timestamp("2024-03-12") - pd.Timedelta(days=horizon + 1)
            changed = actuals.copy()
            changed.loc[changed.calendar_date.gt(safe_date), "received_cases"] = 1_000_000
            replay = predict_time_series_candidates(rows, changed, ("SeasonalNaive",))["SeasonalNaive"]

            self.assertTrue(original.eq(replay).all())
            self.assertTrue(original.eq(series.loc[prior_date]).all())

    def test_all_candidates_return_finite_nonnegative_forecasts_for_both_horizons(self):
        predictions = predict_time_series_candidates(self.example_frame(), self.daily_actuals())

        self.assertEqual(set(predictions), set(TIME_SERIES_CANDIDATES))
        for values in predictions.values():
            self.assertEqual(len(values), 4)
            self.assertTrue(np.isfinite(values).all())
            self.assertTrue(values.ge(0).all())
            self.assertEqual(values.iloc[0], values.iloc[2])
            self.assertEqual(values.iloc[1], values.iloc[3])

    def test_receipt_days_not_posted_before_cutoff_are_excluded_from_history(self):
        examples = self.example_frame().loc[lambda rows: rows.forecast_horizon.eq(1)]
        actuals = self.daily_actuals()
        cutoff = examples.prediction_at.iloc[0]
        late_date = pd.Timestamp("2024-03-10")
        late = actuals.calendar_date.eq(late_date)
        actuals.loc[late, "available_at"] = cutoff + pd.Timedelta(days=1)
        original = predict_time_series_candidates(examples, actuals, ("HoltWinters",))["HoltWinters"]

        changed = actuals.copy()
        changed.loc[late, "received_cases"] = 1_000_000
        replay = predict_time_series_candidates(examples, changed, ("HoltWinters",))["HoltWinters"]

        pd.testing.assert_series_equal(original, replay)

    def test_missing_availability_timestamps_are_rejected(self):
        actuals = self.daily_actuals().drop(columns="available_at")
        with self.assertRaisesRegex(ValueError, "availability timestamps"):
            predict_time_series_candidates(self.example_frame(), actuals, ("HoltWinters",))


if __name__ == "__main__":
    unittest.main()

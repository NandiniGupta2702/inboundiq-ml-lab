"""Verify comparable DC scoring and snapshot-only model inputs."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.models.dc_inbound_forecast import ARTIFACT, RULE, breakdown, checked_splits, score_cases, train_dc
from src.models.dc_inbound_time_series import TIME_SERIES_CANDIDATES
from src.models.po_training import RUNS, Run
from src.models.predict import predict_examples
from src.preprocessing.feature_engineering import CAPACITY, SPLITS, TASKS


class DCModelTests(unittest.TestCase):
    @staticmethod
    def examples():
        task = TASKS["dc_inbound"]
        records = []
        for split, day in zip(SPLITS, pd.date_range("2024-01-08", periods=3, freq="14D")):
            for stage in ("planning", "dock"):
                for lag in (1, 7):
                    for category, actual, baseline in ((1, 0, 3), (2, 10, 8), (3, 20, 20)):
                        cutoff = day - pd.Timedelta(days=lag) + pd.Timedelta(hours=18)
                        records.append({
                            **dict.fromkeys(task.features, 0), "dc_id": 1, "category_id": category,
                            "stage": stage, "forecast_horizon": lag, "snapshot_id": (1 if stage == "dock" else 10) + lag,
                            "cohort_date": day, "forecast_date": day, "prediction_at": cutoff,
                            "features_available_at": cutoff - pd.Timedelta(minutes=1),
                            "label_available_at": day + pd.Timedelta(days=1), "split": split,
                            "forecast_cases": baseline, "actual_cases": actual,
                            **dict.fromkeys(CAPACITY, 100.0 if stage == "dock" else np.nan),
                        })
        return pd.DataFrame(records)

    def test_zero_actuals_and_same_row_breakdown(self):
        rows = pd.DataFrame({"stage": ["dock", "dock", "planning"], "forecast_horizon": [1, 1, 7],
                             "actual_cases": [0, 10, 0]}, index=[5, 11, 42])
        forecasts = {"rule": pd.Series([4, 8, 3], index=rows.index)}
        result = breakdown(rows, forecasts)
        dock_all = result.query("stage == 'dock' and horizon == 1 and population == 'all'").iloc[0]
        self.assertEqual((dock_all.rows, dock_all.wmape, dock_all.total_signed_bias, dock_all.predicted_on_zero_rows),
                         (2, .6, 2, 4))
        self.assertEqual(dock_all.bias, 1)
        dock_nonzero = result.query("stage == 'dock' and horizon == 1 and population == 'nonzero'").iloc[0]
        self.assertEqual((dock_nonzero.rows, dock_nonzero.wmape, dock_nonzero.total_signed_bias), (1, .2, -2))
        self.assertTrue(np.isnan(dock_nonzero.r2))
        self.assertTrue(np.isnan(score_cases([0], [3])["wmape"]))

    def test_rejects_future_feature_time_stage_leak_and_incorrect_horizon(self):
        run = RUNS[ARTIFACT]
        frame = self.examples()
        leaked = frame.copy()
        leaked.loc[0, "features_available_at"] = leaked.loc[0, "prediction_at"] + pd.Timedelta(seconds=1)
        with self.assertRaisesRegex(ValueError, "correct side of prediction"):
            checked_splits(leaked, run)
        leaked = frame.copy()
        leaked.loc[0, "available_doors"] = 2
        with self.assertRaisesRegex(ValueError, "dock-stage"):
            checked_splits(leaked, run)
        leaked = frame.copy()
        leaked.loc[0, "forecast_horizon"] = 7
        with self.assertRaisesRegex(ValueError, "match the forecast date"):
            checked_splits(leaked, run)

    def test_training_scores_unchanged_rule_and_predicts_from_saved_model(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)
            frame = self.examples()
            frame.to_csv(path / "ml_dc_inbound.csv", index=False)
            run = Run("dc_inbound", ("LinearRegression", "RandomForest"))
            def high_time_series_predictions(rows, daily_actuals, candidates=TIME_SERIES_CANDIDATES):
                return {
                    name: pd.Series(100.0, index=rows.index)
                    for name in candidates
                }

            daily = pd.DataFrame(columns=["dc_id", "category_id", "calendar_date", "received_cases"])
            with patch.dict(RUNS, {ARTIFACT: run}), \
                    patch("src.models.dc_inbound_forecast.load_daily_actuals", return_value=daily), \
                    patch("src.models.dc_inbound_forecast.predict_time_series_candidates",
                          side_effect=high_time_series_predictions), \
                    redirect_stdout(StringIO()):
                table = train_dc(path, path, path)
            test = frame.loc[frame.split.eq("test")]
            baseline = table.loc[table.baseline].iloc[0]
            self.assertEqual(baseline.model, RULE)
            self.assertEqual(baseline.mae, np.abs(test.actual_cases - test.forecast_cases).mean())
            self.assertTrue(table.rows.eq(len(test)).all())
            self.assertTrue({"validation_rmse", "validation_wmape", "validation_bias"} <= set(table.columns))
            details = pd.read_csv(path / f"{ARTIFACT}_breakdown.csv")
            self.assertTrue(details.query("stage == 'all' and horizon == 'all' and population == 'nonzero'").rows.eq(8).all())
            winner = table.loc[table.selected, "model"].item()
            algorithm, target, sample = predict_examples(ARTIFACT, path, path, 3)
            self.assertEqual((algorithm, target, len(sample)), (winner, "actual_cases", 3))
            self.assertEqual(sample.rule_baseline.tolist(), [3, 8, 20])
            self.assertTrue(sample.predicted.ge(0).all())

    def test_selected_time_series_model_is_saved_and_used_for_inference(self):
        class ConstantModel:
            def predict(self, features):
                return np.full(len(features), 100.0)

        with TemporaryDirectory() as directory:
            path = Path(directory)
            frame = self.examples()
            frame.to_csv(path / "ml_dc_inbound.csv", index=False)
            run = Run("dc_inbound", ("LinearRegression", "RandomForest"))

            def perfect_seasonal_prediction(rows, daily_actuals, candidates=TIME_SERIES_CANDIDATES):
                values = rows.category_id.astype(str).map({"1": 0.0, "2": 10.0, "3": 20.0})
                return {
                    name: values if name == "SeasonalNaive" else pd.Series(100.0, index=rows.index)
                    for name in candidates
                }

            def predict_saved_time_series(rows, daily_actuals, candidates):
                return {
                    name: rows.category_id.astype(str).map({"1": 0.0, "2": 10.0, "3": 20.0})
                    for name in candidates
                }

            daily = pd.DataFrame(columns=["dc_id", "category_id", "calendar_date", "received_cases"])
            fitted = (
                {name: ConstantModel() for name in run.candidates},
                {}, [], run.candidates[0],
            )
            with patch.dict(RUNS, {ARTIFACT: run}), \
                    patch("src.models.dc_inbound_forecast.fit_candidates", return_value=fitted), \
                    patch("src.models.dc_inbound_forecast.load_daily_actuals", return_value=daily), \
                    patch("src.models.dc_inbound_forecast.predict_time_series_candidates",
                          side_effect=perfect_seasonal_prediction), \
                    redirect_stdout(StringIO()):
                table = train_dc(path, path, path)

            self.assertEqual(table.loc[table.selected, "model"].item(), "SeasonalNaive")
            with patch("src.models.predict.load_daily_actuals", return_value=daily), \
                    patch("src.models.predict.predict_time_series_candidates",
                          side_effect=predict_saved_time_series):
                algorithm, _, sample = predict_examples(ARTIFACT, path, path, 3, path)
            self.assertEqual(algorithm, "SeasonalNaive")
            self.assertTrue(sample.predicted.eq(sample.actual).all())

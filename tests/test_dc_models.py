"""Verify comparable DC scoring and snapshot-only model inputs."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.models.dc_inbound_forecast import ARTIFACT, CANDIDATES, RULE, breakdown, checked_splits, score_cases, train_dc
from src.models.po_training import RUNS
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

    def test_catboost_holt_winters_comparison_saves_both_predictions_and_selects_on_validation(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)
            frame = self.examples()
            frame.to_csv(path / "ml_dc_inbound.csv", index=False)
            daily = pd.DataFrame(columns=[
                "dc_id", "category_id", "calendar_date", "received_cases", "available_at",
            ])

            def fit_catboost(data, model_task):
                return (
                    {"mock": "catboost"},
                    pd.DataFrame({"iteration": [1], "learn_metric": [10.0], "validation_metric": [12.0]}),
                    pd.DataFrame({
                        "model": ["CatBoost"], "feature": [model_task.features[0]],
                        "importance_mean": [1.0], "importance_std": [np.nan], "validation_rows": [len(data["validation"])],
                    }),
                    {
                        "training_rows": len(data["train"]),
                        "training_target_dates": data["train"].forecast_date.nunique(),
                        "training_series": data["train"][["dc_id", "category_id"]].drop_duplicates().shape[0],
                        "training_time_seconds": 0.1,
                        "best_iteration": 1,
                        "features": list(model_task.features),
                        "configuration": {"iterations": 120},
                    },
                )

            def fit_holt_winters(daily_actuals, validation_cutoff, training_rows):
                self.assertTrue(daily_actuals.empty)
                self.assertEqual(training_rows.category_id.nunique(), 3)
                return (
                    {
                        "algorithm": "HoltWinters", "model_type": "time_series", "dataset": "dc_inbound",
                        "configuration": {"seasonal_periods": 7}, "training_cutoff": validation_cutoff,
                        "fitted_series_models": {}, "series_keys": [],
                    },
                    pd.DataFrame({
                        "dc_id": [1] * 3, "category_id": [1, 2, 3],
                        "training_observations": [40] * 3, "fit_seconds": [0.01] * 3,
                    }),
                    pd.DataFrame(columns=["dc_id", "category_id", "calendar_date", "actual_cases",
                                          "level", "trend", "seasonal"]),
                )

            def predictions(rows, daily_actuals, candidates, diagnostics=None):
                self.assertEqual(candidates, ("HoltWinters",))
                self.assertTrue(daily_actuals.empty)
                if diagnostics is not None:
                    for _, origin in rows.drop_duplicates([
                        "dc_id", "category_id", "forecast_date", "prediction_at", "forecast_horizon",
                    ]).iterrows():
                        diagnostics.append({
                            "dc_id": origin.dc_id, "category_id": origin.category_id,
                            "forecast_date": origin.forecast_date, "prediction_at": origin.prediction_at,
                            "forecast_horizon": origin.forecast_horizon, "split": origin.split,
                            "fit_seconds": 0.01, "training_observations": 40,
                        })
                values = rows.category_id.astype(int).map({1: 0.0, 2: 10.0, 3: 20.0})
                if diagnostics is not None and rows.split.eq("test").all():
                    values[:] = 1_000.0
                return {"HoltWinters": values}

            def catboost_predictions(model, features, classification=False):
                self.assertEqual(model, {"mock": "catboost"})
                self.assertFalse(classification)
                return np.full(len(features), 100.0), None

            with patch("src.models.dc_inbound_forecast.fit_catboost", side_effect=fit_catboost), \
                    patch("src.models.dc_inbound_forecast.fit_holt_winters_artifacts",
                          side_effect=fit_holt_winters), \
                    patch("src.models.dc_inbound_forecast.load_daily_actuals", return_value=daily), \
                    patch("src.models.dc_inbound_forecast.predict_time_series_candidates", side_effect=predictions), \
                    patch("src.models.dc_inbound_forecast.predict_values", side_effect=catboost_predictions), \
                    redirect_stdout(StringIO()):
                table = train_dc(path, path, path)
            test = frame.loc[frame.split.eq("test")]
            baseline = table.loc[table.baseline].iloc[0]
            self.assertEqual(baseline.model, RULE)
            self.assertEqual(baseline.mae, np.abs(test.actual_cases - test.forecast_cases).mean())
            self.assertTrue(table.rows.eq(len(test)).all())
            self.assertEqual(CANDIDATES, ("CatBoost", "HoltWinters"))
            self.assertEqual(RUNS[ARTIFACT].candidates, ("CatBoost",))
            self.assertEqual(table.loc[table.selected, "model"].item(), "HoltWinters")
            self.assertLess(
                table.loc[table.model.eq("CatBoost"), "mae"].item(),
                table.loc[table.model.eq("HoltWinters"), "mae"].item(),
            )
            self.assertTrue({"validation_rmse", "validation_wmape", "validation_bias", "training_time_seconds"}
                            <= set(table.columns))
            details = pd.read_csv(path / f"{ARTIFACT}_breakdown.csv")
            self.assertTrue(details.query("stage == 'all' and horizon == 'all' and population == 'nonzero'").rows.eq(8).all())
            saved_predictions = pd.read_csv(path / f"{ARTIFACT}_predictions.csv")
            self.assertEqual(set(saved_predictions.split), {"validation", "test"})
            self.assertFalse(saved_predictions[["catboost_prediction", "holt_winters_prediction"]]
                             .isna().any().any())
            self.assertTrue({
                "dc_id", "forecast_date", "category_id", "forecast_horizon", "actual_cases",
                "rule_based_forecast", "catboost_prediction", "holt_winters_prediction",
                "rule_based_error", "rule_based_absolute_error", "catboost_error", "holt_winters_error",
            } <= set(saved_predictions.columns))
            with patch("src.models.predict.load_daily_actuals", return_value=daily), \
                    patch("src.models.predict.predict_values", side_effect=catboost_predictions), \
                    patch("src.models.predict.predict_time_series_candidates", side_effect=predictions):
                algorithm, target, sample = predict_examples(ARTIFACT, path, path, 3, path)
            self.assertEqual((algorithm, target, len(sample)), ("HoltWinters", "actual_cases", 3))
            self.assertEqual(sample.rule_baseline.tolist(), [3, 8, 20])
            self.assertEqual(sample.predicted.tolist(), [0.0, 10.0, 20.0])
            self.assertEqual(sample.rule_error.tolist(), [3, -2, 0])

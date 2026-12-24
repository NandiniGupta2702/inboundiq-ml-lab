"""Tests for rendering saved classifier results and reusing artifacts."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd

from src.evaluation.model_comparison import markdown_table, selected_model
from src.evaluation.run_all_evaluation import (
    CLASSIFIER, DC_TASK, ensure_artifacts, required_results, run_evaluation, task_summary, write_report,
)
from src.visualization.charts import classifier_charts, dc_inbound_comparison_charts


class EvaluationTests(unittest.TestCase):
    def test_evaluation_does_not_train_missing_purchase_order_models(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / f"{CLASSIFIER}.joblib").touch()
            for name in required_results(CLASSIFIER):
                if not name.endswith("_test_scores.csv"):
                    (root / name).touch()
            with self.assertRaisesRegex(FileNotFoundError, "Train that PO model explicitly"):
                ensure_artifacts(CLASSIFIER, root, root, root)
            for name in required_results(CLASSIFIER):
                (root / name).touch()
            ensure_artifacts(CLASSIFIER, root, root, root)

    def test_dc_only_command_bypasses_purchase_order_evaluation(self):
        with patch(
            "src.evaluation.run_all_evaluation.run_dc_inbound_evaluation",
            return_value=(Path("dc_report.md"), (1, 2)),
        ) as run_dc:
            path = run_evaluation(dc_inbound_only=True)

        self.assertEqual(path, Path("dc_report.md"))
        run_dc.assert_called_once()

    def test_po_summary_reports_catboost_without_model_selection(self):
        classifier = pd.DataFrame([{
            "model": "CatBoost", "selected": True, "baseline": False, "validation_f1": .7,
            "accuracy": .8, "precision": .75, "recall": .7, "f1": .72, "roc_auc": .8,
            "pr_auc": .7, "tn": 4, "fp": 1, "fn": 2, "tp": 5,
        }])
        summary = task_summary(CLASSIFIER, classifier, "CatBoost")

        self.assertIn("CatBoost-only training", summary)
        self.assertNotIn("difference vs", summary)
        self.assertIn("CatBoost", summary)

    def test_full_report_summarizes_both_dc_candidates_and_rule(self):
        classifier = pd.DataFrame([{
            "selected": True, "fn": 2, "fp": 3, "roc_auc": .75,
        }])
        days = pd.DataFrame([{"selected": True, "r2": .2}])
        dc = pd.DataFrame([
            {"model": "CatBoost", "selected": True, "baseline": False, "mae": 2.0,
             "rows": 10},
            {"model": "HoltWinters", "selected": False, "baseline": False, "mae": 3.0,
             "rows": 10},
            {"model": "RuleBaseline", "selected": False, "baseline": True, "mae": 4.0,
             "rows": 10},
        ])
        breakdown = pd.DataFrame([
            {"stage": "dock", "horizon": "1", "population": "all", "model": model,
             "rows": 10, "mae": mae, "rmse": mae, "wmape": .2,
             "total_signed_bias": 1.0, "r2": .1}
            for model, mae in (("CatBoost", 2.0), ("HoltWinters", 3.0), ("RuleBaseline", 4.0))
        ] + [
            {"stage": "all", "horizon": "all", "population": "all", "model": "CatBoost",
             "rows": 10, "nonzero_rows": 8, "mae": 2.0, "rmse": 2.0, "wmape": .2,
             "total_signed_bias": 1.0, "r2": .1},
        ])
        with TemporaryDirectory() as directory:
            path = Path(directory) / "report.md"
            write_report(
                path, ["classifier", "days", "quantity", "eta", "DC comparison"],
                {CLASSIFIER: classifier, "delay_regressor": days, DC_TASK: dc},
                breakdown, (1, 2),
            )
            report = path.read_text(encoding="utf-8")

        self.assertIn("CatBoost had the lower descriptive test MAE", report)
        self.assertIn("HoltWinters", report)
        self.assertIn("RuleBaseline", report)
        self.assertIn("Of 10 test snapshot rows, 8 had positive receipts.", report)
        self.assertIn("dc_inbound_evaluation_report.md", report)

    def test_classifier_charts_render_headlessly(self):
        scores = pd.DataFrame({
            "model": ["Reference"] * 4 + ["Candidate"] * 4,
            "actual": [0, 0, 1, 1] * 2,
            "probability_late": [.1, .3, .6, .8, .1, .8, .2, .6],
        })
        with TemporaryDirectory() as directory:
            path = Path(directory)
            classifier_charts(scores, "Reference", path)
            self.assertEqual({file.name for file in path.iterdir()}, {
                "delay_classifier_confusion_matrices.png", "delay_classifier_roc.png", "delay_classifier_pr.png",
            })
            for file in path.iterdir():
                self.assertEqual(file.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")

    def test_dc_comparison_charts_render_both_models_headlessly(self):
        predictions = pd.DataFrame({
            "split": ["test"] * 4,
            "stage": ["dock"] * 4,
            "dc_id": [1] * 4,
            "category_id": [2] * 4,
            "forecast_date": pd.date_range("2025-11-15", periods=4, freq="7D"),
            "forecast_horizon": [1, 7, 1, 7],
            "actual_cases": [0, 10, 5, 20],
            "rule_based_forecast": [1, 9, 6, 18],
            "catboost_prediction": [2, 8, 7, 19],
            "holt_winters_prediction": [0, 12, 4, 22],
            "catboost_error": [2, -2, 2, -1],
            "holt_winters_error": [0, 2, -1, 2],
            "catboost_absolute_error": [2, 2, 2, 1],
            "holt_winters_absolute_error": [0, 2, 1, 2],
        })
        comparisons = pd.DataFrame({
            "model": ["CatBoost", "HoltWinters", "RuleBaseline"],
            "mae": [1.75, 1.25, 1.0], "rmse": [2.0, 1.5, 1.2],
            "wmape": [.1, .08, .07], "bias": [.25, .75, .5],
            "training_time_seconds": [.2, 1.5, float("nan")],
        })
        slices = pd.DataFrame([
            {
                "split": "test", "group_type": group_type, "forecast_horizon": 1,
                group_column: group_value, "model": model, "mae": value,
            }
            for group_type, group_column, group_value in (
                ("season", "season_period", "Peak (Nov-Dec)"),
                ("volume_regime", "volume_regime", "Sudden spike"),
            )
            for model, value in (("CatBoost", 2.0), ("HoltWinters", 1.0))
        ])
        learning_curve = pd.DataFrame({
            "iteration": [1, 2], "learn_metric": [10.0, 8.0],
            "validation_metric": [12.0, 9.0], "metric_name": ["RMSE"] * 2,
        })
        importance = pd.DataFrame({
            "feature": ["prior_week_cases"], "importance_mean": [2.5],
        })
        components = pd.DataFrame({
            "dc_id": [1, 1], "category_id": [2, 2],
            "calendar_date": pd.date_range("2025-01-01", periods=2),
            "actual_cases": [4.0, 5.0], "level": [4.5, 4.7],
            "trend": [.1, .2], "seasonal": [-.2, .2],
        })
        with TemporaryDirectory() as directory:
            path = Path(directory)
            dc_inbound_comparison_charts(
                predictions, comparisons, slices, learning_curve, importance, components, path,
            )
            expected = {
                "dc_models_actual_vs_predicted.png", "dc_model_metrics.png", "dc_model_training_time.png",
                "dc_error_distributions.png", "dc_accuracy_by_segment.png",
                "dc_accuracy_by_season_and_spike.png", "dc_catboost_learning_curve.png",
                "dc_catboost_feature_importance.png", "dc_holt_winters_components.png",
            }
            self.assertEqual({file.name for file in path.iterdir()}, expected)
            for file in path.iterdir():
                self.assertEqual(file.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")

    def test_report_uses_validation_selected_flag_and_formats_percentages(self):
        table = pd.DataFrame({"model": ["TestWinner", "ValidationWinner"], "selected": [False, True],
                              "wmape": [.1, .2], "r2": [.3, float("nan")]})
        self.assertEqual(selected_model(table), "ValidationWinner")
        report = markdown_table(table, ("model", "wmape", "r2"), percentages=("wmape",))
        self.assertIn("| ValidationWinner | 20.00% | — |", report)

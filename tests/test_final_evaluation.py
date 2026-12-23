"""Tests for rendering saved classifier results and reusing artifacts."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd

from src.evaluation.model_comparison import markdown_table, selected_model
from src.evaluation.run_all_evaluation import CLASSIFIER, ensure_artifacts, required_results
from src.visualization.charts import classifier_charts


class EvaluationTests(unittest.TestCase):
    def test_trainer_only_called_for_missing_required_artifact(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / f"{CLASSIFIER}.joblib").touch()
            for name in required_results(CLASSIFIER):
                if not name.endswith("_test_scores.csv"):
                    (root / name).touch()
            with patch("src.evaluation.run_all_evaluation.train_and_save") as train, redirect_stdout(StringIO()):
                ensure_artifacts(CLASSIFIER, root, root, root)
                train.assert_called_once_with(CLASSIFIER, root, root, root)
                (root / f"{CLASSIFIER}_test_scores.csv").touch()
                train.reset_mock()
                ensure_artifacts(CLASSIFIER, root, root, root)
                train.assert_not_called()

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

    def test_report_uses_validation_selected_flag_and_formats_percentages(self):
        table = pd.DataFrame({"model": ["TestWinner", "ValidationWinner"], "selected": [False, True],
                              "wmape": [.1, .2], "r2": [.3, float("nan")]})
        self.assertEqual(selected_model(table), "ValidationWinner")
        report = markdown_table(table, ("model", "wmape", "r2"), percentages=("wmape",))
        self.assertIn("| ValidationWinner | 20.00% | — |", report)

"""Cover score definitions, split isolation, and saved model inference."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import joblib
import numpy as np
import pandas as pd

from src.evaluation.classification_metrics import classification_scores
from src.evaluation.model_comparison import select_model
from src.evaluation.regression_metrics import regression_scores
from src.models.po_training import RUNS, split_examples, train_and_save
from src.models.predict import main as predict_main, predict_examples
from src.preprocessing.feature_engineering import TASKS


class MetricsTests(unittest.TestCase):
    def test_classification_confusion_and_auc(self):
        scores = classification_scores([0, 0, 1, 1], [.1, .7, .4, .9])
        self.assertEqual([scores[key] for key in ("tn", "fp", "fn", "tp")], [1, 1, 1, 1])
        self.assertEqual(scores["f1"], .5)
        self.assertEqual(scores["roc_auc"], .75)
        self.assertAlmostEqual(scores["pr_auc"], 19 / 24)
        self.assertTrue(np.isnan(classification_scores([0, 0], [.1, .4])["roc_auc"]))

    def test_quantity_bias_cancels_but_wmape_does_not(self):
        scores = regression_scores([10, 30], [20, 20], case_volume=True)
        self.assertEqual((scores["mae"], scores["rmse"], scores["r2"], scores["wmape"], scores["bias"]),
                         (10, 10, 0, .5, 0))
        self.assertTrue(np.isnan(regression_scores([0, 0], [1, 0], case_volume=True)["wmape"]))

    def test_rank_uses_correct_metric_direction(self):
        self.assertEqual(select_model({"a": {"f1": .5}, "b": {"f1": .6}}, True), "b")
        self.assertEqual(select_model({"a": {"mae": .5}, "b": {"mae": .6}}, False), "a")


class TrainingTests(unittest.TestCase):
    @staticmethod
    def examples():
        task = TASKS["delay_classification"]
        rows = []
        for index, split in enumerate(["train"] * 20 + ["validation"] * 8 + ["test"] * 8):
            at = pd.Timestamp("2024-01-01") + pd.Timedelta(days=index * 2)
            rows.append({**dict.fromkeys(task.features, 1), "po_id": index, "po_line_id": index, "cohort_date": at,
                         "prediction_at": at, "features_available_at": at, "label_available_at": at + pd.Timedelta(days=1),
                         "ordered_cases": index % 2 * 20 + 10, "fill_rate": .7 if split == "train" else 1,
                         "supplier_country": "UK" if split == "train" else "Unseen country",
                         "is_delayed": index % 2, "split": split})
        return pd.DataFrame(rows)

    def test_rejects_overlap_and_mismatched_feature_availability(self):
        frame = self.examples()
        run = RUNS["delay_classifier"]
        frame.loc[0, "label_available_at"] = frame.loc[20, "prediction_at"]
        with self.assertRaisesRegex(ValueError, "Earlier labels"):
            split_examples(frame, run)
        frame.loc[0, "features_available_at"] = frame.loc[20, "prediction_at"]
        with self.assertRaisesRegex(ValueError, "correct side of prediction"):
            split_examples(frame, run)

    def test_all_po_training_runs_use_catboost_only(self):
        for task in ("delay_classifier", "delay_regressor", "quantity_regressor", "eta_regressor"):
            with self.subTest(task=task):
                self.assertEqual(RUNS[task].candidates, ("CatBoost",))

    def test_training_fit_is_train_only_and_loaded_cli_uses_test_rows(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            self.examples().to_csv(folder / "ml_delay_classification.csv", index=False)
            with redirect_stdout(StringIO()):
                table = train_and_save("delay_classifier", folder, folder, folder)
            self.assertEqual(table.model.tolist(), ["CatBoost"])
            self.assertTrue(table.loc[table.selected, "selected"].item())
            self.assertFalse(table.baseline.any())
            self.assertEqual(table.loc[table.selected, "f1"].item(), 1)
            bundle = joblib.load(folder / "delay_classifier.joblib")
            self.assertEqual(bundle["algorithm"], "CatBoost")
            self.assertIn("ordered_cases", pd.read_csv(folder / "delay_classifier_feature_importance.csv").feature.tolist())
            scores = pd.read_csv(folder / "delay_classifier_test_scores.csv")
            self.assertEqual(scores.model.unique().tolist(), ["CatBoost"])
            self.assertEqual(scores.po_line_id.tolist(), list(range(28, 36)))
            self.assertEqual(scores.actual.tolist(), [0, 1] * 4)
            self.assertTrue(scores.probability_late.between(0, 1).all())
            _, _, samples = predict_examples("delay_classifier", folder, folder, 2)
            self.assertEqual(samples.po_line_id.tolist(), [28, 29])
            self.assertEqual(samples.predicted.tolist(), samples.actual.tolist())
            _, _, all_test_rows = predict_examples("delay_classifier", folder, folder)
            self.assertEqual(all_test_rows.po_line_id.tolist(), list(range(28, 36)))
            stdout = StringIO()
            with redirect_stdout(stdout):
                predict_main(["--task", "delay_classifier", "--n", "2", "--data-dir", directory, "--models-dir", directory])
            self.assertIn("probability_late", stdout.getvalue())
            self.assertIn("held-out test rows", stdout.getvalue())

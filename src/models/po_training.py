"""Fit CatBoost on the Phase 5 PO splits and save trained pipelines."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from threadpoolctl import threadpool_limits

from src.evaluation.classification_metrics import classification_scores
from src.evaluation.model_comparison import comparison_table
from src.evaluation.regression_metrics import regression_scores
from src.preprocessing.feature_engineering import SPLITS, TASKS
from src.utils.config import EVALUATION_RESULTS_DIR, MODELS_DIR, PROCESSED_DATA_DIR, RANDOM_SEED

CATEGORICAL = {"supplier_id", "supplier_country", "planner_id", "dc_id", "category_id", "sku_id",
               "carrier_id", "carrier_type", "stage"}
MISSING = "__missing__"
THREADS = 2
CATBOOST_CONFIG = {
    "iterations": 120,
    "depth": 5,
    "learning_rate": 0.08,
    "random_seed": RANDOM_SEED,
    "thread_count": THREADS,
    "verbose": False,
    "allow_writing_files": False,
}


@dataclass(frozen=True)
class Run:
    dataset: str
    candidates: tuple[str, ...] = ("CatBoost",)

    @property
    def classification(self):
        return self.dataset == "delay_classification"


RUNS = {
    "delay_classifier": Run("delay_classification"),
    "delay_regressor": Run("delay_regression"),
    "quantity_regressor": Run("quantity_prediction"),
    "eta_regressor": Run("eta_prediction"),
    "dc_inbound_forecaster": Run("dc_inbound"),
}


def read_examples(data_dir, run):
    task = TASKS[run.dataset]
    categorical = {column: str for column in task.features if column in CATEGORICAL}
    path = data_dir / f"ml_{run.dataset}.csv"
    frame = pd.read_csv(path, dtype=categorical)
    required = set(task.columns)
    if not required.issubset(frame.columns):
        raise ValueError(f"{path.name}: missing columns: {', '.join(sorted(required - set(frame)))}")
    return frame


def split_examples(frame, run):
    task = TASKS[run.dataset]
    if set(frame.split) != set(SPLITS) or frame[task.target].isna().any():
        raise ValueError("Expected train, validation and test rows with observed labels.")
    if frame[task.group].isna().any() or frame.groupby(task.group).split.nunique().gt(1).any():
        raise ValueError(f"Each {task.group} must belong to exactly one split.")
    frame = frame.copy()
    columns = ["prediction_at", "features_available_at", "label_available_at"]
    for column in columns:
        frame[column] = pd.to_datetime(frame[column], format="ISO8601")
    if not (frame.features_available_at.le(frame.prediction_at)
            & frame.label_available_at.gt(frame.prediction_at)).all():
        raise ValueError("Feature timestamps and labels must be on the correct side of prediction.")
    parts = {split: frame.loc[frame.split.eq(split)] for split in SPLITS}
    for earlier, later in zip(SPLITS, SPLITS[1:]):
        if parts[earlier].label_available_at.max() >= parts[later].prediction_at.min():
            raise ValueError("Earlier labels must be available before the next split starts.")
    return parts


def catboost_frame(frame, categories):
    result = frame.copy()
    result[list(categories)] = result[list(categories)].fillna(MISSING).astype(str)
    numerical = result.columns.difference(categories, sort=False)
    result[numerical] = result[numerical].astype(float)
    return result


def pipeline(name, features, classification):
    if name != "CatBoost":
        raise ValueError(f"Only CatBoost is supported for PO model training, not {name}.")
    categorical = [column for column in features if column in CATEGORICAL]
    model = CatBoostClassifier if classification else CatBoostRegressor
    prepare = FunctionTransformer(catboost_frame, kw_args={"categories": categorical})
    estimator = model(**CATBOOST_CONFIG, cat_features=categorical)
    return Pipeline([("prepare", prepare), ("estimator", estimator)])


def predict_values(model, features, classification):
    if classification:
        probabilities = model.predict_proba(features)[:, 1]
        return (probabilities >= .5).astype(int), probabilities
    return np.asarray(model.predict(features)).clip(min=0), None


def predict_scores(model, frame, task, run):
    target = frame[task.target]
    prediction, probability = predict_values(model, frame[list(task.features)], run.classification)
    if run.classification:
        return classification_scores(target, probability)
    return regression_scores(target, prediction, case_volume=run.dataset == "quantity_prediction")


def importance_rows(model, frame, task, run, name):
    sample = frame.sample(n=min(256, len(frame)), random_state=RANDOM_SEED)
    metric = "f1" if run.classification else "neg_mae"

    def score(estimator, features, actual):
        prediction, probability = predict_values(estimator, features, run.classification)
        if run.classification:
            return classification_scores(actual, probability)["f1"]
        return -np.abs(actual - prediction).mean()

    result = permutation_importance(model, sample[list(task.features)], sample[task.target],
                                    scoring=score, n_repeats=2, random_state=RANDOM_SEED)
    return [
        {"model": name, "feature": feature, "validation_metric": metric,
         "importance_mean": mean, "importance_std": std, "validation_rows": len(sample)}
        for feature, mean, std in zip(task.features, result.importances_mean, result.importances_std)
    ]


def fit_catboost(run, data):
    task = TASKS[run.dataset]
    with threadpool_limits(limits=THREADS):
        model = pipeline("CatBoost", task.features, run.classification)
        model.fit(data["train"][list(task.features)], data["train"][task.target])
        validation = predict_scores(model, data["validation"], task, run)
    importance = importance_rows(model, data["validation"], task, run, "CatBoost")
    return model, validation, importance


def save_artifacts(artifact_name, models_dir, results_dir, model, winner, table, importance, *,
                   model_type="ml"):
    run = RUNS[artifact_name]
    task = TASKS[run.dataset]
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "algorithm": winner, "features": task.features,
                 "classification": run.classification, "dataset": run.dataset, "model_type": model_type},
                models_dir / f"{artifact_name}.joblib", compress=3)
    table.to_csv(results_dir / f"{artifact_name}_comparison.csv", index=False)
    importance_columns = [
        "model", "feature", "validation_metric", "importance_mean", "importance_std", "validation_rows",
    ]
    importance_frame = pd.DataFrame(importance, columns=importance_columns)
    if not importance_frame.empty:
        importance_frame = importance_frame.sort_values(
            ["model", "importance_mean"], ascending=[True, False],
        )
    importance_frame.to_csv(results_dir / f"{artifact_name}_feature_importance.csv", index=False)


def train_and_save(artifact_name, data_dir, models_dir, results_dir):
    run = RUNS[artifact_name]
    task = TASKS[run.dataset]
    data = split_examples(read_examples(data_dir, run), run)
    model, validation_score, importance = fit_catboost(run, data)
    winner = "CatBoost"
    held_out = data["test"]
    curve_rows = []
    with threadpool_limits(limits=THREADS):
        if run.classification:
            _, probability = predict_values(model, held_out[list(task.features)], True)
            test = {"CatBoost": classification_scores(held_out[task.target], probability)}
            curve_rows.append(held_out[list(task.keys)].assign(
                model=winner, actual=held_out[task.target], probability_late=probability,
            ))
        else:
            test = {"CatBoost": predict_scores(model, held_out, task, run)}
    metric = "f1" if run.classification else "mae"
    table = comparison_table({"CatBoost": validation_score}, test, winner, "", metric)
    save_artifacts(artifact_name, models_dir, results_dir, model, winner, table, importance)
    if curve_rows:
        pd.concat(curve_rows).to_csv(results_dir / f"{artifact_name}_test_scores.csv", index=False)
    print("Rows: " + ", ".join(f"{key}={len(value):,}" for key, value in data.items()))
    print(table.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"Saved {winner} as {artifact_name}.joblib.")
    return table


def main(artifact_name):
    parser = argparse.ArgumentParser(description=f"Train CatBoost for {artifact_name}.")
    parser.add_argument("--data-dir", type=Path, default=PROCESSED_DATA_DIR)
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--results-dir", type=Path, default=EVALUATION_RESULTS_DIR)
    args = parser.parse_args()
    try:
        train_and_save(artifact_name, args.data_dir, args.models_dir, args.results_dir)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\nRun Phase 5 first and use its validated CSV exports.\n")

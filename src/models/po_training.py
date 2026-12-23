"""Fit model candidates on the Phase 5 splits and save validation-selected pipelines."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier, XGBRegressor

from src.evaluation.classification_metrics import classification_scores
from src.evaluation.model_comparison import comparison_table, select_model
from src.evaluation.regression_metrics import regression_scores
from src.preprocessing.feature_engineering import SPLITS, TASKS
from src.utils.config import EVALUATION_RESULTS_DIR, MODELS_DIR, PROCESSED_DATA_DIR, RANDOM_SEED

CATEGORICAL = {"supplier_id", "supplier_country", "planner_id", "dc_id", "category_id", "sku_id",
               "carrier_id", "carrier_type", "stage"}
MISSING = "__missing__"
THREADS = 2


@dataclass(frozen=True)
class Run:
    dataset: str
    candidates: tuple[str, ...]

    @property
    def classification(self):
        return self.dataset == "delay_classification"


RUNS = {
    "delay_classifier": Run("delay_classification", ("LogisticRegression", "RandomForest", "CatBoost", "XGBoost")),
    "delay_regressor": Run("delay_regression", ("RandomForest", "CatBoost", "XGBoost", "HistGradientBoosting")),
    "quantity_regressor": Run("quantity_prediction", ("LinearRegression", "RandomForest", "CatBoost", "XGBoost")),
    "eta_regressor": Run("eta_prediction", ("LinearRegression", "RandomForest", "HistGradientBoosting", "CatBoost", "XGBoost")),
    "dc_inbound_forecaster": Run("dc_inbound", ("LinearRegression", "RandomForest", "HistGradientBoosting", "CatBoost", "XGBoost")),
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
    categorical = [column for column in features if column in CATEGORICAL]
    numerical = [column for column in features if column not in CATEGORICAL]
    if name == "CatBoost":
        model = CatBoostClassifier if classification else CatBoostRegressor
        prepare = FunctionTransformer(catboost_frame, kw_args={"categories": categorical})
        estimator = model(iterations=120, depth=5, learning_rate=.08, random_seed=RANDOM_SEED,
                          thread_count=THREADS, verbose=False, allow_writing_files=False, cat_features=categorical)
        return Pipeline([("prepare", prepare), ("estimator", estimator)])

    numeric_steps = [("missing", SimpleImputer(strategy="median", keep_empty_features=True))]
    if name in ("LogisticRegression", "LinearRegression"):
        numeric_steps.append(("scale", StandardScaler()))
    dense = name == "HistGradientBoosting"
    prepare = ColumnTransformer([
        ("numeric", Pipeline(numeric_steps), numerical),
        ("category", Pipeline([("missing", SimpleImputer(strategy="constant", fill_value=MISSING)),
                               ("one_hot", OneHotEncoder(handle_unknown="ignore", sparse_output=not dense))]),
         categorical),
    ], sparse_threshold=0 if dense else 1)

    if name == "LogisticRegression":
        estimator = LogisticRegression(max_iter=500, random_state=RANDOM_SEED)
    elif name == "LinearRegression":
        estimator = LinearRegression()
    elif name == "RandomForest":
        model = RandomForestClassifier if classification else RandomForestRegressor
        estimator = model(n_estimators=80, max_depth=12, min_samples_leaf=5, n_jobs=THREADS, random_state=RANDOM_SEED)
    elif name == "XGBoost":
        model = XGBClassifier if classification else XGBRegressor
        estimator = model(n_estimators=100, max_depth=4, learning_rate=.08, tree_method="hist",
                          n_jobs=THREADS, random_state=RANDOM_SEED)
    elif name == "HistGradientBoosting":
        estimator = HistGradientBoostingRegressor(max_iter=80, max_leaf_nodes=15, early_stopping=False,
                                                   random_state=RANDOM_SEED)
    else:
        raise ValueError(f"Unknown estimator: {name}")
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


def fit_candidates(run, data):
    task = TASKS[run.dataset]
    trained, validation = {}, {}
    importance = []
    with threadpool_limits(limits=THREADS):
        for name in run.candidates:
            model = pipeline(name, task.features, run.classification)
            model.fit(data["train"][list(task.features)], data["train"][task.target])
            trained[name] = model
            validation[name] = predict_scores(model, data["validation"], task, run)
            if name in ("RandomForest", "CatBoost", "XGBoost", "HistGradientBoosting"):
                importance.extend(importance_rows(model, data["validation"], task, run, name))
    return trained, validation, importance, select_model(validation, run.classification)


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
    trained, validation, importance, winner = fit_candidates(run, data)
    held_out = data["test"]
    curve_rows = []
    with threadpool_limits(limits=THREADS):
        test = {}
        for name, model in trained.items():
            if run.classification:
                _, probability = predict_values(model, held_out[list(task.features)], True)
                test[name] = classification_scores(held_out[task.target], probability)
                curve_rows.append(held_out[list(task.keys)].assign(
                    model=name, actual=held_out[task.target], probability_late=probability,
                ))
            else:
                test[name] = predict_scores(model, held_out, task, run)
    metric = "f1" if run.classification else "mae"
    table = comparison_table(validation, test, winner, run.candidates[0], metric)
    save_artifacts(artifact_name, models_dir, results_dir, trained[winner], winner, table, importance)
    if curve_rows:
        pd.concat(curve_rows).to_csv(results_dir / f"{artifact_name}_test_scores.csv", index=False)
    print("Rows: " + ", ".join(f"{key}={len(value):,}" for key, value in data.items()))
    print(table.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"Saved {winner} (selected by validation {metric}) as {artifact_name}.joblib.")
    return table


def main(artifact_name):
    parser = argparse.ArgumentParser(description=f"Train and compare models for {artifact_name}.")
    parser.add_argument("--data-dir", type=Path, default=PROCESSED_DATA_DIR)
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--results-dir", type=Path, default=EVALUATION_RESULTS_DIR)
    args = parser.parse_args()
    try:
        train_and_save(artifact_name, args.data_dir, args.models_dir, args.results_dir)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\nRun Phase 5 first and use its validated CSV exports.\n")

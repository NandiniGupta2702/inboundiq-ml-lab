"""Load a trusted saved model and show predictions for held-out examples."""

import argparse
from pathlib import Path

import joblib

from src.models.po_training import RUNS, predict_values, read_examples
from src.models.dc_inbound_time_series import load_daily_actuals, predict_time_series_candidates
from src.models.dc_inbound_forecast import (
    ARTIFACT as DC_ARTIFACT,
    CATBOOST_ARTIFACT,
    HOLT_WINTERS_ARTIFACT,
)
from src.preprocessing.feature_engineering import TASKS
from src.utils.config import MODELS_DIR, PROCESSED_DATA_DIR, RAW_DATA_DIR


def predict_examples(artifact_name, data_dir, models_dir, n=None, raw_dir=RAW_DATA_DIR):
    run = RUNS[artifact_name]
    task = TASKS[run.dataset]
    bundle = joblib.load(models_dir / f"{artifact_name}.joblib")
    if (bundle["dataset"], bundle["features"], bundle["classification"]) != (
        run.dataset, task.features, run.classification,
    ):
        raise ValueError("Saved model does not match the current feature contract; retrain it.")
    frame = read_examples(data_dir, run)
    test = frame.loc[frame.split.eq("test")].sort_values("prediction_at", kind="stable")
    if n is not None:
        test = test.head(n)
    if test.empty:
        raise ValueError("No held-out test examples found.")
    if artifact_name == DC_ARTIFACT:
        catboost_bundle = joblib.load(models_dir / f"{CATBOOST_ARTIFACT}.joblib")
        holt_winters_bundle = joblib.load(models_dir / f"{HOLT_WINTERS_ARTIFACT}.joblib")
        for candidate, candidate_bundle in (
            ("CatBoost", catboost_bundle),
            ("HoltWinters", holt_winters_bundle),
        ):
            if candidate_bundle.get("algorithm") != candidate or candidate_bundle.get("dataset") != run.dataset:
                raise ValueError(f"Saved {candidate} artifact does not match the DC inbound task.")
        daily_actuals = load_daily_actuals(raw_dir)
        catboost_values, _ = predict_values(
            catboost_bundle["model"], test[list(task.features)], classification=False,
        )
        holt_winters_values = predict_time_series_candidates(
            test, daily_actuals, candidates=("HoltWinters",),
        )["HoltWinters"].to_numpy()
        candidate_values = {
            "CatBoost": catboost_values,
            "HoltWinters": holt_winters_values,
        }
        if bundle["algorithm"] not in candidate_values:
            raise ValueError("The selected DC model artifact is not CatBoost or Holt-Winters.")
        values = candidate_values[bundle["algorithm"]]
        probability = None
    elif bundle.get("model_type", "ml") == "time_series":
        daily_actuals = load_daily_actuals(raw_dir)
        values = predict_time_series_candidates(
            test, daily_actuals, candidates=(bundle["algorithm"],),
        )[bundle["algorithm"]].to_numpy()
        probability = None
        candidate_values = None
    elif bundle.get("model_type", "ml") == "ml":
        values, probability = predict_values(bundle["model"], test[list(task.features)], run.classification)
        candidate_values = None
    else:
        raise ValueError(f"Unknown saved model type: {bundle.get('model_type')}")
    context = ["stage", "forecast_horizon", "forecast_cases", "split"] if run.dataset == "dc_inbound" else []
    sample = test[list(task.keys) + context + [task.target]].rename(
        columns={task.target: "actual", "forecast_cases": "rule_baseline", "forecast_date": "forecast_date"},
    )
    sample["predicted"] = values
    if candidate_values is not None:
        sample["rule_error"] = sample.rule_baseline - sample.actual
        sample["rule_absolute_error"] = sample.rule_error.abs()
        sample["catboost_prediction"] = candidate_values["CatBoost"]
        sample["holt_winters_prediction"] = candidate_values["HoltWinters"]
        sample["catboost_error"] = sample.catboost_prediction - sample.actual
        sample["catboost_absolute_error"] = sample.catboost_error.abs()
        sample["holt_winters_error"] = sample.holt_winters_prediction - sample.actual
        sample["holt_winters_absolute_error"] = sample.holt_winters_error.abs()
    if probability is not None:
        sample["probability_late"] = probability
    return bundle["algorithm"], task.target, sample


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=RUNS, required=True)
    parser.add_argument("--n", type=int, default=5)
    parser.add_argument("--data-dir", type=Path, default=PROCESSED_DATA_DIR)
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--raw-dir", type=Path, default=RAW_DATA_DIR)
    args = parser.parse_args(argv)
    if args.n < 1:
        parser.error("--n must be positive")
    try:
        algorithm, target, sample = predict_examples(
            args.task, args.data_dir, args.models_dir, args.n, args.raw_dir,
        )
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"{error}\nPrepare Phase 5 data and train the requested model first.\n")
    print(f"{args.task} ({algorithm}) — held-out test rows, target: {target}")
    print(sample.to_string(index=False, float_format=lambda value: f"{value:.3f}"))


if __name__ == "__main__":
    main()

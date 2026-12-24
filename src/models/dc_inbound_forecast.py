"""Compare CatBoost and Holt-Winters for DC inbound volume forecasting."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.forecasting.baseline import HORIZONS
from src.forecasting.ledger import STAGES
from src.models.dc_inbound_time_series import (
    HOLT_WINTERS_CANDIDATES,
    HOLT_WINTERS_CONFIG,
    fit_holt_winters,
    load_daily_actuals,
    predict_time_series_candidates,
    visible_history,
)
from src.models.po_training import (
    CATBOOST_CONFIG,
    RUNS,
    THREADS,
    pipeline,
    predict_values,
    read_examples,
    save_artifacts,
    split_examples,
)
from src.preprocessing.feature_engineering import CAPACITY, TASKS
from src.utils.config import EVALUATION_RESULTS_DIR, MODELS_DIR, PROCESSED_DATA_DIR, RAW_DATA_DIR

ARTIFACT = "dc_inbound_forecaster"
CATBOOST_ARTIFACT = f"{ARTIFACT}_catboost"
HOLT_WINTERS_ARTIFACT = f"{ARTIFACT}_holt_winters"
RULE = "RuleBaseline"
CANDIDATES = ("CatBoost", "HoltWinters")
EARLY_STOPPING_ROUNDS = 20


def checked_splits(frame, run):
    task = TASKS[run.dataset]
    if frame[list(task.keys)].isna().any().any() or frame.duplicated(list(task.keys)).any():
        raise ValueError("Each DC, forecast date, category and snapshot must identify one row.")
    if not frame.stage.isin(STAGES).all() or not frame.forecast_horizon.isin(HORIZONS).all():
        raise ValueError("Unknown snapshot stage or forecast horizon.")
    if frame.loc[frame.stage.ne("dock"), list(CAPACITY)].notna().any().any():
        raise ValueError("Capacity inputs are only available to dock-stage snapshots.")
    if not np.isfinite(frame[[task.target, "forecast_cases"]]).all().all() or (
        frame[[task.target, "forecast_cases"]].lt(0).any().any()
    ):
        raise ValueError("Expected finite, nonnegative actual cases and rule forecasts.")
    splits = split_examples(frame, run)
    for rows in splits.values():
        date = pd.to_datetime(rows.forecast_date, format="ISO8601")
        lag = (date - rows.prediction_at.dt.normalize()).dt.days
        if not lag.eq(rows.forecast_horizon).all() or not rows.label_available_at.ge(date + pd.Timedelta(days=1)).all():
            raise ValueError("Snapshot horizon and label timestamps must match the forecast date.")
    return splits


def score_cases(actual, prediction):
    actual, prediction = np.asarray(actual), np.asarray(prediction)
    nonzero = actual > 0
    scores = dict(rows=len(actual), nonzero_rows=int(nonzero.sum()), actual_cases=actual.sum(),
                  predicted_on_zero_rows=prediction[~nonzero].sum())
    if not len(actual):
        return {**scores, **dict.fromkeys(
            ("mae", "rmse", "wmape", "bias", "total_signed_bias", "r2"), np.nan,
        )}
    from src.evaluation.regression_metrics import regression_scores

    common = regression_scores(actual, prediction, case_volume=True)
    return {**scores, "mae": common["mae"], "rmse": common["rmse"], "wmape": common["wmape"],
            "bias": common["bias"], "total_signed_bias": (prediction - actual).sum(),
            "r2": common["r2"] if np.unique(actual).size > 1 else np.nan}


def breakdown(rows, predictions):
    groups = [("all", "all", rows)]
    for key, values in rows.groupby(["stage", "forecast_horizon"], sort=False):
        groups.append((*key, values))
    for stage, values in rows.groupby("stage", sort=False):
        groups.append((stage, "all", values))
    for horizon, values in rows.groupby("forecast_horizon", sort=False):
        groups.append(("all", horizon, values))
    result = []
    for stage, horizon, values in groups:
        for population, subset in (("all", values), ("nonzero", values.loc[values.actual_cases.gt(0)])):
            for name, prediction in predictions.items():
                scores = score_cases(subset.actual_cases, prediction.loc[subset.index])
                result.append({"stage": stage, "horizon": horizon, "population": population, "model": name, **scores})
    return pd.DataFrame(result)


def fit_catboost(data, task):
    """Fit CatBoost once and retain its validation learning curve."""
    train, validation = data["train"], data["validation"]
    model = pipeline("CatBoost", task.features, classification=False)
    preparation = model.named_steps["prepare"]
    estimator = model.named_steps["estimator"]
    train_features, validation_features = train[list(task.features)], validation[list(task.features)]

    started = perf_counter()
    preparation.fit(train_features, train[task.target])
    train_matrix = preparation.transform(train_features)
    validation_matrix = preparation.transform(validation_features)
    with threadpool_limits(limits=THREADS):
        estimator.fit(
            train_matrix,
            train[task.target],
            eval_set=(validation_matrix, validation[task.target]),
            early_stopping_rounds=EARLY_STOPPING_ROUNDS,
            verbose=False,
        )
    fit_seconds = perf_counter() - started

    evaluations = estimator.get_evals_result()
    learn = evaluations.get("learn")
    valid = evaluations.get("validation", evaluations.get("validation_0"))
    if not learn or not valid:
        raise ValueError("CatBoost did not return both training and validation learning curves.")
    metric_names = [metric for metric in learn if metric in valid]
    if not metric_names:
        raise ValueError("CatBoost training and validation curves have no shared metric.")
    metric = metric_names[0]
    curve = pd.DataFrame({
        "iteration": np.arange(1, len(learn[metric]) + 1),
        "learn_metric": learn[metric],
        "validation_metric": valid[metric],
    })
    curve["metric_name"] = metric
    importance = pd.DataFrame({
        "model": "CatBoost",
        "feature": task.features,
        "validation_metric": "native_feature_importance",
        "importance_mean": estimator.get_feature_importance(),
        "importance_std": np.nan,
        "validation_rows": len(validation),
    }).sort_values("importance_mean", ascending=False)
    info = {
        "training_rows": len(train),
        "training_target_dates": train.forecast_date.nunique(),
        "training_series": train[["dc_id", "category_id"]].drop_duplicates().shape[0],
        "training_time_seconds": fit_seconds,
        "best_iteration": estimator.best_iteration_,
        "features": list(task.features),
        "configuration": {
            **CATBOOST_CONFIG,
            "cat_features": [feature for feature in task.features
                             if feature in ("dc_id", "category_id", "stage")],
            "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
            "loss": "RMSE",
        },
    }
    return model, curve, importance, info


def fit_holt_winters_artifacts(daily_actuals, validation_cutoff, training_rows):
    """Persist one train-period Holt-Winters fit per DC/category for inspection and reuse."""
    cutoff = pd.Timestamp(validation_cutoff)
    models, histories, records = {}, {}, []
    for (dc_id, category_id), rows in daily_actuals.groupby(["dc_id", "category_id"], sort=True):
        series = rows.set_index("calendar_date")[["received_cases", "available_at"]].sort_index()
        history = visible_history(series, cutoff)
        if len(history) < 28:
            raise ValueError(f"Holt-Winters needs 28 historical observations for DC {dc_id}, category {category_id}.")
        started = perf_counter()
        fitted = fit_holt_winters(history)
        fit_seconds = perf_counter() - started
        key = (int(dc_id), int(category_id))
        models[key] = fitted
        histories[key] = history
        records.append({
            "dc_id": int(dc_id),
            "category_id": int(category_id),
            "training_observations": len(history),
            "history_start": history.index[0],
            "history_end": history.index[-1],
            "fit_seconds": fit_seconds,
        })

    fit_info = pd.DataFrame(records)
    if set(models) != set(map(tuple, training_rows[["dc_id", "category_id"]].drop_duplicates().astype(int).values)):
        raise ValueError("Holt-Winters artifacts must cover every DC/category in the training examples.")
    representative = (
        training_rows.groupby(["dc_id", "category_id"], as_index=False).actual_cases.sum()
        .sort_values(["actual_cases", "dc_id", "category_id"], ascending=[False, True, True])
        .iloc[0]
    )
    representative_key = (int(representative.dc_id), int(representative.category_id))
    fitted = models[representative_key]
    history = histories[representative_key]
    components = pd.DataFrame({
        "calendar_date": history.index,
        "actual_cases": history.to_numpy(dtype=float),
        "level": np.asarray(fitted.level, dtype=float),
        "trend": np.asarray(fitted.trend, dtype=float),
        "seasonal": np.asarray(fitted.season, dtype=float),
    })
    components.insert(0, "category_id", representative_key[1])
    components.insert(0, "dc_id", representative_key[0])
    artifact = {
        "algorithm": "HoltWinters",
        "model_type": "time_series",
        "dataset": "dc_inbound",
        "configuration": HOLT_WINTERS_CONFIG,
        "training_cutoff": cutoff,
        "fitted_series_models": models,
        "series_keys": sorted(models),
    }
    return artifact, fit_info, components


def _candidate_predictions(rows, catboost_model, daily_actuals, *, diagnostics=None):
    task = TASKS["dc_inbound"]
    with threadpool_limits(limits=THREADS):
        catboost_values, _ = predict_values(catboost_model, rows[list(task.features)], classification=False)
    catboost = pd.Series(catboost_values, index=rows.index, name="CatBoost")
    time_series = predict_time_series_candidates(
        rows,
        daily_actuals,
        candidates=HOLT_WINTERS_CANDIDATES,
        diagnostics=diagnostics,
    )
    return {"CatBoost": catboost, "HoltWinters": time_series["HoltWinters"]}


def prediction_export(rows, predictions, daily_actuals):
    columns = [
        "dc_id", "forecast_date", "category_id", "forecast_horizon", "stage", "snapshot_id",
        "prediction_at", "split", "actual_cases", "forecast_cases",
    ]
    result = rows[columns].rename(columns={"forecast_cases": "rule_based_forecast"}).copy()
    result["catboost_prediction"] = predictions["CatBoost"].reindex(rows.index)
    result["holt_winters_prediction"] = predictions["HoltWinters"].reindex(rows.index)
    result["rule_based_error"] = result.rule_based_forecast - result.actual_cases
    result["rule_based_absolute_error"] = result.rule_based_error.abs()
    result["forecast_date"] = pd.to_datetime(result.forecast_date, format="ISO8601")
    for model, column in (
        ("catboost", "catboost_prediction"),
        ("holt_winters", "holt_winters_prediction"),
    ):
        result[f"{model}_error"] = result[column] - result.actual_cases
        result[f"{model}_absolute_error"] = result[f"{model}_error"].abs()

    history = daily_actuals.sort_values(["dc_id", "category_id", "calendar_date"]).copy()
    history["dc_id"] = history.dc_id.astype(str)
    history["category_id"] = history.category_id.astype(str)
    grouped = history.groupby(["dc_id", "category_id"], sort=False).received_cases
    history["prior_28d_mean"] = grouped.transform(
        lambda values: values.shift(1).rolling(28, min_periods=28).mean(),
    )
    history["prior_28d_std"] = grouped.transform(
        lambda values: values.shift(1).rolling(28, min_periods=28).std(ddof=0),
    )
    result = result.merge(
        history[["dc_id", "category_id", "calendar_date", "prior_28d_mean", "prior_28d_std"]],
        left_on=["dc_id", "category_id", "forecast_date"],
        right_on=["dc_id", "category_id", "calendar_date"],
        how="left",
        validate="many_to_one",
    ).drop(columns="calendar_date")
    result["season_period"] = np.where(
        pd.to_datetime(result.forecast_date).dt.month.isin((11, 12)),
        "Peak (Nov-Dec)",
        "Normal (Jan-Oct)",
    )
    result["volume_spike"] = (
        result.prior_28d_mean.notna()
        & result.actual_cases.gt(result.prior_28d_mean + 2 * result.prior_28d_std)
        & result.actual_cases.gt(0)
    )
    result["volume_regime"] = np.where(result.volume_spike, "Sudden spike", "Other")
    return result.sort_values(
        ["split", "forecast_date", "forecast_horizon", "stage", "dc_id", "category_id"],
        kind="stable",
    ).reset_index(drop=True)


def slice_metrics(predictions):
    """Score operational dock snapshots by DC, category, horizon, season, and volume regime."""
    rows = predictions.loc[predictions.stage.eq("dock")].copy()
    groupings = (
        ("overall", []),
        ("horizon", ["forecast_horizon"]),
        ("dc", ["dc_id", "forecast_horizon"]),
        ("category", ["category_id", "forecast_horizon"]),
        ("dc_category", ["dc_id", "category_id", "forecast_horizon"]),
        ("season", ["season_period", "forecast_horizon"]),
        ("volume_regime", ["volume_regime", "forecast_horizon"]),
    )
    result = []
    for split, split_rows in rows.groupby("split", sort=False):
        for group_type, columns in groupings:
            groups = [((), split_rows)] if not columns else split_rows.groupby(columns, sort=True, dropna=False)
            for key, group in groups:
                values = key if isinstance(key, tuple) else (key,)
                metadata = dict(zip(columns, values))
                for model, prediction_column in (
                    ("CatBoost", "catboost_prediction"),
                    ("HoltWinters", "holt_winters_prediction"),
                    (RULE, "rule_based_forecast"),
                ):
                    result.append({
                        "split": split,
                        "group_type": group_type,
                        **metadata,
                        "model": model,
                        **score_cases(group.actual_cases, group[prediction_column]),
                    })
    return pd.DataFrame(result)


def _metrics_by_model(rows, predictions):
    return {
        name: score_cases(rows.actual_cases, values.reindex(rows.index))
        for name, values in predictions.items()
    }


def _comparison_table(validation, test, model_details, winner):
    records = []
    for name in (*CANDIDATES, RULE):
        valid_scores, test_scores = validation[name], test[name]
        detail = model_details.loc[model_details.model.eq(name)]
        record = {
            "model": name,
            "selected": name == winner,
            "baseline": name == RULE,
            "validation_mae": valid_scores["mae"],
            "validation_rmse": valid_scores["rmse"],
            "validation_wmape": valid_scores["wmape"],
            "validation_bias": valid_scores["bias"],
            "mae": test_scores["mae"],
            "rmse": test_scores["rmse"],
            "wmape": test_scores["wmape"],
            "bias": test_scores["bias"],
            "total_signed_bias": test_scores["total_signed_bias"],
            "r2": test_scores["r2"],
            "rows": test_scores["rows"],
        }
        if not detail.empty:
            record.update({
                "training_time_seconds": detail.training_time_seconds.item(),
                "training_rows": detail.training_rows.item(),
                "fit_instances": detail.fit_instances.item(),
            })
        else:
            record.update({
                "training_time_seconds": np.nan,
                "training_rows": np.nan,
                "fit_instances": 0,
            })
        records.append(record)
    return pd.DataFrame(records)


def train_dc(data_dir, models_dir, results_dir, raw_dir=RAW_DATA_DIR):
    run = RUNS[ARTIFACT]
    task = TASKS[run.dataset]
    data = checked_splits(read_examples(data_dir, run), run)
    catboost_model, learning_curve, importance, catboost_info = fit_catboost(data, task)
    daily_actuals = load_daily_actuals(raw_dir)

    validation_rows = data["validation"]
    validation_diagnostics = []
    validation_predictions = _candidate_predictions(
        validation_rows, catboost_model, daily_actuals, diagnostics=validation_diagnostics,
    )
    validation_predictions[RULE] = validation_rows.forecast_cases
    validation = _metrics_by_model(validation_rows, validation_predictions)

    held_out = data["test"]
    test_diagnostics = []
    test_predictions = _candidate_predictions(
        held_out, catboost_model, daily_actuals, diagnostics=test_diagnostics,
    )
    test_predictions[RULE] = held_out.forecast_cases
    test = _metrics_by_model(held_out, test_predictions)
    winner = min(CANDIDATES, key=lambda name: validation[name]["mae"])

    validation_cutoff = validation_rows.prediction_at.min()
    hw_artifact, hw_fit_info, components = fit_holt_winters_artifacts(
        daily_actuals, validation_cutoff, data["train"],
    )
    hw_artifact_seconds = hw_fit_info.fit_seconds.sum()
    hw_backtest_diagnostics = pd.DataFrame(validation_diagnostics + test_diagnostics)
    hw_backtest_seconds = hw_backtest_diagnostics.fit_seconds.sum()
    hw_history_lengths = pd.concat(
        [hw_fit_info.training_observations, hw_backtest_diagnostics.training_observations],
        ignore_index=True,
    )

    catboost_model_details = {
        "model": "CatBoost",
        "model_type": "Supervised gradient-boosted trees",
        "training_rows": catboost_info["training_rows"],
        "training_target_dates": catboost_info["training_target_dates"],
        "training_series": catboost_info["training_series"],
        "fit_instances": 1,
        "mean_history_observations_per_fit": np.nan,
        "training_time_seconds": catboost_info["training_time_seconds"],
        "input_features": json.dumps(catboost_info["features"]),
        "configuration": json.dumps(catboost_info["configuration"], sort_keys=True),
        "best_iteration": catboost_info["best_iteration"],
    }
    hw_model_details = {
        "model": "HoltWinters",
        "model_type": "Rolling-origin additive Holt-Winters",
        "training_rows": int(hw_fit_info.training_observations.sum()),
        "training_target_dates": data["train"].forecast_date.nunique(),
        "training_series": len(hw_fit_info),
        "fit_instances": len(hw_fit_info) + len(hw_backtest_diagnostics),
        "mean_history_observations_per_fit": hw_history_lengths.mean(),
        "training_time_seconds": hw_artifact_seconds + hw_backtest_seconds,
        "input_features": "Daily received_cases and calendar_date; no exogenous features",
        "configuration": json.dumps(HOLT_WINTERS_CONFIG, sort_keys=True),
        "best_iteration": np.nan,
    }
    model_details = pd.DataFrame([catboost_model_details, hw_model_details])

    validation_exports = prediction_export(validation_rows, validation_predictions, daily_actuals)
    test_exports = prediction_export(held_out, test_predictions, daily_actuals)
    all_predictions = pd.concat([validation_exports, test_exports], ignore_index=True)
    slices = slice_metrics(all_predictions)

    comparison = _comparison_table(validation, test, model_details, winner)
    test_breakdown = breakdown(held_out, test_predictions)
    importance = importance.copy()

    models_path, results_path = Path(models_dir), Path(results_dir)
    models_path.mkdir(parents=True, exist_ok=True)
    results_path.mkdir(parents=True, exist_ok=True)
    catboost_bundle = {
        "model": catboost_model,
        "algorithm": "CatBoost",
        "features": task.features,
        "classification": False,
        "dataset": run.dataset,
        "model_type": "ml",
        "configuration": catboost_info["configuration"],
        "training_rows": catboost_info["training_rows"],
    }
    joblib.dump(catboost_bundle, models_path / f"{CATBOOST_ARTIFACT}.joblib", compress=3)
    joblib.dump(hw_artifact, models_path / f"{HOLT_WINTERS_ARTIFACT}.joblib", compress=3)

    winner_model = catboost_model if winner == "CatBoost" else hw_artifact
    winner_type = "ml" if winner == "CatBoost" else "time_series"
    save_artifacts(
        ARTIFACT, models_path, results_path, winner_model, winner, comparison, importance.to_dict("records"),
        model_type=winner_type,
    )
    all_predictions.to_csv(results_path / f"{ARTIFACT}_predictions.csv", index=False)
    test_breakdown.to_csv(results_path / f"{ARTIFACT}_breakdown.csv", index=False)
    slices.to_csv(results_path / f"{ARTIFACT}_slices.csv", index=False)
    learning_curve.to_csv(results_path / f"{ARTIFACT}_catboost_learning_curve.csv", index=False)
    components.to_csv(results_path / f"{ARTIFACT}_holt_winters_components.csv", index=False)
    model_details.to_csv(results_path / f"{ARTIFACT}_model_details.csv", index=False)
    hw_fit_info.to_csv(results_path / f"{ARTIFACT}_holt_winters_training_series.csv", index=False)
    hw_backtest_diagnostics.to_csv(results_path / f"{ARTIFACT}_holt_winters_backtest_fits.csv", index=False)

    print("Rows: " + ", ".join(f"{key}={len(value):,}" for key, value in data.items()))
    print(f"CatBoost input features ({len(task.features)}): {', '.join(task.features)}")
    print(f"CatBoost configuration: {json.dumps(catboost_info['configuration'], sort_keys=True)}")
    print(
        f"CatBoost training: {catboost_info['training_rows']:,} labeled rows, "
        f"{catboost_info['training_target_dates']:,} target dates, "
        f"{catboost_info['training_time_seconds']:.2f} seconds, "
        f"best iteration {catboost_info['best_iteration']}."
    )
    print(
        f"Holt-Winters: {len(hw_fit_info):,} DC/category training series, "
        f"{int(hw_fit_info.training_observations.sum()):,} historical observations in saved fits; "
        f"{len(hw_backtest_diagnostics):,} rolling validation/test fits, "
        f"{hw_artifact_seconds + hw_backtest_seconds:.2f} seconds total fit time."
    )
    print("Holt-Winters input: daily received_cases by calendar_date; no exogenous features.")
    print(f"Holt-Winters configuration: {json.dumps(HOLT_WINTERS_CONFIG, sort_keys=True)}")
    print("Candidate comparison (CatBoost and Holt-Winters selected by validation MAE; rule is reference only):")
    print(comparison.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"Saved both candidate artifacts and validation-selected {winner} as {ARTIFACT}.joblib.")
    print(f"Saved paired validation/test predictions to {results_path / f'{ARTIFACT}_predictions.csv'}.")
    return comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROCESSED_DATA_DIR)
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--results-dir", type=Path, default=EVALUATION_RESULTS_DIR)
    parser.add_argument("--raw-dir", type=Path, default=RAW_DATA_DIR)
    args = parser.parse_args()
    try:
        train_dc(args.data_dir, args.models_dir, args.results_dir, args.raw_dir)
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        parser.exit(
            1,
            f"{error}\nCheck the validated Phase 5 exports and raw daily_inbound_actuals.csv.\n",
        )


if __name__ == "__main__":
    main()

"""Build the Phase 8 report from trusted saved models and held-out results."""

import argparse
from pathlib import Path

import pandas as pd
from threadpoolctl import threadpool_limits

from src.evaluation.model_comparison import markdown_table, selected_model
from src.models.dc_inbound_forecast import (
    ARTIFACT as DC_TASK,
    CATBOOST_ARTIFACT,
    HOLT_WINTERS_ARTIFACT,
    RULE,
    train_dc,
)
from src.models.po_training import THREADS
from src.models.predict import predict_examples
from src.utils.config import EVALUATION_RESULTS_DIR, MODELS_DIR, PROCESSED_DATA_DIR, RAW_DATA_DIR, REPORTS_DIR
from src.visualization.charts import (
    classifier_charts, comparison_chart, dc_charts, dc_inbound_comparison_charts,
    importance_chart, regression_chart,
)

TASK_LABELS = {
    "delay_classifier": ("Late arrival classification", ""),
    "delay_regressor": ("Days late", "days"),
    "quantity_regressor": ("Received quantity", "cases"),
    "eta_regressor": ("Shipment transit time", "days"),
    DC_TASK: ("DC inbound volume", "cases"),
}
CLASSIFIER = "delay_classifier"


def required_results(task):
    suffixes = ["comparison", "feature_importance"]
    if task == CLASSIFIER:
        suffixes.append("test_scores")
    if task == DC_TASK:
        suffixes.extend((
            "breakdown", "predictions", "slices", "model_details", "catboost_learning_curve",
            "holt_winters_components", "holt_winters_training_series", "holt_winters_backtest_fits",
        ))
    return [f"{task}_{suffix}.csv" for suffix in suffixes]


def ensure_artifacts(task, data_dir, models_dir, results_dir, raw_dir=RAW_DATA_DIR):
    paths = [models_dir / f"{task}.joblib", *(results_dir / filename for filename in required_results(task))]
    if task == DC_TASK:
        paths.extend((
            models_dir / f"{CATBOOST_ARTIFACT}.joblib",
            models_dir / f"{HOLT_WINTERS_ARTIFACT}.joblib",
        ))
    missing = [path.name for path in paths if not path.is_file()]
    if not missing:
        return
    if task == DC_TASK:
        print(f"Training {task}: missing {', '.join(missing)}")
        train_dc(data_dir, models_dir, results_dir, raw_dir)
        return
    raise FileNotFoundError(
        f"Missing required {task} artifacts: {', '.join(missing)}. "
        "Train that PO model explicitly; final evaluation will not train unrelated PO models."
    )


def task_summary(task, table, winner):
    if task == CLASSIFIER:
        columns = ("model", "validation_f1", "accuracy", "precision", "recall", "f1",
                   "roc_auc", "pr_auc", "tn", "fp", "fn", "tp")
        criterion = ("CatBoost-only training; validation F1 is reported at the fixed 0.50 threshold"
                     if task != DC_TASK else "highest validation F1 at the fixed 0.50 threshold")
    else:
        columns = ("model", "validation_mae", "mae", "rmse", "r2")
        criterion = ("CatBoost-only training; validation MAE is reported"
                     if task != DC_TASK else "lowest validation MAE among trainable candidates")
        if "wmape" in table:
            columns += ("wmape", "total_signed_bias" if task == DC_TASK else "bias")
    chosen = table.loc[table.selected].iloc[0]
    metric = "f1" if task == CLASSIFIER else "mae"
    comparison = ""
    if task == DC_TASK:
        base = table.loc[table.baseline].iloc[0]
        delta = chosen[metric] - base[metric]
        comparison = f"Test {metric.upper()} difference vs {base.model}: {delta:+.4f}."
    return (
        f"## {TASK_LABELS[task][0]}\n\n"
        f"**Saved model: {winner}** ({criterion}). {comparison}\n\n"
        + markdown_table(table, columns, percentages=("wmape",))
        + f"\n\n[Evaluation chart](figures/{task}_comparison.png) · "
        + f"[Tree feature importance](figures/{task}_importance.png)"
    )


def _slice_comparison(slices, group_type, value, value_column):
    rows = slices.loc[
        slices.split.eq("test")
        & slices.group_type.eq(group_type)
        & slices[value_column].eq(value)
        & slices.forecast_horizon.eq(1)
        & slices.model.isin(("CatBoost", "HoltWinters"))
    ]
    if len(rows) < 2:
        return f"Insufficient held-out {value} rows for a paired comparison."
    scores = rows.set_index("model").mae
    better = scores.idxmin()
    gap = abs(scores["CatBoost"] - scores["HoltWinters"])
    return (
        f"{better} had lower T-1 dock MAE ({scores[better]:.2f} cases; "
        f"the difference was {gap:.2f} cases)."
    )


def write_dc_inbound_report(path, comparison, details, slices, prediction_path):
    winner = selected_model(comparison)
    test_winner = comparison.loc[comparison.model.eq(winner)].iloc[0]
    rule = comparison.loc[comparison.model.eq(RULE)].iloc[0]
    catboost = comparison.loc[comparison.model.eq("CatBoost")].iloc[0]
    holt_winters = comparison.loc[comparison.model.eq("HoltWinters")].iloc[0]
    test_leader = min((catboost, holt_winters), key=lambda row: row.mae)

    metrics = markdown_table(
        comparison,
        ("model", "validation_mae", "mae", "rmse", "wmape", "bias", "training_time_seconds"),
        percentages=("wmape",),
    )
    training = markdown_table(
        details,
        ("model", "training_rows", "training_target_dates", "training_series", "fit_instances",
         "mean_history_observations_per_fit", "training_time_seconds", "best_iteration"),
    )
    season_rows = slices.loc[
        slices.split.eq("test") & slices.group_type.eq("season") & slices.forecast_horizon.eq(1)
    ]
    spike_rows = slices.loc[
        slices.split.eq("test") & slices.group_type.eq("volume_regime") & slices.forecast_horizon.eq(1)
    ]
    seasonal_table = markdown_table(
        season_rows,
        ("season_period", "model", "rows", "mae", "rmse", "wmape", "bias"),
        percentages=("wmape",),
    ) if not season_rows.empty else "No seasonal test slices were available."
    spike_table = markdown_table(
        spike_rows,
        ("volume_regime", "model", "rows", "mae", "rmse", "wmape", "bias"),
        percentages=("wmape",),
    ) if not spike_rows.empty else "No sudden-spike test slices were available."

    cat_features = details.loc[details.model.eq("CatBoost"), "input_features"].item()
    cat_config = details.loc[details.model.eq("CatBoost"), "configuration"].item()
    hw_features = details.loc[details.model.eq("HoltWinters"), "input_features"].item()
    hw_config = details.loc[details.model.eq("HoltWinters"), "configuration"].item()
    body = [
        "# DC Inbound Forecast Model Comparison",
        "This report compares CatBoost and Holt-Winters for daily cases by distribution centre and category. "
        "Both candidates use identical chronological validation and test rows, the same target dates, and T-1/T-7 "
        "forecast horizons. The rule-based forecast is a reference benchmark, not a model-selection candidate.",
        "## Selection and held-out results",
        f"**Selected using validation MAE:** {winner} ({test_winner.validation_mae:.2f} validation cases per row). "
        f"On untouched test rows, {test_leader.model} had the lower descriptive MAE "
        f"({test_leader.mae:.2f} cases), while the rule benchmark scored {rule.mae:.2f}. "
        "Test results are reported after selection and are not used to select the model.",
        metrics,
        "Metrics are calculated on the same held-out prediction rows. WMAPE is a ratio in the CSV and is formatted "
        "as a percentage here; positive bias means overforecasting. Zero-receipt rows remain in the all-row metrics.",
        "## What each model learned from",
        f"### CatBoost\n\n"
        f"- Supervised training examples: {int(details.loc[details.model.eq('CatBoost'), 'training_rows'].item()):,} "
        f"rows across {int(details.loc[details.model.eq('CatBoost'), 'training_target_dates'].item()):,} target dates "
        f"and {int(details.loc[details.model.eq('CatBoost'), 'training_series'].item()):,} DC/category series.\n"
        f"- Input features: `{cat_features}`\n"
        f"- Configuration: `{cat_config}`\n"
        "- The training and validation curve is written per boosting iteration. Validation data is also used for "
        "early stopping and selection; the test data is kept out of fitting.",
        f"### Holt-Winters\n\n"
        f"- It is a univariate, rolling-origin model: each DC/category series is fitted using only the complete daily "
        f"receipt history available before that forecast cutoff. It does not use PO, shipment, capacity, or CatBoost "
        f"features.\n"
        f"- Input: `{hw_features}`\n"
        f"- Configuration: `{hw_config}`\n"
        "- The saved artifact contains a fitted model per DC/category using the training-period cutoff. Validation "
        "and test forecasts are refitted at each origin with only earlier history.",
        "## Training size and fit time",
        training,
        "CatBoost training time measures its supervised fit. Holt-Winters fit time includes the saved training-period "
        "series fits and all validation/test rolling-origin refits; it is not a one-time fit, so compare this with the "
        "fit-instance count and mean history length.",
        "## Normal months, peak season, and sudden volume changes",
        "For this report, November–December are labeled peak months and January–October normal months. This is a "
        "retail-calendar comparison, not a claim that every product category has the same seasonal peak. A sudden "
        "volume spike is a held-out actual above the prior 28-day mean plus two standard deviations. This label is "
        "used only to interpret test errors; it is not a prediction input.",
        seasonal_table,
        spike_table,
        f"On normal months, {_slice_comparison(slices, 'season', 'Normal (Jan-Oct)', 'season_period')} "
        f"On peak months, {_slice_comparison(slices, 'season', 'Peak (Nov-Dec)', 'season_period')} "
        f"On sudden-spike days, {_slice_comparison(slices, 'volume_regime', 'Sudden spike', 'volume_regime')}",
        "Read the DC, category, and horizon slices with their row counts. Small or zero-volume groups can make WMAPE "
        "undefined or unstable; MAE and signed bias should be considered alongside it.",
        "## Outputs and charts",
        f"- Paired validation and test predictions: `{prediction_path}`. It includes identifiers, stage, split, "
        "actuals, rule forecast, both model predictions, and signed/absolute errors.\n"
        "- Model artifacts: `artifacts/models/dc_inbound_forecaster_catboost.joblib`, "
        "`artifacts/models/dc_inbound_forecaster_holt_winters.joblib`, and the validation-selected "
        "`artifacts/models/dc_inbound_forecaster.joblib`.\n"
        "- CatBoost learning curve, native feature importance, Holt-Winters component series, and per-origin "
        "fit diagnostics are saved under `artifacts/evaluation_results/`.\n"
        "- Charts: `dc_models_actual_vs_predicted.png`, `dc_model_metrics.png`, `dc_model_training_time.png`, "
        "`dc_error_distributions.png`, `dc_accuracy_by_segment.png`, `dc_accuracy_by_season_and_spike.png`, "
        "`dc_catboost_learning_curve.png`, `dc_catboost_feature_importance.png`, and "
        "`dc_holt_winters_components.png` under `reports/figures/`.",
        "The Holt-Winters component chart shows the training-period level, damped trend and weekly seasonal "
        "component for a representative training DC/category. CatBoost importance describes model reliance, not "
        "causality.",
    ]
    path.write_text("\n\n".join(body) + "\n", encoding="utf-8")


def _dc_sample(predictions, winner):
    sample = predictions.loc[predictions.split.eq("test")].copy()
    sample = sample.rename(columns={"actual_cases": "actual", "rule_based_forecast": "rule_baseline"})
    column = "catboost_prediction" if winner == "CatBoost" else "holt_winters_prediction"
    sample["predicted"] = sample[column]
    return sample


def run_dc_inbound_evaluation(data_dir=PROCESSED_DATA_DIR, models_dir=MODELS_DIR,
                              results_dir=EVALUATION_RESULTS_DIR, reports_dir=REPORTS_DIR,
                              raw_dir=RAW_DATA_DIR):
    """Run only the DC inbound evaluation; never train unrelated PO models."""
    ensure_artifacts(DC_TASK, data_dir, models_dir, results_dir, raw_dir)
    comparison = pd.read_csv(results_dir / f"{DC_TASK}_comparison.csv")
    predictions = pd.read_csv(
        results_dir / f"{DC_TASK}_predictions.csv",
        parse_dates=["forecast_date", "prediction_at"],
    )
    breakdown = pd.read_csv(results_dir / f"{DC_TASK}_breakdown.csv", dtype={"horizon": str})
    slices = pd.read_csv(results_dir / f"{DC_TASK}_slices.csv")
    details = pd.read_csv(results_dir / f"{DC_TASK}_model_details.csv")
    learning_curve = pd.read_csv(results_dir / f"{DC_TASK}_catboost_learning_curve.csv")
    importance = pd.read_csv(results_dir / f"{DC_TASK}_feature_importance.csv")
    components = pd.read_csv(
        results_dir / f"{DC_TASK}_holt_winters_components.csv", parse_dates=["calendar_date"],
    )

    winner = selected_model(comparison)
    fig_dir = reports_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    sample = _dc_sample(predictions, winner)
    sample_pair = dc_charts(sample, breakdown, winner, RULE, fig_dir)
    dc_inbound_comparison_charts(
        predictions, comparison, slices, learning_curve, importance, components, fig_dir,
    )
    path = reports_dir / "dc_inbound_evaluation_report.md"
    write_dc_inbound_report(
        path, comparison, details, slices, f"artifacts/evaluation_results/{DC_TASK}_predictions.csv",
    )
    print(f"DC inbound report: {path}\nFigures: {fig_dir}")
    return path, sample_pair


def write_report(path, summaries, tables, breakdown, sample_pair):
    classifier = tables[CLASSIFIER].loc[tables[CLASSIFIER].selected].iloc[0]
    days = tables["delay_regressor"].loc[tables["delay_regressor"].selected].iloc[0]
    dc = tables[DC_TASK].loc[tables[DC_TASK].selected].iloc[0]
    rule = tables[DC_TASK].loc[tables[DC_TASK].baseline].iloc[0]
    dc_candidates = tables[DC_TASK].loc[tables[DC_TASK].model.isin(["CatBoost", "HoltWinters"])]
    test_leader = dc_candidates.loc[dc_candidates.mae.idxmin()]
    overall_test = breakdown.loc[
        breakdown.model.eq(dc.model)
        & breakdown.stage.eq("all")
        & breakdown.horizon.eq("all")
        & breakdown.population.eq("all")
    ]
    if (len(overall_test) != 1 or "nonzero_rows" not in overall_test
            or overall_test[["rows", "nonzero_rows"]].isna().any().any()):
        raise ValueError("DC inbound breakdown is missing its single overall test summary.")
    overall_test = overall_test.iloc[0]
    test_rows = int(overall_test.rows)
    nonzero_test_rows = int(overall_test.nonzero_rows)
    verdict = ("The rule beat the validation-selected model on test MAE" if rule.mae < dc.mae else
               "The validation-selected model beat the rule on test MAE" if dc.mae < rule.mae else
               "The rule and validation-selected model tied on test MAE")
    details = breakdown.loc[breakdown.model.isin([rule.model, "CatBoost", "HoltWinters"])
                            & ((breakdown.population.eq("all") & breakdown.stage.ne("all")
                                & breakdown.horizon.ne("all"))
                               | (breakdown.stage.eq("all") & breakdown.horizon.eq("all")))]
    dc_summary = (
        f"{verdict}: **{rule.mae:.2f}** for the rule vs **{dc.mae:.2f}** cases per row for {dc.model}. "
        f"Among the two learned candidates, {test_leader.model} had the lower descriptive test MAE "
        f"({test_leader.mae:.2f}); model selection still used validation MAE only. "
        f"Of {test_rows:,} test snapshot rows, {nonzero_test_rows:,} had positive receipts. "
        "Positive predictions on zero-receipt rows count against all-row error. The detailed DC report includes "
        "normal/peak and spike-day interpretations, both model configurations and paired predictions.\n\n"
        + markdown_table(details, ("stage", "horizon", "population", "model", "rows", "mae", "rmse",
                                   "wmape", "total_signed_bias", "r2"), percentages=("wmape",))
        + f"\n\n[DC {sample_pair[0]}, category {sample_pair[1]} over time](figures/dc_forecast_over_time.png)"
        " · [MAE by stage and horizon](figures/dc_mae_by_stage_horizon.png)"
        " · [Zero vs nonzero receipts](figures/dc_zero_vs_nonzero.png)"
        " · [Detailed CatBoost/Holt-Winters report](dc_inbound_evaluation_report.md). "
        "The time series illustrates the test pair with the most posted cases in the 1-day dock slice, "
        "not a model-selection result."
    )
    body = [
        "# InboundIQ ML Lab — final evaluation",
        "These are held-out results on synthetic data, not production performance. "
        "A saved winner is the best candidate by the **validation** criterion, not necessarily "
        "the best row in the **test** table. A negative signed bias means underforecasting.",
        "## Walk through the lifecycle\n\n"
        "1. **Define the decision and target.** Flag a late PO before it arrives; estimate days late, "
        "received cases, and time in transit; plan DC capacity from posted cases by site, date, and category.\n"
        "2. **Generate and validate linked data.** Connect plans, POs, confirmations, shipments, docks, and receipts; "
        "check keys, quantities, and event order. Explore how often days have zero receipts.\n"
        "3. **Make a baseline before learning.** Count each case once at its furthest visible stage. "
        "A more recent dock snapshot can know about a booking that planning could not see.\n"
        "4. **Build features as of prediction.** Use only facts available at order, acknowledgement, dispatch, "
        "or snapshot cutoff. Later receipts supply labels, never today's inputs.\n"
        "5. **Split by time and fit.** Train the four PO tasks with CatBoost only; select the DC inbound "
        "candidate using validation MAE. Keep test rows untouched until scoring.\n"
        "6. **Evaluate like-for-like.** MAE is the average miss; RMSE emphasizes large misses; WMAPE divides "
        "total absolute case error by total actual cases. Inspect residuals and false alarms, not just aggregate scores.\n"
        "7. **Save, reload, and monitor.** Joblib stores the fitted pipeline. Use the prediction CLI below, "
        "then compare future predictions to actuals once those actuals are available.",
        *summaries[:1],
        "[Confusion matrices](figures/delay_classifier_confusion_matrices.png) · "
        "[ROC curves](figures/delay_classifier_roc.png) · [Precision–recall curves](figures/delay_classifier_pr.png). "
        f"At 0.50, the saved classifier missed {classifier.fn:,} late lines and raised {classifier.fp:,} false alerts.",
    ]
    for task, summary in zip(("delay_regressor", "quantity_regressor", "eta_regressor"), summaries[1:4]):
        body += [summary, f"[Actual vs predicted and residuals](figures/{task}_diagnostics.png)"]
    body += [
        summaries[-1], dc_summary,
        "## Limits and next experiments\n\n"
        f"- Order-time delay has little usable signal here: classifier test ROC-AUC is {classifier.roc_auc:.3f} "
        f"and days-late test R² is {days.r2:.3f}. Try choosing a threshold on **validation** by comparing the cost of "
        "missed late lines and unnecessary follow-ups; keep a new test period for confirmation.\n"
        "- DC volume is zero-heavy. Try a two-stage (hurdle) model: first predict whether any receipts post, "
        "then estimate cases given positive volume. Compare against the unchanged rule on the same rows.\n"
        "- The linked orders are synthetic; historical backtest performance is not production evidence. "
        "Revalidate on real operational data before relying on these forecasts.\n"
        "- CatBoost feature importance indicates model reliance, not causality; correlated inputs can share credit.",
        "## Save/reload demo\n\n"
        "Run from the project root after training. This reads saved Joblib pipelines and prints predictions against actuals "
        "without refitting. Load only trusted Joblib files.\n\n"
        "```powershell\npython -m src.models.predict --task delay_classifier --n 5\n"
        "python -m src.models.predict --task dc_inbound_forecaster --n 5\n```",
    ]
    path.write_text("\n\n".join(body) + "\n", encoding="utf-8")


def run_evaluation(data_dir=PROCESSED_DATA_DIR, models_dir=MODELS_DIR,
                   results_dir=EVALUATION_RESULTS_DIR, reports_dir=REPORTS_DIR,
                   raw_dir=RAW_DATA_DIR, dc_inbound_only=False):
    if dc_inbound_only:
        path, _ = run_dc_inbound_evaluation(data_dir, models_dir, results_dir, reports_dir, raw_dir)
        return path

    fig_dir = reports_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    summaries, tables = [], {}
    for task, (label, units) in TASK_LABELS.items():
        ensure_artifacts(task, data_dir, models_dir, results_dir, raw_dir)
        table = pd.read_csv(results_dir / f"{task}_comparison.csv")
        if task != DC_TASK and set(table.model) != {"CatBoost"}:
            raise ValueError(f"{task}: saved results include non-CatBoost models; rerun its trainer.")
        tables[task] = table
        winner = selected_model(table)
        metric = "f1" if task == CLASSIFIER else "mae"
        comparison_chart(table, label, metric, fig_dir / f"{task}_comparison.png")
        importance = pd.read_csv(results_dir / f"{task}_feature_importance.csv")
        tree_scores = table.loc[table.model.isin(importance.model)].sort_values(
            f"validation_{metric}", ascending=metric != "f1",
        )
        tree = winner if winner in set(importance.model) else tree_scores.model.iloc[0]
        importance_chart(importance.loc[importance.model.eq(tree)], f"{label} — {tree}",
                         fig_dir / f"{task}_importance.png")
        summaries.append(task_summary(task, table, winner))

        with threadpool_limits(limits=THREADS):
            saved, _, sample = predict_examples(task, data_dir, models_dir)
        if saved != winner:
            raise ValueError(f"{task}: saved model and comparison CSV disagree; retrain the task.")
        if task == CLASSIFIER:
            classifier_charts(pd.read_csv(results_dir / f"{task}_test_scores.csv"), winner, fig_dir)
        elif task == DC_TASK:
            dc = pd.read_csv(results_dir / f"{task}_breakdown.csv", dtype={"horizon": str})
            sample_pair = dc_charts(sample, dc, winner, RULE, fig_dir)
        else:
            regression_chart(sample, f"{label} — {winner}", units, fig_dir / f"{task}_diagnostics.png")

    path = reports_dir / "final_evaluation_report.md"
    _, sample_pair = run_dc_inbound_evaluation(
        data_dir, models_dir, results_dir, reports_dir, raw_dir,
    )
    write_report(path, summaries, tables, dc, sample_pair)
    print(f"Report: {path}\nFigures: {fig_dir}")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag, default in (("data-dir", PROCESSED_DATA_DIR), ("models-dir", MODELS_DIR),
                          ("results-dir", EVALUATION_RESULTS_DIR), ("reports-dir", REPORTS_DIR),
                          ("raw-dir", RAW_DATA_DIR)):
        parser.add_argument(f"--{flag}", type=Path, default=default)
    parser.add_argument(
        "--dc-inbound-only",
        action="store_true",
        help="Evaluate only CatBoost/Holt-Winters inbound forecasts; do not require or train PO models.",
    )
    try:
        run_evaluation(**vars(parser.parse_args()))
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\nPrepare Phase 5 data before running evaluation.\n")


if __name__ == "__main__":
    main()

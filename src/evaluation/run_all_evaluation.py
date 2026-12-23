"""Build the Phase 8 report from trusted saved models and held-out results."""

import argparse
from pathlib import Path

import pandas as pd
from threadpoolctl import threadpool_limits

from src.evaluation.model_comparison import markdown_table, selected_model
from src.models.dc_inbound_forecast import ARTIFACT as DC_TASK, RULE, train_dc
from src.models.po_training import THREADS, train_and_save
from src.models.predict import predict_examples
from src.utils.config import EVALUATION_RESULTS_DIR, MODELS_DIR, PROCESSED_DATA_DIR, REPORTS_DIR
from src.visualization.charts import (
    classifier_charts, comparison_chart, dc_charts, importance_chart, regression_chart,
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
        suffixes.append("breakdown")
    return [f"{task}_{suffix}.csv" for suffix in suffixes]


def ensure_artifacts(task, data_dir, models_dir, results_dir):
    paths = [models_dir / f"{task}.joblib", *(results_dir / filename for filename in required_results(task))]
    missing = [path.name for path in paths if not path.is_file()]
    if not missing:
        return
    print(f"Training {task}: missing {', '.join(missing)}")
    if task == DC_TASK:
        train_dc(data_dir, models_dir, results_dir)
    else:
        train_and_save(task, data_dir, models_dir, results_dir)


def task_summary(task, table, winner):
    if task == CLASSIFIER:
        columns = ("model", "validation_f1", "accuracy", "precision", "recall", "f1",
                   "roc_auc", "pr_auc", "tn", "fp", "fn", "tp")
        criterion = "highest validation F1 at the fixed 0.50 threshold"
    else:
        columns = ("model", "validation_mae", "mae", "rmse", "r2")
        criterion = "lowest validation MAE among trainable candidates"
        if "wmape" in table:
            columns += ("wmape", "total_signed_bias" if task == DC_TASK else "bias")
    chosen = table.loc[table.selected].iloc[0]
    base = table.loc[table.baseline].iloc[0]
    metric = "f1" if task == CLASSIFIER else "mae"
    delta = chosen[metric] - base[metric]
    return (
        f"## {TASK_LABELS[task][0]}\n\n"
        f"**Saved model: {winner}** ({criterion}). "
        f"Test {metric.upper()} difference vs {base.model}: {delta:+.4f}.\n\n"
        + markdown_table(table, columns, percentages=("wmape",))
        + f"\n\n[Comparison chart](figures/{task}_comparison.png) · "
        + f"[Tree feature importance](figures/{task}_importance.png)"
    )


def write_report(path, summaries, tables, breakdown, sample_pair):
    classifier = tables[CLASSIFIER].loc[tables[CLASSIFIER].selected].iloc[0]
    days = tables["delay_regressor"].loc[tables["delay_regressor"].selected].iloc[0]
    dc = tables[DC_TASK].loc[tables[DC_TASK].selected].iloc[0]
    rule = tables[DC_TASK].loc[tables[DC_TASK].baseline].iloc[0]
    verdict = ("The rule beat the selected ML model on test MAE" if rule.mae < dc.mae else
               "The selected ML model beat the rule on test MAE" if dc.mae < rule.mae else
               "The rule and selected ML model tied on test MAE")
    details = breakdown.loc[breakdown.model.isin([rule.model, dc.model])
                            & ((breakdown.population.eq("all") & breakdown.stage.ne("all")
                                & breakdown.horizon.ne("all"))
                               | (breakdown.stage.eq("all") & breakdown.horizon.eq("all")))]
    dc_summary = (
        f"{verdict}: **{rule.mae:.2f}** for the rule vs **{dc.mae:.2f}** cases per row for {dc.model}. "
        f"Of {dc.rows:,} test snapshot rows, {dc.nonzero_rows:,} had positive receipts"
        + f". On zero-receipt rows, the rule predicted {rule.predicted_on_zero_rows:,.0f} cases "
        f"and {dc.model} predicted {dc.predicted_on_zero_rows:,.0f}. "
        "Positive predictions there count against all-row error. Each stage/horizon slice scores an "
        "outcome once; the overall scores pool several snapshots of each outcome.\n\n"
        + markdown_table(details, ("stage", "horizon", "population", "model", "rows", "mae", "rmse",
                                   "wmape", "total_signed_bias", "r2"), percentages=("wmape",))
        + f"\n\n[DC {sample_pair[0]}, category {sample_pair[1]} over time](figures/dc_forecast_over_time.png)"
        " · [MAE by stage and horizon](figures/dc_mae_by_stage_horizon.png)"
        " · [Zero vs nonzero receipts](figures/dc_zero_vs_nonzero.png). The time series illustrates the test pair "
        "with the most posted cases in the 1-day dock slice, not a model-selection result."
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
        "5. **Split by time and fit.** Train preprocessing and model parameters on the oldest period; "
        "use validation F1 for the classifier and validation MAE for regressors; keep test untouched until scoring.\n"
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
        "- The test window has only a few snapshot target dates, and the linked orders are synthetic. "
        "Extend the snapshot window, backtest several periods, and revalidate on real operational data before relying on it.\n"
        "- Permutation importance uses validation data and is not causal; correlated inputs can share credit. "
        "When the selected pipeline is linear, the chart uses the best validation-scoring tree candidate instead.",
        "## Save/reload demo\n\n"
        "Run from the project root after training. This reads saved Joblib pipelines and prints predictions against actuals "
        "without refitting. Load only trusted Joblib files.\n\n"
        "```powershell\npython -m src.models.predict --task delay_classifier --n 5\n"
        "python -m src.models.predict --task dc_inbound_forecaster --n 5\n```",
    ]
    path.write_text("\n\n".join(body) + "\n", encoding="utf-8")


def run_evaluation(data_dir=PROCESSED_DATA_DIR, models_dir=MODELS_DIR,
                   results_dir=EVALUATION_RESULTS_DIR, reports_dir=REPORTS_DIR):
    fig_dir = reports_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    summaries, tables = [], {}
    for task, (label, units) in TASK_LABELS.items():
        ensure_artifacts(task, data_dir, models_dir, results_dir)
        table = pd.read_csv(results_dir / f"{task}_comparison.csv")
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
    write_report(path, summaries, tables, dc, sample_pair)
    print(f"Report: {path}\nFigures: {fig_dir}")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag, default in (("data-dir", PROCESSED_DATA_DIR), ("models-dir", MODELS_DIR),
                          ("results-dir", EVALUATION_RESULTS_DIR), ("reports-dir", REPORTS_DIR)):
        parser.add_argument(f"--{flag}", type=Path, default=default)
    try:
        run_evaluation(**vars(parser.parse_args()))
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\nPrepare Phase 5 data before running evaluation.\n")


if __name__ == "__main__":
    main()

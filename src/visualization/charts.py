"""Headless charts for the lab's held-out evaluation."""
import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator
import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve

from src.forecasting.ledger import STAGES

RULE = "#5c6874"
ML = "#126c91"
ACTUAL = "#263525"


def save(fig, path):
    try:
        fig.savefig(path, dpi=140, bbox_inches="tight")
    finally:
        plt.close(fig)


def comparison_chart(table, title, metric, path):
    ordered = table.sort_values(metric, ascending=metric != "f1", na_position="last")
    fig, ax = plt.subplots(figsize=(8, 3.4), layout="constrained")
    colors = [ML if row.selected else RULE if row.baseline else "#a9b8c6"
              for row in ordered.itertuples()]
    bars = ax.barh(ordered.model, ordered[metric], color=colors)
    ax.invert_yaxis()
    ax.margins(x=.17)
    ax.bar_label(bars, fmt="%.3f" if metric == "f1" else "%.2f", padding=4)
    ax.set(xlabel="Test F1 (higher is better)" if metric == "f1" else "Test MAE (lower is better)",
           title=f"{title} — held-out comparison")
    save(fig, path)


def classifier_charts(scores, selected, fig_dir):
    groups = list(scores.groupby("model", sort=False))
    fig, axes = plt.subplots(1, len(groups), figsize=(3 * len(groups), 3.8),
                             squeeze=False, layout="constrained")
    matrices = [confusion_matrix(rows.actual, rows.probability_late.ge(.5), labels=[0, 1])
                for _, rows in groups]
    scale = max(matrix.max() for matrix in matrices)
    for ax, (name, _), matrix in zip(axes[0], groups, matrices):
        ax.imshow(matrix, cmap="Blues", vmin=0, vmax=scale)
        for (i, j), count in np.ndenumerate(matrix):
            ax.text(j, i, str(count), ha="center", va="center",
                    color="white" if count > scale / 2 else "black")
        ax.set(title=name + (" (selected)" if name == selected else ""), xlabel="Predicted", ylabel="Actual",
               xticks=[0, 1], yticks=[0, 1], xticklabels=["On time", "Late"], yticklabels=["On time", "Late"])
    fig.suptitle("Delay classifiers — test confusion matrices at threshold 0.50")
    save(fig, fig_dir / "delay_classifier_confusion_matrices.png")

    for kind in ("roc", "pr"):
        fig, ax = plt.subplots(figsize=(6.5, 5), layout="constrained")
        reference = groups[0][1].actual.mean()
        if kind == "roc":
            ax.plot([0, 1], [0, 1], "--", color=RULE, label="Chance")
            ax.set(xlabel="False-positive rate", ylabel="True-positive rate", title="Delay classifiers — test ROC curves")
        else:
            ax.axhline(reference, linestyle="--", color=RULE, label="Test late rate")
            ax.set(xlabel="Recall", ylabel="Precision", title="Delay classifiers — test precision–recall")
        for name, rows in groups:
            if rows.actual.nunique() < 2:
                continue
            if kind == "roc":
                x, y, _ = roc_curve(rows.actual, rows.probability_late)
            else:
                y, x, _ = precision_recall_curve(rows.actual, rows.probability_late)
            ax.plot(x, y, label=name, linewidth=2.3 if name == selected else 1.25)
        ax.set(xlim=(0, 1), ylim=(0, 1.02))
        ax.legend(loc="best", fontsize=8)
        save(fig, fig_dir / f"delay_classifier_{kind}.png")


def regression_chart(sample, title, units, path):
    fig, (scatter, residuals) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    limit = max(sample.actual.max(), sample.predicted.max(), 1)
    scatter.scatter(sample.actual, sample.predicted, alpha=.24, s=12, color=ML)
    scatter.plot([0, limit], [0, limit], "--", color=RULE)
    scatter.set(xlabel=f"Actual ({units})", ylabel=f"Predicted ({units})", title="Actual vs predicted")
    residuals.scatter(sample.predicted, sample.predicted - sample.actual, alpha=.24, s=12, color=ML)
    residuals.axhline(0, linestyle="--", color=RULE)
    residuals.set(xlabel=f"Predicted ({units})", ylabel=f"Predicted − actual ({units})", title="Residuals")
    fig.suptitle(title)
    save(fig, path)


def importance_chart(rows, title, path):
    rows = rows.nlargest(8, "importance_mean").sort_values("importance_mean")
    score = "F1" if rows.validation_metric.iloc[0] == "f1" else "negative MAE"
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    ax.barh(rows.feature, rows.importance_mean, color=ML)
    ax.axvline(0, color=RULE, linewidth=1)
    ax.set(xlabel=f"Mean drop in validation {score} after shuffling", title=title)
    save(fig, path)


def dc_charts(sample, breakdown, winner, rule, fig_dir):
    dock = sample.loc[sample.stage.eq("dock") & sample.forecast_horizon.eq(1)]
    totals = dock.groupby(["dc_id", "category_id"]).actual.sum()
    dc_id, category = totals.idxmax()
    series = dock.loc[dock.dc_id.eq(dc_id) & dock.category_id.eq(category)].sort_values("forecast_date")

    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    dates = mdates.date2num(series.forecast_date.to_numpy(dtype="datetime64[D]"))
    for col, label, color in (("actual", "Actual", ACTUAL), ("rule_baseline", rule, RULE),
                              ("predicted", winner, ML)):
        ax.plot(dates, series[col], "o-", label=label, color=color)
    ax.xaxis.set_major_locator(FixedLocator(dates) if len(dates) <= 6 else mdates.AutoDateLocator(maxticks=6))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.set(title=f"DC {dc_id}, category {category} — 1-day dock snapshots", ylabel="Posted cases")
    ax.legend()
    save(fig, fig_dir / "dc_forecast_over_time.png")

    horizons = sorted(sample.forecast_horizon.unique())
    matrix_rows = breakdown.loc[breakdown.population.eq("all") & breakdown.stage.ne("all")
                                & breakdown.horizon.ne("all")]
    matrices = [matrix_rows.loc[matrix_rows.model.eq(model)]
                .pivot(index="stage", columns="horizon", values="mae")
                .reindex(index=STAGES, columns=list(map(str, horizons))).to_numpy()
                for model in (rule, winner)]
    largest = np.nanmax(matrices)
    fig, axes = plt.subplots(1, 2, figsize=(8, 4), layout="constrained")
    for ax, data, name in zip(axes, matrices, (rule, winner)):
        ax.imshow(data, cmap="Blues", vmin=0, vmax=largest, aspect="auto")
        for (i, j), value in np.ndenumerate(data):
            ax.text(j, i, f"{value:.1f}", ha="center", va="center",
                    color="white" if value > largest / 2 else "black")
        ax.set(title=name, xticks=range(len(horizons)), xticklabels=[f"{h} day" for h in horizons],
               yticks=range(len(STAGES)), yticklabels=STAGES)
    fig.suptitle("Held-out MAE (cases per row) by stage and horizon")
    save(fig, fig_dir / "dc_mae_by_stage_horizon.png")

    fig, ax = plt.subplots(figsize=(7.5, 4), layout="constrained")
    for i, (column, label, color) in enumerate((("rule_baseline", rule, RULE), ("predicted", winner, ML))):
        labels, values = [], []
        for mask, population in ((sample.actual.eq(0), "Zero receipts"), (sample.actual.gt(0), "Nonzero receipts")):
            labels.append(f"{population}\n(n={mask.sum():,})")
            values.append((sample.loc[mask, column] - sample.loc[mask, "actual"]).abs().mean())
        bars = ax.bar(np.arange(2) + (i - .5) * .34, values, .34, label=label, color=color)
        ax.bar_label(bars, fmt="%.1f", padding=3)
    ax.set(xticks=[0, 1], xticklabels=labels, ylabel="MAE (cases per snapshot row)",
           title="DC held-out errors on zero vs nonzero receipts")
    ax.margins(y=.16)
    ax.legend()
    save(fig, fig_dir / "dc_zero_vs_nonzero.png")
    return dc_id, category

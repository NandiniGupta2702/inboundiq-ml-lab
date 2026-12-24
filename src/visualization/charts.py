"""Headless charts for the lab's held-out evaluation."""
import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator
import numpy as np
import pandas as pd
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
    chart_title = "held-out comparison" if len(ordered) > 1 else "held-out score"
    ax.set(xlabel="Test F1 (higher is better)" if metric == "f1" else "Test MAE (lower is better)",
           title=f"{title} — {chart_title}")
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


def dc_inbound_comparison_charts(predictions, comparisons, slices, learning_curve, importance, components, fig_dir):
    """Render paired CatBoost/Holt-Winters diagnostics on identical held-out rows."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    test = predictions.loc[predictions.split.eq("test")].copy()
    dock = test.loc[test.stage.eq("dock")]
    if test.empty or dock.empty:
        raise ValueError("DC inbound comparison charts need held-out dock-stage predictions.")

    labels = ["CatBoost", "HoltWinters", "RuleBaseline"]
    colors = {"CatBoost": ML, "HoltWinters": "#dc8b2f", "RuleBaseline": RULE}
    metrics = (
        ("mae", "MAE (cases)"),
        ("rmse", "RMSE (cases)"),
        ("wmape", "WMAPE (%)"),
        ("bias", "Mean signed bias (cases)"),
    )
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    for ax, (metric, label) in zip(axes.flat, metrics):
        values = comparisons.set_index("model")[metric].reindex(labels)
        if metric == "wmape":
            values = values * 100
        bars = ax.bar(labels, values, color=[colors[name] for name in labels])
        ax.bar_label(bars, fmt="%.2f", padding=3)
        if metric == "bias":
            ax.axhline(0, color=RULE, linewidth=1)
        ax.set(title=label, ylabel=label)
        ax.tick_params(axis="x", rotation=12)
    fig.suptitle("DC inbound held-out test performance")
    save(fig, fig_dir / "dc_model_metrics.png")

    timed = comparisons.loc[comparisons.model.isin(("CatBoost", "HoltWinters"))].set_index("model")
    fig, ax = plt.subplots(figsize=(6, 3.8), layout="constrained")
    bars = ax.bar(
        ["CatBoost", "Holt-Winters"],
        [timed.loc["CatBoost", "training_time_seconds"], timed.loc["HoltWinters", "training_time_seconds"]],
        color=[colors["CatBoost"], colors["HoltWinters"]],
    )
    ax.bar_label(bars, fmt="%.2f s", padding=3)
    ax.set(ylabel="Fit time (seconds)", title="Training and rolling-origin fit time")
    ax.text(
        .01, -.28,
        "CatBoost: one supervised fit. Holt-Winters: saved series fits plus validation/test refits.",
        transform=ax.transAxes, fontsize=8,
    )
    save(fig, fig_dir / "dc_model_training_time.png")

    errors = dock[["catboost_error", "holt_winters_error"]].dropna()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    axes[0].hist(errors.catboost_error, bins=30, alpha=.68, label="CatBoost", color=colors["CatBoost"])
    axes[0].hist(errors.holt_winters_error, bins=30, alpha=.58, label="Holt-Winters",
                 color=colors["HoltWinters"])
    axes[0].axvline(0, linestyle="--", color=RULE)
    axes[0].set(xlabel="Prediction − actual (cases)", ylabel="Rows", title="Signed error distribution")
    axes[0].legend()
    axes[1].boxplot(
        [errors.catboost_error.abs(), errors.holt_winters_error.abs()],
        tick_labels=["CatBoost", "Holt-Winters"],
        showfliers=False,
    )
    axes[1].set(ylabel="Absolute error (cases)", title="Absolute error distribution")
    save(fig, fig_dir / "dc_error_distributions.png")

    horizon_rows = dock.loc[dock.forecast_horizon.eq(1)]
    totals = horizon_rows.groupby(["dc_id", "category_id"]).actual_cases.sum()
    if totals.empty:
        raise ValueError("No one-day dock-stage test rows are available for the time-series chart.")
    dc_id, category_id = totals.idxmax()
    series = horizon_rows.loc[
        horizon_rows.dc_id.eq(dc_id) & horizon_rows.category_id.eq(category_id)
    ].sort_values("forecast_date")
    fig, ax = plt.subplots(figsize=(10, 4.5), layout="constrained")
    x = pd.to_datetime(series.forecast_date)
    for column, label, color in (
        ("actual_cases", "Actual", ACTUAL),
        ("rule_based_forecast", "Rule baseline", RULE),
        ("catboost_prediction", "CatBoost", colors["CatBoost"]),
        ("holt_winters_prediction", "Holt-Winters", colors["HoltWinters"]),
    ):
        ax.plot(x, series[column], "o-", label=label, color=color)
    ax.set(title=f"Test forecasts — DC {dc_id}, category {category_id}, dock T-1",
           xlabel="Target date", ylabel="Received cases")
    ax.legend()
    save(fig, fig_dir / "dc_models_actual_vs_predicted.png")

    def grouped_mae(group_column):
        group_rows = []
        for key, group in dock.groupby(group_column, sort=True):
            for model, column in (
                ("CatBoost", "catboost_absolute_error"),
                ("HoltWinters", "holt_winters_absolute_error"),
            ):
                group_rows.append({"group": str(key), "model": model, "mae": group[column].mean()})
        return pd.DataFrame(group_rows)

    by_dc, by_category = grouped_mae("dc_id"), grouped_mae("category_id")
    by_horizon = []
    for horizon, group in dock.groupby("forecast_horizon", sort=True):
        for model, column in (
            ("CatBoost", "catboost_absolute_error"),
            ("HoltWinters", "holt_winters_absolute_error"),
        ):
            by_horizon.append({"group": f"T-{horizon}", "model": model, "mae": group[column].mean()})
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), layout="constrained")
    for ax, data, title in (
        (axes[0], by_dc, "By DC"),
        (axes[1], by_category, "By category"),
        (axes[2], pd.DataFrame(by_horizon), "By horizon"),
    ):
        wide = data.pivot(index="group", columns="model", values="mae").reindex(columns=["CatBoost", "HoltWinters"])
        wide.plot.bar(ax=ax, color=[colors["CatBoost"], colors["HoltWinters"]], rot=35, legend=False)
        ax.set(title=title, ylabel="MAE (cases)", xlabel="")
    axes[0].legend(title="Model", fontsize=8)
    fig.suptitle("Dock-stage test MAE by DC, category and horizon")
    save(fig, fig_dir / "dc_accuracy_by_segment.png")

    seasonal_data = slices.loc[
        slices.split.eq("test") & slices.group_type.isin(("season", "volume_regime"))
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained")
    for ax, group_type, title in (
        (axes[0], "season", "Normal vs peak months"),
        (axes[1], "volume_regime", "Sudden-spike vs other days"),
    ):
        group_column = "season_period" if group_type == "season" else "volume_regime"
        selected = seasonal_data.loc[
            seasonal_data.group_type.eq(group_type) & seasonal_data.forecast_horizon.eq(1)
        ]
        wide = selected.pivot(index=group_column, columns="model", values="mae")
        wide = wide.reindex(columns=["CatBoost", "HoltWinters"])
        wide.plot.bar(ax=ax, color=[colors["CatBoost"], colors["HoltWinters"]], rot=15)
        ax.set(title=title, ylabel="MAE (cases)", xlabel="")
    fig.suptitle("One-day dock test errors by operating regime")
    save(fig, fig_dir / "dc_accuracy_by_season_and_spike.png")

    if not learning_curve.empty:
        fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
        ax.plot(learning_curve.iteration, learning_curve.learn_metric, label="Training", color=ML)
        ax.plot(learning_curve.iteration, learning_curve.validation_metric, label="Validation", color="#dc8b2f")
        ax.set(xlabel="Boosting iteration", ylabel=learning_curve.metric_name.iloc[0],
               title="CatBoost training and validation learning curve")
        ax.legend()
        save(fig, fig_dir / "dc_catboost_learning_curve.png")

    if not importance.empty:
        selected = importance.nlargest(15, "importance_mean").sort_values("importance_mean")
        fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
        ax.barh(selected.feature, selected.importance_mean, color=ML)
        ax.set(xlabel="CatBoost feature importance", title="CatBoost — top input features")
        save(fig, fig_dir / "dc_catboost_feature_importance.png")

    if not components.empty:
        components = components.sort_values("calendar_date")
        fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True, layout="constrained")
        axes[0].plot(components.calendar_date, components.actual_cases, label="Actual", color=ACTUAL, alpha=.7)
        axes[0].plot(components.calendar_date, components.level, label="Estimated level", color=ML)
        axes[0].set(ylabel="Cases", title="Holt-Winters level")
        axes[0].legend()
        axes[1].plot(components.calendar_date, components.trend, color="#dc8b2f")
        axes[1].set(ylabel="Trend", title="Damped trend component")
        axes[2].plot(components.calendar_date, components.seasonal, color="#7652a8")
        axes[2].axhline(0, color=RULE, linewidth=1)
        axes[2].set(ylabel="Seasonal effect", xlabel="Date", title="Weekly seasonal component")
        fig.suptitle(
            f"Holt-Winters components — DC {components.dc_id.iloc[0]}, "
            f"category {components.category_id.iloc[0]} (training history only)",
        )
        save(fig, fig_dir / "dc_holt_winters_components.png")

    return int(dc_id), int(category_id)

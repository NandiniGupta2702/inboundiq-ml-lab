"""Build the rule baseline, score closed days, and write six derived CSVs."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_generation.generate_data import DAY, HISTORY_END
from src.forecasting.ledger import BUCKETS, KEYS, STAGES, build_ledger
from src.forecasting.operations import capacity_outputs
from src.utils.config import PROCESSED_DATA_DIR, RAW_DATA_DIR
from src.validation.schema import SOURCE_SCHEMAS

HORIZONS = (1, 7)
START = pd.Timestamp("2023-01-01")
END = HISTORY_END - DAY
VOLUME = [f"{bucket}_cases" for bucket in BUCKETS]
ESTIMATES = [f"{bucket}_estimate_cases" for bucket in BUCKETS]


def schedule(start, end):
    """Sample monthly dates for multi-year backtests and weekly dates for short custom runs."""
    start, end = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()
    if start > end:
        raise ValueError("Forecast schedule start must not be after its end.")
    if (end - start).days >= 365:
        month_starts = pd.date_range(start=start.to_period("M").start_time,
                                     end=end.to_period("M").start_time, freq="MS")
        targets = month_starts + pd.Timedelta(days=14)
        targets = targets[(targets >= start) & (targets <= end)]
    else:
        targets = pd.date_range(start, end, freq="7D")
    if targets.empty:
        raise ValueError("Forecast schedule contains no target dates.")
    rows = sorted((target - lag * DAY + pd.Timedelta(hours=18), lag, STAGES.index(stage), target, stage)
                  for target, lag, stage in product(targets, HORIZONS, STAGES))
    snapshots = pd.DataFrame(rows, columns=["forecast_created_at", "forecast_horizon", "_order", "forecast_date", "stage"])
    snapshots.insert(0, "snapshot_id", range(1, len(snapshots) + 1))
    return snapshots.drop(columns="_order")


def aggregate(ledger, history, grid, target):
    due = ledger.loc[ledger.forecast_date.eq(target)]
    result = grid.join(history[["run_rate", "history_available_at"]])
    for bucket, cases, estimates in zip(BUCKETS, VOLUME, ESTIMATES):
        totals = due.loc[due.bucket.eq(bucket)].groupby(KEYS)[["cases", "expected_cases"]].sum()
        result = result.join(totals.rename(columns={"cases": cases, "expected_cases": estimates}))
    result = result.join(due.groupby(KEYS).latest_source_at.max())
    result["latest_source_at"] = result[["latest_source_at", "history_available_at"]].max(axis=1)
    result = result.drop(columns="history_available_at")
    result[VOLUME] = result[VOLUME].astype("Int64").fillna(0)
    columns = [*ESTIMATES, "run_rate"]
    result[columns] = result[columns].astype(float).fillna(0)
    # Stabilize fractional case sums before CSV replay and downstream bias feedback.
    result[ESTIMATES] = result[ESTIMATES].round(8)
    result["raw_forecast_cases"] = result[ESTIMATES].sum(axis=1).round(8)
    result["confirmed_percentage"] = (
        (result.acknowledged_estimate_cases + result.shipped_estimate_cases)
        / result.raw_forecast_cases.replace(0, np.nan)
    ).fillna(0).clip(0, 1)
    return result


def adjust_for_bias(frame, past):
    frame = frame.join(past, how="left")
    eligible = frame.count_scored.ge(4) & frame.actual_sum.gt(0) & frame.raw_sum.gt(0)
    factor = (frame.actual_sum.astype(float) / frame.raw_sum.astype(float)).where(eligible, 1).clip(.75, 1.25)
    frame["forecast_cases"] = frame.raw_forecast_cases * factor
    # Half-case forecasts remain useful while keeping residuals exactly comparable after CSV parsing.
    frame["forecast_cases"] = (frame.forecast_cases * 2).round() / 2
    frame["bias_adjustment_cases"] = frame.forecast_cases - frame.raw_forecast_cases
    frame["feedback_available_at"] = frame.feedback_available_at.where(eligible)
    frame["bias_adjustment_cases"] = frame.bias_adjustment_cases.round(8)
    frame["forecast_cases"] = frame.forecast_cases.round(8)
    return frame.drop(columns=["count_scored", "actual_sum", "raw_sum"])


def score(frame, actuals, target, history_end):
    if target >= history_end:
        return None
    outcomes = frame[["forecast_id", "raw_forecast_cases", "forecast_cases"]].join(actuals, how="left")
    outcomes["actual_cases"] = outcomes.actual_cases.fillna(0).astype(int)
    outcomes["evaluated_at"] = outcomes.last_posted_at.clip(lower=target + DAY).fillna(target + DAY)
    if outcomes.evaluated_at.gt(history_end).any():
        return None
    outcomes["bias"] = outcomes.forecast_cases - outcomes.actual_cases
    outcomes["mad"] = outcomes.bias.abs()
    outcomes["mape"] = outcomes.mad / outcomes.actual_cases.replace(0, np.nan)
    # One row is a group of one; run-level WMAPE uses totals, not the average of this column.
    outcomes["wmape"] = outcomes.mape
    return outcomes.drop(columns="last_posted_at")


def available_feedback(queue, cutoff):
    eligible = [part.loc[part.evaluated_at.lt(cutoff)] for part in queue]
    columns = ["count_scored", "actual_sum", "raw_sum", "feedback_available_at"]
    if not eligible:
        return pd.DataFrame(columns=columns, index=pd.MultiIndex.from_arrays([[], []], names=KEYS)).astype(
            {"feedback_available_at": "datetime64[ns]"},
        )
    return pd.concat(eligible).groupby(KEYS).agg(
        count_scored=("actual_cases", "size"), actual_sum=("actual_cases", "sum"),
        raw_sum=("raw_forecast_cases", "sum"), feedback_available_at=("evaluated_at", "max"),
    )


def build_forecasts(tables, start=START, end=END, history_end=HISTORY_END):
    snapshots = schedule(start, end)
    lines = tables["purchase_order_lines"].merge(tables["purchase_orders"], on="po_id").merge(
        tables["suppliers"][["supplier_id", "supplier_country"]], on="supplier_id",
    )
    receipts = tables["goods_receipts"].merge(lines[["po_line_id", "category_id"]], on="po_line_id")
    actual = receipts.groupby(["receipt_date", *KEYS]).agg(actual_cases=("grn_qty", "sum"),
                                                            last_posted_at=("posted_at", "max"))
    grid = pd.DataFrame(index=pd.MultiIndex.from_product(
        [tables["distribution_centres"].dc_id, tables["categories"].category_id], names=KEYS,
    ))
    calendar = tables["fiscal_calendar"]
    holidays = set(calendar.loc[calendar.holiday_flag, "calendar_date"])
    feedback = {(stage, lag): [] for stage, lag in product(STAGES, HORIZONS)}
    forecasts, accuracy = [], []
    empty_actual = actual.iloc[:0].droplevel("receipt_date")
    next_id = 1

    for snapshot in snapshots.itertuples(index=False):
        cutoff, target, lag, stage = (snapshot.forecast_created_at, snapshot.forecast_date,
                                      snapshot.forecast_horizon, snapshot.stage)
        ledger, history = build_ledger(tables, lines, receipts, cutoff, stage, holidays)
        frame = aggregate(ledger, history, grid, target)
        queue = feedback[stage, lag]
        frame = adjust_for_bias(frame, available_feedback(queue, cutoff))
        frame.insert(0, "forecast_id", range(next_id, next_id + len(frame)))
        next_id += len(frame)
        frame = frame.assign(snapshot_id=snapshot.snapshot_id, forecast_date=target,
                             forecast_created_at=cutoff, forecast_horizon=lag)
        forecasts.append(frame.reset_index())
        daily_actual = actual.xs(target) if target in actual.index.levels[0] else empty_actual
        outcomes = score(frame, daily_actual, target, history_end)
        if outcomes is not None:
            queue.append(outcomes)
            accuracy.append(outcomes.drop(columns="raw_forecast_cases").assign(
                forecast_date=target, lag_days=lag,
            ).reset_index())
    forecasts = pd.concat(forecasts, ignore_index=True)
    accuracy_columns = [*KEYS, "forecast_id", "forecast_cases", "actual_cases", "evaluated_at",
                        "bias", "mad", "mape", "wmape", "forecast_date", "lag_days"]
    accuracy = pd.concat(accuracy, ignore_index=True) if accuracy else pd.DataFrame(columns=accuracy_columns)
    accuracy.insert(0, "accuracy_id", range(1, len(accuracy) + 1))
    breaches, categories, recommendations = capacity_outputs(tables, snapshots, forecasts)
    return dict(forecast_snapshots=snapshots, inbound_forecasts=forecasts, capacity_breaches=breaches,
                breach_categories=categories, ai_recommendations=recommendations, forecast_accuracy=accuracy)


def accuracy_summary(outputs):
    """Use one comparable snapshot per DC/date/category/lag: dock, not all four stages."""
    dock = outputs["forecast_snapshots"].query("stage == 'dock'").snapshot_id
    ids = outputs["inbound_forecasts"].loc[lambda frame: frame.snapshot_id.isin(dock), "forecast_id"]
    accuracy = outputs["forecast_accuracy"].loc[lambda frame: frame.forecast_id.isin(ids)]
    summary = accuracy.groupby("lag_days").agg(
        rows=("bias", "size"), mape_rows=("mape", "count"), mape=("mape", "mean"), mad=("mad", "mean"),
        total_absolute_error=("mad", "sum"), actual_cases=("actual_cases", "sum"),
        total_bias=("bias", "sum"), bias=("bias", "mean"),
    )
    summary["wmape"] = summary.total_absolute_error / summary.actual_cases.replace(0, np.nan)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=RAW_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=PROCESSED_DATA_DIR)
    args = parser.parse_args()
    # Reuse source parsing and report malformed inputs before attempting the forecast.
    from src.validation.validate_data import Report, load_tables

    report = Report()
    tables = load_tables(args.raw_dir, report, SOURCE_SCHEMAS)
    if report.failures:
        for check in report.checks:
            if check.status == "FAIL":
                print(f"FAIL: {check.name}: {check.detail}")
        return 1
    outputs = build_forecasts(tables)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in outputs.items():
        frame.to_csv(args.output_dir / f"{name}.csv", index=False)
        print(f"{name}: {len(frame):,} rows")
    print("Dock-stage accuracy (same target dates; bias = forecast - actual):")
    print(accuracy_summary(outputs)[["rows", "mape_rows", "mape", "wmape", "mad", "bias", "total_bias"]].to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

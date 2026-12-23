"""Export chronological, labeled feature datasets without training any models."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.data_generation.generate_data import HISTORY_END
from src.forecasting.baseline import ESTIMATES, VOLUME
from src.preprocessing.clean_data import load_inputs
from src.utils.config import PROCESSED_DATA_DIR, RAW_DATA_DIR

SPLITS = ("train", "validation", "test")
TIMES = ("cohort_date", "prediction_at", "features_available_at", "label_available_at")
SUPPLIER = ("on_time_percentage", "fill_rate", "asn_percentage")
PO_FEATURES = ("ordered_cases", "planned_lead_days", "due_weekday", "supplier_id", "supplier_country",
               "planner_id", "dc_id", "category_id", "sku_id", *SUPPLIER)
CONFIRMATION = ("acknowledged_quantity", "acknowledged_ratio", "confirmed_ship_lead_days")
DISPATCH = ("shipped_cases", "distance_km", "carrier_id", "carrier_type", "dispatch_lead_days", "eta_transit_days")
FISCAL = ("fiscal_week", "fiscal_period", "day_of_week", "holiday_flag")
CONFIDENCE = tuple(f"{part}_confidence" for part in ("ordered", "acknowledged", "planned"))
CAPACITY = ("facility_capacity", "available_doors", "chamber_capacity")
HISTORY_FEATURES = (
    "actual_cases_lag_1d", "actual_cases_lag_7d", "actual_cases_lag_14d",
    "actual_cases_rolling_mean_7d", "actual_cases_rolling_mean_28d",
    "actual_cases_same_weekday",
)
DC_FEATURES = ("dc_id", "category_id", "stage", "forecast_horizon", *VOLUME, *ESTIMATES, *CONFIDENCE,
               "raw_forecast_cases", "bias_adjustment_cases", "forecast_cases", "confirmed_percentage",
               "run_rate", *FISCAL, "ly_received_cases", *HISTORY_FEATURES, *CAPACITY)


@dataclass(frozen=True)
class Task:
    keys: tuple[str, ...]
    group: str
    target: str
    features: tuple[str, ...]

    @property
    def columns(self):
        return list(dict.fromkeys((*self.keys, self.group, *TIMES, "split", *self.features, self.target)))


TASKS = {
    "delay_classification": Task(("po_line_id",), "po_id", "is_delayed", PO_FEATURES),
    "delay_regression": Task(("po_line_id",), "po_id", "delay_days", PO_FEATURES),
    "quantity_prediction": Task(("po_line_id",), "po_id", "actual_received_cases", PO_FEATURES + CONFIRMATION),
    "eta_prediction": Task(("shipment_id", "po_line_id"), "po_id", "actual_transit_duration_days", PO_FEATURES + DISPATCH),
    "dc_inbound": Task(("dc_id", "forecast_date", "category_id", "snapshot_id"), "forecast_date",
                       "actual_cases", DC_FEATURES),
}


def backward_join(left, right, by, right_on, *, exact=False):
    return pd.merge_asof(left.sort_values("prediction_at"), right.sort_values(right_on), by=by,
                         left_on="prediction_at", right_on=right_on, allow_exact_matches=exact)


def with_supplier_history(frame, performance, event):
    frame = frame.assign(prediction_at=frame[event])
    history = performance[["supplier_id", "available_at", *SUPPLIER]].rename(
        columns={"available_at": "history_available_at"},
    )
    result = backward_join(frame, history, "supplier_id", "history_available_at")
    result["features_available_at"] = result[["prediction_at", "history_available_at"]].max(axis=1)
    return result


def add_dc_history_features(frame, daily_actuals):
    history = daily_actuals[
        ["dc_id", "category_id", "calendar_date", "received_cases"]
    ].sort_values(["dc_id", "category_id", "calendar_date"]).copy()
    grouped = history.groupby(["dc_id", "category_id"], sort=False).received_cases
    history["actual_cases_lag_1d"] = grouped.shift(0)
    history["actual_cases_lag_7d"] = grouped.shift(6)
    history["actual_cases_lag_14d"] = grouped.shift(13)
    history["actual_cases_rolling_mean_7d"] = grouped.transform(
        lambda values: values.rolling(7, min_periods=7).mean(),
    )
    history["actual_cases_rolling_mean_28d"] = grouped.transform(
        lambda values: values.rolling(28, min_periods=28).mean(),
    )
    history = history.rename(columns={"calendar_date": "history_date"})

    result = frame.copy()
    result["history_date"] = result.prediction_at.dt.normalize() - pd.Timedelta(days=1)
    result = result.merge(
        history[["dc_id", "category_id", "history_date", *HISTORY_FEATURES[:-1]]],
        on=["dc_id", "category_id", "history_date"],
        how="left",
        validate="many_to_one",
    )
    result["same_weekday_date"] = result.forecast_date - pd.to_timedelta(
        7 * ((result.forecast_horizon + 7) // 7),
        unit="D",
    )
    same_weekday = daily_actuals[
        ["dc_id", "category_id", "calendar_date", "received_cases"]
    ].rename(columns={
        "calendar_date": "same_weekday_date",
        "received_cases": "actual_cases_same_weekday",
    })
    result = result.merge(
        same_weekday,
        on=["dc_id", "category_id", "same_weekday_date"],
        how="left",
        validate="many_to_one",
    )
    if result[list(HISTORY_FEATURES)].isna().any().any():
        raise ValueError("DC inbound time-series features require complete prior daily actual history.")
    result["history_available_at"] = result.history_date + pd.Timedelta(days=1)
    return result


def build_po_candidates(raw):
    lines = raw["purchase_order_lines"].merge(raw["purchase_orders"], on="po_id", validate="many_to_one").merge(
        raw["suppliers"][["supplier_id", "supplier_country"]], on="supplier_id", validate="many_to_one",
    )
    lines["cohort_date"] = lines.po_creation_date
    lines["planned_lead_days"] = (lines.due_date - lines.po_creation_date).dt.days
    lines["due_weekday"] = lines.due_date.dt.dayofweek + 1
    receipts = raw["goods_receipts"]
    outcomes = receipts.groupby("po_line_id").agg(
        first_arrival=("actual_arrival_at", "min"), actual_received_cases=("grn_qty", "sum"),
    )
    performance = raw["supplier_performance"]
    labeled = lines.join(outcomes, on="po_line_id").dropna(subset=["first_arrival"])
    delay = with_supplier_history(labeled, performance, "po_creation_date")
    raw_delay = (delay.first_arrival.dt.normalize() - delay.due_date).dt.days
    delay["is_delayed"] = raw_delay.gt(0).astype(int)
    delay["delay_days"] = raw_delay.clip(lower=0)
    delay["label_available_at"] = delay.closed_at.fillna(HISTORY_END)
    completed_delay = delay.dropna(subset=["closed_at"])

    # One prediction at the first visible acknowledgement, not one per revision.
    ack = raw["supplier_acknowledgements"].sort_values("available_at").drop_duplicates("po_line_id")
    quantity = labeled.dropna(subset=["closed_at"]).merge(ack, on="po_line_id", validate="one_to_one")
    quantity = quantity[quantity.available_at.lt(quantity.closed_at)].copy()
    quantity["acknowledged_ratio"] = quantity.acknowledged_quantity / quantity.ordered_cases
    quantity["confirmed_ship_lead_days"] = (quantity.revised_sta - quantity.po_creation_date).dt.days
    quantity = with_supplier_history(quantity, performance, "available_at")
    quantity["label_available_at"] = quantity.closed_at

    arrivals = receipts.groupby(["po_line_id", "shipment_id"], as_index=False).agg(
        arrival=("actual_arrival_at", "min"), label_available_at=("posted_at", "min"),
    )
    transit = raw["asns"].merge(lines, on="po_line_id", validate="many_to_one").merge(
        arrivals, on=["po_line_id", "shipment_id"], validate="one_to_one",
    ).merge(raw["carriers"][["carrier_id", "carrier_type"]], on="carrier_id", validate="many_to_one")
    transit = transit[transit.available_at.lt(transit.arrival)].copy()
    transit["actual_transit_duration_days"] = (transit.arrival.dt.normalize() - transit.shipment_date).dt.days
    transit["dispatch_lead_days"] = (transit.shipment_date - transit.po_creation_date).dt.days
    transit["eta_transit_days"] = (transit.eta - transit.shipment_date).dt.days
    transit = with_supplier_history(transit, performance, "available_at")
    return dict(delay_classification=delay, delay_regression=completed_delay,
                quantity_prediction=quantity, eta_prediction=transit)


def build_dc_candidates(raw, forecasts):
    calendar = raw["fiscal_calendar"]
    frame = forecasts["inbound_forecasts"].merge(
        forecasts["forecast_snapshots"][["snapshot_id", "stage"]], on="snapshot_id", validate="many_to_one",
    ).merge(forecasts["forecast_accuracy"][["forecast_id", "actual_cases", "evaluated_at"]],
            on="forecast_id", validate="one_to_one").rename(
        columns={"evaluated_at": "label_available_at", "forecast_created_at": "prediction_at"},
    ).merge(calendar[["calendar_date", "fiscal_year", *FISCAL]], left_on="forecast_date", right_on="calendar_date",
            validate="many_to_one")
    frame["cohort_date"] = frame.forecast_date
    fiscal_key = ["dc_id", "category_id", "fiscal_year", "fiscal_week", "day_of_week"]
    prior = raw["ly_actuals"][fiscal_key + ["received_cases", "prior_year_calendar_date"]].copy()
    prior["fiscal_year"] += 1
    prior["ly_available_at"] = prior.prior_year_calendar_date + pd.Timedelta(days=1)
    prior = prior.rename(columns={"received_cases": "ly_received_cases"})
    frame = frame.merge(prior.drop(columns="prior_year_calendar_date"), on=fiscal_key, how="left", validate="many_to_one")
    frame["ly_available_at"] = frame.ly_available_at.where(frame.ly_available_at.lt(frame.prediction_at))
    frame["ly_received_cases"] = frame.ly_received_cases.where(frame.ly_available_at.notna())

    keys = ["dc_id", "forecast_date"]
    limits = raw["dc_capacity"].rename(columns={"capacity_date": "forecast_date", "cases_per_day": "facility_capacity",
                                               "available_at": "capacity_available_at"})
    dock = frame[frame.stage.eq("dock")][["forecast_id", "category_id", "prediction_at", *keys]]
    dock = backward_join(dock, limits, keys, "capacity_available_at").merge(
        raw["dc_category_chambers"], on=["dc_id", "category_id"], validate="many_to_one",
    ).merge(raw["dc_chamber_limits"].rename(columns={"cases_per_day": "chamber_capacity"}),
            on=["chamber_id", "capacity_id"], how="left", validate="many_to_one")
    frame = frame.merge(dock[["forecast_id", "capacity_available_at", *CAPACITY]], on="forecast_id",
                        how="left", validate="one_to_one")
    for part in ("ordered", "acknowledged", "planned"):
        frame[f"{part}_confidence"] = frame[f"{part}_estimate_cases"] / frame[f"{part}_cases"].where(
            frame[f"{part}_cases"].gt(0),
        )
    frame = add_dc_history_features(frame, raw["daily_inbound_actuals"])
    frame["features_available_at"] = frame[[
        "latest_source_at", "feedback_available_at", "ly_available_at", "capacity_available_at",
        "history_available_at",
    ]].max(axis=1).fillna(frame.prediction_at)
    return frame


def split_chronologically(frame, group):
    """Group by business entity, then purge windows crossing the next prediction period."""
    dates = pd.Index(frame.cohort_date.unique()).sort_values()
    if len(dates) < 3:
        raise ValueError("At least three distinct cohort dates are needed for chronological splits.")
    first = max(1, int(len(dates) * .6))
    second = max(first + 1, int(len(dates) * .8))
    frame = frame.copy()
    frame["split"] = "test"
    frame.loc[frame.cohort_date.lt(dates[second]), "split"] = "validation"
    frame.loc[frame.cohort_date.lt(dates[first]), "split"] = "train"
    for previous, following in zip(SPLITS, SPLITS[1:]):
        boundary = frame.loc[frame.split.eq(following), "prediction_at"].min()
        current = frame.split.eq(previous)
        overlap = current & (frame.prediction_at.ge(boundary) | frame.label_available_at.ge(boundary))
        frame = frame.loc[~(current & frame[group].isin(frame.loc[overlap, group]))].copy()
    if set(frame.split) != set(SPLITS):
        raise ValueError("Insufficient non-overlapping labeled rows for all three splits.")
    return frame.sort_values(["prediction_at", group], kind="stable").reset_index(drop=True)


def build_datasets(raw, forecasts):
    candidates = build_po_candidates(raw)
    candidates["dc_inbound"] = build_dc_candidates(raw, forecasts)
    return {name: split_chronologically(candidates[name], task.group)[task.columns] for name, task in TASKS.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=RAW_DATA_DIR)
    parser.add_argument("--forecast-dir", type=Path, default=PROCESSED_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=PROCESSED_DATA_DIR)
    args = parser.parse_args()
    try:
        raw, forecasts = load_inputs(args.raw_dir, args.forecast_dir)
        datasets = build_datasets(raw, forecasts)
    except ValueError as error:
        parser.exit(1, f"{error}\n")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in datasets.items():
        task = TASKS[name]
        frame.to_csv(args.output_dir / f"ml_{name}.csv", index=False)
        print(f"ml_{name}: {frame.shape[0]:,} rows × {frame.shape[1]} columns; {len(task.features)} features")
        print(f"  {task.target}: min={frame[task.target].min()}, mean={frame[task.target].mean():.2f}, "
              f"max={frame[task.target].max()}")
        for split in SPLITS:
            selected = frame[frame.split.eq(split)]
            print(f"  {split}: {len(selected):,}, prediction dates {selected.prediction_at.min():%Y-%m-%d} "
                  f"to {selected.prediction_at.max():%Y-%m-%d}")


if __name__ == "__main__":
    main()

"""Allocate visible cases to one stage and one expected arrival date."""

import numpy as np
import pandas as pd

from src.data_generation.generate_data import DAY

STAGES = ("planning", "confirmation", "shipment", "dock")
KEYS = ["dc_id", "category_id"]
BUCKETS = ("planned", "ordered", "acknowledged", "shipped")


def seen(frame, cutoff, column="available_at"):
    """Use the time a record became known, not its planned date."""
    return frame[frame[column].lt(cutoff)]


def latest(frame, key, column="available_at"):
    return frame.sort_values(column, kind="stable").drop_duplicates(key, keep="last")


def open_buckets(ordered, acknowledged, shipped_remaining, received):
    """Split a line after reserving active shipments and subtracting known GRNs."""
    remaining = (ordered - received - shipped_remaining).clip(lower=0)
    confirmed = (acknowledged - received - shipped_remaining).clip(lower=0)
    confirmed = np.minimum(remaining, confirmed)
    return remaining - confirmed, confirmed


def receipt_history(tables, receipts, cutoff):
    known = seen(receipts, cutoff, "posted_at")
    recent = known[known.receipt_date.ge(cutoff.normalize() - 28 * DAY)]
    grouped = recent.groupby(KEYS).agg(
        run_rate=("grn_qty", "sum"),
        receipt_days=("receipt_date", "nunique"),
        history_available_at=("posted_at", "max"),
    )
    grouped["run_rate"] /= 28
    return known, grouped


def appointment_details(tables, cutoff):
    booked = seen(tables["dock_appointments"], cutoff)
    active = booked[~booked.appointment_id.isin(booked.replaces_appointment_id.dropna())]
    links = seen(tables["appointment_asns"], cutoff, "linked_at").merge(active, on="appointment_id")
    return latest(links, "asn_id", "linked_at").set_index("asn_id")[["appointment_date", "linked_at"]].rename(
        columns={"linked_at": "booking_available_at"},
    )


def make_portions(frame, bucket, cases, expected, weight, times):
    result = frame[KEYS].copy()
    result["bucket"] = bucket
    result["cases"] = cases
    result["forecast_date"] = expected
    result["weight"] = weight
    result["latest_source_at"] = frame[times].max(axis=1)
    result["booked"] = frame["appointment_date"].notna() if "appointment_date" in frame else False
    return result.loc[result.cases.gt(0)]


def build_ledger(tables, lines, receipts, cutoff, stage, holidays):
    """Allocate known stock flow without letting later-stage inputs into earlier views."""
    level = STAGES.index(stage)
    known_receipts, history = receipt_history(tables, receipts, cutoff)
    active = seen(lines, cutoff, "po_creation_date")
    active = active[active.closed_at.isna() | active.closed_at.ge(cutoff)].copy()

    lots = seen(tables["planned_arrivals"], cutoff).join(history, on=KEYS)
    conversions = seen(tables["planned_arrival_po_allocations"], cutoff).groupby("planned_arrival_id").agg(
        allocated=("allocated_cases", "sum"), conversion_available_at=("available_at", "max"),
    )
    lots = lots.join(conversions, on="planned_arrival_id")
    plan_weight = .65 + .25 * lots.receipt_days.fillna(0) / 28
    portions = [make_portions(lots, "planned",
                              lots.planned_cases - lots.allocated.fillna(0), lots.planned_arrival_date,
                              plan_weight, ["available_at", "conversion_available_at", "history_available_at"])]

    shipments = seen(tables["asns"], cutoff) if level >= 2 else tables["asns"].iloc[:0]
    shipments = shipments.merge(active[["po_line_id", *KEYS]], on="po_line_id")
    received_by_shipment = known_receipts.groupby(["po_line_id", "shipment_id"]).agg(
        received=("grn_qty", "sum"), shipment_posted_at=("posted_at", "max"),
    )
    shipments = shipments.join(received_by_shipment, on=["po_line_id", "shipment_id"])
    shipments["in_transit"] = (shipments.shipped_cases - shipments.received.fillna(0)).clip(lower=0)
    if level >= 3:
        shipments = shipments.join(appointment_details(tables, cutoff), on="asn_id")
    else:
        shipments["appointment_date"] = pd.NaT
        shipments["booking_available_at"] = pd.NaT
    portions.append(make_portions(
        shipments, "shipped", shipments.in_transit, shipments.appointment_date.fillna(shipments.eta), 1.0,
        ["available_at", "shipment_posted_at", "booking_available_at"],
    ))

    line_receipts = known_receipts.groupby("po_line_id").agg(received=("grn_qty", "sum"), posted_at=("posted_at", "max"))
    line_shipments = shipments.groupby("po_line_id").agg(in_transit=("in_transit", "sum"),
                                                         asn_available_at=("available_at", "max"))
    active = active.join(line_receipts, on="po_line_id").join(line_shipments, on="po_line_id")
    acks = tables["supplier_acknowledgements"]
    acks = seen(acks, cutoff) if level >= 1 else acks.iloc[:0]
    active = active.join(
        latest(acks, "po_line_id").set_index("po_line_id")[["acknowledged_quantity", "revised_sta", "available_at"]]
        .rename(columns={"available_at": "ack_available_at"}), on="po_line_id",
    )
    performance = latest(seen(tables["supplier_performance"], cutoff), "supplier_id").set_index("supplier_id")
    active = active.join(performance[["on_time_percentage", "fill_rate", "asn_percentage", "available_at"]]
                         .rename(columns={"available_at": "performance_available_at"}), on="supplier_id")

    on_time = active.on_time_percentage.fillna(.75)
    fill = active.fill_rate.fillna(.85)
    coverage = active.asn_percentage.fillna(.85)
    notice_weight = .85 + .15 * (1 - coverage) if level >= 2 else 1.0
    ordered_weight = fill * (.55 + .45 * on_time) * notice_weight
    confirmed_weight = (.5 + .5 * fill) * (.70 + .30 * on_time) * notice_weight
    ordered, confirmed = open_buckets(active.ordered_cases, active.acknowledged_quantity.fillna(0),
                                      active.in_transit.fillna(0), active.received.fillna(0))
    route = np.where(active.supplier_country.isin(("United Kingdom", "France", "Germany")), 4, 21)
    scheduled = active.revised_sta + pd.to_timedelta(route, unit="D")
    source_times = ["po_creation_date", "posted_at", "asn_available_at", "ack_available_at", "performance_available_at"]
    portions.append(make_portions(active, "ordered", ordered, active.due_date, ordered_weight, source_times))
    portions.append(make_portions(active, "acknowledged", confirmed, scheduled, confirmed_weight, source_times))

    nonempty = [frame for frame in portions if not frame.empty]
    ledger = pd.concat(nonempty, ignore_index=True) if nonempty else portions[0].copy()
    # A known holiday can move a date; merely passing the date is not a new ETA.
    shift = ledger.forecast_date.isin(holidays) & ~ledger.booked
    while shift.any():
        ledger.loc[shift, "forecast_date"] += DAY
        shift = ledger.forecast_date.isin(holidays) & ~ledger.booked
    ledger = ledger.loc[ledger.forecast_date.gt(cutoff.normalize())].copy()
    ledger["expected_cases"] = ledger.cases * ledger.weight
    return ledger.drop(columns="booked"), history

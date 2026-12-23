"""Validate the linked source and optional baseline CSVs without changing them."""

import argparse
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_generation.generate_data import DAY, HISTORY_END, _us_retail_calendar
from src.utils.config import PROCESSED_DATA_DIR, RAW_DATA_DIR, REPORTS_DIR
from src.validation.schema import FORECAST_SCHEMAS, SCHEMAS, SOURCE_SCHEMAS

PENDING = ("Run again with --forecast-dir after building the six forecast CSVs.",)


@dataclass
class Check:
    name: str
    status: str
    violations: int
    detail: str = ""


@dataclass
class Report:
    checks: list[Check] = field(default_factory=list)
    observations: list[str] = field(default_factory=list)
    forecast_requested: bool = False

    def record(self, name, violations, detail=""):
        violations = int(violations)
        self.checks.append(Check(name, "FAIL" if violations else "PASS", violations, detail))

    def require(self, name, condition, detail=""):
        self.record(name, (~condition.fillna(False)).sum(), detail)

    @property
    def failures(self):
        return sum(check.status == "FAIL" for check in self.checks)


def parse_column(values, kind):
    if kind == "integer":
        valid = values.str.fullmatch(r"[+-]?\d{1,18}").fillna(False)
        return pd.to_numeric(values.where(valid)).astype("Int64")
    if kind == "fraction":
        number = pd.to_numeric(values, errors="coerce")
        return number.where(number.between(0, 1))
    if kind == "number":
        number = pd.to_numeric(values, errors="coerce")
        return number.where(np.isfinite(number))
    if kind == "date":
        valid = values.str.fullmatch(r"\d{4}-\d{2}-\d{2}").fillna(False)
        return pd.to_datetime(values.where(valid), format="%Y-%m-%d", errors="coerce")
    if kind == "timestamp":
        valid = values.str.fullmatch(r"\d{4}-\d{2}-\d{2}( \d{2}:\d{2}:\d{2})?").fillna(False)
        return pd.to_datetime(values.where(valid), format="ISO8601", errors="coerce")
    if kind == "boolean":
        return values.map({"True": True, "False": False}).astype("boolean")
    if kind == "time":
        return values.where(values.str.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d").fillna(False))
    return values


def load_tables(raw_dir, report, schemas=SOURCE_SCHEMAS):
    tables = {}
    for name, definition in schemas.items():
        try:
            frame = pd.read_csv(raw_dir / f"{name}.csv", dtype="string", keep_default_na=False)
        except (OSError, UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as error:
            report.record(f"{name}: CSV readable", 1, str(error))
            continue
        expected = {item.name for item in definition.fields}
        missing = sorted(expected - set(frame))
        extra = sorted(set(frame) - expected)
        report.record(f"{name}: required columns", len(missing),
                      f"Missing: {missing}; additional generated fields: {extra}" if missing or extra
                      else f"{len(expected)} required columns")
        if name not in ("capacity_breaches", "breach_categories", "ai_recommendations", "forecast_accuracy"):
            report.record(f"{name}: has rows", int(frame.empty), f"{len(frame):,} rows")
        if missing:
            continue
        problems = []
        for item in definition.fields:
            values = frame[item.name].str.strip()
            values = values.mask(values.eq(""))
            parsed = parse_column(values, item.kind)
            invalid = parsed.isna() & (values.notna() | (not item.nullable))
            if invalid.any():
                problems.append((item.name, int(invalid.sum())))
            frame[item.name] = parsed
        report.record(f"{name}: field types and required values", sum(count for _, count in problems),
                      ", ".join(f"{column}: {count}" for column, count in problems))
        key = list(definition.primary_key)
        bad = frame[key].isna().any(axis=1) | frame.duplicated(key, keep=False)
        report.record(f"{name}: primary key", bad.sum(), ", ".join(key))
        tables[name] = frame
    return tables


def check_references(tables, report):
    for name, frame in tables.items():
        for item in SCHEMAS[name].fields:
            if not item.reference:
                continue
            target, column = item.reference.split(".", 1)
            values = frame[item.name].dropna()
            result = f"{name}.{item.name}: foreign key"
            if target not in tables:
                report.record(result, len(values), "Linked table not loaded; only blank links can be checked without it.")
            else:
                report.require(result, values.isin(tables[target][column]), item.reference)


def totals_within(children, key, quantity, parents, limit):
    totals = children.groupby(key)[quantity].sum()
    return totals.le(parents.set_index(key)[limit].reindex(totals.index))


def fields_match(left, right, key, fields):
    joined = left.merge(right[[key, *fields]], on=key, suffixes=("", "_linked"), validate="many_to_one")
    return pd.Series(True, index=joined.index) & joined[fields].eq(
        joined[[f"{column}_linked" for column in fields]].set_axis(fields, axis=1)
    ).all(axis=1)


def validate_flow(t, report):
    pos = t["purchase_orders"]
    lines = t["purchase_order_lines"].merge(pos, on="po_id", validate="many_to_one")
    acks = t["supplier_acknowledgements"].merge(lines, on="po_line_id", validate="many_to_one")
    asns = t["asns"].merge(lines, on="po_line_id", validate="many_to_one")
    receipts = t["goods_receipts"].merge(lines, on=["po_line_id"], suffixes=("", "_line"), validate="many_to_one")
    first = receipts.groupby("po_line_id").actual_arrival_at.min()
    last = receipts.groupby("po_line_id").posted_at.max()
    closed = lines[lines.closed_at.notna()]
    linked = receipts[receipts.asn_id.notna()].merge(
        t["asns"], on="asn_id", suffixes=("", "_asn"), validate="many_to_one",
    )

    report.require("PO headers have lines", pos.po_id.isin(lines.po_id))
    report.require("Recorded POs precede the historical cutoff", pos.po_creation_date.lt(HISTORY_END))
    report.require("PO line due date follows creation", lines.due_date.ge(lines.po_creation_date))
    report.require("PO category matches the SKU", fields_match(lines, t["skus"], "sku_id", ["category_id"]))
    owners = lines.merge(t["planner_categories"], on=["planner_id", "category_id"], how="left", indicator=True)
    report.require("PO lines have a planner for that category", owners._merge.eq("both"))
    mabd = lines.dropna(subset=["mabd_id"]).merge(t["inbound_plans"], on="mabd_id", suffixes=("", "_plan"))
    report.require("PO line MABD matches date, facility and category",
                   mabd.due_date.eq(mabd.mabd) & mabd.dc_id.eq(mabd.dc_id_plan) & mabd.category_id.eq(mabd.category_id_plan))

    report.record("Only one acknowledgement per source PO line", acks.po_line_id.duplicated(keep=False).sum())
    report.require("Acknowledgement dates and visibility follow PO creation",
                   acks.po_creation_date.le(acks.acknowledgement_date)
                   & acks.acknowledgement_date.le(acks.revised_sta)
                   & acks.available_at.ge(acks.acknowledgement_date)
                   & acks.available_at.lt(HISTORY_END))
    report.require("Acknowledged cases do not exceed ordered cases", acks.acknowledged_quantity.le(acks.ordered_cases))
    report.record("ASN physical shipment identifiers are unique", asns.shipment_id.duplicated(keep=False).sum())
    report.require("Shipment dates, ETA and availability are chronological",
                   asns.po_creation_date.le(asns.shipment_date)
                   & asns.shipment_date.le(asns.eta)
                   & asns.shipment_date.le(asns.available_at)
                   & asns.available_at.lt(HISTORY_END))
    report.require("Total reported cases do not exceed ordered cases",
                   totals_within(asns, "po_line_id", "shipped_cases", lines, "ordered_cases"))
    per_line_ack = acks.groupby("po_line_id", as_index=False).agg(
        acknowledged_quantity=("acknowledged_quantity", "max"), acknowledgement_date=("acknowledgement_date", "min"),
    )
    with_ack = asns.merge(per_line_ack, on="po_line_id", validate="many_to_one")
    report.require("Reported shipment follows recorded acknowledgement where present",
                   with_ack.shipment_date.ge(with_ack.acknowledgement_date))
    report.require("Total reported cases do not exceed acknowledged cases",
                   totals_within(with_ack, "po_line_id", "shipped_cases", per_line_ack, "acknowledged_quantity"),
                   "No overship exception flag exists in this source. Missing acknowledgements are allowed, not counted as zero.")
    report.require("Receipt facility matches its PO line", receipts.dc_id.eq(receipts.dc_id_line))
    report.require("Receipts arrive and post in order before the historical cutoff",
                   receipts.actual_arrival_at.ge(receipts.po_creation_date)
                   & receipts.receipt_date.ge(receipts.actual_arrival_at.dt.normalize())
                   & receipts.posted_at.dt.normalize().eq(receipts.receipt_date)
                   & receipts.unloaded_at.ge(receipts.actual_arrival_at)
                   & receipts.posted_at.ge(receipts.unloaded_at)
                   & receipts.posted_at.lt(HISTORY_END))
    report.require("Matched ASN and GRN agree on shipment and line, and ASN was visible when posted",
                   linked.po_line_id.eq(linked.po_line_id_asn)
                   & linked.shipment_id.eq(linked.shipment_id_asn)
                   & linked.actual_arrival_at.ge(linked.shipment_date)
                   & linked.posted_at.ge(linked.available_at))
    known = receipts.merge(t["asns"][["shipment_id", "available_at", "shipment_date", "shipped_cases"]],
                           on="shipment_id", how="inner")
    report.require("A visible ASN is linked to its receipt",
                   known.available_at.gt(known.posted_at) | known.asn_id.notna())
    report.require("Receipts of a reported shipment follow its dispatch", known.actual_arrival_at.ge(known.shipment_date))
    by_shipment = receipts.groupby("shipment_id")
    report.require("Partial GRNs for a shipment agree on line and physical arrival",
                   by_shipment.po_line_id.nunique().eq(1) & by_shipment.actual_arrival_at.nunique().eq(1))
    report.require("Reported shipment receipts do not exceed shipped cases",
                   known.groupby("shipment_id").grn_qty.sum().le(known.groupby("shipment_id").shipped_cases.max()))
    report.require("Line receipts do not exceed ordered cases",
                   totals_within(receipts, "po_line_id", "grn_qty", lines, "ordered_cases"))
    report.require("Closed lines have a final GRN posting at close",
                   closed.closed_at.eq(closed.po_line_id.map(last)) & closed.po_line_id.map(first).notna())

    no_asn = int(by_shipment.asn_id.count().eq(0).sum())
    partial = int(by_shipment.size().gt(1).sum())
    rare_delay = linked.loc[(linked.actual_arrival_at.dt.normalize() - linked.eta).dt.days.ge(12), "shipment_id"].nunique()
    report.observations.extend((
        f"{no_asn:,} of {by_shipment.ngroups:,} received shipment portions have no linked ASN. "
        "These are intentional missing notices; their GRNs still link to a PO line.",
        f"{partial:,} received shipment portions have multiple GRNs. These are intentional partial postings, not duplicate keys.",
        f"{int((~lines.po_line_id.isin(acks.po_line_id)).sum()):,} PO lines have no recorded acknowledgement. "
        "An absent acknowledgement is unknown, not zero cases.",
        f"{rare_delay:,} received shipment portions with an ASN arrived at least 12 days after ETA. "
        "These long delays are retained as plausible synthetic outliers.",
    ))
    return lines, receipts



def validate_planning(t, lines, report):
    plans = t["replenishment_plans"]
    lots = t["planned_arrivals"]
    allocations = t["planned_arrival_po_allocations"]
    expected_owners = plans.merge(t["planner_categories"], on=["planner_id", "category_id"], how="left", indicator=True)
    report.require("Replenishment plans have a planner for that category", expected_owners._merge.eq("both"))
    report.require("Planned lots match their plan facility and category",
                   fields_match(lots, plans, "plan_id", ["dc_id", "category_id"]))
    timed = lots.merge(plans[["plan_id", "planning_date"]], on="plan_id")
    report.require("Planned lots become visible after their plan and before arrival",
                   timed.available_at.ge(timed.planning_date) & timed.available_at.le(timed.planned_arrival_date))
    lot_totals = lots.groupby("plan_id").planned_cases.sum()
    report.require("Lots reconcile to each replenishment plan", plans.planned_cases.eq(plans.plan_id.map(lot_totals)))

    allocated = allocations.merge(lots, on="planned_arrival_id", suffixes=("", "_lot")).merge(
        lines, on="po_line_id", suffixes=("", "_line"),
    )
    report.require("Plan conversions match the line facility and category and are visible in event order",
                   allocated.dc_id.eq(allocated.dc_id_line)
                   & allocated.category_id.eq(allocated.category_id_line)
                   & allocated.available_at.ge(allocated.available_at_lot)
                   & allocated.available_at.ge(allocated.po_creation_date))
    report.require("Allocations do not exceed a planned lot",
                   totals_within(allocations, "planned_arrival_id", "allocated_cases", lots, "planned_cases"))
    report.require("Allocations do not exceed an order line",
                   totals_within(allocations, "po_line_id", "allocated_cases", lines, "ordered_cases"))
    by_lot = allocations.groupby("planned_arrival_id").allocated_cases.sum()
    planned_cases = lots.planned_arrival_id.map(by_lot).fillna(0)
    unconverted = int((lots.planned_cases > planned_cases).sum())
    no_po = int(planned_cases.eq(0).sum())
    report.record("Planning data contains positive unconverted arrivals", int(not no_po or not unconverted),
                  f"{no_po:,} lots without a PO allocation; {unconverted:,} lots with an unconverted balance.")

    dates = t["fiscal_calendar"].set_index("calendar_date")
    timeline = t["fiscal_calendar"]
    fiscal_year, fiscal_week, fiscal_period = _us_retail_calendar(pd.DatetimeIndex(timeline.calendar_date))
    report.require("Fiscal calendar uses valid consecutive dates, US retail weeks and holidays",
                   timeline.calendar_date.diff().fillna(DAY).eq(DAY)
                   & timeline.fiscal_year.eq(fiscal_year)
                   & timeline.fiscal_week.eq(fiscal_week)
                   & timeline.day_of_week.eq(timeline.calendar_date.dt.dayofweek + 1)
                   & timeline.fiscal_period.eq(fiscal_period)
                   & timeline.holiday_flag.eq(timeline.holiday_name.notna()))
    mabd = t["inbound_plans"]
    report.require("MABD fiscal week and availability match the business date",
                   mabd.fiscal_week.eq(mabd.mabd.map(dates.fiscal_week)) & mabd.available_at.le(mabd.mabd))
    expected_mabd = lots.rename(columns={"planned_arrival_date": "mabd"}).groupby(
        ["dc_id", "category_id", "mabd"], as_index=False,
    ).agg(planned_cases=("planned_cases", "sum"), available_at=("available_at", "min"))
    compare_derived("MABD baseline reconciles to planned lots", mabd, expected_mabd,
                    ["dc_id", "category_id", "mabd"], ["planned_cases", "available_at"], report)


def validate_facilities(t, lines, report):
    docks = t["dock_appointments"]
    limit = t["dc_capacity"]
    report.require("Dock booking belongs to the door's facility", fields_match(docks, t["dc_doors"], "door_id", ["dc_id"]))
    appointment_at = docks.appointment_date + pd.to_timedelta(docks.slot_time + ":00")
    report.require("Bookings are known before their slots and before the source cutoff",
                   docks.available_at.le(appointment_at) & docks.available_at.lt(HISTORY_END))
    active_docks = docks[docks.appointment_status.isin(("completed", "booked", "rescheduled"))]
    report.record("Unique active slot per door, date and time",
                  active_docks.duplicated(["door_id", "appointment_date", "slot_time"], keep=False).sum())
    versions = docks.dropna(subset=["replaces_appointment_id"]).merge(
        docks, left_on="replaces_appointment_id", right_on="appointment_id", suffixes=("", "_old"),
    )
    report.require("Rescheduled slots follow the earlier booking at the same facility",
                   versions.available_at.gt(versions.available_at_old)
                   & versions.appointment_date.gt(versions.appointment_date_old)
                   & versions.dc_id.eq(versions.dc_id_old)
                   & versions.carrier_id.eq(versions.carrier_id_old))
    links = t["appointment_asns"].merge(
        docks[["appointment_id", "dc_id", "carrier_id", "available_at"]].rename(
            columns={"available_at": "appointment_available_at"},
        ), on="appointment_id",
    ).merge(
        t["asns"][["asn_id", "po_line_id", "carrier_id", "available_at"]].rename(
            columns={"carrier_id": "asn_carrier_id", "available_at": "asn_available_at"},
        ), on="asn_id",
    )
    report.require("Dock shipment carrier, facility and visibility agree",
                   links.carrier_id.eq(links.asn_carrier_id)
                   & links.dc_id.eq(links.po_line_id.map(lines.set_index("po_line_id").dc_id))
                   & links.linked_at.ge(links.appointment_available_at)
                   & links.linked_at.ge(links.asn_available_at))
    report.record("Unique capacity per facility and date", limit.duplicated(["dc_id", "capacity_date"], keep=False).sum())
    doors = t["dc_doors"].groupby("dc_id").size()
    report.require("Available doors and capacity dates are plausible",
                   limit.available_doors.le(limit.dc_id.map(doors)) & limit.available_at.le(limit.capacity_date))
    chambers = t["dc_chamber_limits"].merge(
        t["dc_chambers"][["chamber_id", "dc_id", "chamber_capacity"]], on="chamber_id",
    ).merge(limit, on="capacity_id", suffixes=("", "_facility"))
    report.require("Daily chamber limit belongs to facility and fits nominal and daily capacity",
                   chambers.dc_id.eq(chambers.dc_id_facility)
                   & chambers.cases_per_day.le(chambers.chamber_capacity)
                   & chambers.cases_per_day.le(chambers.cases_per_day_facility))
    report.require("DC category chamber belongs to its facility",
                   fields_match(t["dc_category_chambers"], t["dc_chambers"], "chamber_id", ["dc_id"]))
    storage = t["dc_storage_capacity"]
    report.require("Storage snapshots account for nominal capacity and overflow",
                   storage.storage_capacity_cuft.ge(0)
                   & storage.used_storage_cuft.ge(0)
                   & storage.available_storage_cuft.ge(0)
                   & storage.overflow_storage_cuft.ge(0)
                   & pd.Series(np.isclose(
                       storage.used_storage_cuft + storage.available_storage_cuft,
                       storage.storage_capacity_cuft + storage.overflow_storage_cuft,
                   ), index=storage.index)
                   & pd.Series(np.isclose(
                       storage.available_storage_cuft,
                       (storage.storage_capacity_cuft - storage.used_storage_cuft).clip(lower=0),
                   ), index=storage.index)
                   & pd.Series(np.isclose(
                       storage.overflow_storage_cuft,
                       (storage.used_storage_cuft - storage.storage_capacity_cuft).clip(lower=0),
                   ), index=storage.index))


def compare_derived(name, actual, expected, keys, fields, report, *, atol=1e-12):
    duplicate = actual.duplicated(keys, keep=False)
    actual = actual[~duplicate]
    joined = expected.merge(actual[keys + fields], on=keys, how="outer", suffixes=("", "_csv"), indicator=True)
    matches = joined._merge.eq("both")
    for column in fields:
        observed = joined[f"{column}_csv"]
        reference = joined[column]
        if pd.api.types.is_float_dtype(reference):
            close = np.isclose(reference.to_numpy(dtype=float, na_value=np.nan),
                               observed.to_numpy(dtype=float, na_value=np.nan), atol=atol, rtol=0, equal_nan=True)
            matches &= close
        else:
            matches &= reference.eq(observed) | (reference.isna() & observed.isna())
    report.record(name, (~matches.fillna(False)).sum() + duplicate.sum())


def validate_receipt_history(t, receipts, report):
    perf = t["supplier_performance"]
    closed = receipts.dropna(subset=["closed_at"])
    completed = closed.groupby(["supplier_id", "po_line_id"], as_index=False).agg(
        first_arrival=("actual_arrival_at", "min"), closed_at=("closed_at", "first"),
        due_date=("due_date", "first"), ordered=("ordered_cases", "first"), received=("grn_qty", "sum"),
    )
    completed["on_time"] = completed.first_arrival.dt.normalize().le(completed.due_date)
    completed["performance_period"] = completed.closed_at.dt.to_period("M").dt.start_time
    keys = ["supplier_id", "performance_period"]
    months = completed.groupby(keys).agg(on_time_percentage=("on_time", "mean"), ordered=("ordered", "sum"),
                                         received=("received", "sum"))
    months["fill_rate"] = months.received / months.ordered
    coverage = closed.assign(
        performance_period=closed.closed_at.dt.to_period("M").dt.start_time, has_asn=closed.asn_id.notna(),
    ).groupby(keys + ["shipment_id"]).has_asn.any()
    months["asn_percentage"] = coverage.groupby(level=[0, 1]).mean()
    months = months.reset_index()
    months["available_at"] = months.performance_period + pd.offsets.MonthBegin()
    compare_derived("Supplier performance reconciles to closed transactions and month-end visibility",
                    perf, months, keys, ["on_time_percentage", "fill_rate", "asn_percentage", "available_at"], report)
    master = t["suppliers"]
    eligible = months.merge(master[["supplier_id", "history_available_at"]], on="supplier_id")
    eligible = eligible[eligible.available_at.le(eligible.history_available_at)]
    stats = eligible.groupby("supplier_id")[["on_time_percentage", "fill_rate", "asn_percentage"]].mean().add_prefix("historical_")
    expected = master[["supplier_id"]].join(stats, on="supplier_id")
    expected["supplier_reliability"] = expected.historical_on_time_percentage
    compare_derived("Supplier master scores use only months available by their timestamp",
                    master, expected, ["supplier_id"], [*stats.columns, "supplier_reliability"], report)

    ly = t["ly_actuals"].rename(columns={"prior_year_calendar_date": "receipt_date"})
    ly_keys = ["dc_id", "category_id", "receipt_date"]
    covered_days = pd.date_range("2023-01-01", HISTORY_END - DAY)
    expected_ly = pd.MultiIndex.from_product(
        (t["distribution_centres"].dc_id, t["categories"].category_id, covered_days), names=ly_keys,
    ).to_frame(index=False)
    daily = receipts.groupby(ly_keys).grn_qty.sum().rename("received_cases")
    expected_ly = expected_ly.join(daily, on=ly_keys)
    expected_ly["received_cases"] = expected_ly.received_cases.fillna(0)
    fiscal = t["fiscal_calendar"].set_index("calendar_date")
    fiscal_fields = ["fiscal_year", "fiscal_week", "day_of_week"]
    expected_ly = expected_ly.join(fiscal[fiscal_fields], on="receipt_date")
    compare_derived("LY actuals reconcile to closed historical receipt days and fiscal calendar",
                    ly, expected_ly, ly_keys, ["received_cases", *fiscal_fields], report)

    stock = t["inventory_availability"]
    report.require("Inventory snapshots reconcile availability and safety stock",
                   stock.inventory_date.lt(HISTORY_END)
                   & stock.available_cases.le(stock.on_hand_cases)
                   & stock.reserved_cases.le(stock.on_hand_cases)
                   & stock.shortage_cases.eq((stock.safety_stock_cases - stock.available_cases).clip(lower=0))
                   & pd.to_numeric(stock.stockout_flag).eq(stock.available_cases.eq(0).astype(int)))


def validate_forecasts(tables, outputs, receipts, report):
    from src.forecasting.baseline import ESTIMATES, VOLUME, build_forecasts, schedule
    from src.forecasting.operations import capacity_outputs

    snapshots = outputs["forecast_snapshots"]
    forecast = outputs["inbound_forecasts"]
    accuracy = outputs["forecast_accuracy"]
    grain = ["dc_id", "category_id", "forecast_date", "snapshot_id"]
    expected_schedule = schedule(snapshots.forecast_date.min(), snapshots.forecast_date.max())
    compare_derived("Forecast uses the fixed cutoff schedule and all four stages", snapshots, expected_schedule,
                    ["snapshot_id"], ["forecast_created_at", "forecast_date", "forecast_horizon", "stage"], report)
    expected_grid = snapshots.merge(tables["dc_category_chambers"][["dc_id", "category_id"]], how="cross")
    compare_derived("Forecast grain: one row per DC, date, category and snapshot", forecast, expected_grid,
                    grain, ["forecast_created_at", "forecast_horizon"], report)
    cutoff = forecast.forecast_created_at
    report.require("Forecast source and feedback timestamps are strictly before cutoff",
                   (forecast.latest_source_at.isna() | forecast.latest_source_at.lt(cutoff))
                   & (forecast.feedback_available_at.isna() | forecast.feedback_available_at.lt(cutoff)))
    weighted = forecast[ESTIMATES].to_numpy(dtype=float)
    unweighted = forecast[VOLUME].to_numpy(dtype=float)
    valid_weights = (weighted >= 0) & (weighted <= unweighted)
    report.record("Stage estimates do not add cases within any ledger bucket", (~valid_weights).sum())
    report.record("Raw cases reconcile to portions and adjusted cases to feedback",
                  (~np.isclose(forecast.raw_forecast_cases.astype(float), forecast[ESTIMATES].sum(axis=1).astype(float))
                   | ~np.isclose(forecast.forecast_cases.astype(float),
                                 (forecast.raw_forecast_cases + forecast.bias_adjustment_cases).astype(float))).sum())
    if report.failures:
        return

    actual = receipts.groupby(["dc_id", "category_id", "receipt_date"]).agg(
        actual_cases=("grn_qty", "sum"), last_posted_at=("posted_at", "max"),
    ).rename_axis(["dc_id", "category_id", "forecast_date"])
    expected = forecast.loc[forecast.forecast_date.lt(HISTORY_END)].join(
        actual, on=["dc_id", "category_id", "forecast_date"],
    ).rename(columns={"forecast_horizon": "lag_days"})
    expected["actual_cases"] = expected.actual_cases.fillna(0)
    day_closed = expected.forecast_date + DAY
    expected["evaluated_at"] = expected.last_posted_at.clip(lower=day_closed).fillna(day_closed)
    expected["bias"] = (expected.forecast_cases - expected.actual_cases).astype(float)
    expected["mad"] = expected.bias.abs()
    expected["mape"] = expected.mad.div(expected.actual_cases.replace(0, np.nan)).astype(float)
    expected["wmape"] = expected.mape
    compare_derived("Accuracy matches closed actual periods, lag, and receipt totals", accuracy, expected,
                    ["forecast_id"], ["dc_id", "category_id", "forecast_date", "forecast_cases", "actual_cases",
                                      "lag_days", "evaluated_at", "bias", "mad", "mape", "wmape"], report)
    breaches, categories, recommendations = capacity_outputs(tables, snapshots, forecast)
    compare_derived("Capacity breaches reconcile to cutoff-visible facility and chamber loads",
                    outputs["capacity_breaches"], breaches, ["exception_id"], list(breaches.columns[1:]), report,
                    atol=1e-9)
    compare_derived("Breach categories match forecast contributions", outputs["breach_categories"], categories,
                    ["exception_id", "category_id"], ["forecast_cases"], report)
    compare_derived("Recommendations match rule and remain suggestions", outputs["ai_recommendations"], recommendations,
                    ["recommendation_id"], list(recommendations.columns[1:]), report)

    # Rebuild from the source event ledger, not from the exported component totals.
    replay = build_forecasts(tables, snapshots.forecast_date.min(), snapshots.forecast_date.max())
    fields = [*VOLUME, *ESTIMATES, "raw_forecast_cases", "bias_adjustment_cases", "confirmed_percentage",
              "run_rate", "latest_source_at", "feedback_available_at"]
    compare_derived("As-of ledger replay reconciles unconverted plans, disjoint PO cases and past bias",
                    forecast, replay["inbound_forecasts"], grain, fields, report)


def validate_ml_features(tables, outputs, features_dir, report):
    from src.preprocessing.feature_engineering import SPLITS, TASKS, TIMES, build_datasets

    try:
        expected = build_datasets(tables, outputs)
    except (ValueError, KeyError) as error:
        report.record("ML inputs can build non-overlapping datasets", 1, str(error))
        return
    for name, task in TASKS.items():
        try:
            frame = pd.read_csv(features_dir / f"ml_{name}.csv")
        except (OSError, UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as error:
            report.record(f"{name}: ML export readable", 1, str(error))
            continue
        unexpected = set(frame) ^ set(task.columns)
        report.record(f"{name}: stage feature allowlist and exact columns", len(unexpected), ", ".join(sorted(unexpected)))
        if unexpected:
            continue
        dates = [*TIMES, *(["forecast_date"] if name == "dc_inbound" else [])]
        for column in dates:
            frame[column] = pd.to_datetime(frame[column], format="ISO8601", errors="coerce")
        report.require(f"{name}: inputs and target known on the correct side of prediction",
                       frame.features_available_at.le(frame.prediction_at)
                       & frame.label_available_at.gt(frame.prediction_at))
        group_splits = frame.groupby(task.group, dropna=False).split.nunique()
        report.record(f"{name}: no entity or target date crosses splits",
                      group_splits.ne(1).sum() + frame[task.group].isna().sum())
        windows = frame.groupby("split").agg(
            start=("prediction_at", "min"), end=("prediction_at", "max"), last_label=("label_available_at", "max"),
        ).reindex(SPLITS)
        report.record(f"{name}: chronological splits with mature labels",
                      len(set(frame.split) ^ set(SPLITS))
                      + (~(windows.end.lt(windows.start.shift(-1)) & windows.last_label.lt(windows.start.shift(-1)))).iloc[:-1].sum())
        compare_derived(f"{name}: feature values and labels reconcile to as-of source", frame, expected[name],
                        list(task.keys), [column for column in task.columns if column not in task.keys], report,
                        atol=1e-9)


def validate_data(raw_dir, forecast_dir=None, features_dir=None):
    if features_dir is not None and forecast_dir is None:
        forecast_dir = PROCESSED_DATA_DIR
    report = Report(forecast_requested=forecast_dir is not None)
    tables = load_tables(raw_dir, report)
    outputs = load_tables(forecast_dir, report, FORECAST_SCHEMAS) if report.forecast_requested else {}
    if report.failures:
        report.observations.append("Fix missing files, schema errors or primary keys before running linked checks.")
        return report
    check_references(tables | outputs, report)
    if report.failures:
        report.observations.append("Linked business checks were blocked by broken foreign keys.")
        return report

    for name, frame in tables.items():
        if name == "inventory_events":
            continue
        amounts = frame.filter(regex=r"(_cases$|_qty$|_quantity$|^cases_per_day$|^available_doors$|^chamber_capacity$|^distance_km$)")
        if len(amounts.columns):
            numeric_amounts = amounts.apply(pd.to_numeric, errors="coerce")
            report.record(f"{name}: no negative quantities", numeric_amounts.lt(0).sum().sum())
    for name, column in (("purchase_order_lines", "ordered_cases"), ("asns", "shipped_cases"),
                         ("goods_receipts", "grn_qty"), ("planned_arrival_po_allocations", "allocated_cases")):
        report.require(f"{name}: {column} is positive", tables[name][column].gt(0))

    lines, receipts = validate_flow(tables, report)
    validate_planning(tables, lines, report)
    validate_facilities(tables, lines, report)
    validate_receipt_history(tables, receipts, report)
    if outputs and not report.failures:
        validate_forecasts(tables, outputs, receipts, report)
    elif outputs:
        report.observations.append("Forecast reconciliation was blocked by source business-rule failures.")
    if features_dir is not None and not report.failures:
        validate_ml_features(tables, outputs, features_dir, report)
    return report


def write_reports(report, report_dir):
    report_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(asdict(check) for check in report.checks).to_csv(report_dir / "data_quality_checks.csv", index=False)
    lines = [
        "# InboundIQ data quality report",
        "",
        f"**{len(report.checks) - report.failures} passed, {report.failures} failed**",
        "",
        "Violations count rows, keys or values as described by each check. "
        "The checks do not change or drop records. For a failure, fix the source and rerun validation.",
        "",
        "## Check results",
        "",
        "| Check | Status | Violations | Details |",
        "| --- | --- | ---: | --- |",
    ]
    for check in report.checks:
        detail = check.detail.replace("|", "\\|").replace("\n", " ")
        lines.append(f"| {check.name} | {check.status} | {check.violations:,} | {detail} |")
    lines.extend(["", "## Source observations", "", *[f"- {item}" for item in report.observations]])
    if not report.forecast_requested:
        lines.extend(["", "## Pending Phase 4", "", *[f"- {item}" for item in PENDING]])
    (report_dir / "data_quality_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=RAW_DATA_DIR)
    parser.add_argument("--report-dir", type=Path, default=REPORTS_DIR)
    parser.add_argument("--forecast-dir", type=Path, nargs="?", const=PROCESSED_DATA_DIR,
                        help="Also validate forecast outputs (default directory: data/processed).")
    parser.add_argument("--features-dir", type=Path, nargs="?", const=PROCESSED_DATA_DIR,
                        help="Also validate Phase 5 feature exports (implies forecast validation).")
    args = parser.parse_args()
    report = validate_data(args.raw_dir, args.forecast_dir, args.features_dir)
    write_reports(report, args.report_dir)
    print(f"Data quality: {len(report.checks) - report.failures} passed, {report.failures} failed.")
    for check in report.checks:
        if check.status == "FAIL":
            print(f"FAIL: {check.name} ({check.violations:,}) {check.detail}".rstrip())
    print(f"Reports: {args.report_dir / 'data_quality_report.md'} and {args.report_dir / 'data_quality_checks.csv'}")
    return int(bool(report.failures))


if __name__ == "__main__":
    raise SystemExit(main())

"""Explore validated synthetic inbound data and write a reproducible report."""

from __future__ import annotations

import argparse
import calendar
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.data_generation.generate_data import HISTORY_END, HISTORY_START
from src.utils.config import RAW_DATA_DIR, REPORTS_DIR
from src.validation.schema import SOURCE_SCHEMAS

EDA_COLUMNS = {
    "appointment_asns": ("appointment_id", "asn_id", "linked_at"),
    "asns": ("asn_id", "shipment_id", "po_line_id", "shipment_date", "available_at"),
    "categories": ("category_id", "category_name"),
    "dc_capacity": (
        "dc_id", "capacity_date", "cases_per_day", "overtime_cases", "actual_inbound_cases",
        "queued_cases", "unprocessed_cases", "staff_count", "shifts", "maintenance_flag",
    ),
    "dc_chambers": ("chamber_id", "dc_id", "chamber_name"),
    "dc_storage_capacity": (
        "dc_id", "chamber_id", "capacity_date", "storage_capacity_cuft", "used_storage_cuft",
        "available_storage_cuft", "overflow_storage_cuft",
    ),
    "distribution_centres": ("dc_id", "location", "region"),
    "dock_appointments": ("appointment_id", "appointment_date", "appointment_status", "available_at"),
    "fiscal_calendar": ("calendar_date", "fiscal_year", "fiscal_week", "holiday_flag", "day_of_week"),
    "future_receipt_ground_truth": ("receipt_date", "actual_received_cases", "information_class"),
    "goods_receipts": (
        "grn_id", "po_line_id", "dc_id", "receipt_date", "shipment_id", "grn_qty",
        "actual_arrival_at", "posted_at", "rejected_cases",
    ),
    "inventory_availability": (
        "dc_id", "sku_id", "inventory_date", "on_hand_cases", "available_cases",
        "safety_stock_cases", "unmet_demand_cases", "shortage_cases", "stockout_flag",
    ),
    "inbound_plans": ("dc_id", "category_id", "mabd", "planned_cases", "available_at"),
    "daily_inbound_actuals": ("dc_id", "category_id", "calendar_date", "received_cases"),
    "physical_shipments": (
        "shipment_id", "po_line_id", "carrier_id", "transport_mode", "shipped_cases",
        "dispatch_date", "physical_arrival_at", "distance_miles", "origin_country", "disruption_flag",
    ),
    "purchase_order_line_status": (
        "po_line_id", "status", "received_cases", "cancelled_cases", "remaining_open_cases",
    ),
    "purchase_order_lines": (
        "po_line_id", "po_id", "sku_id", "category_id", "dc_id", "ordered_cases", "due_date",
        "promotional_flag", "urgent_flag",
    ),
    "purchase_orders": ("po_id", "supplier_id", "po_creation_date"),
    "shipment_events": ("shipment_id", "event_type", "available_at"),
    "skus": ("sku_id", "category_id", "velocity", "seasonality_class", "temperature_zone", "volume_cuft"),
    "supplier_simulator_parameters": ("supplier_id", "archetype"),
    "suppliers": ("supplier_id", "supplier_country"),
}

DATE_FIELDS = {
    "appointment_asns": ("linked_at",),
    "asns": ("shipment_date", "available_at"),
    "dc_capacity": ("capacity_date",),
    "dc_storage_capacity": ("capacity_date",),
    "dock_appointments": ("appointment_date", "available_at"),
    "fiscal_calendar": ("calendar_date",),
    "future_receipt_ground_truth": ("receipt_date",),
    "goods_receipts": ("receipt_date", "actual_arrival_at", "posted_at"),
    "inbound_plans": ("mabd", "available_at"),
    "daily_inbound_actuals": ("calendar_date",),
    "physical_shipments": ("dispatch_date", "physical_arrival_at"),
    "purchase_order_lines": ("due_date",),
    "purchase_orders": ("po_creation_date",),
    "shipment_events": ("available_at",),
}

DELAY_BANDS = ("Early", "On time", "1–2 days", "3–5 days", "6–14 days", "15–30 days", ">30 days")
DELAY_CUTS = (-np.inf, -1, 0, 2, 5, 14, 30, np.inf)
CAPACITY_BANDS = ("Under 70%", "70–90%", "90–100%", "Over 100%", "Over 150%")
CAPACITY_CUTS = (-np.inf, .7, .9, 1, 1.5, np.inf)


def _require_recent_validation(raw_dir: Path, reports_dir: Path) -> int:
    check_path = reports_dir / "data_quality_checks.csv"
    if not check_path.is_file():
        raise FileNotFoundError(
            f"Missing {check_path}; run python -m src.validation.validate_data first."
        )
    source_files = list(raw_dir.glob("*.csv"))
    if not source_files:
        raise FileNotFoundError(f"No source CSV files found in {raw_dir}.")
    newest_source = max(path.stat().st_mtime for path in source_files)
    if check_path.stat().st_mtime < newest_source:
        raise RuntimeError("Source CSVs changed after validation; rerun the data validator before EDA.")
    checks = pd.read_csv(check_path, usecols=["status"])
    failures = int(checks.status.ne("PASS").sum())
    if checks.empty or failures:
        raise RuntimeError(
            f"EDA requires a passing data-quality report; found {failures} failed or invalid checks."
        )
    return len(checks)


def _load_tables(raw_dir: Path) -> dict[str, pd.DataFrame]:
    tables = {}
    for name, columns in EDA_COLUMNS.items():
        if name not in SOURCE_SCHEMAS:
            raise KeyError(f"EDA table {name!r} is not defined in SOURCE_SCHEMAS.")
        schema_columns = {field.name for field in SOURCE_SCHEMAS[name].fields}
        if not set(columns).issubset(schema_columns):
            raise ValueError(f"EDA columns for {name} do not match the shared source schema.")
        path = raw_dir / f"{name}.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Missing required source table: {path}")
        header = pd.read_csv(path, nrows=0).columns
        missing = sorted(set(columns) - set(header))
        if missing:
            raise ValueError(f"{path.name} is missing EDA columns: {', '.join(missing)}")
        frame = pd.read_csv(path, usecols=list(columns))
        for column in DATE_FIELDS.get(name, ()):
            frame[column] = pd.to_datetime(frame[column], errors="coerce")
        tables[name] = frame
    return tables


def _line_outcomes(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    lines = tables["purchase_order_lines"].merge(
        tables["purchase_orders"], on="po_id", validate="many_to_one",
    ).merge(
        tables["categories"], on="category_id", validate="many_to_one",
    )
    receipts = tables["goods_receipts"].groupby("po_line_id", as_index=False).agg(
        received_cases=("grn_qty", "sum"),
        first_arrival=("actual_arrival_at", "min"),
    )
    statuses = tables["purchase_order_line_status"][
        ["po_line_id", "status", "cancelled_cases", "remaining_open_cases"]
    ]
    outcomes = lines.merge(receipts, on="po_line_id", how="left", validate="one_to_one").merge(
        statuses, on="po_line_id", validate="one_to_one",
    )
    outcomes["received_cases"] = outcomes.received_cases.fillna(0)
    outcomes["fill_rate"] = (
        outcomes.received_cases / outcomes.ordered_cases.replace(0, np.nan)
    ).clip(0, 1)
    outcomes["delay_days"] = (
        outcomes.first_arrival.dt.normalize() - outcomes.due_date
    ).dt.days
    return outcomes


def _markdown_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "_No rows._"
    values = frame.fillna("—").astype(str)
    headers = list(values.columns)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in values.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(value.replace("|", "\\|").replace("\n", " ") for value in row) + " |")
    return "\n".join(lines)


def _fmt_percent(value: float) -> str:
    return "n/a" if pd.isna(value) else f"{100 * value:.1f}%"


def _save_figure(fig, path: Path) -> None:
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def _longest_overload_run(capacity: pd.DataFrame) -> int:
    longest = 0
    for _, rows in capacity.sort_values("capacity_date").groupby("dc_id"):
        overloaded = rows.utilization.gt(1).to_numpy()
        run = 0
        for flag in overloaded:
            run = run + 1 if flag else 0
            longest = max(longest, run)
    return longest


def _iqr_outliers(values: pd.Series) -> int:
    values = values.dropna()
    if values.empty:
        return 0
    lower, upper = values.quantile([.25, .75])
    spread = upper - lower
    return int(values.gt(upper + 1.5 * spread).sum())


def _make_charts(tables, outcomes, output_dir: Path) -> list[str]:
    charts_dir = output_dir / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    chart_names = []

    daily = tables["daily_inbound_actuals"].copy()
    daily = daily.loc[daily.calendar_date.ge(HISTORY_START) & daily.calendar_date.lt(HISTORY_END)]
    daily["year"] = daily.calendar_date.dt.year
    annual = daily.groupby("year", as_index=False).received_cases.sum()
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    sns.barplot(data=annual, x="year", y="received_cases", color="#3f7f93", errorbar=None, ax=ax)
    ax.set(title="Historical posted receipts by calendar year", xlabel="Year", ylabel="Received cases")
    name = "annual_receipts.png"
    _save_figure(fig, charts_dir / name)
    chart_names.append(name)

    daily["month"] = daily.calendar_date.dt.month
    monthly = daily.groupby(["category_id", "month"], as_index=False).received_cases.mean()
    category_average = daily.groupby("category_id").received_cases.mean()
    monthly["seasonality_factor"] = monthly.apply(
        lambda row: row.received_cases / category_average.loc[row.category_id]
        if category_average.loc[row.category_id] else 0,
        axis=1,
    )
    names = tables["categories"].set_index("category_id").category_name
    month_order = [calendar.month_abbr[month] for month in range(1, 13)]
    monthly["month_name"] = pd.Categorical(
        monthly.month.map(lambda month: calendar.month_abbr[month]),
        categories=month_order,
        ordered=True,
    )
    categories = sorted(monthly.category_id.unique(), key=lambda category_id: names.loc[category_id])
    fig, axes = plt.subplots(4, 3, figsize=(15, 13), sharey=True, layout="constrained")
    for category_id, ax in zip(categories, axes.flat):
        sns.barplot(
            data=monthly.loc[monthly.category_id.eq(category_id)],
            x="month_name", y="seasonality_factor", order=month_order,
            color="#d29b4d", errorbar=None, ax=ax,
        )
        ax.set(title=names.loc[category_id], xlabel="", ylabel="Relative receipts")
        ax.tick_params(axis="x", rotation=45)
    fig.suptitle("Category-specific monthly receipt seasonality")
    name = "category_monthly_seasonality.png"
    _save_figure(fig, charts_dir / name)
    chart_names.append(name)

    delays = outcomes.delay_days.dropna()
    delay_counts = pd.cut(delays, bins=DELAY_CUTS, labels=DELAY_BANDS).value_counts().reindex(DELAY_BANDS, fill_value=0)
    delay_frame = delay_counts.rename_axis("delay_band").reset_index(name="lines")
    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    sns.barplot(data=delay_frame, x="delay_band", y="lines", color="#bd7844", errorbar=None, ax=ax)
    ax.set(title="First-arrival delay from original due date", xlabel="Delay band", ylabel="PO lines")
    ax.tick_params(axis="x", rotation=20)
    name = "arrival_delay_distribution.png"
    _save_figure(fig, charts_dir / name)
    chart_names.append(name)

    category_fill = outcomes.groupby("category_name", as_index=False).agg(
        line_fill_rate=("fill_rate", "mean"),
    ).sort_values("line_fill_rate")
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    sns.barplot(
        data=category_fill, x="line_fill_rate", y="category_name",
        color="#6e9a6f", errorbar=None, ax=ax,
    )
    ax.set(xlim=(0, 1), title="Mean received-to-ordered rate by category", xlabel="Line-level fill rate", ylabel="")
    name = "fulfillment_by_category.png"
    _save_figure(fig, charts_dir / name)
    chart_names.append(name)

    supplier_metrics = _supplier_metrics(tables, outcomes)
    plotted_suppliers = supplier_metrics.dropna(subset=["mean_delay_days", "fill_rate"])
    if not plotted_suppliers.empty:
        archetype_metrics = plotted_suppliers.groupby("archetype", as_index=False).agg(
            mean_fill_rate=("fill_rate", "mean"),
            mean_delay_days=("mean_delay_days", "mean"),
        )
        fig, axes = plt.subplots(1, 2, figsize=(13, 6), layout="constrained")
        sns.barplot(
            data=archetype_metrics.sort_values("mean_fill_rate"),
            x="mean_fill_rate", y="archetype", color="#6e9a6f", errorbar=None, ax=axes[0],
        )
        axes[0].set(xlim=(0, 1), title="Mean fill rate by supplier profile", xlabel="Fill rate", ylabel="")
        sns.barplot(
            data=archetype_metrics.sort_values("mean_delay_days"),
            x="mean_delay_days", y="archetype", color="#bd7844", errorbar=None, ax=axes[1],
        )
        axes[1].set(title="Mean arrival delay by supplier profile", xlabel="Delay (days)", ylabel="")
        name = "supplier_delay_fill.png"
        _save_figure(fig, charts_dir / name)
        chart_names.append(name)

    capacity = _capacity_metrics(tables)
    annual_capacity = capacity.assign(
        year=capacity.capacity_date.dt.year,
    ).groupby(["dc_id", "year"], as_index=False).utilization.mean().merge(
        tables["distribution_centres"], on="dc_id", validate="many_to_one",
    )
    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    sns.barplot(
        data=annual_capacity, x="year", y="utilization", hue="location",
        errorbar=None, ax=ax,
    )
    ax.set(title="Annual average receiving-capacity utilization", xlabel="Year", ylabel="Actual / standard capacity")
    name = "capacity_utilization.png"
    _save_figure(fig, charts_dir / name)
    chart_names.append(name)

    confirmations = tables["shipment_events"].event_type.value_counts().rename_axis("event_type").reset_index(name="events")
    confirmations = confirmations.loc[confirmations.event_type.isin((
        "neither_confirmation", "appointment_only", "asn_only", "asn_and_appointment",
    ))]
    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    sns.barplot(
        data=confirmations, x="event_type", y="events",
        color="#8264a0", errorbar=None, ax=ax,
    )
    ax.set(title="Shipment ASN and appointment combinations", xlabel="Confirmation combination", ylabel="Shipment events")
    ax.tick_params(axis="x", rotation=15)
    name = "shipment_confirmation_combinations.png"
    _save_figure(fig, charts_dir / name)
    chart_names.append(name)

    shipments = tables["physical_shipments"].copy()
    shipments["transit_days"] = (
        shipments.physical_arrival_at.dt.normalize() - shipments.dispatch_date
    ).dt.days
    transit_summary = shipments.groupby("transport_mode").transit_days.agg(
        median_days="median",
        p90_days=lambda values: values.quantile(.9),
    ).reset_index().melt(
        id_vars="transport_mode", var_name="statistic", value_name="transit_days",
    )
    transit_summary["statistic"] = transit_summary.statistic.map({
        "median_days": "Median", "p90_days": "90th percentile",
    })
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    sns.barplot(
        data=transit_summary, x="transport_mode", y="transit_days", hue="statistic",
        errorbar=None, ax=ax,
    )
    ax.set(title="Typical transit duration by transport mode", xlabel="Transport mode", ylabel="Transit days")
    name = "transit_by_mode.png"
    _save_figure(fig, charts_dir / name)
    chart_names.append(name)

    inventory = tables["inventory_availability"].merge(
        tables["distribution_centres"][["dc_id", "location"]], on="dc_id", validate="many_to_one",
    )
    stockouts = inventory.groupby("location", as_index=False).stockout_flag.mean()
    storage = tables["dc_storage_capacity"].merge(
        tables["dc_chambers"][["chamber_id", "chamber_name"]], on="chamber_id", validate="many_to_one",
    )
    overflow = storage.groupby("chamber_name", as_index=False).overflow_storage_cuft.sum()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    sns.barplot(
        data=stockouts, x="location", y="stockout_flag",
        color="#c27c72", errorbar=None, ax=axes[0],
    )
    axes[0].set(title="Share of SKU-day stockout snapshots", xlabel="DC", ylabel="Stockout share")
    axes[0].tick_params(axis="x", rotation=20)
    sns.barplot(
        data=overflow, x="chamber_name", y="overflow_storage_cuft",
        color="#d29b4d", errorbar=None, ax=axes[1],
    )
    axes[1].set(title="Cumulative storage overflow volume", xlabel="Storage zone", ylabel="Cubic feet")
    name = "inventory_stockouts_and_overflow.png"
    _save_figure(fig, charts_dir / name)
    chart_names.append(name)

    correlations = _daily_relationships(tables, outcomes)["target_correlations"].rename_axis(
        "measure",
    ).reset_index(name="spearman_rho")
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    sns.barplot(
        data=correlations, x="spearman_rho", y="measure",
        color="#8264a0", errorbar=None, ax=ax,
    )
    ax.set(title="Daily measure associations with receipts", xlabel="Spearman correlation", ylabel="")
    name = "daily_relationships.png"
    _save_figure(fig, charts_dir / name)
    chart_names.append(name)
    return chart_names


def _supplier_metrics(tables, outcomes):
    observed = outcomes.groupby("supplier_id").agg(
        line_count=("po_line_id", "nunique"),
        ordered_cases=("ordered_cases", "sum"),
        received_cases=("received_cases", "sum"),
        mean_delay_days=("delay_days", "mean"),
        on_time_rate=("delay_days", lambda values: values.dropna().le(0).mean()),
        cancellation_rate=("cancelled_cases", lambda values: values.gt(0).mean()),
    )
    observed["fill_rate"] = (
        observed.received_cases / observed.ordered_cases.replace(0, np.nan)
    ).clip(0, 1)
    line_suppliers = outcomes[["po_line_id", "supplier_id"]]
    physical = tables["physical_shipments"].merge(line_suppliers, on="po_line_id", validate="many_to_one")
    physical["has_asn"] = physical.shipment_id.isin(tables["asns"].shipment_id)
    route_metrics = physical.groupby("supplier_id").agg(
        shipment_count=("shipment_id", "nunique"),
        asn_coverage=("has_asn", "mean"),
    )
    split = physical.groupby(["supplier_id", "po_line_id"]).shipment_id.nunique().gt(1)
    route_metrics["split_shipment_rate"] = split.groupby(level=0).mean()
    profiles = tables["supplier_simulator_parameters"]
    return observed.join(route_metrics, how="left").reset_index().merge(
        profiles, on="supplier_id", how="left", validate="one_to_one",
    )


def _capacity_metrics(tables):
    capacity = tables["dc_capacity"].copy()
    capacity = capacity.loc[
        capacity.capacity_date.ge(HISTORY_START) & capacity.capacity_date.lt(HISTORY_END)
    ].merge(tables["distribution_centres"], on="dc_id", validate="many_to_one")
    capacity["utilization"] = (
        capacity.actual_inbound_cases / capacity.cases_per_day.replace(0, np.nan)
    )
    capacity["utilization_band"] = pd.cut(
        capacity.utilization, bins=CAPACITY_CUTS, labels=CAPACITY_BANDS, include_lowest=True,
    )
    return capacity


def _daily_relationships(tables, outcomes):
    daily = tables["daily_inbound_actuals"].groupby(
        ["dc_id", "calendar_date"], as_index=False,
    ).received_cases.sum()
    capacity = tables["dc_capacity"].rename(columns={"capacity_date": "calendar_date"})
    daily = daily.merge(
        capacity[["dc_id", "calendar_date", "cases_per_day", "overtime_cases"]],
        on=["dc_id", "calendar_date"], how="left", validate="one_to_one",
    )
    planned = tables["inbound_plans"].groupby(
        ["dc_id", "mabd"], as_index=False,
    ).planned_cases.sum().rename(columns={"mabd": "calendar_date"})
    daily = daily.merge(planned, on=["dc_id", "calendar_date"], how="left", validate="one_to_one")
    due_orders = outcomes.assign(
        promotional_cases=np.where(outcomes.promotional_flag, outcomes.ordered_cases, 0),
    ).groupby(["dc_id", "due_date"], as_index=False).agg(
        due_order_cases=("ordered_cases", "sum"),
        promotional_order_cases=("promotional_cases", "sum"),
    ).rename(columns={"due_date": "calendar_date"})
    daily = daily.merge(due_orders, on=["dc_id", "calendar_date"], how="left", validate="one_to_one")
    daily = daily.sort_values(["dc_id", "calendar_date"])
    grouped = daily.groupby("dc_id").received_cases
    daily["previous_day_receipts"] = grouped.shift(1)
    daily["previous_7_day_average"] = grouped.transform(
        lambda values: values.shift(1).rolling(7, min_periods=3).mean(),
    )
    columns = [
        "received_cases", "planned_cases", "due_order_cases", "promotional_order_cases",
        "cases_per_day", "overtime_cases", "previous_day_receipts", "previous_7_day_average",
    ]
    correlation = daily[columns].fillna(0).corr(method="spearman")
    target_correlations = correlation["received_cases"].drop("received_cases").sort_values(
        key=lambda values: values.abs(), ascending=False,
    )
    return {"daily": daily, "correlation": correlation, "target_correlations": target_correlations}


def _report_text(tables, outcomes, supplier_metrics, capacity, relationships, validation_checks, charts):
    daily_actuals = tables["daily_inbound_actuals"]
    dates = daily_actuals.calendar_date
    categories = tables["categories"].set_index("category_id").category_name
    actuals = daily_actuals.loc[dates.ge(HISTORY_START) & dates.lt(HISTORY_END)].copy()
    actuals["year"] = actuals.calendar_date.dt.year
    actuals["month"] = actuals.calendar_date.dt.month
    annual = actuals.groupby("year", as_index=False).received_cases.sum()
    annual["year_over_year"] = annual.received_cases.pct_change().map(
        lambda value: "—" if pd.isna(value) else f"{value:+.1%}",
    )
    annual["received_cases"] = annual.received_cases.map(lambda value: f"{value:,.0f}")

    monthly_mean = actuals.groupby(["category_id", "month"]).received_cases.mean()
    base = actuals.groupby("category_id").received_cases.mean()
    seasonality = monthly_mean.div(base, level="category_id").rename("factor").reset_index()
    peak_rows = []
    for category_id, rows in seasonality.groupby("category_id"):
        peak = rows.loc[rows.factor.idxmax()]
        trough = rows.loc[rows.factor.idxmin()]
        peak_rows.append((
            categories.loc[category_id], calendar.month_name[int(peak.month)],
            float(peak.factor), calendar.month_name[int(trough.month)], f"{trough.factor:.2f}×",
        ))
    peak_table = pd.DataFrame(
        peak_rows, columns=["Category", "Peak receipt month", "_peak_factor", "Low month", "Low vs average"],
    ).sort_values("_peak_factor", ascending=False)
    peak_table["Peak vs category average"] = peak_table.pop("_peak_factor").map(lambda value: f"{value:.2f}×")
    peak_table = peak_table[
        ["Category", "Peak receipt month", "Peak vs category average", "Low month", "Low vs average"]
    ]

    delays = outcomes.delay_days.dropna()
    delay_counts = pd.cut(delays, bins=DELAY_CUTS, labels=DELAY_BANDS).value_counts().reindex(
        DELAY_BANDS, fill_value=0,
    )
    delay_table = pd.DataFrame({
        "Delay band": delay_counts.index,
        "PO lines": delay_counts.values,
        "Share": [f"{value:.1%}" for value in delay_counts / max(1, delay_counts.sum())],
    })
    delivered = outcomes.first_arrival.notna()
    supplier_by_archetype = supplier_metrics.groupby("archetype", as_index=False).agg(
        suppliers=("supplier_id", "nunique"),
        lines=("line_count", "sum"),
        mean_fill_rate=("fill_rate", "mean"),
        on_time_rate=("on_time_rate", "mean"),
        asn_coverage=("asn_coverage", "mean"),
        split_shipment_rate=("split_shipment_rate", "mean"),
    )
    for column in ("mean_fill_rate", "on_time_rate", "asn_coverage", "split_shipment_rate"):
        supplier_by_archetype[column] = supplier_by_archetype[column].map(_fmt_percent)
    supplier_by_archetype = supplier_by_archetype.rename(columns={
        "archetype": "Simulator profile", "suppliers": "Suppliers", "lines": "PO lines",
        "mean_fill_rate": "Observed fill rate", "on_time_rate": "Observed on-time rate",
        "asn_coverage": "Observed ASN coverage", "split_shipment_rate": "Observed split rate",
    })

    fill_by_category = outcomes.groupby("category_name", as_index=False).agg(
        lines=("po_line_id", "nunique"), mean_fill_rate=("fill_rate", "mean"),
        cases_ordered=("ordered_cases", "sum"), cases_received=("received_cases", "sum"),
    ).sort_values("mean_fill_rate")
    fill_by_category["mean_fill_rate"] = fill_by_category.mean_fill_rate.map(_fmt_percent)
    fill_by_category["cases_ordered"] = fill_by_category.cases_ordered.map(lambda value: f"{value:,.0f}")
    fill_by_category["cases_received"] = fill_by_category.cases_received.map(lambda value: f"{value:,.0f}")
    fill_by_category = fill_by_category.rename(columns={
        "category_name": "Category", "lines": "PO lines", "mean_fill_rate": "Mean fill rate",
        "cases_ordered": "Ordered cases", "cases_received": "Received cases",
    })

    capacity_summary = capacity.groupby("utilization_band", observed=False).size().reindex(
        CAPACITY_BANDS, fill_value=0,
    )
    capacity_table = pd.DataFrame({
        "Utilization band": capacity_summary.index,
        "DC-days": capacity_summary.values,
        "Share": [f"{value:.1%}" for value in capacity_summary / max(1, len(capacity))],
    })
    dc_capacity = capacity.groupby("location").agg(
        dc_days=("capacity_date", "size"),
        mean_utilization=("utilization", "mean"),
        overloaded_days=("utilization", lambda values: int(values.gt(1).sum())),
        queued_cases=("queued_cases", "sum"),
        unprocessed_cases=("unprocessed_cases", "sum"),
    ).reset_index()
    dc_capacity["mean_utilization"] = dc_capacity.mean_utilization.map(_fmt_percent)
    dc_capacity[["queued_cases", "unprocessed_cases"]] = dc_capacity[
        ["queued_cases", "unprocessed_cases"]
    ].apply(lambda column: column.map(lambda value: f"{value:,.0f}"))
    dc_capacity = dc_capacity.rename(columns={
        "location": "DC", "dc_days": "Historical days", "mean_utilization": "Mean standard-capacity use",
        "overloaded_days": "Overloaded days", "queued_cases": "Queued cases", "unprocessed_cases": "Unprocessed cases",
    })

    shipments = tables["physical_shipments"].copy()
    shipments["transit_days"] = (
        shipments.physical_arrival_at.dt.normalize() - shipments.dispatch_date
    ).dt.days
    route_table = shipments.groupby(["transport_mode", "origin_country"], as_index=False).agg(
        portions=("shipment_id", "nunique"),
        median_transit_days=("transit_days", "median"),
        p90_transit_days=("transit_days", lambda values: values.quantile(.9)),
        median_distance_miles=("distance_miles", "median"),
        disruption_share=("disruption_flag", "mean"),
    ).sort_values(["transport_mode", "portions"], ascending=[True, False])
    route_table["median_distance_miles"] = route_table.median_distance_miles.map(lambda value: f"{value:,.0f}")
    route_table["disruption_share"] = route_table.disruption_share.map(_fmt_percent)
    route_table = route_table.rename(columns={
        "transport_mode": "Mode", "origin_country": "Origin", "portions": "Shipment portions",
        "median_transit_days": "Median transit days", "p90_transit_days": "P90 transit days",
        "median_distance_miles": "Median miles", "disruption_share": "Disruption-flag share",
    })

    event_counts = tables["shipment_events"].event_type.value_counts()
    confirmation_names = {
        "asn_and_appointment": "ASN and appointment",
        "asn_only": "ASN only",
        "appointment_only": "Appointment only",
        "neither_confirmation": "Neither",
    }
    confirmation_table = pd.DataFrame([
        (label, int(event_counts.get(event, 0)),
         _fmt_percent(event_counts.get(event, 0) / max(1, sum(event_counts.get(key, 0) for key in confirmation_names))))
        for event, label in confirmation_names.items()
    ], columns=["Confirmation type", "Shipment portions", "Share"])

    inventory = tables["inventory_availability"]
    storage = tables["dc_storage_capacity"]
    stockout_share = inventory.stockout_flag.mean()
    shortage_days = int(inventory.shortage_cases.gt(0).sum())
    overflow_rows = int(storage.overflow_storage_cuft.gt(0).sum())
    overflow_max = storage.overflow_storage_cuft.max()
    daily_zero_share = actuals.received_cases.eq(0).mean()
    sku_coverage = outcomes.sku_id.nunique() / max(1, tables["skus"].sku_id.nunique())
    unresolved = outcomes.status.isin(("open", "overdue", "partially_fulfilled")).sum()

    annual_numbers = actuals.groupby("year").received_cases.sum()
    yoy = annual_numbers.pct_change().dropna()
    yoy_text = ", ".join(f"{year}: {value:+.1%}" for year, value in yoy.items()) or "not enough years"
    first_peak = peak_table.iloc[0] if not peak_table.empty else None
    max_overload_run = _longest_overload_run(capacity)
    correlations = relationships["target_correlations"].head(6).rename_axis("Measure").reset_index(name="Spearman rho")
    correlations["Spearman rho"] = correlations["Spearman rho"].map(lambda value: f"{value:+.2f}")
    outliers = pd.DataFrame([
        ("Ordered cases per PO line", _iqr_outliers(outcomes.ordered_cases)),
        ("Received cases per GRN", _iqr_outliers(tables["goods_receipts"].grn_qty)),
        ("Transit duration", _iqr_outliers(shipments.transit_days)),
    ], columns=["Measure", "Above IQR upper fence"])
    future = tables["future_receipt_ground_truth"]
    future_only = bool(
        future.receipt_date.ge(HISTORY_END).all()
        and future.information_class.eq("ground_truth_only").all()
    )

    recommendations = []
    if daily_zero_share > .25:
        recommendations.append(
            f"Daily actuals are zero on {daily_zero_share:.1%} of DC-category-days; keep a zero-inflation indicator or separate receipt-occurrence task."
        )
    if first_peak is not None and float(first_peak["Peak vs category average"].replace("×", "")) >= 1.5:
        recommendations.append(
            f"Seasonality is category-specific: {first_peak['Category']} peaks in {first_peak['Peak receipt month']} at {first_peak['Peak vs category average']} its average. Add retail month/week and category-specific seasonal features."
        )
    if delays.gt(30).any():
        recommendations.append(
            f"{int(delays.gt(30).sum()):,} delivered lines arrived more than 30 days after due date; review supplier and route causes and retain these valid long-delay outcomes rather than automatically dropping or capping them."
        )
    if len(yoy) and yoy.gt(0).all():
        recommendations.append(
            f"Receipt volume increased in every year ({yoy_text}); confirm this growth trend is intentional before comparing raw volumes across years or treating the series as stationary."
        )
    if capacity.utilization.gt(1).any():
        recommendations.append(
            f"{int(capacity.utilization.gt(1).sum()):,} historical DC-days exceeded standard receiving capacity; use point-in-time capacity, staffing, overtime, and backlog features."
        )
    if overflow_rows:
        recommendations.append(
            f"{overflow_rows:,} storage snapshots record overflow; preserve overflow volume as an operational signal and investigate unusually persistent cases."
        )
    if unresolved:
        recommendations.append(
            f"{unresolved:,} lines remain open, overdue, or partially fulfilled; model unresolved status separately from confirmed zero delivery."
        )
    if not recommendations:
        recommendations.append("No threshold-based data improvement alert was triggered; inspect the category and supplier tables for finer-grained patterns.")

    report_lines = [
        "# Synthetic US retail inbound data: EDA",
        "",
        "This report describes the validated source CSVs. It does not change source data, train a model, or implement a forecast.",
        "",
        f"- Historical interval: **{HISTORY_START.date()} through {(HISTORY_END - pd.Timedelta(days=1)).date()}**.",
        f"- Validation checks in the latest report: **{validation_checks:,} passed; 0 failed**.",
        f"- Daily actuals contain **{len(actuals):,} of {len(tables['distribution_centres']) * len(tables['categories']) * (HISTORY_END - HISTORY_START).days:,} expected DC × category × day rows**.",
        f"- SKU transaction coverage: **{sku_coverage:.1%}** of the SKU master appears in PO lines.",
        "",
        "## Dataset coverage and annual pattern",
        "",
        f"- PO lines: **{len(outcomes):,}**; receipt records: **{len(tables['goods_receipts']):,}**; shipment portions: **{shipments.shipment_id.nunique():,}**.",
        f"- Calendar days with zero receipts across the complete DC-category grid: **{daily_zero_share:.1%}**.",
        f"- Historical year-over-year receipt-case changes: **{yoy_text}**.",
        "",
        _markdown_table(annual.rename(columns={"year": "Year", "received_cases": "Received cases", "year_over_year": "YoY change"})),
        "",
        "## Seasonal patterns",
        "",
        "Each category's bar chart normalizes monthly average receipts by that category's daily mean; it shows inbound timing, not consumer demand.",
        "",
        _markdown_table(peak_table),
        "",
        "## Supplier behavior, delays, and fulfillment",
        "",
        f"- Lines with a physical first arrival: **{int(delivered.sum()):,}**; unresolved/open/overdue/partial lines: **{unresolved:,}**.",
        f"- Mean line fill rate (including lines with no receipts): **{outcomes.fill_rate.mean():.1%}**; mean fill on lines with a receipt: **{outcomes.loc[delivered, 'fill_rate'].mean():.1%}**.",
        f"- Delivered-line delay median / 90th percentile: **{delays.median():.1f} / {delays.quantile(.9):.1f} days**.",
        "",
        _markdown_table(delay_table),
        "",
        "Observed supplier outcomes grouped by simulator archetype (archetype is generator metadata, not a model feature):",
        "",
        _markdown_table(supplier_by_archetype),
        "",
        "Fill rate by category:",
        "",
        _markdown_table(fill_by_category),
        "",
        "## Transportation, shipment confirmation, and capacity",
        "",
        _markdown_table(route_table),
        "",
        _markdown_table(confirmation_table),
        "",
        f"- Standard-capacity overloads: **{int(capacity.utilization.gt(1).sum()):,} DC-days**; longest consecutive overload run: **{max_overload_run} days**.",
        f"- Historical storage snapshots with overflow: **{overflow_rows:,}**; maximum recorded overflow: **{overflow_max:,.1f} cubic feet**.",
        "",
        _markdown_table(capacity_table),
        "",
        _markdown_table(dc_capacity),
        "",
        "## Inventory, relationships, and potential anomalies",
        "",
        f"- SKU-day stockout share: **{stockout_share:.1%}**; SKU-days below safety stock: **{shortage_days:,}**.",
        f"- Future ground truth is separated from history and marked `ground_truth_only`: **{future_only}** ({len(future):,} rows).",
        f"- IQR upper-fence counts are candidates for review, not automatic data errors:",
        "",
        _markdown_table(outliers),
        "",
        "Spearman associations with same-day receipts (descriptive only; same-day outcomes are not point-in-time features):",
        "",
        _markdown_table(correlations),
        "",
        "## Leakage safeguards",
        "",
        "- `grn_qty`, `actual_arrival_at`, `posted_at`, and future ground-truth outcomes are labels or outcomes; only use them as predictors when their availability timestamp precedes the prediction cutoff.",
        "- Supplier simulator parameters (including archetype) are generator settings and should not be used as production model inputs.",
        "- The same-day correlations above are exploratory. Candidate features must be rebuilt from records available at T-1/T-7, respecting `available_at`, `posted_at`, and `linked_at`.",
        f"- Future ground-truth separation check: **{'passed' if future_only else 'FAILED'}**.",
        "",
        "## Data improvement suggestions",
        "",
        *[f"- {item}" for item in recommendations],
        "- Preserve unresolved orders as unknown outcomes until their observation window closes; do not convert open orders into confirmed non-deliveries.",
        "- Compare intended simulator assumptions with observed rates by year, supplier × category, supplier × DC, and carrier × route before using these values as training labels.",
        "",
        "## Feature engineering recommendations (for a later phase)",
        "",
        "- Consider retail fiscal week/period, US holiday distance, category-specific seasonal factors, and SKU lifecycle age.",
        "- Consider lagged inbound volume, rolling receipt rates, and same-DC/category prior-year comparisons, computed only from dates and postings available before each cutoff.",
        "- Consider supplier/category/DC reliability, fill, delay variability, ASN coverage, split rates, carrier/mode transit history, and disruption exposure using strictly historical windows.",
        "- Consider point-in-time receiving capacity, staffed shifts, overtime, queued cases, and storage overflow; keep actual future load and receipt outcomes out of forecast inputs.",
        "",
        "## Charts",
        "",
        *[f"![{name.replace('_', ' ').removesuffix('.png').title()}](charts/{name})" for name in charts],
        "",
        "## Reproducibility",
        "",
        "Run `python -m src.analysis.eda` from the project root after a fresh successful validation. Charts use deterministic group-by summaries; EDA reads source CSVs and writes only this report and its bar charts.",
        "",
    ]
    return "\n".join(report_lines)


def run_eda(raw_dir: Path = RAW_DATA_DIR, reports_dir: Path = REPORTS_DIR) -> Path:
    raw_dir = Path(raw_dir)
    reports_dir = Path(reports_dir)
    validation_checks = _require_recent_validation(raw_dir, reports_dir)
    tables = _load_tables(raw_dir)
    outcomes = _line_outcomes(tables)
    supplier_metrics = _supplier_metrics(tables, outcomes)
    capacity = _capacity_metrics(tables)
    relationships = _daily_relationships(tables, outcomes)
    output_dir = reports_dir / "eda"
    charts = _make_charts(tables, outcomes, output_dir)
    report = _report_text(
        tables, outcomes, supplier_metrics, capacity, relationships, validation_checks, charts,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "eda_report.md"
    report_path.write_text(report, encoding="utf-8")
    return report_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=RAW_DATA_DIR)
    parser.add_argument("--reports-dir", type=Path, default=REPORTS_DIR)
    args = parser.parse_args()
    try:
        report_path = run_eda(args.raw_dir, args.reports_dir)
    except (FileNotFoundError, RuntimeError, ValueError, KeyError) as error:
        parser.error(str(error))
    print(f"EDA report: {report_path}")
    print(f"EDA charts: {report_path.parent / 'charts'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

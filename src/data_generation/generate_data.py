"""Generate reproducible, linked synthetic US retail inbound-planning data."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.utils.config import (
    N_CARRIERS,
    N_PURCHASE_ORDERS,
    N_SKUS,
    N_SUPPLIERS,
    RANDOM_SEED,
    RAW_DATA_DIR,
)

DAY = pd.Timedelta(days=1)
WARMUP_START = pd.Timestamp("2021-01-01")
HISTORY_START = pd.Timestamp("2022-01-01")
HISTORY_END = pd.Timestamp("2026-01-01")
SIMULATION_END = pd.Timestamp("2026-05-01")
CALENDAR_END = pd.Timestamp("2026-06-30")
APPOINTMENT_SEARCH_DAYS = 14

COUNTRIES = ("United States", "China", "India", "Bangladesh", "Vietnam", "Mexico", "Canada")
CATEGORIES = (
    "Grocery", "Apparel", "Homeware", "Electronics", "Health & Beauty", "Frozen",
    "Produce", "Beverages", "Seasonal", "Pet Care", "Toys", "Household",
)
DC_INFO = (
    ("Ontario DC", "Ontario", "West", "America/Los_Angeles", 34.0633, -117.6509),
    ("Dallas DC", "Dallas", "South", "America/Chicago", 32.7767, -96.7970),
    ("Chicago DC", "Chicago", "Midwest", "America/Chicago", 41.8781, -87.6298),
    ("Atlanta DC", "Atlanta", "Southeast", "America/New_York", 33.7490, -84.3880),
    ("Newark DC", "Newark", "Northeast", "America/New_York", 40.7357, -74.1724),
)
PLANNER_NAMES = (
    "Avery Brooks", "Jordan Rivera", "Morgan Bailey", "Taylor Kim", "Casey Patel",
    "Riley Johnson", "Quinn Davis", "Parker Nguyen", "Cameron Reed", "Skyler Morgan",
    "Drew Chen", "Rowan Garcia", "Emerson Lee", "Finley Shah", "Harper Wilson",
)
PRODUCTS = {
    "Grocery": ("Pasta", "Rice", "Olive Oil", "Canned Tomatoes", "Cereal", "Coffee", "Tea", "Flour"),
    "Apparel": ("T-Shirt", "Jeans", "Sweatshirt", "Jacket", "Scarf", "Socks", "Shorts", "Leggings"),
    "Homeware": ("Duvet Set", "Towel", "Storage Box", "Table Lamp", "Bath Mat", "Kitchen Knife", "Cushion", "Curtain"),
    "Electronics": ("Speaker", "USB Cable", "Wireless Mouse", "Power Bank", "Earbuds", "Webcam", "Keyboard", "Adapter"),
    "Health & Beauty": ("Shampoo", "Conditioner", "Body Wash", "Hand Cream", "Sunscreen", "Toothpaste", "Deodorant", "Vitamin"),
    "Frozen": ("Garden Peas", "Pizza", "Fish Fingers", "Ice Cream", "Mixed Berries", "Chicken Nuggets", "Garlic Bread", "Oven Chips"),
    "Produce": ("Bananas", "Apples", "Tomatoes", "Carrots", "Broccoli", "Spinach", "Avocados", "Lemons"),
    "Beverages": ("Cola", "Orange Juice", "Sparkling Water", "Energy Drink", "Iced Tea", "Lemonade", "Coffee", "Oat Milk"),
    "Seasonal": ("Christmas Decor", "Easter Eggs", "Pumpkin Decor", "Valentine Cards", "Fireworks", "Beach Set", "BBQ Set", "Gift Wrap"),
    "Pet Care": ("Dog Biscuits", "Cat Kibble", "Cat Litter", "Bird Seed", "Pet Shampoo", "Cat Treats", "Dog Toys", "Pet Wipes"),
    "Toys": ("Building Blocks", "Plush Bear", "RC Car", "Jigsaw Puzzle", "Board Game", "Colouring Set", "Toy Train", "Science Kit"),
    "Household": ("Laundry Detergent", "Bin Liners", "Kitchen Roll", "Glass Cleaner", "Toilet Paper", "Dishwasher Tablets", "Floor Cleaner", "Rubber Gloves"),
}
PACKS = ("Single", "Value Pack", "Family Pack", "Bulk Pack", "Seasonal Pack", "Premium Pack")
TEMP_ZONES = ("Ambient", "Chilled", "Frozen")
MODES = ("Truck", "Ocean", "Air", "Rail")
SEASONAL_WINDOWS = {
    "Christmas": (8, 9, 10, 11), "Back to School": (6, 7, 8), "Summer": (3, 4, 5, 6),
    "Winter": (8, 9, 10, 11), "Easter": (1, 2, 3), "Halloween": (7, 8, 9),
    "Thanksgiving": (9, 10), "Independence Day": (4, 5, 6), "Black Friday": (9, 10),
}


@dataclass(frozen=True)
class SimulationConfig:
    """Dimensions are configurable for quick tests and larger production runs."""

    n_suppliers: int = N_SUPPLIERS
    n_carriers: int = N_CARRIERS
    n_skus: int = N_SKUS
    inventory_skus_per_dc: int = 12
    plan_frequency: str = "W"


def table(columns: str, rows):
    return pd.DataFrame.from_records(rows, columns=columns.split())


def _us_holidays(dates: pd.DatetimeIndex) -> pd.Series:
    fixed = {
        "01-01": "New Year's Day", "06-19": "Juneteenth", "07-04": "Independence Day",
        "11-11": "Veterans Day", "12-25": "Christmas Day",
    }
    result = dates.strftime("%m-%d").map(fixed)
    for year in sorted(set(dates.year)):
        a = year % 19
        b, c = divmod(year, 100)
        d, e = divmod(b, 4)
        f = (b + 8) // 25
        g = (b - f + 1) // 3
        h = (19 * a + b - d - g + 15) % 30
        i, k = divmod(c, 4)
        ell = (32 + 2 * e + 2 * i - h - k) % 7
        m = (a + 11 * h + 22 * ell) // 451
        easter_value = h + ell - 7 * m + 114
        easter = pd.Timestamp(year=year, month=easter_value // 31, day=easter_value % 31 + 1)
        thanksgiving = pd.Timestamp(year=year, month=11, day=1)
        thanksgiving += pd.Timedelta(days=(3 - thanksgiving.day_of_week) % 7 + 21)
        black_friday = thanksgiving + DAY
        memorial = pd.Timestamp(year=year, month=5, day=31)
        memorial -= pd.Timedelta(days=memorial.day_of_week % 7)
        labor = pd.Timestamp(year=year, month=9, day=1)
        labor += pd.Timedelta(days=(0 - labor.day_of_week) % 7)
        for date, name in ((easter, "Easter"), (thanksgiving, "Thanksgiving"), (black_friday, "Black Friday"),
                           (memorial, "Memorial Day"), (labor, "Labor Day")):
            result = result.where(dates != date, name)
    return result


def _us_retail_calendar(dates: pd.DatetimeIndex):
    """Assign dates to a US 4-5-4 calendar with a 53rd week when required."""
    starts = []
    for year in range(int(dates.min().year) - 2, int(dates.max().year) + 3):
        february_first = pd.Timestamp(year=year, month=2, day=1)
        previous_sunday = february_first - pd.Timedelta(days=(february_first.day_of_week + 1) % 7)
        next_sunday = previous_sunday + pd.Timedelta(days=7)
        start = min((previous_sunday, next_sunday),
                    key=lambda value: abs((value - february_first).days))
        starts.append(start)
    starts = pd.DatetimeIndex(starts)
    start_index = np.searchsorted(starts.values, dates.values, side="right") - 1
    fiscal_start = starts.take(start_index)
    week = ((dates - fiscal_start).days // 7 + 1).astype("int64")
    period = np.searchsorted((4, 9, 13, 17, 22, 26, 30, 35, 39, 43, 48, 52), week) + 1
    period = np.minimum(period, 12)
    return fiscal_start.year.to_numpy(), week, period


def _seasonality(product: str, category: str, month: int) -> float:
    """SKU-level selling periods translated to advance inbound stocking activity."""
    windows = {
        "Christmas": ("Christmas",), "Easter": ("Easter",), "Pumpkin": ("Halloween",),
        "Valentine": ("Valentine",), "Fireworks": ("Independence Day",),
        "Beach": ("Summer",), "BBQ": ("Summer",), "Jacket": ("Winter",),
        "Scarf": ("Winter",), "Shorts": ("Summer",), "Backpack": ("Back to School",),
        "Notebook": ("Back to School",),
    }
    selected = next((name for token, (name,) in windows.items() if token.lower() in product.lower()), None)
    if category == "Toys":
        selected = selected or "Christmas"
    if category == "Apparel":
        selected = selected or ("Back to School" if month in (7, 8, 9) else "Winter")
    if selected:
        months = SEASONAL_WINDOWS.get(selected, ())
        return 1.8 if month in months else 0.78
    if category in ("Grocery", "Beverages", "Household"):
        return 1.12 if month in (11, 12) else (1.05 if month in (6, 7) else 1.0)
    return 1.0


def _reference_tables(rng: np.random.Generator, config: SimulationConfig):
    dates = pd.date_range(WARMUP_START - pd.Timedelta(days=365), CALENDAR_END, freq="D")
    fiscal_year, fiscal_week, fiscal_period = _us_retail_calendar(dates)
    holiday = _us_holidays(dates)
    fiscal = pd.DataFrame({
        "calendar_date": dates, "fiscal_year": fiscal_year,
        "fiscal_week": fiscal_week, "fiscal_period": fiscal_period,
        "day_of_week": dates.day_of_week + 1, "holiday_name": holiday,
    })
    fiscal["holiday_flag"] = fiscal.holiday_name.notna()
    categories = table("category_id category_name", enumerate(CATEGORIES, 1))
    dcs = table("dc_id dc_name location region time_zone latitude longitude", (
        (i, *row) for i, row in enumerate(DC_INFO, 1)
    ))

    sku_rows = []
    sku_id = 1
    per_category = max(1, config.n_skus // len(CATEGORIES))
    for category_id, category in categories.itertuples(index=False, name=None):
        names = PRODUCTS[category]
        for variant in range(per_category):
            product = names[variant % len(names)]
            pack = PACKS[(variant // len(names)) % len(PACKS)]
            temp = "Frozen" if category == "Frozen" else (
                "Chilled" if category in ("Produce", "Health & Beauty") else "Ambient"
            )
            velocity = ("Fast", "Medium", "Slow", "Seasonal")[variant % 4]
            weight = float(np.round(rng.lognormal(1.0, .7), 2))
            units = int(rng.choice((1, 2, 4, 6, 12)))
            cases_per_pallet = int(rng.choice((40, 48, 56, 64, 72)))
            introduced = pd.Timestamp("2022-01-01") + pd.Timedelta(days=int(rng.integers(0, 1000)))
            discontinued = pd.NaT
            if variant % 17 == 0:
                discontinued = pd.Timestamp("2025-01-01") + pd.Timedelta(days=int(rng.integers(0, 365)))
            season = next((name for name, months in SEASONAL_WINDOWS.items()
                           if any(token.lower() in product.lower() for token in name.split())), "")
            sku_rows.append((
                sku_id, category_id, f"{product} {pack}", units, cases_per_pallet, weight,
                round(weight * float(rng.uniform(.8, 2.2)), 3), velocity, season or "Year-round",
                int(rng.choice((30, 60, 90, 180, 365, 730))), temp, "Standard" if temp == "Ambient" else temp,
                introduced, discontinued if pd.notna(discontinued) else None,
                bool(rng.random() < .10), bool(season), int(rng.integers(1, 15)),
                round(float(rng.uniform(80, 1100)), 2), round(float(rng.uniform(25, 400)), 2),
            ))
            sku_id += 1
    skus = table(
        "sku_id category_id sku_name units_per_case cases_per_pallet weight_lb volume_cuft velocity "
        "seasonality_class shelf_life_days temperature_zone handling_requirement introduced_at discontinued_at "
        "critical_stock_flag promo_sensitive rescheduling_restriction_days rescheduling_cost_usd "
        "detention_cost_usd", sku_rows,
    )

    supplier_rows, profile_rows, catalog_rows, mapping_rows = [], [], [], []
    supplier_names = []
    profiles = {}
    archetypes = ("reliable", "delayed", "inconsistent", "improving", "deteriorating",
                  "newly_onboarded", "discontinued")
    for supplier_id in range(1, config.n_suppliers + 1):
        country = COUNTRIES[(supplier_id - 1) % len(COUNTRIES)]
        archetype = archetypes[(supplier_id - 1) % len(archetypes)]
        supplier_name = f"Fictional {country.split()[0]} Supply {supplier_id:03d}"
        supplier_names.append(supplier_name)
        category_ids = sorted({1 + (supplier_id * 3 + offset * 5) % len(CATEGORIES)
                               for offset in range(3 + supplier_id % 3)})
        dc_ids = sorted({1 + (supplier_id + offset * 2) % len(DC_INFO)
                         for offset in range(1 + supplier_id % 3)})
        reliability = {
            "reliable": .94, "delayed": .67, "inconsistent": .78, "improving": .70,
            "deteriorating": .91, "newly_onboarded": .76, "discontinued": .84,
        }[archetype]
        fill = {"reliable": .97, "delayed": .90, "inconsistent": .79, "improving": .86,
                "deteriorating": .94, "newly_onboarded": .84, "discontinued": .88}[archetype]
        asn_rate = .96 if archetype == "reliable" else (.65 if archetype == "inconsistent" else .84)
        onboarded = pd.Timestamp("2021-01-01") + pd.Timedelta(days=int(rng.integers(0, 1400)))
        discontinued_at = pd.Timestamp("2025-01-01") + pd.Timedelta(days=int(rng.integers(0, 365))) if archetype == "discontinued" else None
        supplier_rows.append((supplier_id, supplier_name, country, onboarded, discontinued_at))
        profile_rows.append((supplier_id, archetype, reliability, fill, asn_rate,
                             int(rng.integers(30, 240)), round(float(rng.uniform(0, 1)), 2),
                             int(rng.integers(1, 15)), int(rng.integers(14, 46)),
                             round(float(rng.uniform(250, 2400)), 2),
                             round(float(rng.uniform(100, 1200)), 2)))
        for category_id in category_ids:
            catalog_rows.append((supplier_id, category_id))
        for dc_id in dc_ids:
            mapping_rows.append((supplier_id, dc_id))
        profiles[supplier_id] = (country, archetype, reliability, fill, asn_rate, category_ids, dc_ids)
    suppliers = table(
        "supplier_id supplier_name supplier_country onboarded_at discontinued_at", supplier_rows,
    )
    parameters = table(
        "supplier_id archetype base_on_time_rate base_fill_rate base_asn_rate monthly_capacity "
        "seasonal_congestion_sensitivity flexibility_days notice_period_days rescheduling_cost_usd "
        "cancellation_cost_usd", profile_rows,
    )

    planners = table("planner_id planner_name", enumerate(PLANNER_NAMES, 1))
    planner_categories = table("planner_id category_id", (
        (1 + (category - 1) % len(PLANNER_NAMES), category) for category in range(1, len(CATEGORIES) + 1)
    ))
    carriers = table("carrier_id carrier_name carrier_type reliability", (
        (i, f"Fictional Carrier {i:02d}", MODES[(i - 1) % len(MODES)], round(float(rng.uniform(.76, .99)), 3))
        for i in range(1, config.n_carriers + 1)
    ))
    doors = table("door_id dc_id door_type", (
        (dc * 100 + door, dc, "Chilled" if door <= 2 else "General")
        for dc in range(1, len(DC_INFO) + 1) for door in range(1, 13)
    ))
    chambers = table("chamber_id dc_id chamber_name chamber_capacity", (
        (dc * 10 + i, dc, name, cap)
        for dc in range(1, len(DC_INFO) + 1)
        for i, (name, cap) in enumerate((("Ambient", 90000), ("Chilled", 35000), ("Frozen", 22000)), 1)
    ))
    dc_categories = table("dc_id category_id chamber_id", (
        (dc, category, dc * 10 + (3 if category == 6 else 2 if category in (5, 7) else 1))
        for dc in range(1, len(DC_INFO) + 1) for category in range(1, len(CATEGORIES) + 1)
    ))
    disruptions = _make_disruptions(rng)
    origin_holidays = table(
        "country holiday_name start_month end_month", (
            ("China", "Lunar New Year", 1, 2), ("India", "Diwali season", 10, 11),
            ("Bangladesh", "Eid production slowdown", 3, 5), ("Vietnam", "Tet", 1, 2),
            ("Mexico", "Independence Day", 9, 9), ("Canada", "Thanksgiving", 10, 10),
        ),
    )
    supplier_events = []
    for row in suppliers.itertuples(index=False):
        supplier_events.append((len(supplier_events) + 1, row.supplier_id, "onboarded", row.onboarded_at))
        if pd.notna(row.discontinued_at):
            supplier_events.append((len(supplier_events) + 1, row.supplier_id, "discontinued", row.discontinued_at))
    return {
        "fiscal_calendar": fiscal, "categories": categories, "skus": skus,
        "planners": planners, "planner_categories": planner_categories, "suppliers": suppliers,
        "supplier_simulator_parameters": parameters, "supplier_category_catalog": table(
            "supplier_id category_id", catalog_rows),
        "supplier_dc_mappings": table("supplier_id dc_id", mapping_rows),
        "distribution_centres": dcs, "carriers": carriers, "dc_doors": doors,
        "dc_chambers": chambers, "dc_category_chambers": dc_categories,
        "disruptions": disruptions, "supplier_origin_holidays": origin_holidays,
        "supplier_profile_events": table(
            "supplier_event_id supplier_id event_type available_at", supplier_events),
    }, profiles


def _make_disruptions(rng):
    types = ("Supplier Shutdown", "Production Shortage", "Port Congestion", "Winter Storm",
             "Hurricane", "Carrier Shortage", "Labor Shortage", "DC Closure")
    rows = []
    for i in range(1, 161):
        start = pd.Timestamp("2021-01-01") + pd.Timedelta(days=int(rng.integers(0, 1750)))
        duration = int(rng.choice((2, 3, 5, 7, 10, 14), p=(.20, .22, .20, .18, .12, .08)))
        region = str(rng.choice(("West", "South", "Midwest", "Southeast", "Northeast", "Global")))
        rows.append((i, str(rng.choice(types)), region, start, start + duration * DAY,
                     round(float(rng.uniform(.08, .55)), 2), int(rng.integers(1, 4))))
    return table("disruption_id disruption_type region start_date end_date severity affected_supplier_id", rows)


def _date_weights(dates: pd.DatetimeIndex) -> np.ndarray:
    year_factor = np.select(
        [dates.year == 2021, dates.year == 2022, dates.year == 2023, dates.year == 2024, dates.year == 2025],
        [.48, .72, .88, 1.0, 1.12], default=.65,
    )
    month_factor = np.asarray([1.0, .88, 1.04, 1.0, 1.02, 1.05, 1.12, 1.16, 1.10, 1.20, 1.34, 1.40])[dates.month - 1]
    weekday_factor = np.where(dates.day_of_week < 5, 1.0, .45)
    holiday = pd.notna(_us_holidays(dates))
    return year_factor * month_factor * weekday_factor * np.where(holiday, .52, 1.0)


def _route(country: str, rng: np.random.Generator):
    if country == "United States":
        mode = str(rng.choice(("Truck", "Rail"), p=(.82, .18)))
        miles = int(rng.integers(250, 2300))
        lead = int(rng.integers(2, 9)) if mode == "Truck" else int(rng.integers(5, 13))
    elif country in ("Mexico", "Canada"):
        mode = str(rng.choice(("Truck", "Rail"), p=(.72, .28)))
        miles = int(rng.integers(700, 3600))
        lead = int(rng.integers(6, 19)) if mode == "Truck" else int(rng.integers(9, 23))
    else:
        mode = str(rng.choice(("Ocean", "Air"), p=(.84, .16)))
        miles = int(rng.integers(6000, 9500)) if mode == "Ocean" else int(rng.integers(6500, 9000))
        lead = int(rng.integers(24, 49)) if mode == "Ocean" else int(rng.integers(5, 15))
    return mode, miles, lead


def build_plans(rng, tables):
    plan_rows, lot_rows = [], []
    weeks = pd.date_range(HISTORY_START, SIMULATION_END - DAY, freq="W-MON")
    lot_id = plan_id = 1
    for dc in tables["distribution_centres"].itertuples(index=False):
        for category in range(1, len(CATEGORIES) + 1):
            for due in weeks:
                seasonal = _seasonality(PRODUCTS[CATEGORIES[category - 1]][(dc.dc_id + category) % 8],
                                        CATEGORIES[category - 1], due.month)
                base = float(rng.lognormal(8.7, .55))
                cases = max(100, int(base * seasonal * (1 + .07 * (due.year - 2022))))
                planning_date = due - pd.Timedelta(days=int(rng.integers(28, 63)))
                planner = 1 + (category - 1) % len(PLANNER_NAMES)
                plan_rows.append((plan_id, dc.dc_id, category, planning_date, cases, planner))
                # Planned lots are split occasionally to represent phased replenishment.
                portions = (cases // 2, cases - cases // 2) if plan_id % 5 == 0 else (cases,)
                for portion in portions:
                    lot_rows.append((lot_id, plan_id, dc.dc_id, category, due, portion, planning_date))
                    lot_id += 1
                plan_id += 1
    plans = table("plan_id dc_id category_id planning_date planned_cases planner_id", plan_rows)
    lots = table("planned_arrival_id plan_id dc_id category_id planned_arrival_date planned_cases available_at",
                 lot_rows)
    baseline = lots.groupby(["dc_id", "category_id", "planned_arrival_date"], as_index=False).agg(
        planned_cases=("planned_cases", "sum"), available_at=("available_at", "min"),
    ).rename(columns={"planned_arrival_date": "mabd"})
    baseline.insert(0, "mabd_id", range(1, len(baseline) + 1))
    fiscal_weeks = tables["fiscal_calendar"].set_index("calendar_date").fiscal_week
    baseline["fiscal_week"] = baseline.mabd.map(fiscal_weeks).astype("int64")
    tables.update(replenishment_plans=plans, planned_arrivals=lots, inbound_plans=baseline)


def generate_orders(rng, tables, profiles, n_orders):
    dates = pd.date_range(WARMUP_START, pd.Timestamp("2025-12-31"), freq="D")
    date_prob = _date_weights(dates)
    date_prob = date_prob / date_prob.sum()
    po_rows, line_rows, ack_rows, allocation_rows = [], [], [], []
    physical_rows, asn_rows, receipt_rows = [], [], []
    appointment_rows, appointment_link_rows, appointment_event_rows = [], [], []
    po_event_rows, revision_rows, shipment_event_rows = [], [], []
    supplier_load = defaultdict(int)
    used_slots = set()
    alloc_left = tables["planned_arrivals"].set_index("planned_arrival_id").planned_cases.to_dict()
    plan_lookup = defaultdict(list)
    for lot in tables["planned_arrivals"].itertuples(index=False):
        plan_lookup[(lot.dc_id, lot.category_id, lot.planned_arrival_date.to_period("M"))].append(lot)
    mabd_lookup = {
        (int(row.dc_id), int(row.category_id), row.mabd): int(row.mabd_id)
        for row in tables["inbound_plans"].itertuples(index=False)
    }
    sku_groups = {key: value.copy() for key, value in tables["skus"].groupby("category_id")}
    dc_map = {supplier: profile[6] for supplier, profile in profiles.items()}
    supplier_table = tables["suppliers"].set_index("supplier_id")
    dc_region = tables["distribution_centres"].set_index("dc_id").region.to_dict()
    disruptions = tables["disruptions"]
    carrier_groups = {
        mode: group for mode, group in tables["carriers"].groupby("carrier_type")
    }
    carrier_reliability_by_id = tables["carriers"].set_index("carrier_id").reliability.to_dict()
    origin_holidays = {
        row.country: set(range(int(row.start_month), int(row.end_month) + 1))
        for row in tables["supplier_origin_holidays"].itertuples(index=False)
    }
    historical_end = HISTORY_END

    for po_id in range(1, n_orders + 1):
        creation = pd.Timestamp(rng.choice(dates, p=date_prob))
        available_suppliers = tables["suppliers"].loc[
            tables["suppliers"].onboarded_at.le(creation)
            & (tables["suppliers"].discontinued_at.isna()
               | tables["suppliers"].discontinued_at.gt(creation)), "supplier_id"
        ].to_numpy()
        if not len(available_suppliers):
            supplier_id = int(tables["suppliers"].sort_values("onboarded_at").iloc[0].supplier_id)
            creation = max(creation, supplier_table.loc[supplier_id, "onboarded_at"])
        else:
            supplier_id = int(rng.choice(available_suppliers))
        country, archetype, base_on_time, fill_rate, asn_rate, categories, dcs = profiles[supplier_id]
        dc_id = int(rng.choice(dcs))
        order_category = int(rng.choice(categories))
        planner_id = 1 + (order_category - 1) % len(PLANNER_NAMES)
        po_rows.append((po_id, supplier_id, planner_id, creation))
        count = int(rng.choice((1, 2, 3), p=(.42, .42, .16)))
        month_key = (supplier_id, creation.year, creation.month)
        supplier_load[month_key] += 1
        workload = max(0, supplier_load[month_key] / 65 - 1)
        for _ in range(count):
            line_id = len(line_rows) + 1
            category_id = order_category
            dc_id = int(rng.choice(dc_map[supplier_id]))
            category_skus = sku_groups[category_id]
            active_skus = category_skus.loc[
                category_skus.introduced_at.le(creation)
                & (category_skus.discontinued_at.isna() | category_skus.discontinued_at.gt(creation))
            ]
            if active_skus.empty:
                active_skus = category_skus
            sku_id = int(rng.choice(active_skus.sku_id.to_numpy()))
            sku = tables["skus"].iloc[sku_id - 1]
            mode, miles, route_days = _route(country, rng)
            due = creation + pd.Timedelta(days=route_days + int(rng.integers(2, 10)))
            seasonality = _seasonality(str(sku.sku_name), CATEGORIES[category_id - 1], due.month)
            promotion = bool((due.month in (7, 8, 11, 12)) and rng.random() < .18)
            urgency = bool(rng.random() < .035)
            quantity = max(12, int(rng.lognormal(5.5, .7) * seasonality * (1.5 if promotion else 1.0)
                                  * (1.35 if urgency else 1.0)))
            if rng.random() < .075:
                revised_quantity = max(1, int(quantity * rng.uniform(.72, 1.12)))
                revised_due = due + pd.Timedelta(days=int(rng.integers(-2, 8)))
                revision_at = creation + pd.Timedelta(days=int(rng.integers(1, 5)))
                if revision_at < historical_end:
                    revision_rows.append((len(revision_rows) + 1, line_id, "quantity_and_due_date_revision",
                                          revision_at, revised_quantity, revised_due))
            mabd_id = None
            if rng.random() < .38:
                candidates = plan_lookup.get((dc_id, category_id, due.to_period("M")), [])
                candidates = [lot for lot in candidates if lot.available_at <= creation and alloc_left[lot.planned_arrival_id] > 0]
                if candidates:
                    lot = candidates[int(rng.integers(0, len(candidates)))]
                    amount = min(quantity, alloc_left[lot.planned_arrival_id], max(1, int(quantity * rng.uniform(.25, .85))))
                    if amount > 0:
                        allocation_rows.append((len(allocation_rows) + 1, lot.planned_arrival_id, line_id, amount, creation))
                        alloc_left[lot.planned_arrival_id] -= amount
                        mabd_id = mabd_lookup.get((dc_id, category_id, due))

            line_rows.append((line_id, po_id, sku_id, category_id, dc_id, quantity, due, mabd_id, None,
                              promotion, urgency))
            status_draw = rng.random()
            cancel_at = creation + pd.Timedelta(days=int(rng.integers(1, 10)))
            reject_at = creation + pd.Timedelta(days=int(rng.integers(1, 5)))
            canceled = status_draw < .018 and cancel_at < historical_end
            rejected = .018 <= status_draw < .030 and reject_at < historical_end
            if canceled:
                po_event_rows.append((len(po_event_rows) + 1, po_id, line_id, "cancelled", cancel_at, quantity, "buyer cancellation"))
                continue
            if rejected:
                po_event_rows.append((len(po_event_rows) + 1, po_id, line_id, "rejected", reject_at, 0, "supplier rejection"))
                continue
            cancelled_quantity = 0
            partial_cancel_at = creation + pd.Timedelta(days=int(rng.integers(1, 8)))
            if rng.random() < .025 and partial_cancel_at < historical_end:
                cancelled_quantity = max(1, int(quantity * rng.uniform(.10, .45)))
                po_event_rows.append((len(po_event_rows) + 1, po_id, line_id, "partial_cancellation",
                                      partial_cancel_at,
                                      cancelled_quantity, "buyer reduced remaining order"))
            effective_quantity = quantity - cancelled_quantity

            relationship_age = max(0, (creation - supplier_table.loc[supplier_id, "onboarded_at"]).days)
            trend = .12 * min(1.0, relationship_age / 730) if archetype == "improving" else (
                -.12 * min(1.0, relationship_age / 730) if archetype == "deteriorating" else 0.0
            )
            if archetype == "newly_onboarded" and relationship_age < 120:
                trend -= .14
            effective_fill = float(np.clip(fill_rate - .07 * workload + trend / 2, .5, 1.0))
            effective_ontime = float(np.clip(base_on_time - .10 * workload + trend, .25, .99))
            ack_date = creation + pd.Timedelta(days=int(rng.integers(1, 6)))
            shipment_ack_date = None
            ack_probability = .90 if archetype == "reliable" else (.66 if archetype == "inconsistent" else .80)
            ack_qty = (max(0, min(effective_quantity, int(effective_quantity * rng.uniform(.58, .99))))
                       if rng.random() > effective_fill else effective_quantity)
            if rng.random() < ack_probability and ack_date < historical_end:
                revised = ack_date + pd.Timedelta(days=max(1, route_days + int(rng.integers(-2, 6))))
                ack_rows.append((len(ack_rows) + 1, line_id, ack_qty, ack_date, revised, ack_date))
                shipment_ack_date = ack_date
                po_event_rows.append((len(po_event_rows) + 1, po_id, line_id, "acknowledged", ack_date, ack_qty, "supplier confirmation"))
            else:
                ack_qty = effective_quantity

            shipment_probability = .90 if archetype == "reliable" else .84
            if rng.random() > shipment_probability:
                continue
            delay_groups = ("early", "on_time", "minor", "moderate", "major", "severe", "exceptional")
            on_time_probability = min(effective_ontime, .92)
            late_weights = np.asarray((.19, .12, .055, .018, .003), dtype=float)
            late_weights /= late_weights.sum()
            delay_probabilities = np.r_[.06, on_time_probability, (1 - .06 - on_time_probability) * late_weights]
            delay_group = str(rng.choice(delay_groups, p=delay_probabilities))
            delay_days = {
                "early": -int(rng.integers(1, 4)), "on_time": int(rng.integers(-1, 2)),
                "minor": int(rng.integers(1, 3)), "moderate": int(rng.integers(3, 6)),
                "major": int(rng.integers(6, 15)), "severe": int(rng.integers(15, 31)),
                "exceptional": int(rng.integers(31, 51)),
            }[delay_group]
            disruption = disruptions.loc[
                disruptions.start_date.le(due + pd.Timedelta(days=route_days))
                & disruptions.end_date.ge(due)
                & disruptions.region.isin((dc_region[dc_id], "Global"))
            ]
            if not disruption.empty:
                delay_days += int(disruption.severity.max() * rng.integers(2, 11))
            supplier_holiday = country in origin_holidays and due.month in origin_holidays[country]
            if supplier_holiday:
                delay_days += int(rng.integers(2, 8))
            if country not in ("United States",) and mode in ("Truck", "Rail") and rng.random() < .32:
                delay_days += int(rng.integers(1, 5))
            if mode == "Ocean" and rng.random() < .18:
                delay_days += int(rng.integers(2, 10))
            if due.month in (12, 1, 2) and dc_region[dc_id] in ("Midwest", "Northeast", "West"):
                if rng.random() < .08:
                    delay_days += int(rng.integers(2, 12))
            if dc_region[dc_id] in ("South", "Southeast") and due.month in (6, 7, 8, 9, 10):
                if rng.random() < .045:
                    delay_days += int(rng.integers(4, 16))
            delay_days += int(workload > .4) * int(rng.integers(1, 6))
            total_shipped = int(ack_qty * rng.uniform(.60, .98)) if rng.random() > effective_fill else ack_qty
            total_shipped = min(effective_quantity, total_shipped)
            zero_fulfillment = rng.random() < .012
            if zero_fulfillment:
                total_shipped = 0
            if total_shipped <= 0:
                continue
            split_count = int(rng.choice((1, 2, 3), p=(.72, .24, .04)))
            split_quantities = [total_shipped // split_count] * split_count
            split_quantities[-1] += total_shipped - sum(split_quantities)
            for part, shipped in enumerate(split_quantities, 1):
                if shipped <= 0:
                    continue
                dispatch = due - pd.Timedelta(days=route_days) + pd.Timedelta(days=max(0, delay_days) // 2)
                arrival = due + pd.Timedelta(days=delay_days + part - 1)
                if dispatch < creation:
                    dispatch = creation + DAY
                    arrival = dispatch + pd.Timedelta(days=route_days + delay_days)
                if shipment_ack_date is not None:
                    dispatch = max(dispatch, shipment_ack_date)
                arrival = max(arrival, dispatch + DAY)
                shipment_id = f"SHP-{line_id:07d}-{part}"
                mode_carriers = carrier_groups[mode]
                carrier_id = int(rng.choice(
                    mode_carriers.carrier_id.to_numpy(),
                    p=mode_carriers.reliability.to_numpy()
                    / mode_carriers.reliability.sum(),
                ))
                if rng.random() > carrier_reliability_by_id[carrier_id]:
                    arrival += pd.Timedelta(days=int(rng.integers(1, 6)))
                physical_arrival = arrival + pd.Timedelta(hours=int(rng.integers(2, 23)))
                unloading_at = physical_arrival + pd.Timedelta(minutes=int(rng.integers(30, 301)))
                if dispatch >= historical_end or unloading_at >= historical_end:
                    continue
                physical_id = len(physical_rows) + 1
                physical_rows.append((physical_id, shipment_id, line_id, carrier_id, mode, shipped,
                                      dispatch, arrival, physical_arrival, unloading_at, miles, country,
                                      bool(disruption.shape[0]), supplier_holiday))
                asn_present = rng.random() < asn_rate
                late_asn = bool(asn_present and rng.random() < .11)
                asn_available = dispatch + pd.Timedelta(days=int(rng.integers(1, 8) if late_asn else rng.integers(0, 2)))
                asn_id = None
                if asn_present and asn_available < historical_end:
                    asn_id = len(asn_rows) + 1
                    eta = max(
                        dispatch + DAY,
                        arrival + pd.Timedelta(days=int(rng.integers(-2, 3))),
                    )
                    asn_rows.append((asn_id, shipment_id, line_id, carrier_id, shipped, dispatch, eta,
                                     round(miles * 1.60934), asn_available))
                    if late_asn:
                        shipment_event_rows.append((len(shipment_event_rows) + 1, shipment_id, "late_asn",
                                                    asn_available, "ASN submitted after dispatch"))
                elif asn_present:
                    asn_present = False

                appointment_id = None
                if rng.random() < .58:
                    appointment_id = _book_appointment(
                        rng, appointment_rows, appointment_event_rows, used_slots, dc_id, carrier_id,
                        dispatch, physical_arrival, unloading_at, asn_id,
                    )
                appointment_linked_at = None
                if appointment_id is not None and asn_id is not None:
                    appointment_available_at = appointment_rows[appointment_id - 1][9]
                    appointment_linked_at = max(appointment_available_at, asn_available)
                    appointment_link_rows.append((appointment_id, asn_id, appointment_linked_at))
                if appointment_id is not None:
                    appointment_event_rows.append((len(appointment_event_rows) + 1, appointment_id,
                                                   "shipment_linked",
                                                       appointment_linked_at if appointment_linked_at is not None
                                                       else appointment_rows[appointment_id - 1][9],
                                                   shipment_id))

                damaged = rng.random() < .035
                rejected_qty = int(shipped * rng.uniform(.05, .35)) if damaged else 0
                received_qty = max(0, shipped - rejected_qty)
                if rng.random() < .045:
                    received_qty = int(received_qty * rng.uniform(.50, .85))
                grn_parts = [received_qty]
                if received_qty >= 4 and rng.random() < .22:
                    grn_parts = [received_qty // 2, received_qty - received_qty // 2]
                for split, grn_qty in enumerate(grn_parts):
                    receipt_date = unloading_at.normalize() + pd.Timedelta(days=split)
                    if appointment_id is not None:
                        receipt_date = max(receipt_date, appointment_rows[appointment_id - 1][4])
                    posted_at = receipt_date + pd.Timedelta(hours=int(rng.integers(11, 22)))
                    if posted_at < unloading_at:
                        receipt_date += DAY
                        posted_at += DAY
                    if posted_at >= historical_end:
                        break
                    linked_asn = asn_id if asn_id is not None and asn_available <= posted_at else None
                    receipt_rows.append((len(receipt_rows) + 1, line_id, dc_id, receipt_date, linked_asn,
                                         shipment_id, grn_qty, physical_arrival, unloading_at, posted_at,
                                         rejected_qty if split == 0 else 0, damaged))
                confirmation_available = max(
                    dispatch,
                    asn_available if asn_id is not None else dispatch,
                    appointment_linked_at if appointment_linked_at is not None else (
                        appointment_rows[appointment_id - 1][9] if appointment_id is not None else dispatch
                    ),
                )
                if asn_id is None and appointment_id is None:
                    shipment_event_rows.append((len(shipment_event_rows) + 1, shipment_id,
                                                "neither_confirmation", confirmation_available, "No ASN or appointment"))
                elif asn_id is None:
                    shipment_event_rows.append((len(shipment_event_rows) + 1, shipment_id,
                                                "appointment_only", confirmation_available, "Physical shipment without ASN"))
                elif appointment_id is None:
                    shipment_event_rows.append((len(shipment_event_rows) + 1, shipment_id,
                                                "asn_only", confirmation_available, "No dock appointment"))
                else:
                    shipment_event_rows.append((len(shipment_event_rows) + 1, shipment_id,
                                                "asn_and_appointment", confirmation_available, "Both confirmations present"))

    line_frame = table(
        "po_line_id po_id sku_id category_id dc_id ordered_cases due_date mabd_id closed_at "
        "promotional_flag urgent_flag", line_rows,
    )
    po_frame = table("po_id supplier_id planner_id po_creation_date", po_rows)
    receipts = table(
        "grn_id po_line_id dc_id receipt_date asn_id shipment_id grn_qty actual_arrival_at unloaded_at "
        "posted_at rejected_cases damaged", receipt_rows,
    )
    if not receipts.empty:
        receipt_totals = receipts.groupby("po_line_id").grn_qty.sum()
        final_posted = receipts.groupby("po_line_id").posted_at.max()
        total = pd.Series(
            line_frame.po_line_id.map(receipt_totals).fillna(0).to_numpy(),
            index=line_frame.po_line_id,
        )
        closed_short = {}
        line_status_rows = []
        canceled_lines = {
            row[2]: ("cancelled" if row[3] == "cancelled" else "rejected")
            for row in po_event_rows if row[3] in ("cancelled", "rejected")
        }
        cancelled_quantities = defaultdict(int)
        for event in po_event_rows:
            if event[3] == "partial_cancellation":
                cancelled_quantities[event[2]] += int(event[5])
        for line in line_frame.itertuples(index=False):
            quantity_received = int(total.loc[line.po_line_id])
            cancelled_cases = cancelled_quantities[line.po_line_id]
            if canceled_lines.get(line.po_line_id) in ("cancelled", "rejected"):
                cancelled_cases = int(line.ordered_cases)
            remaining_cases = max(0, int(line.ordered_cases) - quantity_received - cancelled_cases)
            if line.po_line_id in canceled_lines:
                status = canceled_lines[line.po_line_id]
            elif remaining_cases == 0:
                status = "completed"
            elif quantity_received > 0 and rng.random() < .58:
                status = "closed_short"
                closed_short[line.po_line_id] = True
            elif quantity_received > 0:
                status = "partially_fulfilled"
            elif line.due_date < HISTORY_END:
                status = "overdue"
            else:
                status = "open"
            line_status_rows.append((line.po_line_id, status, quantity_received, cancelled_cases,
                                     remaining_cases, HISTORY_END))
            po_event_rows.append((len(po_event_rows) + 1, line.po_id, line.po_line_id, status,
                                  HISTORY_END, quantity_received, "status at historical cutoff"))
        line_frame["closed_at"] = line_frame.po_line_id.map(final_posted)
        closed_ids = {
            row[0] for row in line_status_rows if row[1] in ("completed", "closed_short")
        }
        should_remain_open = ~line_frame.po_line_id.isin(closed_ids)
        line_frame.loc[should_remain_open, "closed_at"] = pd.NaT
    else:
        line_status_rows = []
        canceled_lines = {
            row[2]: ("cancelled" if row[3] == "cancelled" else "rejected")
            for row in po_event_rows if row[3] in ("cancelled", "rejected")
        }
        for line in line_frame.itertuples(index=False):
            status = canceled_lines.get(line.po_line_id, "overdue" if line.due_date < HISTORY_END else "open")
            cancelled_cases = int(line.ordered_cases) if status in ("cancelled", "rejected") else 0
            remaining_cases = int(line.ordered_cases) - cancelled_cases
            line_status_rows.append((line.po_line_id, status, 0, cancelled_cases, remaining_cases, HISTORY_END))
            po_event_rows.append((len(po_event_rows) + 1, line.po_id, line.po_line_id, status,
                                  HISTORY_END, 0, "status at historical cutoff"))
        line_frame["closed_at"] = pd.NaT
    tables.update(
        purchase_orders=po_frame, purchase_order_lines=line_frame,
        planned_arrival_po_allocations=table(
            "allocation_id planned_arrival_id po_line_id allocated_cases available_at", allocation_rows),
        supplier_acknowledgements=table(
            "acknowledgement_id po_line_id acknowledged_quantity acknowledgement_date revised_sta available_at",
            ack_rows),
        physical_shipments=table(
            "physical_shipment_id shipment_id po_line_id carrier_id transport_mode shipped_cases dispatch_date "
            "planned_arrival_date physical_arrival_at unloaded_at distance_miles origin_country disruption_flag "
            "supplier_origin_holiday_flag", physical_rows),
        asns=table("asn_id shipment_id po_line_id carrier_id shipped_cases shipment_date eta distance_km available_at",
                   asn_rows),
        goods_receipts=receipts,
        dock_appointments=table(
            "appointment_id dc_id carrier_id door_id appointment_date slot_time appointment_status "
            "replaces_appointment_id recommendation_id available_at", appointment_rows),
        appointment_asns=table("appointment_id asn_id linked_at", appointment_link_rows),
        appointment_events=table("appointment_event_id appointment_id event_type available_at detail",
                                 appointment_event_rows),
        purchase_order_events=table(
            "event_id po_id po_line_id event_type available_at quantity reason", po_event_rows),
        purchase_order_line_status=table(
            "po_line_id status received_cases cancelled_cases remaining_open_cases as_of", line_status_rows),
        purchase_order_line_revisions=table(
            "revision_id po_line_id event_type available_at quantity due_date",
            revision_rows),
        shipment_events=table("shipment_event_id shipment_id event_type available_at detail", shipment_event_rows        ),
    )
    for name, column in (
        ("purchase_order_lines", "mabd_id"), ("goods_receipts", "asn_id"),
        ("dock_appointments", "replaces_appointment_id"), ("dock_appointments", "recommendation_id"),
    ):
        tables[name][column] = tables[name][column].astype("Int64")
    tables["appointment_asns"]["asn_id"] = tables["appointment_asns"]["asn_id"].astype("Int64")
    lots = tables["planned_arrivals"]
    allocated = tables["planned_arrival_po_allocations"].groupby(
        "planned_arrival_id"
    ).allocated_cases.sum()
    lots["converted_cases"] = lots.planned_arrival_id.map(allocated).fillna(0).astype("int64")
    lots["remaining_cases"] = lots.planned_cases - lots.converted_cases
    lots["conversion_status"] = np.select(
        (lots.converted_cases.eq(0), lots.remaining_cases.eq(0)),
        ("unconverted", "fully_converted"), default="partially_converted",
    )
    tables["replenishment_plan_status"] = lots[[
        "planned_arrival_id", "planned_cases", "converted_cases", "remaining_cases", "conversion_status",
    ]].copy()


def _book_appointment(rng, rows, events, occupied, dc_id, carrier_id, dispatch, actual_arrival, unloading_at, asn_id):
    booked_at = dispatch + pd.Timedelta(hours=int(rng.integers(1, 25)))
    if booked_at >= unloading_at or booked_at >= HISTORY_END:
        return None
    appointment_date = max(dispatch.normalize() + DAY, (booked_at + DAY).normalize())
    door_ids = range(dc_id * 100 + 1, dc_id * 100 + 13)
    slot = None
    for offset in range(APPOINTMENT_SEARCH_DAYS):
        date = appointment_date + pd.Timedelta(days=offset)
        if date > CALENDAR_END:
            break
        if date.day_of_week >= 5:
            continue
        for hour in (6, 8, 10, 12, 14, 16, 18):
            candidates = [door for door in door_ids if (door, date, hour) not in occupied]
            if candidates:
                slot = (int(rng.choice(candidates)), date, hour)
                break
        if slot:
            break
    if slot is None:
        return None
    door, date, hour = slot
    occupied.add(slot)
    status = str(rng.choice(("completed", "no_show", "cancelled", "rescheduled"),
                            p=(.78, .06, .08, .08)))
    if date >= HISTORY_END:
        status = "booked"
    if status == "rescheduled" and booked_at + pd.Timedelta(hours=1) >= HISTORY_END:
        status = "completed"
    appointment_id = len(rows) + 1
    rows.append((appointment_id, dc_id, carrier_id, door, date, f"{hour:02d}:00", status,
                 None, None, booked_at))
    events.append((len(events) + 1, appointment_id, "booked", booked_at, f"ASN {asn_id or 'missing'}"))
    if status == "rescheduled":
        occupied.remove(slot)
        replacement = None
        for offset in range(1, APPOINTMENT_SEARCH_DAYS + 1):
            new_date = date + offset * DAY
            if new_date > CALENDAR_END:
                break
            if new_date.day_of_week >= 5:
                continue
            for new_hour in (6, 8, 10, 12, 14, 16, 18):
                candidates = [door for door in door_ids if (door, new_date, new_hour) not in occupied]
                if candidates:
                    replacement = (int(rng.choice(candidates)), new_date, new_hour)
                    break
            if replacement is not None:
                break
        rows[-1] = (appointment_id, dc_id, carrier_id, door, date, f"{hour:02d}:00", "cancelled",
                    None, None, booked_at)
        replacement_available = booked_at + pd.Timedelta(hours=1)
        events.append((len(events) + 1, appointment_id, "cancelled", replacement_available, "Slot released"))
        if replacement is None:
            events.append((len(events) + 1, appointment_id, "rescheduling_failed", replacement_available,
                           "No replacement slot within the booking window"))
            return None

        new_id = len(rows) + 1
        new_door, new_date, new_hour = replacement
        occupied.add(replacement)
        rows.append((new_id, dc_id, carrier_id, new_door, new_date, f"{new_hour:02d}:00", "rescheduled",
                     appointment_id, None, replacement_available))
        events.append((len(events) + 1, new_id, "rescheduled", replacement_available, "Replacement booking"))
        return new_id
    if status in ("cancelled", "no_show"):
        occupied.discard(slot)
        events.append((len(events) + 1, appointment_id, status, date + pd.Timedelta(hours=hour), "Appointment outcome"))
        return None
    return appointment_id


def build_capacity(rng, tables):
    receipts = tables["goods_receipts"]
    actual = receipts.groupby(["dc_id", "receipt_date"]).grn_qty.sum()
    rows, chamber_rows = [], []
    capacity_dates = pd.date_range(WARMUP_START, SIMULATION_END - DAY)
    holiday_dates = set(capacity_dates[pd.notna(_us_holidays(capacity_dates))])
    for dc_id in tables["distribution_centres"].dc_id:
        for date in capacity_dates:
            holiday = date in holiday_dates
            weekday = date.day_of_week < 5
            shifts = 2 if weekday else 1
            staff = int(rng.integers(35, 91)) if weekday else int(rng.integers(14, 42))
            if holiday:
                staff = int(staff * .42)
            maintenance = bool(rng.random() < .012)
            open_doors = max(0, 12 - int(rng.random() < .12) - (3 if not weekday else 0))
            standard = max(1500, int(staff * 105 * shifts * rng.uniform(.78, 1.12)))
            if maintenance:
                standard = int(standard * .72)
            overtime = int(standard * .24) if rng.random() < .14 else 0
            cases = int(actual.get((dc_id, date), 0))
            capacity_id = len(rows) + 1
            rows.append((capacity_id, dc_id, date, standard, open_doors, date - pd.Timedelta(days=14),
                         staff, shifts, round(standard / max(1, staff * shifts), 2), overtime, maintenance,
                         cases, max(0, cases - standard), max(0, cases - standard - overtime)))
            for index, chamber_id in enumerate((dc_id * 10 + 1, dc_id * 10 + 2, dc_id * 10 + 3)):
                share = (.68, .21, .11)[index]
                chamber_rows.append((capacity_id, chamber_id, max(1, int(standard * share))))
    tables["dc_capacity"] = table(
        "capacity_id dc_id capacity_date cases_per_day available_doors available_at staff_count shifts "
        "cases_per_worker_shift overtime_cases maintenance_flag actual_inbound_cases queued_cases "
        "unprocessed_cases", rows,
    )
    tables["dc_chamber_limits"] = table("capacity_id chamber_id cases_per_day", chamber_rows)


def build_receipt_history(tables, rng, config):
    receipts = tables["goods_receipts"].merge(
        tables["purchase_order_lines"][["po_line_id", "sku_id", "category_id", "po_id", "due_date",
                                        "ordered_cases", "closed_at"]], on="po_line_id",
    ).merge(tables["purchase_orders"][["po_id", "supplier_id"]], on="po_id")
    completed = receipts.dropna(subset=["closed_at"])
    line_outcomes = completed.groupby(
        ["supplier_id", "po_line_id", "closed_at", "due_date", "ordered_cases"], as_index=False,
    ).agg(first_arrival=("actual_arrival_at", "min"), received_cases=("grn_qty", "sum"))
    line_outcomes["delay_days"] = (
        line_outcomes.first_arrival.dt.normalize() - line_outcomes.due_date
    ).dt.days
    line_outcomes["on_time"] = line_outcomes.delay_days.le(0)
    line_outcomes["performance_period"] = line_outcomes.closed_at.dt.to_period("M").dt.start_time
    line_outcomes["line_fill_rate"] = (
        line_outcomes.received_cases / line_outcomes.ordered_cases
    ).clip(0, 1)
    if "purchase_order_line_status" in tables:
        status = tables["purchase_order_line_status"].set_index("po_line_id")
        line_outcomes["cancelled_cases"] = line_outcomes.po_line_id.map(status.cancelled_cases).fillna(0)
    else:
        line_outcomes["cancelled_cases"] = 0
    split_counts = tables["physical_shipments"].groupby("po_line_id").shipment_id.nunique()
    line_outcomes["shipment_count"] = line_outcomes.po_line_id.map(split_counts).fillna(0)
    monthly = line_outcomes.groupby(["supplier_id", "performance_period"], as_index=False).agg(
        on_time_percentage=("on_time", "mean"), fill_received=("received_cases", "sum"),
        fill_ordered=("ordered_cases", "sum"), average_delay_days=("delay_days", "mean"),
        median_delay_days=("delay_days", "median"), delay_std_days=("delay_days", "std"),
        early_percentage=("delay_days", lambda x: x.lt(0).mean()),
        late_percentage=("delay_days", lambda x: x.gt(0).mean()),
        cancellation_rate=("cancelled_cases", lambda x: x.gt(0).mean()),
        split_shipment_rate=("shipment_count", lambda x: x.gt(1).mean()),
    )
    monthly["fill_rate"] = (monthly.fill_received / monthly.fill_ordered).clip(0, 1)
    monthly["delay_std_days"] = monthly.delay_std_days.fillna(0)
    if not completed.empty:
        asn_coverage = completed.assign(
            performance_period=completed.closed_at.dt.to_period("M").dt.start_time,
            has_asn=completed.asn_id.notna(),
        ).groupby(["supplier_id", "performance_period", "shipment_id"]).has_asn.max()
        asn_coverage = asn_coverage.groupby(level=[0, 1]).mean().rename("asn_percentage")
        monthly = monthly.join(asn_coverage, on=["supplier_id", "performance_period"])
    else:
        monthly["asn_percentage"] = 0.0
    monthly["available_at"] = monthly.performance_period + pd.offsets.MonthBegin(1)
    monthly.insert(0, "supplier_performance_id", range(1, len(monthly) + 1))
    tables["supplier_performance"] = monthly[[
        "supplier_performance_id", "supplier_id", "performance_period", "on_time_percentage",
        "asn_percentage", "fill_rate", "available_at", "average_delay_days", "median_delay_days",
        "delay_std_days", "early_percentage", "late_percentage", "cancellation_rate", "split_shipment_rate",
    ]]

    # Granular observed aggregates are monthly and only become visible after the period closes.
    granular = line_outcomes.merge(
        receipts[["po_line_id", "dc_id", "category_id", "sku_id"]].drop_duplicates("po_line_id"),
        on="po_line_id",
    )
    granular = granular.groupby(
        ["supplier_id", "category_id", "sku_id", "dc_id", "performance_period"], as_index=False,
    ).agg(lines=("po_line_id", "nunique"), average_delay_days=("delay_days", "mean"),
          received_cases=("received_cases", "sum"), ordered_cases=("ordered_cases", "sum"),
          on_time_percentage=("on_time", "mean"))
    granular["fill_rate"] = (granular.received_cases / granular.ordered_cases).clip(0, 1)
    granular = granular.drop(columns=["received_cases", "ordered_cases"])
    granular["available_at"] = granular.performance_period + pd.offsets.MonthBegin(1)
    tables["supplier_performance_detail"] = granular

    rolling_rows = []
    month_ends = pd.date_range(HISTORY_START, HISTORY_END - DAY, freq="ME")
    for supplier_id, supplier_rows in line_outcomes.groupby("supplier_id"):
        for cutoff in month_ends:
            known = supplier_rows.loc[supplier_rows.closed_at.lt(cutoff + DAY)]
            for window in (7, 30, 90, 180, 365):
                window_rows = known.loc[known.closed_at.ge(cutoff - pd.Timedelta(days=window - 1))]
                if window_rows.empty:
                    continue
                rolling_rows.append((
                    supplier_id, cutoff, window, len(window_rows), window_rows.on_time.mean(),
                    window_rows.line_fill_rate.mean(), window_rows.delay_days.mean(),
                    window_rows.delay_days.median(), window_rows.delay_days.std(ddof=0),
                    cutoff + DAY,
                ))
    tables["supplier_performance_rolling"] = table(
        "supplier_id cutoff_date window_days line_count on_time_percentage fill_rate "
        "average_delay_days median_delay_days delay_std_days available_at", rolling_rows)

    shipment_history = tables["physical_shipments"].merge(
        tables["purchase_order_lines"][["po_line_id", "dc_id", "due_date"]], on="po_line_id",
    ).merge(receipts.groupby("shipment_id").actual_arrival_at.min().rename("actual_arrival_at"),
            on="shipment_id", how="inner")
    shipment_history["performance_period"] = shipment_history.actual_arrival_at.dt.to_period("M").dt.start_time
    shipment_history["transit_days"] = (
        shipment_history.actual_arrival_at.dt.normalize() - shipment_history.dispatch_date
    ).dt.days
    routes = shipment_history.groupby(
        ["carrier_id", "transport_mode", "origin_country", "dc_id", "performance_period"], as_index=False,
    ).agg(shipment_count=("shipment_id", "nunique"), average_transit_days=("transit_days", "mean"),
          transit_std_days=("transit_days", "std"))
    routes["transit_std_days"] = routes.transit_std_days.fillna(0)
    routes["available_at"] = routes.performance_period + pd.offsets.MonthBegin(1)
    tables["carrier_route_performance"] = routes

    # Complete daily receipt coverage for the four historical years.
    daily_dates = pd.date_range(HISTORY_START, HISTORY_END - DAY)
    grid = pd.MultiIndex.from_product(
        (tables["distribution_centres"].dc_id, tables["categories"].category_id, daily_dates),
        names=("dc_id", "category_id", "calendar_date"),
    ).to_frame(index=False)
    daily = receipts.groupby(["dc_id", "category_id", "receipt_date"]).grn_qty.sum().rename("received_cases")
    daily.index = daily.index.set_names("calendar_date", level="receipt_date")
    grid = grid.join(daily, on=["dc_id", "category_id", "calendar_date"])
    grid["received_cases"] = grid.received_cases.fillna(0).astype("int64")
    calendar = tables["fiscal_calendar"].set_index("calendar_date")
    grid = grid.join(calendar[["fiscal_year", "fiscal_week", "day_of_week"]], on="calendar_date")
    grid.insert(0, "actual_id", range(1, len(grid) + 1))
    tables["daily_inbound_actuals"] = grid
    ly = grid[grid.calendar_date.ge(pd.Timestamp("2023-01-01"))].copy()
    tables["ly_actuals"] = ly.rename(columns={
        "actual_id": "ly_actual_id", "calendar_date": "prior_year_calendar_date",
    })

    perf = tables["suppliers"][["supplier_id"]].merge(
        tables["supplier_performance"], on="supplier_id", how="left",
    )
    warmup = perf.loc[perf.available_at.le(HISTORY_START)].groupby("supplier_id").agg(
        historical_on_time_percentage=("on_time_percentage", "mean"),
        historical_fill_rate=("fill_rate", "mean"), historical_asn_percentage=("asn_percentage", "mean"),
    )
    suppliers = tables["suppliers"].join(warmup, on="supplier_id")
    suppliers["supplier_reliability"] = suppliers.historical_on_time_percentage
    suppliers["history_available_at"] = HISTORY_START
    tables["suppliers"] = suppliers
    _build_inventory(tables, receipts, rng, config)
    _build_future_truth(tables, rng)


def _build_inventory(tables, receipts, rng, config):
    skus_per_category = max(
        1, (config.inventory_skus_per_dc + len(CATEGORIES) - 1) // len(CATEGORIES)
    )
    selected = tables["skus"].sort_values(["velocity", "sku_id"]).groupby("category_id").head(
        skus_per_category
    )
    receipt_daily = receipts.merge(selected[["sku_id"]], on="sku_id", how="inner").groupby(
        ["dc_id", "sku_id", "receipt_date"], as_index=False,
    ).grn_qty.sum().rename(columns={"receipt_date": "inventory_date", "grn_qty": "inbound_cases"})
    receipt_lookup = {
        (int(row.dc_id), int(row.sku_id), row.inventory_date): int(row.inbound_cases)
        for row in receipt_daily.itertuples(index=False)
    }
    opening_rows, snapshot_rows, event_rows = [], [], []
    for dc_id in tables["distribution_centres"].dc_id:
        for sku in selected.itertuples(index=False):
            stock = int(rng.integers(80, 1600))
            safety = max(10, int(stock * rng.uniform(.12, .30)))
            opening_rows.append((dc_id, sku.sku_id, HISTORY_START, stock, safety))
            for date in pd.date_range(HISTORY_START, HISTORY_END - DAY):
                inbound = receipt_lookup.get((int(dc_id), int(sku.sku_id), date), 0)
                demand_season = _seasonality(str(sku.sku_name), CATEGORIES[int(sku.category_id) - 1], date.month)
                demand = max(0, int(rng.lognormal(2.2 if sku.velocity == "Fast" else 1.4, .55) * demand_season))
                stock_available = stock + inbound
                reserved = min(stock_available, int(demand * rng.uniform(.1, .4)))
                fulfilled_demand = min(demand, stock_available)
                stock = stock_available - fulfilled_demand
                transfer = int(rng.integers(1, 26)) if rng.random() < .004 else 0
                transfer = min(transfer, stock)
                stock -= transfer
                adjustment = int(rng.choice((-1, 0, 0, 0, 1, 2)))
                adjustment = max(-stock, adjustment)
                stock += adjustment
                reserved = min(stock, reserved)
                available = max(0, stock - reserved)
                snapshot_rows.append((dc_id, sku.sku_id, date, stock, available, reserved, safety,
                                      max(0, demand - fulfilled_demand),
                                      max(0, safety - available), int(available == 0)))
                if inbound:
                    event_rows.append((len(event_rows) + 1, dc_id, sku.sku_id, date, "inbound_receipt", inbound))
                if fulfilled_demand:
                    event_rows.append((len(event_rows) + 1, dc_id, sku.sku_id, date,
                                       "outbound_demand", -fulfilled_demand))
                if transfer:
                    event_rows.append((len(event_rows) + 1, dc_id, sku.sku_id, date, "transfer_out", -transfer))
                if adjustment:
                    event_rows.append((len(event_rows) + 1, dc_id, sku.sku_id, date, "adjustment", adjustment))
    tables["inventory_opening_balances"] = table(
        "dc_id sku_id opening_date opening_cases safety_stock_cases", opening_rows)
    tables["inventory_availability"] = table(
        "dc_id sku_id inventory_date on_hand_cases available_cases reserved_cases safety_stock_cases "
        "unmet_demand_cases shortage_cases stockout_flag", snapshot_rows)
    tables["inventory_events"] = table(
        "inventory_event_id dc_id sku_id event_date event_type quantity_cases", event_rows)
    _build_storage_capacity(tables)


def _build_storage_capacity(tables):
    stock = tables["inventory_availability"].merge(
        tables["skus"][["sku_id", "temperature_zone", "volume_cuft"]], on="sku_id",
    )
    stock["used_cuft"] = stock.on_hand_cases * stock.volume_cuft
    usage = stock.groupby(["dc_id", "inventory_date", "temperature_zone"]).used_cuft.sum()
    chamber_number = {"Ambient": 1, "Chilled": 2, "Frozen": 3}
    chamber_capacity = tables["dc_chambers"].set_index("chamber_id").chamber_capacity.to_dict()
    typical_volume = tables["skus"].groupby("temperature_zone").volume_cuft.median().to_dict()
    rows = []
    for dc_id in tables["distribution_centres"].dc_id:
        for date in pd.date_range(HISTORY_START, HISTORY_END - DAY):
            for zone, chamber_index in chamber_number.items():
                chamber_id = int(dc_id * 10 + chamber_index)
                capacity_cuft = int(chamber_capacity[chamber_id]) * float(typical_volume[zone])
                used_cuft = float(usage.get((dc_id, date, zone), 0.0))
                available_cuft = max(0.0, capacity_cuft - used_cuft)
                overflow_cuft = max(0.0, used_cuft - capacity_cuft)
                rows.append((dc_id, chamber_id, date, capacity_cuft, used_cuft,
                             available_cuft, overflow_cuft, date - DAY))
    tables["dc_storage_capacity"] = table(
        "dc_id chamber_id capacity_date storage_capacity_cuft used_storage_cuft available_storage_cuft "
        "overflow_storage_cuft available_at", rows)


def _build_delivery_constraints(tables):
    lines = tables["purchase_order_lines"].merge(
        tables["purchase_orders"][["po_id", "supplier_id", "po_creation_date"]], on="po_id",
    ).merge(
        tables["supplier_simulator_parameters"][[
            "supplier_id", "flexibility_days", "notice_period_days", "rescheduling_cost_usd",
            "cancellation_cost_usd",
        ]], on="supplier_id",
    ).merge(
        tables["skus"][[
            "sku_id", "critical_stock_flag", "promo_sensitive", "detention_cost_usd",
        ]], on="sku_id",
    )
    lines["earliest_delivery_date"] = lines.due_date - pd.to_timedelta(lines.flexibility_days, unit="D")
    lines["latest_delivery_date"] = lines.due_date + pd.to_timedelta(lines.flexibility_days, unit="D")
    lines["overtime_cost_usd"] = np.where(lines.urgent_flag, 220.0, 125.0)
    tables["delivery_rescheduling_constraints"] = lines[[
        "po_line_id", "earliest_delivery_date", "latest_delivery_date", "flexibility_days",
        "notice_period_days", "critical_stock_flag", "promo_sensitive", "rescheduling_cost_usd",
        "cancellation_cost_usd", "detention_cost_usd", "overtime_cost_usd", "po_creation_date",
    ]].rename(columns={"po_creation_date": "available_at"})


def _build_future_truth(tables, rng):
    rows = []
    plan = tables["inbound_plans"]
    plans = plan.loc[plan.mabd.ge(HISTORY_END) & plan.mabd.lt(SIMULATION_END)]
    for entry in plans.itertuples(index=False):
        product = PRODUCTS[CATEGORIES[int(entry.category_id) - 1]][(int(entry.dc_id) + int(entry.category_id)) % 8]
        seasonal = _seasonality(product,
                                CATEGORIES[int(entry.category_id) - 1], entry.mabd.month)
        actual = max(0, int(entry.planned_cases * rng.uniform(.55, 1.18) * seasonal))
        rows.append((len(rows) + 1, entry.dc_id, entry.category_id, entry.mabd, entry.planned_cases,
                     actual, entry.mabd + DAY, "ground_truth_only"))
    tables["future_receipt_ground_truth"] = table(
        "ground_truth_id dc_id category_id receipt_date planned_cases actual_received_cases "
        "available_at information_class", rows)


def _quality_summary(tables):
    lines = tables["purchase_order_lines"]
    receipts = tables["goods_receipts"]
    shipments = tables["physical_shipments"]
    appointments = tables["dock_appointments"]
    totals = receipts.groupby("po_line_id").grn_qty.sum()
    ordered = lines.set_index("po_line_id").ordered_cases
    actual_load = tables["dc_capacity"].actual_inbound_cases
    standard_capacity = tables["dc_capacity"].cases_per_day
    transit = shipments.merge(lines[["po_line_id", "due_date"]], on="po_line_id")
    delay_days = (transit.physical_arrival_at.dt.normalize() - transit.due_date).dt.days
    delay_bands = {
        "early": int(delay_days.lt(0).sum()),
        "on_time": int(delay_days.eq(0).sum()),
        "minor_1_2": int(delay_days.between(1, 2).sum()),
        "moderate_3_5": int(delay_days.between(3, 5).sum()),
        "major_6_14": int(delay_days.between(6, 14).sum()),
        "severe_15_30": int(delay_days.between(15, 30).sum()),
        "exceptional_over_30": int(delay_days.gt(30).sum()),
    }
    confirmation_counts = tables["shipment_events"].loc[
        tables["shipment_events"].event_type.isin(
            ("neither_confirmation", "appointment_only", "asn_only", "asn_and_appointment")
        ), "event_type"
    ].value_counts().to_dict()
    utilization = actual_load / standard_capacity.replace(0, np.nan)
    return {
        "historical_po_lines": len(lines),
        "historical_receipts": len(receipts),
        "active_skus": int(tables["skus"].sku_id.nunique()),
        "suppliers": int(tables["suppliers"].supplier_id.nunique()),
        "carriers": int(tables["carriers"].carrier_id.nunique()),
        "receipt_coverage_start": str(receipts.receipt_date.min().date()) if not receipts.empty else None,
        "receipt_coverage_end": str(receipts.receipt_date.max().date()) if not receipts.empty else None,
        "missing_asn_shipment_rate": round(
            1 - shipments.shipment_id.isin(tables["asns"].shipment_id).mean(), 4) if not shipments.empty else 0,
        "appointment_confirmation_rate": round(
            appointments.appointment_status.isin(("completed", "booked", "rescheduled")).mean(), 4
        ) if not appointments.empty else 0,
        "partial_or_short_line_rate": round(
            totals.reindex(ordered.index, fill_value=0).lt(ordered).mean(), 4) if len(ordered) else 0,
        "stockout_snapshot_rate": round(
            tables["inventory_availability"].stockout_flag.mean(), 4
        ) if not tables["inventory_availability"].empty else 0,
        "capacity_breach_days": int((actual_load > standard_capacity).sum()),
        "delay_band_shipment_counts": delay_bands,
        "confirmation_combinations": confirmation_counts,
        "capacity_utilization_bands": {
            "under_70_percent": int(utilization.lt(.70).sum()),
            "normal_70_to_90_percent": int(utilization.between(.70, .90).sum()),
            "near_capacity_90_to_100_percent": int(utilization.between(.90, 1).sum()),
            "overloaded_over_100_percent": int(utilization.gt(1).sum()),
        },
        "historical_yearly_receipt_cases": tables["daily_inbound_actuals"].assign(
            year=tables["daily_inbound_actuals"].calendar_date.dt.year
        ).groupby("year").received_cases.sum().to_dict(),
        "key_and_quantity_checks": validate_generated_tables(tables),
    }


def validate_generated_tables(tables):
    """Validate core relational, chronology, and quantity invariants in memory."""
    checks = {}
    for name, key in (
        ("fiscal_calendar", ("calendar_date",)), ("categories", ("category_id",)),
        ("skus", ("sku_id",)), ("planners", ("planner_id",)),
        ("planner_categories", ("planner_id", "category_id")), ("suppliers", ("supplier_id",)),
        ("supplier_simulator_parameters", ("supplier_id",)),
        ("supplier_category_catalog", ("supplier_id", "category_id")),
        ("supplier_dc_mappings", ("supplier_id", "dc_id")),
        ("supplier_origin_holidays", ("country", "holiday_name")),
        ("supplier_profile_events", ("supplier_event_id",)),
        ("distribution_centres", ("dc_id",)), ("carriers", ("carrier_id",)),
        ("dc_doors", ("door_id",)), ("dc_chambers", ("chamber_id",)),
        ("dc_category_chambers", ("dc_id", "category_id")), ("disruptions", ("disruption_id",)),
        ("replenishment_plans", ("plan_id",)), ("planned_arrivals", ("planned_arrival_id",)),
        ("inbound_plans", ("mabd_id",)), ("replenishment_plan_status", ("planned_arrival_id",)),
        ("purchase_orders", ("po_id",)), ("purchase_order_lines", ("po_line_id",)),
        ("purchase_order_line_status", ("po_line_id",)),
        ("purchase_order_line_revisions", ("revision_id",)),
        ("delivery_rescheduling_constraints", ("po_line_id",)),
        ("planned_arrival_po_allocations", ("allocation_id",)),
        ("supplier_acknowledgements", ("acknowledgement_id",)),
        ("physical_shipments", ("physical_shipment_id",)), ("asns", ("asn_id",)),
        ("goods_receipts", ("grn_id",)), ("dock_appointments", ("appointment_id",)),
        ("appointment_asns", ("appointment_id", "asn_id")),
        ("appointment_events", ("appointment_event_id",)),
        ("purchase_order_events", ("event_id",)), ("shipment_events", ("shipment_event_id",)),
        ("supplier_performance", ("supplier_performance_id",)),
        ("supplier_performance_detail", ("supplier_id", "category_id", "sku_id", "dc_id", "performance_period")),
        ("supplier_performance_rolling", ("supplier_id", "cutoff_date", "window_days")),
        ("carrier_route_performance", ("carrier_id", "transport_mode", "origin_country", "dc_id", "performance_period")),
        ("dc_capacity", ("capacity_id",)), ("dc_chamber_limits", ("capacity_id", "chamber_id")),
        ("dc_storage_capacity", ("dc_id", "chamber_id", "capacity_date")),
        ("daily_inbound_actuals", ("actual_id",)), ("ly_actuals", ("ly_actual_id",)),
        ("inventory_opening_balances", ("dc_id", "sku_id")),
        ("inventory_availability", ("dc_id", "sku_id", "inventory_date")),
        ("inventory_events", ("inventory_event_id",)),
        ("future_receipt_ground_truth", ("ground_truth_id",)),
        ("data_quality_exceptions", ("exception_id",)),
    ):
        frame = tables[name]
        checks[f"{name}_primary_key"] = bool(not frame.empty and not frame.duplicated(list(key)).any())
    line_ids = set(tables["purchase_order_lines"].po_line_id)
    checks["receipt_line_references"] = bool(tables["goods_receipts"].po_line_id.isin(line_ids).all())
    physical_ids = set(tables["physical_shipments"].shipment_id)
    checks["receipt_shipment_references"] = bool(
        tables["goods_receipts"].shipment_id.isin(physical_ids).all()
    )
    checks["nonnegative_receipt_quantities"] = bool(tables["goods_receipts"].grn_qty.ge(0).all())
    checks["event_timestamp_order"] = bool(
        tables["goods_receipts"].unloaded_at.ge(tables["goods_receipts"].actual_arrival_at).all()
        and tables["goods_receipts"].posted_at.ge(tables["goods_receipts"].unloaded_at).all()
    )
    line_lookup = tables["purchase_order_lines"].set_index("po_line_id")
    physical = tables["physical_shipments"]
    receipts = tables["goods_receipts"]
    asns = tables["asns"]
    shipment_totals = physical.groupby("shipment_id").shipped_cases.sum()
    receipt_totals = receipts.groupby("shipment_id").grn_qty.sum()
    checks["receipt_cases_within_shipment"] = bool(
        receipt_totals.le(shipment_totals.reindex(receipt_totals.index)).all()
    )
    rejected_totals = receipts.groupby("shipment_id").rejected_cases.sum()
    checks["receipt_and_rejected_cases_within_shipment"] = bool(
        receipt_totals.add(rejected_totals, fill_value=0)
        .le(shipment_totals.reindex(receipt_totals.index)).all()
    )
    physical_arrivals = physical.set_index("shipment_id").physical_arrival_at
    checks["receipt_arrival_matches_physical_shipment"] = bool(
        receipts.actual_arrival_at.eq(receipts.shipment_id.map(physical_arrivals)).all()
    )
    checks["physical_shipment_line_references"] = bool(physical.po_line_id.isin(line_ids).all())
    asn_physical = asns.merge(
        physical[["shipment_id", "po_line_id", "shipped_cases"]],
        on="shipment_id", suffixes=("", "_physical"),
    )
    checks["asn_matches_physical_shipment"] = bool(
        asns.shipment_id.isin(physical_ids).all()
        and asn_physical.po_line_id.eq(asn_physical.po_line_id_physical).all()
        and asn_physical.shipped_cases.eq(asn_physical.shipped_cases_physical).all()
    )
    checks["physical_arrival_after_dispatch"] = bool(
        physical.physical_arrival_at.ge(physical.dispatch_date).all()
    )
    acknowledgements = tables["supplier_acknowledgements"]
    shipped_with_ack = asns.merge(
        acknowledgements[["po_line_id", "acknowledgement_date"]], on="po_line_id", how="inner",
    )
    checks["shipments_after_acknowledgement"] = bool(
        shipped_with_ack.shipment_date.ge(shipped_with_ack.acknowledgement_date).all()
    )
    appointment_links = tables["appointment_asns"].merge(
        tables["dock_appointments"][["appointment_id", "available_at"]].rename(
            columns={"available_at": "appointment_available_at"},
        ), on="appointment_id",
    ).merge(
        asns[["asn_id", "available_at"]].rename(columns={"available_at": "asn_available_at"}),
        on="asn_id",
    )
    checks["appointment_links_after_both_sources"] = bool(
        appointment_links.linked_at.ge(appointment_links.appointment_available_at).all()
        and appointment_links.linked_at.ge(appointment_links.asn_available_at).all()
    )
    line_received = receipts.groupby("po_line_id").grn_qty.sum()
    checks["received_cases_within_order"] = bool(
        line_received.le(line_lookup.ordered_cases.reindex(line_received.index)).all()
    )
    status = tables["purchase_order_line_status"].set_index("po_line_id")
    checks["line_quantities_reconcile"] = bool(
        status.received_cases.add(status.cancelled_cases).add(status.remaining_open_cases).eq(
            line_lookup.ordered_cases.reindex(status.index)
        ).all()
    )
    allocations = tables["planned_arrival_po_allocations"]
    lots = tables["planned_arrivals"].set_index("planned_arrival_id")
    allocation_totals = allocations.groupby("planned_arrival_id").allocated_cases.sum()
    checks["allocated_cases_within_plan"] = bool(
        allocation_totals.le(lots.planned_cases.reindex(allocation_totals.index)).all()
    )
    checks["allocated_cases_within_order"] = bool(
        allocations.groupby("po_line_id").allocated_cases.sum().le(
            line_lookup.ordered_cases.reindex(allocations.groupby("po_line_id").allocated_cases.sum().index)
        ).all()
    )
    inbound_plans = tables["inbound_plans"]
    fiscal_weeks = tables["fiscal_calendar"].set_index("calendar_date").fiscal_week
    expected_plan_weeks = inbound_plans.mabd.map(fiscal_weeks)
    checks["inbound_plan_fiscal_weeks_reconcile"] = bool(
        expected_plan_weeks.notna().all()
        and inbound_plans.fiscal_week.eq(expected_plan_weeks).all()
        and inbound_plans.available_at.le(inbound_plans.mabd).all()
    )
    capacity = tables["dc_capacity"]
    actual_load = receipts.groupby(["dc_id", "receipt_date"]).grn_qty.sum()
    capacity_actual = capacity.set_index(["dc_id", "capacity_date"]).actual_inbound_cases
    checks["capacity_receipts_reconcile"] = bool(
        actual_load.eq(capacity_actual.reindex(actual_load.index)).all()
    )
    actual_grid = tables["daily_inbound_actuals"].set_index(
        ["dc_id", "category_id", "calendar_date"]
    ).received_cases
    historical_receipts = receipts.loc[receipts.receipt_date.ge(HISTORY_START)]
    receipt_daily = historical_receipts.merge(line_lookup[["category_id"]], on="po_line_id").groupby(
        ["dc_id", "category_id", "receipt_date"]
    ).grn_qty.sum()
    receipt_daily.index = receipt_daily.index.set_names(("dc_id", "category_id", "calendar_date"))
    checks["daily_actuals_reconcile"] = bool(
        receipt_daily.eq(actual_grid.reindex(receipt_daily.index)).all()
    )
    checks["daily_actuals_complete_grid"] = bool(
        len(tables["daily_inbound_actuals"])
        == len(tables["distribution_centres"]) * len(tables["categories"])
        * len(pd.date_range(HISTORY_START, HISTORY_END - DAY))
    )
    future = tables["future_receipt_ground_truth"]
    checks["future_ground_truth_is_separate"] = bool(
        future.receipt_date.ge(HISTORY_END).all()
        and future.receipt_date.lt(SIMULATION_END).all()
        and future.information_class.eq("ground_truth_only").all()
    )
    performance = tables["supplier_performance"]
    checks["performance_visibility_and_rates"] = bool(
        performance.available_at.gt(performance.performance_period).all()
        and performance[["on_time_percentage", "asn_percentage", "fill_rate",
                         "early_percentage", "late_percentage"]].apply(
                             lambda values: values.between(0, 1).all()
                         ).all()
    )
    rolling = tables["supplier_performance_rolling"]
    checks["rolling_performance_visibility"] = bool(
        rolling.empty or (
            rolling.available_at.gt(rolling.cutoff_date).all()
            and rolling.window_days.isin((7, 30, 90, 180, 365)).all()
        )
    )
    inventory = tables["inventory_availability"]
    checks["inventory_balance_constraints"] = bool(
        inventory.available_cases.le(inventory.on_hand_cases).all()
        and inventory.reserved_cases.le(inventory.on_hand_cases).all()
        and inventory.shortage_cases.eq(
            (inventory.safety_stock_cases - inventory.available_cases).clip(lower=0)
        ).all()
    )
    movements = tables["inventory_events"].groupby(
        ["dc_id", "sku_id", "event_date"]
    ).quantity_cases.sum()
    movement_index = pd.MultiIndex.from_frame(
        inventory[["dc_id", "sku_id", "inventory_date"]].rename(columns={"inventory_date": "event_date"})
    )
    daily_movement = movements.reindex(movement_index, fill_value=0).to_numpy()
    opening = tables["inventory_opening_balances"].set_index(["dc_id", "sku_id"]).opening_cases
    expected_on_hand = (
        inventory.set_index(["dc_id", "sku_id", "inventory_date"]).index
    )
    snapshot_index = pd.MultiIndex.from_frame(inventory[["dc_id", "sku_id", "inventory_date"]])
    expected = inventory.assign(_movement=daily_movement).sort_values(
        ["dc_id", "sku_id", "inventory_date"]
    )
    expected["_movement_balance"] = expected.groupby(["dc_id", "sku_id"])._movement.cumsum()
    first_date = expected.groupby(["dc_id", "sku_id"]).cumcount().eq(0)
    opening_values = expected.set_index(["dc_id", "sku_id"]).index.map(opening)
    expected["expected_on_hand"] = opening_values + expected._movement_balance
    checks["inventory_movements_reconcile"] = bool(
        expected.on_hand_cases.eq(expected.expected_on_hand).all()
    )
    storage = tables["dc_storage_capacity"]
    checks["storage_capacity_reconciles"] = bool(
        storage.used_storage_cuft.ge(0).all()
        and storage.available_storage_cuft.ge(0).all()
        and storage.overflow_storage_cuft.ge(0).all()
        and np.isclose(
            (storage.used_storage_cuft + storage.available_storage_cuft).to_numpy(),
            (storage.storage_capacity_cuft + storage.overflow_storage_cuft).to_numpy(),
        ).all()
        and np.isclose(
            storage.available_storage_cuft.to_numpy(),
            (storage.storage_capacity_cuft - storage.used_storage_cuft).clip(lower=0).to_numpy(),
        ).all()
        and np.isclose(
            storage.overflow_storage_cuft.to_numpy(),
            (storage.used_storage_cuft - storage.storage_capacity_cuft).clip(lower=0).to_numpy(),
        ).all()
    )
    slots = tables["dock_appointments"]
    active = slots[slots.appointment_status.isin(("completed", "booked", "rescheduled"))]
    checks["unique_active_appointment_slots"] = bool(
        not active.duplicated(["door_id", "appointment_date", "slot_time"]).any()
    )
    checks["us_dc_count"] = bool(len(tables["distribution_centres"]) == 5)
    checks["historical_dates_in_range"] = bool(
        tables["goods_receipts"].empty or (
            tables["goods_receipts"].receipt_date.ge(WARMUP_START).all()
            and tables["goods_receipts"].receipt_date.lt(HISTORY_END).all()
        )
    )
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise ValueError(f"Synthetic data validation failed: {', '.join(failed)}")
    return checks


def generate_inbound_tables(seed=RANDOM_SEED, n_orders=N_PURCHASE_ORDERS, config=None):
    """Generate linked source tables using a repeatable, configurable simulation."""
    if n_orders < 1:
        raise ValueError("n_orders must be positive.")
    config = config or SimulationConfig()
    if config.n_suppliers < 7 or config.n_carriers < 4 or config.n_skus < len(CATEGORIES):
        raise ValueError("Configure at least 7 suppliers, 4 carriers, and 12 SKUs.")
    rng = np.random.default_rng(seed)
    tables, profiles = _reference_tables(rng, config)
    build_plans(rng, tables)
    generate_orders(rng, tables, profiles, n_orders)
    _build_delivery_constraints(tables)
    build_capacity(rng, tables)
    build_receipt_history(tables, rng, config)
    tables["data_quality_exceptions"] = table(
        "exception_id table_name field_name exception_type description", (
            (1, "purchase_orders", "supplier_id", "invalid_reference",
             "Controlled example only; stored here and not injected into clean tables."),
            (2, "goods_receipts", "grn_qty", "negative_quantity",
             "Controlled example only; clean receipt quantities remain nonnegative."),
            (3, "purchase_order_lines", "due_date", "missing_value",
             "Controlled example only; clean source data has required due dates."),
            (4, "asns", "asn_id", "duplicate_key",
             "Controlled example only; clean ASN keys remain unique."),
        ),
    )
    _quality_summary(tables)
    return tables


def main():
    tables = generate_inbound_tables()
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    for name, records in sorted(tables.items()):
        records.to_csv(RAW_DATA_DIR / f"{name}.csv", index=False)
        print(f"{name}.csv: {len(records):,} rows")
    stats = _quality_summary(tables)
    print("\nSynthetic dataset validation summary:")
    for key, value in stats.items():
        print(f"  {key}: {value}")
    print(f"\nSaved {len(tables)} linked source tables to {RAW_DATA_DIR}")


if __name__ == "__main__":
    main()

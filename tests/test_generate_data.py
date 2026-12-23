"""Smoke-test the linked synthetic dataset; the full validator belongs to Phase 3."""

import unittest

import pandas as pd

from src.data_generation.generate_data import (
    APPOINTMENT_SEARCH_DAYS,
    CALENDAR_END,
    HISTORY_END,
    HISTORY_START,
    SIMULATION_END,
    _book_appointment,
    generate_inbound_tables,
    validate_generated_tables,
)


class InboundDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tables = generate_inbound_tables(n_orders=800)

    def test_early_booked_trucks_can_arrive_but_not_post_before_the_slot(self):
        t = self.tables
        booked = t["appointment_asns"].merge(t["dock_appointments"], on="appointment_id")
        current = booked.sort_values("available_at").drop_duplicates("asn_id", keep="last")
        receipts = t["goods_receipts"].merge(current[["asn_id", "appointment_date"]], on="asn_id")
        self.assertTrue(receipts.actual_arrival_at.dt.normalize().lt(receipts.appointment_date).any())
        self.assertTrue(receipts.receipt_date.ge(receipts.appointment_date).all())

    def test_keys_are_present_and_unique(self):
        keys = {
            "fiscal_calendar": "calendar_date", "categories": "category_id", "skus": "sku_id",
            "planners": "planner_id", "planner_categories": "planner_id category_id",
            "suppliers": "supplier_id", "distribution_centres": "dc_id", "carriers": "carrier_id",
            "dc_doors": "door_id", "dc_chambers": "chamber_id", "dc_category_chambers": "dc_id category_id",
            "replenishment_plans": "plan_id", "planned_arrivals": "planned_arrival_id",
            "inbound_plans": "mabd_id", "purchase_orders": "po_id", "purchase_order_lines": "po_line_id",
            "planned_arrival_po_allocations": "allocation_id", "supplier_acknowledgements": "acknowledgement_id",
            "asns": "asn_id", "dock_appointments": "appointment_id", "appointment_asns": "appointment_id asn_id",
            "goods_receipts": "grn_id", "dc_capacity": "capacity_id", "dc_chamber_limits": "capacity_id chamber_id",
            "supplier_performance": "supplier_performance_id", "ly_actuals": "ly_actual_id",
            "inventory_availability": "dc_id sku_id inventory_date",
        }
        tables = self.tables
        self.assertTrue(set(keys).issubset(tables))
        for name, key in keys.items():
            with self.subTest(name=name):
                self.assertFalse(tables[name].empty)
                self.assertFalse(tables[name][key.split()].isna().any().any())
                self.assertFalse(tables[name].duplicated(key.split()).any())
        self.assertTrue(tables["purchase_order_lines"].po_id.duplicated().any())
        self.assertTrue(tables["asns"].po_line_id.duplicated().any())
        self.assertTrue(tables["goods_receipts"].po_line_id.duplicated().any())

    def test_foreign_keys_and_allocated_balances(self):
        tables = self.tables
        parents = {
            "po_id": "purchase_orders", "po_line_id": "purchase_order_lines",
            "supplier_id": "suppliers", "planner_id": "planners", "sku_id": "skus",
            "category_id": "categories", "dc_id": "distribution_centres",
            "door_id": "dc_doors", "chamber_id": "dc_chambers", "capacity_id": "dc_capacity",
            "carrier_id": "carriers", "plan_id": "replenishment_plans", "mabd_id": "inbound_plans",
            "planned_arrival_id": "planned_arrivals", "asn_id": "asns", "appointment_id": "dock_appointments",
        }
        for name, frame in tables.items():
            for column, parent in parents.items():
                if column in frame and name != parent:
                    with self.subTest(name=name, column=column):
                        self.assertTrue(frame[column].dropna().isin(tables[parent][column]).all())
        lots = tables["planned_arrivals"].set_index("planned_arrival_id")
        allocations = tables["planned_arrival_po_allocations"]
        allocated_cases = allocations.groupby("planned_arrival_id").allocated_cases.sum()
        self.assertTrue(allocated_cases.le(lots.planned_cases.reindex(allocated_cases.index)).all())
        allocated = allocated_cases.reindex(lots.index, fill_value=0)
        self.assertTrue(allocated.eq(0).any())
        self.assertTrue((allocated.gt(0) & allocated.lt(lots.planned_cases)).any())
        lines = tables["purchase_order_lines"].set_index("po_line_id")
        matched = allocations.join(lots[["dc_id", "category_id", "available_at"]], on="planned_arrival_id", rsuffix="_plan")
        matched = matched.join(lines[["dc_id", "category_id", "ordered_cases"]], on="po_line_id", rsuffix="_po")
        self.assertTrue(matched.dc_id.eq(matched.dc_id_po).all())
        self.assertTrue(matched.category_id.eq(matched.category_id_po).all())
        self.assertTrue(matched.available_at.ge(matched.available_at_plan).all())
        self.assertTrue(matched.allocated_cases.le(matched.ordered_cases).all())

    def test_dates_and_quantities_follow_the_order_lifecycle(self):
        tables = self.tables
        lines = tables["purchase_order_lines"].merge(tables["purchase_orders"], on="po_id").set_index("po_line_id")
        ack = tables["supplier_acknowledgements"].join(lines[["po_creation_date", "ordered_cases"]], on="po_line_id")
        self.assertTrue(ack.acknowledgement_date.gt(ack.po_creation_date).all())
        self.assertTrue(ack.revised_sta.ge(ack.acknowledgement_date).all())
        self.assertTrue(ack.acknowledged_quantity.le(ack.ordered_cases).all())
        self.assertTrue(ack.acknowledged_quantity.lt(ack.ordered_cases).any())
        asns = tables["asns"].join(lines[["po_creation_date", "ordered_cases"]], on="po_line_id")
        self.assertTrue(asns.shipment_date.gt(asns.po_creation_date).all())
        self.assertTrue(asns.eta.gt(asns.shipment_date).all())
        self.assertTrue(asns.available_at.ge(asns.shipment_date).all())
        known_totals = asns.groupby("po_line_id").shipped_cases.sum()
        self.assertTrue(known_totals.le(lines.ordered_cases.reindex(known_totals.index)).all())
        acknowledged = ack.set_index("po_line_id").acknowledged_quantity
        comparable = known_totals.index.intersection(acknowledged.index)
        self.assertTrue(known_totals.loc[comparable].le(acknowledged.loc[comparable]).all())
        receipts = tables["goods_receipts"].join(
            asns.set_index("asn_id")[["shipment_date", "shipped_cases"]], on="asn_id",
        )
        known = receipts.dropna(subset=["asn_id"])
        self.assertTrue(known.actual_arrival_at.ge(known.shipment_date).all())
        self.assertTrue(receipts.posted_at.ge(receipts.actual_arrival_at).all())
        self.assertTrue(receipts.posted_at.lt(HISTORY_END).all())
        self.assertTrue(receipts.asn_id.isna().any())
        received = known.groupby("asn_id").grn_qty.sum()
        self.assertTrue(received.le(asns.set_index("asn_id").shipped_cases.reindex(received.index)).all())
        for name, frame in tables.items():
            case_cols = frame.filter(regex=r"(_cases$|_qty$|_quantity$|^cases_per_day$)")
            with self.subTest(name=name):
                if name == "inventory_events":
                    continue
                self.assertFalse(case_cols.lt(0).any().any())

    def test_rescheduled_appointments_preserve_history(self):
        appointments = self.tables["dock_appointments"].set_index("appointment_id")
        replacements = appointments.dropna(subset=["replaces_appointment_id"]).join(
            appointments[["appointment_date", "available_at", "dc_id"]], on="replaces_appointment_id", rsuffix="_previous",
        )
        self.assertFalse(replacements.empty)
        self.assertTrue(replacements.appointment_date.gt(replacements.appointment_date_previous).all())
        self.assertTrue(replacements.available_at.gt(replacements.available_at_previous).all())
        self.assertTrue(replacements.dc_id.eq(replacements.dc_id_previous).all())

    def test_rescheduling_does_not_search_forever_when_slots_are_full(self):
        dispatch = pd.Timestamp("2025-12-01 12:00")
        appointment_date = dispatch.normalize() + pd.Timedelta(days=1)
        door_ids = range(101, 113)
        occupied = set()
        for offset in range((CALENDAR_END - appointment_date).days + 1):
            date = appointment_date + pd.Timedelta(days=offset)
            if date.day_of_week < 5:
                occupied.update(
                    (door, date, hour)
                    for door in door_ids
                    for hour in (6, 8, 10, 12, 14, 16, 18)
                )
        occupied.remove((101, appointment_date, 6))

        class RescheduleRng:
            def integers(self, low, high):
                return 1

            def choice(self, values, p=None):
                return "rescheduled" if p is not None else values[0]

        appointments, events = [], []
        result = _book_appointment(
            RescheduleRng(), appointments, events, occupied, 1, 1, dispatch,
            dispatch + pd.Timedelta(days=5), dispatch + pd.Timedelta(days=5, hours=1), None,
        )
        self.assertIsNone(result)
        self.assertEqual(appointments[0][6], "cancelled")
        self.assertLessEqual(appointments[0][4], CALENDAR_END)
        self.assertEqual(APPOINTMENT_SEARCH_DAYS, 14)
        self.assertIn("rescheduling_failed", [event[2] for event in events])

    def test_historical_outputs_come_from_posted_receipts(self):
        tables = self.tables
        history = tables["ly_actuals"]
        grns = tables["goods_receipts"]
        eligible = grns.receipt_date.isin(history.prior_year_calendar_date)
        self.assertEqual(history.received_cases.sum(), grns.loc[eligible, "grn_qty"].sum())
        performance = tables["supplier_performance"]
        self.assertTrue(performance.available_at.gt(performance.performance_period).all())
        for metric in ("on_time_percentage", "fill_rate", "asn_percentage"):
            self.assertTrue(performance[metric].between(0, 1).all())
        stock = tables["inventory_availability"]
        self.assertTrue(stock.available_cases.le(stock.on_hand_cases).all())
        self.assertTrue(stock.shortage_cases.eq(
            (stock.safety_stock_cases - stock.available_cases).clip(lower=0)
        ).all())
        self.assertTrue(stock.stockout_flag.eq(stock.available_cases.eq(0).astype(int)).all())

    def test_same_seed_reproduces_tables(self):
        first = generate_inbound_tables(seed=10, n_orders=200)
        second = generate_inbound_tables(seed=10, n_orders=200)
        for name in first:
            pd.testing.assert_frame_equal(first[name], second[name])
        other_seed = generate_inbound_tables(seed=11, n_orders=200)
        self.assertFalse(first["purchase_orders"].equals(other_seed["purchase_orders"]))

    def test_us_history_future_period_and_simulation_dimensions(self):
        t = self.tables
        self.assertEqual(t["distribution_centres"].location.tolist(),
                         ["Ontario", "Dallas", "Chicago", "Atlanta", "Newark"])
        self.assertGreaterEqual(t["suppliers"].supplier_id.nunique(), 100)
        self.assertGreater(t["supplier_simulator_parameters"].archetype.nunique(), 1)
        self.assertGreaterEqual(t["carriers"].carrier_id.nunique(), 20)
        self.assertGreaterEqual(t["skus"].sku_id.nunique(), 500)
        self.assertEqual(t["daily_inbound_actuals"].calendar_date.min(), HISTORY_START)
        self.assertEqual(t["daily_inbound_actuals"].calendar_date.max(), HISTORY_END - pd.Timedelta(days=1))
        future = t["future_receipt_ground_truth"]
        self.assertTrue(future.receipt_date.ge(HISTORY_END).all())
        self.assertTrue(future.receipt_date.lt(SIMULATION_END).all())
        self.assertTrue(future.information_class.eq("ground_truth_only").all())
        self.assertEqual(set(t["physical_shipments"].transport_mode.unique()),
                         {"Truck", "Ocean", "Air", "Rail"})
        self.assertTrue(
            t["dock_appointments"].appointment_date.isin(t["fiscal_calendar"].calendar_date).all()
        )
        receipts = t["goods_receipts"]
        self.assertTrue(receipts.unloaded_at.ge(receipts.actual_arrival_at).all())
        self.assertTrue(receipts.posted_at.ge(receipts.unloaded_at).all())

    def test_generator_reports_clean_relational_and_chronology_checks(self):
        self.assertTrue(all(validate_generated_tables(self.tables).values()))
        storage = self.tables["dc_storage_capacity"]
        self.assertTrue(storage.overflow_storage_cuft.ge(0).all())
        self.assertTrue((storage.used_storage_cuft + storage.available_storage_cuft).round(8).equals(
            (storage.storage_capacity_cuft + storage.overflow_storage_cuft).round(8)
        ))

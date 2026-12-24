"""Exercise the forecast rules and CSV validation on controlled source events."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from src.data_generation.generate_data import HISTORY_END, generate_inbound_tables
from src.forecasting.baseline import END, START, build_forecasts, schedule
from src.forecasting.ledger import appointment_details, build_ledger, open_buckets
from src.validation.validate_data import Report, load_tables, validate_data


class ForecastTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tables = generate_inbound_tables(n_orders=250)

    def test_case_split_matches_documented_example(self):
        for received, transit, expected in [(0, 700, (100, 200)), (300, 400, (100, 200))]:
            ordered, confirmed = open_buckets(
                pd.Series([1000]), pd.Series([900]), pd.Series([transit]), pd.Series([received]),
            )
            self.assertEqual((ordered.item(), confirmed.item()), expected)
            self.assertEqual(ordered.item() + confirmed.item() + transit + received, 1000)

    def test_default_backtest_samples_each_month_across_normal_and_peak_periods(self):
        snapshots = schedule(START, END)
        targets = pd.DatetimeIndex(snapshots.forecast_date.unique()).sort_values()

        self.assertEqual(len(targets), 36)
        self.assertTrue((targets.day == 15).all())
        self.assertEqual(set(targets.month), set(range(1, 13)))
        self.assertEqual(set(targets.year), {2023, 2024, 2025})
        self.assertEqual(len(snapshots), 36 * 2 * 4)
        self.assertEqual(set(snapshots.forecast_horizon), {1, 7})
        self.assertEqual(set(snapshots.stage), {"planning", "confirmation", "shipment", "dock"})
        self.assertEqual(schedule(pd.Timestamp("2024-11-04"), pd.Timestamp("2024-11-18"))
                         .forecast_date.nunique(), 3)

    def test_partial_conversion_is_available_strictly_before_cutoff(self):
        tables = dict(self.tables)
        cutoff = pd.Timestamp("2024-11-03 18:00")
        tables["planned_arrivals"] = pd.DataFrame({
            "planned_arrival_id": [1], "dc_id": [1], "category_id": [1],
            "planned_cases": [1200], "planned_arrival_date": [pd.Timestamp("2024-11-04")],
            "available_at": [pd.Timestamp("2024-11-01")],
        })
        tables["planned_arrival_po_allocations"] = pd.DataFrame({
            "planned_arrival_id": [1, 1], "allocated_cases": [1000, 200],
            "available_at": [pd.Timestamp("2024-11-02"), cutoff],
        })
        lines = tables["purchase_order_lines"].merge(tables["purchase_orders"], on="po_id").merge(
            tables["suppliers"][["supplier_id", "supplier_country"]], on="supplier_id",
        )
        receipts = tables["goods_receipts"].merge(lines[["po_line_id", "category_id"]], on="po_line_id")
        ledger, _ = build_ledger(tables, lines, receipts, cutoff, "planning", set())
        self.assertEqual(ledger.loc[ledger.bucket.eq("planned"), "cases"].item(), 200)
        self.assertFalse(ledger.bucket.isin(["acknowledged", "shipped"]).any())

    def test_replacement_slot_only_used_when_visible(self):
        cutoff = pd.Timestamp("2024-11-03 18:00")
        tables = {
            "dock_appointments": pd.DataFrame({
                "appointment_id": [1, 2], "replaces_appointment_id": [None, 1],
                "appointment_date": pd.to_datetime(["2024-11-04", "2024-11-05"]),
                "available_at": pd.to_datetime(["2024-11-01", cutoff]),
            }),
            "appointment_asns": pd.DataFrame({
                "appointment_id": [1, 2], "asn_id": [1, 1],
                "linked_at": pd.to_datetime(["2024-11-02", cutoff]),
            }),
        }
        self.assertEqual(appointment_details(tables, cutoff).appointment_date.item(), pd.Timestamp("2024-11-04"))
        self.assertEqual(appointment_details(tables, cutoff + pd.Timedelta(seconds=1)).appointment_date.item(),
                         pd.Timestamp("2024-11-05"))

    def test_overdue_plans_are_not_reassigned_to_the_one_day_target(self):
        target = pd.Timestamp("2024-11-18")
        tables = dict(self.tables)
        tables["planned_arrivals"] = pd.DataFrame({
            "planned_arrival_id": [-1, -2, -3], "dc_id": [1] * 3, "category_id": [1] * 3,
            "planned_cases": [100, 200, 30],
            "planned_arrival_date": [target - pd.Timedelta(days=4), target - pd.Timedelta(days=1), target],
            "available_at": [target - pd.Timedelta(days=30)] * 3,
        })
        forecasts = build_forecasts(tables, target, target)["inbound_forecasts"]
        rows = forecasts.query("dc_id == 1 and category_id == 1")
        self.assertEqual(len(rows), 8)
        self.assertTrue(rows.planned_cases.eq(30).all(), rows[["forecast_horizon", "planned_cases"]])

    def test_future_records_do_not_change_earlier_forecasts(self):
        start = pd.Timestamp("2024-11-04")
        before = build_forecasts(self.tables, start, start)
        changes = {
            "planned_arrivals": "planned_cases", "supplier_acknowledgements": "acknowledged_quantity",
            "asns": "shipped_cases", "supplier_performance": "fill_rate", "dc_capacity": "cases_per_day",
            "goods_receipts": "grn_qty",
        }
        tables = dict(self.tables)
        cutoff = schedule(start, start).forecast_created_at.max()
        for name, field in changes.items():
            frame = tables[name].copy()
            timestamp = "posted_at" if name == "goods_receipts" else "available_at"
            frame.loc[frame[timestamp].ge(cutoff), field] = 0
            tables[name] = frame
        after = build_forecasts(tables, start, start)
        for name in ("inbound_forecasts", "capacity_breaches", "breach_categories", "ai_recommendations"):
            pd.testing.assert_frame_equal(before[name], after[name])

    def test_outputs_reconcile_and_detect_wrong_actual(self):
        start = pd.Timestamp("2024-12-23")
        with TemporaryDirectory() as source, TemporaryDirectory() as derived:
            raw, forecasts = Path(source), Path(derived)
            for name, frame in self.tables.items():
                frame.to_csv(raw / f"{name}.csv", index=False)
            # The command-line forecast consumes parsed CSV values; replay from those same
            # values so longer backtests do not amplify serialization roundoff in feedback.
            source_tables = load_tables(raw, Report())
            outputs = build_forecasts(source_tables, start, pd.Timestamp("2025-01-06"))
            accuracy = outputs["forecast_accuracy"]
            self.assertEqual(set(accuracy.lag_days), {1, 7})
            self.assertTrue(accuracy.forecast_date.lt(HISTORY_END).all())
            self.assertTrue(accuracy.loc[accuracy.actual_cases.eq(0), "mape"].isna().all())
            for name, frame in outputs.items():
                frame.to_csv(forecasts / f"{name}.csv", index=False)
            report = validate_data(raw, forecasts)
            self.assertFalse(report.failures, [check for check in report.checks if check.status == "FAIL"])
            accuracy.loc[0, "actual_cases"] += 1
            accuracy.to_csv(forecasts / "forecast_accuracy.csv", index=False)
            failures = [check.name for check in validate_data(raw, forecasts).checks if check.status == "FAIL"]
            self.assertIn("Accuracy matches closed actual periods, lag, and receipt totals", failures)

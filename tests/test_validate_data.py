"""Exercise the validator with real CSVs and deliberately broken examples."""

import io
import shutil
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd

from src.data_generation.generate_data import generate_inbound_tables
from src.validation.schema import DICTIONARY_PATH, render_dictionary
from src.validation.validate_data import main, validate_data, write_reports


class SourceValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = TemporaryDirectory()
        cls.addClassCleanup(cls.fixture.cleanup)
        cls.source = Path(cls.fixture.name)
        for name, frame in generate_inbound_tables(n_orders=250).items():
            frame.to_csv(cls.source / f"{name}.csv", index=False)

    def editable_copy(self):
        copy = TemporaryDirectory()
        self.addCleanup(copy.cleanup)
        return Path(shutil.copytree(self.source, Path(copy.name) / "raw"))

    def test_clean_data_has_no_failures_and_writes_both_reports(self):
        report = validate_data(self.source)
        self.assertEqual(report.failures, 0, [check for check in report.checks if check.status == "FAIL"])
        with TemporaryDirectory() as directory:
            write_reports(report, Path(directory))
            markdown = (Path(directory) / "data_quality_report.md").read_text(encoding="utf-8")
            checks = pd.read_csv(Path(directory) / "data_quality_checks.csv")
        self.assertIn("Pending Phase 4", markdown)
        self.assertIn("intentional missing notices", markdown)
        self.assertEqual(len(checks), len(report.checks))
        self.assertTrue(checks.status.eq("PASS").all())

    def test_duplicate_key_and_invalid_date_fail_without_cascading(self):
        raw = self.editable_copy()
        path = raw / "purchase_orders.csv"
        orders = pd.read_csv(path)
        orders.loc[0, "po_creation_date"] = "2024-02-31"
        pd.concat([orders, orders.iloc[:1]]).to_csv(path, index=False)
        checks = {check.name: check for check in validate_data(raw).checks}
        self.assertEqual(checks["purchase_orders: field types and required values"].violations, 2)
        self.assertEqual(checks["purchase_orders: primary key"].violations, 2)
        self.assertNotIn("PO headers have lines", checks)

    def test_missing_foreign_key_fails_cli_and_still_writes_report(self):
        raw = self.editable_copy()
        path = raw / "goods_receipts.csv"
        receipts = pd.read_csv(path, dtype={"asn_id": "Int64"})
        receipts.loc[0, "po_line_id"] = 900_000
        receipts.to_csv(path, index=False)
        with TemporaryDirectory() as directory, redirect_stdout(io.StringIO()) as output:
            with patch("sys.argv", ["validate_data", "--raw-dir", str(raw), "--report-dir", directory]):
                self.assertEqual(main(), 1)
            self.assertTrue((Path(directory) / "data_quality_report.md").is_file())
        self.assertIn("FAIL: goods_receipts.po_line_id: foreign key (1)", output.getvalue())

    def test_time_quantity_and_history_errors_are_detected(self):
        raw = self.editable_copy()
        path = raw / "asns.csv"
        asns = pd.read_csv(path)
        asns.loc[0, "available_at"] = str(
            pd.Timestamp(asns.loc[0, "shipment_date"]) - pd.Timedelta(days=1)
        )
        acks = pd.read_csv(raw / "supplier_acknowledgements.csv")
        order = asns.index[asns.po_line_id.isin(acks.po_line_id)][0]
        asns.loc[order, "shipped_cases"] = 1_000_000
        asns.to_csv(path, index=False)
        path = raw / "goods_receipts.csv"
        receipts = pd.read_csv(path, dtype={"asn_id": "Int64"})
        receipts.loc[0, "grn_qty"] = -1
        receipts.to_csv(path, index=False)
        path = raw / "ly_actuals.csv"
        ly = pd.read_csv(path)
        ly.loc[0, "received_cases"] += 1
        ly.to_csv(path, index=False)
        path = raw / "supplier_performance.csv"
        performance = pd.read_csv(path)
        performance.loc[0, "available_at"] = performance.loc[0, "performance_period"]
        performance.to_csv(path, index=False)
        failed = {check.name for check in validate_data(raw).checks if check.status == "FAIL"}
        self.assertTrue({
            "Shipment dates, ETA and availability are chronological",
            "Total reported cases do not exceed acknowledged cases",
            "goods_receipts: no negative quantities",
            "LY actuals reconcile to closed historical receipt days and fiscal calendar",
            "Supplier performance reconciles to closed transactions and month-end visibility",
        } <= failed)

    def test_published_dictionary_matches_validation_schema(self):
        self.assertEqual(DICTIONARY_PATH.read_text(encoding="utf-8"), render_dictionary())

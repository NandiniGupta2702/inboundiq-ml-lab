"""Focused tests for the validated, read-only EDA workflow."""

import os
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.analysis.eda import _line_outcomes, _require_recent_validation


class EdaTests(unittest.TestCase):
    def test_validation_gate_requires_fresh_passing_checks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw = root / "raw"
            reports = root / "reports"
            raw.mkdir()
            reports.mkdir()
            source = raw / "sample.csv"
            source.write_text("value\n1\n", encoding="utf-8")
            checks = reports / "data_quality_checks.csv"
            checks.write_text("status\nPASS\nPASS\n", encoding="utf-8")
            self.assertEqual(_require_recent_validation(raw, reports), 2)

            checks.write_text("status\nPASS\nFAIL\n", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "passing data-quality report"):
                _require_recent_validation(raw, reports)

            checks.write_text("status\nPASS\n", encoding="utf-8")
            newer_source_time = checks.stat().st_mtime + 2
            os.utime(source, (newer_source_time, newer_source_time))
            with self.assertRaisesRegex(RuntimeError, "changed after validation"):
                _require_recent_validation(raw, reports)

    def test_line_outcomes_uses_first_arrival_and_summed_receipts(self):
        tables = {
            "purchase_order_lines": pd.DataFrame([{
                "po_line_id": 1, "po_id": 10, "category_id": 2, "dc_id": 3,
                "sku_id": 4, "ordered_cases": 100, "due_date": pd.Timestamp("2024-01-10"),
                "promotional_flag": False, "urgent_flag": False,
            }]),
            "purchase_orders": pd.DataFrame([{
                "po_id": 10, "supplier_id": 5, "po_creation_date": pd.Timestamp("2024-01-01"),
            }]),
            "categories": pd.DataFrame([{"category_id": 2, "category_name": "Test"}]),
            "goods_receipts": pd.DataFrame([
                {"po_line_id": 1, "grn_qty": 30, "actual_arrival_at": pd.Timestamp("2024-01-09 08:00")},
                {"po_line_id": 1, "grn_qty": 20, "actual_arrival_at": pd.Timestamp("2024-01-12 08:00")},
            ]),
            "purchase_order_line_status": pd.DataFrame([{
                "po_line_id": 1, "status": "partial", "cancelled_cases": 0, "remaining_open_cases": 50,
            }]),
        }

        outcome = _line_outcomes(tables).iloc[0]
        self.assertEqual(outcome.received_cases, 50)
        self.assertEqual(outcome.fill_rate, .5)
        self.assertEqual(outcome.delay_days, -1)


if __name__ == "__main__":
    unittest.main()

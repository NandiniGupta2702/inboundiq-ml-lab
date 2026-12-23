"""Exercise relational cleaning, feature visibility, and chronological splits."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from src.data_generation.generate_data import generate_inbound_tables
from src.forecasting.baseline import build_forecasts
from src.preprocessing.clean_data import load_inputs
from src.preprocessing.feature_engineering import (
    CAPACITY, HISTORY_FEATURES, SPLITS, TASKS, build_dc_candidates, build_datasets,
    split_chronologically, with_supplier_history,
)
from src.validation.validate_data import Report, validate_ml_features


class FeatureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = generate_inbound_tables(n_orders=350)
        cls.forecasts = build_forecasts(cls.raw, pd.Timestamp("2024-09-23"), pd.Timestamp("2024-12-30"))
        directory = TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.path = Path(directory.name)
        for name, frame in (cls.raw | cls.forecasts).items():
            frame.to_csv(cls.path / f"{name}.csv", index=False)
        cls.raw, cls.forecasts = load_inputs(cls.path, cls.path)
        cls.datasets = build_datasets(cls.raw, cls.forecasts)

    def test_input_loader_types_and_rejects_duplicate_keys(self):
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(self.raw["goods_receipts"].posted_at))
        self.assertTrue(self.raw["goods_receipts"].asn_id.isna().any())
        with TemporaryDirectory() as directory:
            raw = Path(directory)
            for name, frame in self.raw.items():
                if name == "purchase_orders":
                    frame = pd.concat([frame, frame.iloc[:1]])
                frame.to_csv(raw / f"{name}.csv", index=False)
            with self.assertRaisesRegex(ValueError, "purchase_orders: primary key"):
                load_inputs(raw, self.path)

    def test_supplier_history_excludes_equal_and_future_timestamps(self):
        moments = pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"])
        performance = pd.DataFrame({"supplier_id": [1] * 3, "available_at": moments,
                                    "fill_rate": [.7, .8, 1], "on_time_percentage": [.7, .8, 1],
                                    "asn_percentage": [.7, .8, 1]})
        predictions = pd.DataFrame({"supplier_id": [1, 1], "event": moments[:2]})
        features = with_supplier_history(predictions, performance, "event")
        self.assertTrue(pd.isna(features.fill_rate.iloc[0]))
        self.assertEqual(features.fill_rate.iloc[1], .7)

    def test_phase_five_targets_and_stage_allowlists(self):
        dc = self.datasets["dc_inbound"]
        self.assertTrue(dc.loc[dc.stage.ne("dock"), list(CAPACITY)].isna().all().all())
        self.assertTrue(dc.loc[dc.stage.eq("dock"), "facility_capacity"].notna().all())
        expected = self.forecasts["forecast_accuracy"].merge(self.forecasts["inbound_forecasts"],
                                                              on="forecast_id", suffixes=("", "_forecast"))
        keys = list(TASKS["dc_inbound"].keys)
        self.assertTrue(dc.merge(expected[keys + ["actual_cases"]], on=keys, suffixes=("", "_source"))
                        .eval("actual_cases == actual_cases_source", engine="python").all())
        for name, task in TASKS.items():
            frame = self.datasets[name]
            self.assertEqual(list(frame), task.columns)
            self.assertTrue(set(frame.split) == set(SPLITS))
            self.assertFalse(set(task.features) & {"grn_qty", "actual_arrival_at", "label_available_at", task.target})
            self.assertTrue(frame.features_available_at.le(frame.prediction_at).all())
            self.assertTrue(frame.label_available_at.gt(frame.prediction_at).all())

    def test_dc_history_features_are_cutoff_safe_and_reconcile_to_daily_actuals(self):
        examples = build_dc_candidates(self.raw, self.forecasts)
        row = examples.iloc[0]
        history_date = row.prediction_at.normalize() - pd.Timedelta(days=1)
        actuals = self.raw["daily_inbound_actuals"]
        series = actuals.loc[
            actuals.dc_id.eq(row.dc_id) & actuals.category_id.eq(row.category_id)
        ].set_index("calendar_date").received_cases

        self.assertEqual(row.actual_cases_lag_1d, series.loc[history_date])
        self.assertEqual(row.actual_cases_lag_7d, series.loc[history_date - pd.Timedelta(days=6)])
        self.assertEqual(
            row.actual_cases_rolling_mean_7d,
            series.loc[history_date - pd.Timedelta(days=6):history_date].mean(),
        )
        self.assertTrue(row.features_available_at <= row.prediction_at)

        modified_raw = dict(self.raw)
        modified_actuals = actuals.copy()
        future_mask = (
            modified_actuals.dc_id.eq(row.dc_id)
            & modified_actuals.category_id.eq(row.category_id)
            & modified_actuals.calendar_date.gt(history_date)
        )
        modified_actuals.loc[future_mask, "received_cases"] = 1_000_000
        modified_raw["daily_inbound_actuals"] = modified_actuals
        modified = build_dc_candidates(modified_raw, self.forecasts).set_index("forecast_id")
        original = examples.set_index("forecast_id").loc[row.forecast_id]
        changed = modified.loc[row.forecast_id]
        self.assertEqual(original[list(HISTORY_FEATURES)].tolist(), changed[list(HISTORY_FEATURES)].tolist())

    def test_split_drops_entire_group_if_any_label_is_late(self):
        days = pd.date_range("2024-01-01", periods=10)
        frame = pd.DataFrame({"cohort_date": days, "prediction_at": days, "label_available_at": days,
                              "key": range(len(days))})
        duplicate = frame.iloc[[2]].assign(label_available_at=days[6])
        split = split_chronologically(pd.concat([frame, duplicate]), "key")
        self.assertNotIn(2, split.key.tolist())
        self.assertTrue(split.groupby("key").split.nunique().eq(1).all())

    def test_validator_rejects_leaked_columns_and_misordered_split(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)
            for name, frame in self.datasets.items():
                frame.to_csv(path / f"ml_{name}.csv", index=False)
            report = Report()
            validate_ml_features(self.raw, self.forecasts, path, report)
            self.assertEqual(report.failures, 0, [check for check in report.checks if check.status == "FAIL"])
            name = "delay_classification"
            self.datasets[name].assign(actual_arrival_at="2024-01-01").to_csv(path / f"ml_{name}.csv", index=False)
            name = "dc_inbound"
            broken = self.datasets[name].copy()
            broken.loc[broken.index[0], "split"] = "test"
            broken.to_csv(path / f"ml_{name}.csv", index=False)
            report = Report()
            validate_ml_features(self.raw, self.forecasts, path, report)
            failures = {check.name for check in report.checks if check.status == "FAIL"}
            self.assertIn("delay_classification: stage feature allowlist and exact columns", failures)
            self.assertIn("dc_inbound: chronological splits with mature labels", failures)

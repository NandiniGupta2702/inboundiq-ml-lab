"""Load typed relational inputs without imputing values or fitting statistics."""

import argparse
from pathlib import Path

from src.utils.config import PROCESSED_DATA_DIR, RAW_DATA_DIR
from src.validation.schema import FORECAST_SCHEMAS, SOURCE_SCHEMAS
from src.validation.validate_data import Report, check_references, load_tables


def load_inputs(raw_dir, forecast_dir):
    report = Report()
    raw = load_tables(raw_dir, report, SOURCE_SCHEMAS)
    forecasts = load_tables(forecast_dir, report, FORECAST_SCHEMAS)
    if not report.failures:
        check_references(raw | forecasts, report)
    failures = [f"{check.name} ({check.violations}): {check.detail}"
                for check in report.checks if check.status == "FAIL"]
    if failures:
        raise ValueError("\n".join(failures))
    return raw, forecasts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=RAW_DATA_DIR)
    parser.add_argument("--forecast-dir", type=Path, default=PROCESSED_DATA_DIR)
    args = parser.parse_args()
    try:
        raw, forecasts = load_inputs(args.raw_dir, args.forecast_dir)
    except ValueError as error:
        parser.exit(1, f"{error}\n")
    print(f"Loaded {len(raw)} source tables and {len(forecasts)} forecast tables.")


if __name__ == "__main__":
    main()

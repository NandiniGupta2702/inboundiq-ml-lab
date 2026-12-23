"""Compare dock-stage volume to known limits and suggest review actions."""

import numpy as np
import pandas as pd

from src.forecasting.ledger import latest

BREACH_FIELDS = ["exception_id", "dc_id", "exception_date", "snapshot_id", "capacity_id", "chamber_id",
                 "forecast_cases", "available_capacity", "excess_cases", "capacity_available_at"]
CATEGORY_FIELDS = ["exception_id", "category_id", "forecast_cases"]
RECOMMENDATION_FIELDS = ["recommendation_id", "exception_id", "owner_planner_id", "action", "owner", "impact", "status"]


def capacity_outputs(tables, snapshots, forecasts):
    forecasts = forecasts.loc[forecasts.snapshot_id.isin(snapshots.loc[snapshots.stage.eq("dock"), "snapshot_id"])]
    forecasts = forecasts.merge(tables["dc_category_chambers"], on=["dc_id", "category_id"])
    capacity = tables["dc_capacity"].rename(columns={"capacity_date": "forecast_date"})
    candidates = forecasts[["snapshot_id", "dc_id", "forecast_date", "forecast_created_at"]].drop_duplicates()
    candidates = candidates.merge(capacity, on=["dc_id", "forecast_date"])
    known = latest(candidates[candidates.available_at.lt(candidates.forecast_created_at)], ["snapshot_id", "dc_id"])
    known = known.rename(columns={"available_at": "capacity_available_at", "cases_per_day": "available_capacity"})
    loads = forecasts.merge(known.drop(columns="forecast_created_at"), on=["snapshot_id", "dc_id", "forecast_date"])
    keys = ["snapshot_id", "dc_id", "forecast_date", "capacity_id", "capacity_available_at"]
    facility = loads.groupby(keys + ["available_capacity"], as_index=False).forecast_cases.sum()
    facility["chamber_id"] = pd.array([None] * len(facility), dtype="Int64")
    chamber_loads = loads.drop(columns="available_capacity").merge(
        tables["dc_chamber_limits"].rename(columns={"cases_per_day": "available_capacity"}),
        on=["capacity_id", "chamber_id"],
    )
    chambers = chamber_loads.groupby(keys + ["available_capacity", "chamber_id"], as_index=False).forecast_cases.sum()
    breaches = pd.concat([facility, chambers], ignore_index=True)
    breaches = breaches.loc[breaches.forecast_cases.gt(breaches.available_capacity)].reset_index(drop=True)
    breaches["excess_cases"] = breaches.forecast_cases - breaches.available_capacity
    breaches.insert(0, "exception_id", range(1, len(breaches) + 1))

    positive = loads.loc[loads.forecast_cases.gt(0), ["snapshot_id", "dc_id", "chamber_id", "category_id", "forecast_cases"]]
    facility_links = breaches.loc[breaches.chamber_id.isna()].merge(positive, on=["snapshot_id", "dc_id"], suffixes=("_total", ""))
    chamber_links = breaches.loc[breaches.chamber_id.notna()].merge(
        positive, on=["snapshot_id", "dc_id", "chamber_id"], suffixes=("_total", ""),
    )
    categories = pd.concat([facility_links[CATEGORY_FIELDS], chamber_links[CATEGORY_FIELDS]], ignore_index=True)
    top = categories.sort_values(["forecast_cases", "category_id"], ascending=[False, True]).drop_duplicates("exception_id")
    planners = tables["planner_categories"].groupby("category_id", as_index=False).planner_id.min()
    recommendations = top.merge(planners, on="category_id", how="left").merge(
        breaches[["exception_id", "excess_cases", "chamber_id"]], on="exception_id",
    ).sort_values("exception_id")
    has_planner = recommendations.planner_id.notna()
    recommendations["owner_planner_id"] = recommendations.planner_id.astype("Int64")
    recommendations["owner"] = np.where(has_planner, "Category planner", "DC operations")
    recommendations["action"] = np.where(
        recommendations.chamber_id.isna(),
        "Review highest-volume category for loads that can be moved to a later dock slot",
        "Review highest-volume category for loads that can be moved to another day in this chamber",
    )
    recommendations["impact"] = recommendations.excess_cases.round(2).map(
        lambda cases: f"Review up to {cases:.2f} excess cases; verify capacity before moving any booking",
    )
    recommendations["status"] = "suggested"
    recommendations.insert(0, "recommendation_id", range(1, len(recommendations) + 1))
    return breaches.rename(columns={"forecast_date": "exception_date"})[BREACH_FIELDS], categories, recommendations[RECOMMENDATION_FIELDS]

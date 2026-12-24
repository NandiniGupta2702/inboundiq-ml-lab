# Revised inbound data architecture

This is the approved architecture. Phases 2 and 3 implement and validate the linked data sources, Phase 4 implements the rule baseline, Phase 5 exports model inputs, and Phases 6 and 7 train PO and DC models. The central question is: **How many cases will arrive at this distribution centre (DC) on this day for this category, given what we knew when we made the forecast?**

## What the original lab did

At the Phase 1 inspection, the lab contained a flat generator and preprocessing code, plus two exploration/feature notebooks. No CSV was present in the checkout; generated files are ignored by Git. Running that original generator in a temporary folder produced `synthetic_purchase_orders.csv`: **50,000 rows, 29 columns, 24 suppliers, 3 DCs and 5 categories**. Each row stood for one PO with one tracked shipment and one final receiving outcome. Phase 2 replaced the flat generator with linked CSVs.

- **Order:** `po_number`, `po_creation_date`, `product_category`, `destination_dc`, `ordered_cases`, `expected_delivery_date`, `planned_lead_time_days`.
- **Supplier:** `supplier_id`, `supplier_country`, `supplier_reliability_score`, `supplier_historical_avg_delay_days`, `supplier_historical_fill_rate`, `supplier_partial_delivery_frequency`, `supplier_lead_time_variability_days`, `confirmed_cases`. These supplier statistics are drawn from fictional starting profiles rather than calculated from transactions.
- **Shipment:** `shipment_id`, `dispatch_date`, `transport_mode`, `carrier_id`, `origin_country`, `destination_country`, `distance_km`, `carrier_historical_delay_days`, `shipped_cases`.
- **Outcome:** `actual_arrival_date`, `actual_received_cases`, `actual_transit_duration_days`, `delay_days`, `is_delayed`.

At inspection, the flat cleaner flagged outliers and the feature module sketched PO creation, confirmation and dispatch inputs. Phase 5 replaces these flat paths with typed relational joins and chronological feature exports. Phase 6 trains four PO models from these exports.

The flat design cannot represent multi-line POs, separate acknowledgements, missing or multiple ASNs (shipment notices), multiple receipts, unconverted plans, or what was known on a past day. It also lacks planners, MABD and fiscal alignment, dock schedules, receiving capacity, and forecast/exception tracking. The revision separates these records instead of adding more columns to the old CSV.

## Proposed CSV tables and keys

A **row grain** says what one row represents. A **primary key (PK)** identifies that row. A **foreign key (FK)** points to a row in another table. In the table below, `?` means a link can be missing for a valid business reason. The counts are planning estimates, not generated results. The names in the fields column follow the Meta Model; additions for linking and tracking availability are described below.

| # | Entity / CSV stem | One row and approximate count | Primary key | Foreign keys and other fields |
| --- | --- | --- | --- | --- |
| 1 | Planner / Buyer — `planners` | One planner; ~8 | `planner_id` | `category_ownership` through `planner_categories` if a planner owns more than one category. |
| 2 | Replenishment Plan — `replenishment_plans` | One planner's plan for a DC, category and planning date; ~2,000 | `plan_id` | `dc_id`, `category_id`, `planner_id`, `planning_date` → calendar; `planned_cases`. |
| 3 | Inbound Plan (MABD) — `inbound_plans` | One daily baseline per DC and category; ~22,000 for a year at full coverage | `mabd_id` | `dc_id`, `category_id`, `mabd` → calendar; `planned_cases`, `fiscal_week` from calendar. Unique DC/category/`mabd`; preserve **MABD** as named. |
| 4 | Planned Arrival (No PO) — `planned_arrivals` | One planned lot, including its history after partial or full conversion to a PO; ~2,500 | `planned_arrival_id` | `dc_id`, `category_id`, `planned_arrival_date` → calendar, `plan_id`?; `planned_cases`. |
| 5 | Supplier Master — `suppliers` | One fictional supplier; ~24 | `supplier_id` | `supplier_name`, `supplier_country`, `supplier_reliability`, `historical_on_time_percentage`, `historical_fill_rate`, `historical_asn_percentage`. Historical values come from performance periods, never a full-data estimate for past snapshots. |
| 6 | Purchase Order — `purchase_orders` | One PO header; ~7,500 | `po_id` | `supplier_id`, `planner_id`, `po_creation_date` → calendar. |
| 7 | Purchase Order Line — `purchase_order_lines` | One SKU line on a PO delivered to one DC; ~12,000 | `po_line_id` | `po_id`, `sku_id`, `category_id`, `dc_id`, `due_date` → calendar, `mabd_id`?; `ordered_cases`. |
| 8 | Supplier Acknowledgement — `supplier_acknowledgements` | One acknowledgement event for a line, including revisions where applicable; ~9,000 | `acknowledgement_id` | `po_line_id`, `acknowledgement_date` and `revised_sta` (supplier-confirmed ship date) → calendar; `acknowledged_quantity`. |
| 9 | Carrier Master — `carriers` | One carrier; ~12 | `carrier_id` | `carrier_name`, `carrier_type`. |
| 10 | ASN (EDI 856) — `asns` | One reported shipment portion for one PO line; ~8,500 | `asn_id` | `po_line_id`, `carrier_id`, `shipment_date` and `eta` → calendar (date component); `shipped_cases`; reuse route/distance where known. |
| 11 | Dock Appointment — `dock_appointments` | One booking or rebooking event for a slot; ~2,000 | `appointment_id` | `dc_id`, `carrier_id`, `door_id`, `appointment_date` → calendar, `replaces_appointment_id`? → appointments, `recommendation_id`? → AI recommendations; `slot_time`, `appointment_status`. |
| 12 | Inbound Forecast — `inbound_forecasts` | One DC × forecast date × category × snapshot; ~24,000 for 100 target days and four snapshots per day, more with additional snapshots | `forecast_id` | `dc_id`, `category_id`, `forecast_date` → calendar, `snapshot_id`; `forecast_created_at`, `forecast_cases`, `confirmed_percentage`, `run_rate`, `forecast_horizon`. |
| 13 | LY Actual — `ly_actuals` | One DC/category per aligned prior-year fiscal day; up to ~22,000 per comparison year at full coverage | `ly_actual_id` | `dc_id`, `category_id`, `prior_year_calendar_date` → calendar; `fiscal_year`, `fiscal_week`, `day_of_week`, `received_cases`. |
| 14 | Fiscal Calendar and Holidays — `fiscal_calendar` | One date covering warm-up, history and future planning; ~1,100 dates | `calendar_date` | No required FK; `fiscal_week`, `fiscal_period`, `fiscal_year`, `day_of_week`, `holiday_flag`, `holiday_name`. |
| 15 | DC Master — `distribution_centres` | One facility; ~5 | `dc_id` | `dc_name`, `location`. |
| 16 | DC Door — `dc_doors` | One dock door; ~40 | `door_id` | `dc_id`; `door_type`. |
| 17 | DC Chamber — `dc_chambers` | One chamber within a DC; ~15 | `chamber_id` | `dc_id`; `chamber_name`, `chamber_capacity`. |
| 18 | DC Capacity — `dc_capacity` | One daily capacity record per DC (latest version known at snapshot time); ~2,000 daily records plus revisions | `capacity_id` | `dc_id`, `capacity_date` → calendar; `cases_per_day`, `available_doors`, `chamber_limits` via `dc_chamber_limits`. |
| 19 | Goods Receipt (GRN) — `goods_receipts` | One posted receipt or partial receipt for a PO line at a DC; ~9,000 | `grn_id` | `po_line_id`, `dc_id`, `receipt_date` → calendar, `asn_id`?; `grn_qty`, `actual_arrival_at` when observed, and `posted_at` for availability. |
| 20 | Supplier Performance — `supplier_performance` | One supplier per closed performance period; ~580 for 24 suppliers over 24 months | `supplier_performance_id` | `supplier_id`; `performance_period`, `on_time_percentage`, `fill_rate`, `asn_percentage`, availability timestamp. |
| 21 | Capacity Breach — `capacity_breaches` | One breach per DC/date/snapshot and impacted capacity scope (facility or chamber); derived, initially tens to hundreds | `exception_id` | `dc_id`, `exception_date` → calendar, `snapshot_id`, `capacity_id`, `chamber_id`?; `forecast_cases`, `available_capacity`, `excess_cases`, `driving_categories` via `breach_categories`. |
| 22 | AI Recommendation — `ai_recommendations` | One suggested action for a breach; derived, ~1–3 per breach | `recommendation_id` | `exception_id`, `owner_planner_id`?; `action`, `owner`, `impact`, `status`. Some owners may be operations roles rather than planners. |
| 23 | Forecast Accuracy — `forecast_accuracy` | One evaluated forecast row and supported lag; derived, at most one per forecast row if each snapshot has one realized lag | `accuracy_id` | `forecast_id`, `dc_id`, `category_id`, `forecast_date` → calendar; `forecast_cases`, `actual_cases`, `lag_days`, `mape`, `wmape`, `mad`, `bias`, `evaluated_at` (when the result became available). |
| 24 | Inventory & Availability (WMS) — `inventory_availability` | One end-of-day stock snapshot per stockholding DC and SKU; ~40,000 for 100 days × 5 DCs × 80 stocked SKUs per DC | `(dc_id, sku_id, inventory_date)` | `dc_id` → DC Master, `sku_id` → SKUs, `inventory_date` → calendar; `on_hand_cases`, `available_cases`. Posted GRNs update the stock balance via the PO line's SKU; reporting and operational context only, not a forecast feature. |

The **~52,500 core transaction rows** are replenishment plans (2,000), planned arrivals (2,500), PO headers (7,500), PO lines (12,000), acknowledgements (9,000), ASNs (8,500), appointments (2,000), and GRNs (9,000). Reference data, daily planning/availability grids, generated forecasts and derived outputs are not part of that target. Include prior-year actuals and an earlier warm-up period for history, a main historical period for fitting and evaluation, and a future planning window without outcome labels. Adjust volumes once realistic event ratios are checked.

Generate related events from the same seeded flow: vary plan volumes by DC, season and holiday; let supplier profiles affect confirmations, delays, partials and fill; let routes and carrier disruptions affect ETA error; link shipments and receipts to the quantities they came from. Keep some missing notices and rescheduled appointments, and make occasional outliers explicit. Derive posted receipts, historical comparisons and breaches from those linked events or forecasts, not independent random values.

### Supporting tables and rules

- **Reference data:** `categories` (PK `category_id`, 10–15 rows), `skus` (PK `sku_id`, FK `category_id`, ~300–600 rows), and `planner_categories` (PK planner/category pair, both FKs, ~12–20 rows). Use a SKU/category-to-chamber rule per DC so chamber forecasts use the same routing as receipts.
- **Flow and booking links:** `planned_arrival_po_allocations` (PK `allocation_id`; FKs planned arrival and PO line; allocated cases and when the allocation was known; roughly 1,500 links). It supports split conversion and makes unconverted cases measurable. `appointment_asns` (PK/FKs appointment/ASN pair; roughly 2,000–3,000 links) allows a booking to cover several shipment portions; keep only the current booking for each ASN as of the snapshot when picking a forecast date. Missing ASN means no fabricated shipment notice; GRN can still point to the PO line.
- **Snapshots and reporting links:** `forecast_snapshots` (PK `snapshot_id`, creation time and stage; hundreds of cutoffs, depending on schedule) identifies an information cutoff. `dc_chamber_limits` (PK/FKs capacity/chamber pair, at most one limit per pair; ~6,000 rows) stores chamber-specific limits. `breach_categories` (PK/FKs exception/category pair; derived) lists contributing categories and their case counts. Include history for volatile data: recording timestamps on events and append-only revisions with stable business identifiers for mutable data (e.g. plans, slots and capacity). Keep first versions available for earlier cutoffs.
- **Relationships:** a PO line must match its SKU category and its MABD DC/category when linked. A receipt must match its PO line's DC; an ASN link on a receipt must be on that same line. A dock booking's door belongs to its DC. Forecast accuracy copies keys from its forecast, not from a separate join on lag.

The diagrams show the main links; calendar date keys and the supporting links described above are omitted where they would obscure the flow. The supplier **tenders to** a carrier by choosing the carrier for each shipment reported in an ASN. The supplier is identified through the ASN's PO line and PO header; not through a separate fixed supplier-to-carrier assignment.

```mermaid
erDiagram
    PLANNER ||--o{ REPLENISHMENT_PLAN : owns
    PLANNER ||--o{ PURCHASE_ORDER : raises
    SUPPLIER ||--o{ PURCHASE_ORDER : supplies
    SUPPLIER ||--o{ SUPPLIER_PERFORMANCE : has
    REPLENISHMENT_PLAN o|--o{ PLANNED_ARRIVAL : plans
    PLANNED_ARRIVAL ||--o{ PLAN_PO_ALLOCATION : converts_through
    PURCHASE_ORDER_LINE ||--o{ PLAN_PO_ALLOCATION : covers
    PURCHASE_ORDER ||--|{ PURCHASE_ORDER_LINE : contains
    INBOUND_PLAN o|--o{ PURCHASE_ORDER_LINE : anchors
    PURCHASE_ORDER_LINE ||--o{ SUPPLIER_ACKNOWLEDGEMENT : receives
    PURCHASE_ORDER_LINE ||--o{ ASN : ships_in
    CARRIER ||--o{ ASN : transports
    CARRIER ||--o{ DOCK_APPOINTMENT : books
    ASN ||--o{ APPOINTMENT_ASN : booked_through
    DOCK_APPOINTMENT ||--o{ APPOINTMENT_ASN : covers
    PURCHASE_ORDER_LINE ||--o{ GOODS_RECEIPT : received_in
    ASN o|--o{ GOODS_RECEIPT : matched_to
```

```mermaid
erDiagram
    DC ||--o{ DC_DOOR : has
    DC ||--o{ DC_CHAMBER : has
    DC ||--o{ DC_CAPACITY : sets
    DC_DOOR ||--o{ DOCK_APPOINTMENT : hosts
    DC ||--o{ GOODS_RECEIPT : posts
    DC ||--o{ LY_ACTUAL : compares
    DC ||--o{ INBOUND_FORECAST : receives
    CATEGORY ||--o{ INBOUND_FORECAST : breaks_down
    FISCAL_CALENDAR ||--o{ INBOUND_FORECAST : dates
    FORECAST_SNAPSHOT ||--o{ INBOUND_FORECAST : freezes
    FORECAST_SNAPSHOT ||--o{ CAPACITY_BREACH : flags
    DC_CAPACITY ||--o{ CAPACITY_BREACH : limits
    CAPACITY_BREACH ||--o{ AI_RECOMMENDATION : suggests
    AI_RECOMMENDATION o|--o{ DOCK_APPOINTMENT : prompts_rebooking
    INBOUND_FORECAST ||--o{ FORECAST_ACCURACY : evaluated_as
```

These arrows show updates and feedback, not foreign keys:

```mermaid
flowchart LR
    GRN["Goods Receipt (GRN)"] -->|updates stock| Inventory["Inventory & Availability (WMS)"]
    Accuracy["Past forecast accuracy"] -.->|recalibrates future forecasts| Forecast["Inbound Forecast"]
    Performance["Supplier performance"] -.->|weights confidence| Forecast
    Recommendation["Accepted AI recommendation"] -->|re-phases or rebooks slot| Appointment["Replacement dock appointment"]
```

## Baseline: count each case once

Build the rule-based forecast separately from ML. Use a case at its **furthest stage known as of the snapshot**. Keep a case ledger before aggregating volumes; joining a PO line directly to multiple ASNs, appointments and GRNs can multiply rows.

1. **Unconverted plan:** Include the planned cases not allocated to POs at the cutoff, on their planned arrival date. Reduce this balance only by conversions already visible. MABD and replenishment totals are comparison or adjustment inputs, not extra inbound cases.
2. **Open PO:** For each line, allocate shipped portions first, then any acknowledged but unshipped quantity, then any residual order quantity that is still open and has not been cancelled or explicitly short-closed. Use only the latest eligible acknowledgement, not the sum of all revisions. Apply known receipts against a matching shipment or reconcile them at line level when the ASN is missing; reduce the open balance only once. Already received cases never become a future contribution.
3. **Date and weight:** Use the active appointment for the linked shipment when known, otherwise the current ASN ETA, the acknowledged schedule (translate the confirmed ship date into an arrival estimate), then the original due date. Weight expected arrivals for open and acknowledged but unshipped cases by supplier performance known at the cutoff: on-time percentage informs the chance of arriving by the estimated date, fill rate informs the expected quantity, and ASN percentage informs how much to trust a missing shipment notice. Don't treat a missing notice as proof that nothing shipped. Shift unbooked holiday dates by the calendar, but exclude dates that have passed from future daily totals until new dated evidence appears. This does not close the order or cancel the plan. Never shift a portion to two dates; keep direct quantities and adjustments visible for debugging.
4. **Aggregate and check capacity:** Sum estimated portions by DC, target date and category within a snapshot. For example, define confirmed percentage as the share of estimated cases supported by an acknowledgement or shipment, counted once; store the past-receipt run rate separately and express the horizon in days. Sum mutually exclusive category volumes for a facility, or map eligible portions to their chamber and compare to the corresponding limit. Excess is `max(0, forecast_cases - available_capacity)`. Suggest rule-based actions (re-phase an appointment, chase an acknowledgement or ASN, review a driving category, rebook a slot); no separate ML model is required for these recommendations.

**Example:** 1,000 ordered, 900 acknowledged and 700 shipped is **not 2,600 cases**. With no receipts, that is 700 shipped + 200 acknowledged but unshipped + up to 100 still open and unconfirmed. If the historical estimate is that half the unconfirmed balance arrives, forecast 950 cases across the relevant dates before other adjustments. If the supplier short-closed the last 100, that bucket is zero. If the 1,000 came from a 1,200-case plan, only the 200 unconverted planned cases are an additional contribution. If 300 of the shipped cases have already been received, only 400 of that 700 are still inbound.

**Forecast feedback:** Use past signed forecast bias by DC and category to recalibrate future forecasts. Compare like stages and horizons where there is enough history, and use only accuracy results recorded before the new snapshot cutoff. If past forecasts consistently overestimated cases, the correction can lower a future estimate. Keep the original rule forecast and the adjustment separate for comparison; use no adjustment if history is insufficient.

**Rebooking:** When an appointment recommendation is accepted, create a replacement dock appointment with `replaces_appointment_id` and the originating `recommendation_id`. Keep the previous record for audit; forecasts use the replacement only once it is recorded and visible at the cutoff. A suggestion alone does not change the booked slot.

**Receipt timing:** The simulator keeps physical arrival separate from dock receiving. An early truck with an existing slot waits until the booked day to be received, and posting may occur later still. The simulator doesn't create a booking after simulated receiving.

## Snapshots and leakage prevention

A snapshot is like a saved view of what the planner **could see at a particular time**. For example, a Monday morning forecast cannot use an ASN uploaded on Monday afternoon, even if the supplier says the truck left Sunday.

| Stage | Inputs newly allowed, if recorded by the cutoff |
| --- | --- |
| 1. Planning | Replenishment/MABD plan, unconverted arrivals, open POs, closed supplier performance periods, prior receipt history, calendar and known holidays. |
| 2. Supplier confirmation | Acknowledged quantities and revised supplier dates, plus Stage 1 inputs. |
| 3. Shipment | ASN, shipped cases, ETA, carrier and known route details, plus earlier inputs. |
| 4. Dock scheduling | Current booking and rescheduling history, door availability and relevant facility/chamber capacity, plus earlier inputs. |

- Use event dates **and** recording timestamps. Select versions available by the cutoff; actual events cannot be features before they occurred. A future booking date is allowed if the booking was already recorded. An estimated ETA is not an actual arrival.
- Never feed the actual GRN cases or arrival dates of the forecasted outcome back into its inputs. Past closed, posted receipts can support historical features; operational depletion may use previously posted receipts for a different date than the target. Benchmark full-day forecasts at cutoffs before the target day so target-day receipts cannot leak in.
- Calculate supplier and carrier history from transactions known and completed before the snapshot, with fallbacks for sparse history. For example, compute supplier on-time rate over eligible completed lines, fill rate as received/ordered, and ASN coverage over eligible completed shipments; document denominators in Phase 3. Use generation profiles to create behavior, not as substitutes for observed performance.
- Split chronologically into train, validation and test. Keep snapshots for the same DC/date/category and repeated views of the same PO line or shipment together. Require training targets to have matured by the training cutoff; leave a buffer or exclude boundary rows with overlapping label windows. Fit imputers/encoders on training data only and compare models on the same held-out cutoffs and horizons.

## ML tasks and evaluation

A PO-level prediction helps manage a supplier order or shipment. A DC-level prediction helps staff a receiving site and reserve capacity across many orders and unconverted plans. Keep those datasets and metrics separate.

| Task | Target and row grain | Inputs and earliest availability | Why useful |
| --- | --- | --- | --- |
| PO delay classification | Late (0/1) at PO line grain; compare first physical arrival to original line due date. Keep unobserved arrivals unlabeled and report coverage. | Ordered cases, due date, DC, category, planner and prior supplier stats at PO creation. | Flag orders for follow-up. |
| PO delay days regression | Nonnegative days from original due date to first physical arrival, one closed PO line; zero for early/on-time. | Same PO creation inputs. | Decide how much lead time to allow. |
| PO received quantity | Sum of posted GRN cases over a completed line, one PO line. | PO creation inputs plus the first visible acknowledgement quantities and confirmed ship timing. No creation fallback is mixed into this dataset. | Estimate how much stock will actually reach the DC. |
| PO shipment ETA / transit | Actual transit days from dispatch to physical arrival for a matched shipment portion; add predicted days to dispatch to estimate ETA. | Dispatch timing, shipped cases, distance, carrier, ETA and prior supplier stats when the ASN is visible. A matched arrival event supplies the label. | Schedule labour and slots around shipment arrival. |
| DC inbound cases | Actual posted GRN case sum by DC × target date × category, paired to one pre-target snapshot per feature row. | Stage-specific baseline portions, supplier history, lagged receipts, calendar and known carrier/dock/capacity details. | Plan staffing and spot potential DC or chamber overloads. |

### Phase 5 feature and split contract

- **Creation (both delay tasks):** ordered cases, original lead time, due weekday, supplier and country, planner, DC, category and SKU, plus the latest published supplier on-time rate, fill rate and ASN coverage. Scorecards are computed from prior closed source transactions and must have been published strictly before the prediction. No scorecard means blank, not zero.
- **Acknowledgement (quantity):** creation features plus acknowledged cases, the share of ordered cases acknowledged, and days from creation to the confirmed ship date. Supplier history is refreshed at acknowledgement. Only scored lines that closed and had an acknowledgement qualify.
- **ASN visibility (transit):** creation features plus shipped cases, distance, carrier ID/type, days from order to dispatch, and the ASN's estimated transit days. Supplier history is refreshed when the ASN became visible. Unmatched shipments and notices first visible after arrival are unscored.
- **DC snapshot:** stage and horizon; DC/category; unweighted and confidence-weighted ledger buckets; their ordered, acknowledged and planned confidence ratios (blank on empty buckets); raw, adjustment and final forecast cases; confirmed share; historical receipt run rate; fiscal week/period, weekday and holiday; same fiscal week/weekday last year; and facility cases/day, available doors and chamber cases/day known before the dock cutoff. Capacity is blank in earlier stages. No matching last-year fiscal week, including an unmatched week 53, means blank rather than zero.

Each `ml_*.csv` contains only labeled rows. An unobserved first arrival is not treated as on time; for a line still open at the data cutoff, an observed classification label is conservatively timestamped at the cutoff. Delay-days and quantity labels wait for line close. Transit labels use first physical arrival from a matched receipt and become visible at first posting. DC examples come from scored Phase 4 snapshots; a covered no-receipt day is zero, and unscored future dates are excluded.

The splitter puts roughly 60%/20%/20% of the distinct cohort dates into train, validation and test before exclusions. PO rows share a cohort with the whole PO, based on creation day; DC snapshots share a cohort with all rows for their target day. Before the next split's first prediction, both the current group's last prediction and its last label must be available; otherwise the entire group is excluded. The resulting row percentages need not be exactly 60/20/20. `TASKS` in `src/preprocessing/feature_engineering.py` is the column allowlist. The validator checks feature visibility, label timing, group isolation, split ordering, and reconciliation to the as-of inputs. Nothing is imputed, encoded, scaled or trained in Phase 5.

Phase 6 trains CatBoost as the only model for each of the four PO prediction tasks. Validation and test scores are reported, but there is no comparison or winner selection among alternative PO algorithms. This does not change Phase 7: DC inbound still compares CatBoost and Holt-Winters with the rule forecast as a reference.

Phase 7 compares CatBoost and Holt-Winters with the unchanged rule forecast as a reference on identical chronological validation and test rows, including T-1/T-7 horizons and the existing Phase 5 DC feature allowlist. CatBoost is trained once on supervised training rows; Holt-Winters is refitted at each forecast origin using only complete daily receipts available before the cutoff. The learned model with the lower validation MAE is selected; test rows remain untouched until final scoring. Both candidate artifacts and paired predictions are saved. The comparison reports MAE, RMSE, WMAPE, mean and total signed bias, and fit time, with DC/category/horizon/season/volume-regime slices. WMAPE divides total absolute error by total actual cases and is undefined when that total is zero. The monthly backtest includes normal months and November–December peak periods. CatBoost learning curves and feature importance, plus Holt-Winters level, trend and seasonal components, are available for interpretation. For PO classification keep precision, recall, F1, confusion matrix and ROC-AUC where defined; accuracy alone can look good if most orders are on time, even when the model misses most late orders. Keep MAE, RMSE and R² for PO regression.

For Forecast Accuracy, match the snapshot's DC, category and target date to the posted GRN totals. Lag is the number of days between snapshot and target date in the DC calendar. Report 1- and 7-day results separately only where matching forecasts and closed actual periods exist. Count no-receipt days as zero only when coverage is known; never treat unknown/future outcomes as zero. For a single row, expose absolute deviation and signed error; report MAD (mean absolute deviation), MAPE (omit zero actuals and show coverage), WMAPE and bias over the corresponding group without double-counting snapshots. For LY Actual, use fiscal year/week/day of week together rather than subtracting 365 days; define a week-53 fallback before evaluation.

### Phase 4 forecast diagnosis

The original rule moved every estimate dated from seven days before the cutoff through cutoff day to the next day. That next day was exactly the 1-day target, not the 7-day target. On the original seeded data, **199,817 of 265,772 raw forecast cases** at the 1-day dock horizon came from this roll-forward. These are forecast-side components; actual GRNs aren't attributed to forecast buckets.

| 1-day dock component | Original estimated cases | From rolling old dates forward |
| --- | ---: | ---: |
| Unconverted plans | 140,726 | 128,141 |
| Open unconfirmed orders | 17,213 | 13,428 |
| Acknowledged, not shipped | 39,493 | 27,147 |
| Shipped, not received | 68,340 | 31,101 |

Original 1-day raw bias was **+214,177 cases** against **51,595 actual cases**. Feedback reduced it by **33,185 cases**, rather than causing it. Removing the roll-forward alone, on the same receipts and dates, brought 1-day WMAPE from **392.91% to 155.67%** and total signed bias from **+180,992 to +12,752 cases**. The 7-day result stayed at **159.41%** and **+9,822 cases**.

The target was sparse, but Monday sampling didn't explain it: 145/900 Monday outcomes had receipts (16.1%) compared with 857/5,040 on the other weekdays combined (17.0%); using physical arrival dates would have yielded only 128/900 Monday outcomes. Of the 274 GRNs in the scored date range with a booking visible at posting, 80 were posted before the booked day in the original simulator. On regenerated data, none of 277 did, although only 114 matched the booked day exactly. Late arrivals and delayed or split postings mean a slot is not a guaranteed GRN date.

After both fixes, the dock-stage WMAPE and total signed bias are **154.18% / +14,232 cases at 1 day** and **158.16% / +8,067 cases at 7 days**. The change to receiving dates also changes the scored actuals, so use the same-source comparison above to isolate the ledger fix. Shorter horizons have more information, but that doesn't guarantee better scores: a single forecast date can still miss on either side of a posting delay, and no-PO plans can remain unconverted while GRNs require a PO line.

## Where the changes live or will go

| Existing path to adapt | Proposed change |
| --- | --- |
| `src/data_generation/generate_data.py` and `src/utils/config.py` | Phase 2 replaced the flat generator at the existing entry point. It keeps the seed and core simulation patterns and writes linked source CSVs to `data/raw/`. |
| `src/validation/` and [data dictionary](data_dictionary.md) | Phase 3 validates the source CSVs independently of model preprocessing and documents their actual columns, keys and allowed blanks. |
| `src/preprocessing/clean_data.py`, `src/preprocessing/feature_engineering.py` | Load typed linked data, join features as of prediction time, and write PO/DC CSVs with chronological splits. |
| `notebooks/01_data_exploration.ipynb`, `02_feature_engineering.ipynb`, `03_model_experiments.ipynb` | Teach keys, event flow and coverage, then snapshots and leakage checks, then held-out model comparisons. |
| `src/models/`, `src/evaluation/`, `src/visualization/charts.py` | Fill the existing four PO model stubs and shared metric/comparison/chart stubs. Add one DC model entry point, `src/models/inbound_cases_forecast.py`. |
| `tests/test_generate_data.py`, `tests/test_preprocessing.py` | Extend the existing tests for the new relationships and features. |

Phase 3 writes the data-quality report under `reports/`. Phase 4 uses `src/forecasting/baseline.py` to build and score snapshots, `ledger.py` to allocate cases, and `operations.py` to check capacity, without fitting models. It writes snapshot, forecast, breach, recommendation and accuracy CSVs under `data/processed/`. Put learned models and metrics under `artifacts/` and charts under `reports/` in later phases.

## Validation plan before training

1. **Keys and relationships:** Check non-null, unique PKs and resolvable FKs (where required); check that every PO has lines and that SKU/category, DC/door, ASN/line and receipt/line/DC agree. Test partial shipments and several GRNs on the same line with no row multiplication.
2. **Dates and quantities:** Validate calendar coverage, time zones and ordering (PO → acknowledgement if present → shipment → arrival → GRN posting). Allow missing notices, no acknowledgement, genuine partial deliveries, explicitly flagged overship exceptions and plausible outliers; don't silently clamp or drop them. Reject negative counts and unexpected overages; compare cumulative receipts against the relevant known shipment quantities, without assuming zero shipped when an ASN is missing.
3. **Forecast and capacity:** Assert one row per DC/date/category/snapshot, reconcile forecast totals to the contributing portions, and test a no-PO plan, partial conversion, split shipment, cancellation, rescheduled dock slot and the 1,000/900/700 example. Reconcile facility and chamber loads, excess cases and driving categories to the capacity version visible at the cutoff.
4. **Actuals and leakage:** Check accuracy joins, fiscal alignment, lag coverage, zero vs unknown actuals and nonoverlapping splits. Add a test that inserts a future acknowledgement, ASN, GRN or capacity revision and proves the earlier forecast is unchanged. Ensure no outcome columns or future performance stats become model inputs.
5. **Report:** Write checked row counts, missingness, failed rules, intentional exceptions and examples to a data-quality report. Block training for structural failures or leakage.

## Revised phases and design defaults

| Phase | Work | Status |
| --- | --- | --- |
| 1 | Inspect the existing dataset and propose the revised architecture. | Approved |
| 2 | Implement the relational generator and produce entity CSVs. | Complete; approved |
| 3 | Validate the data and write the data dictionary. | Complete; ready for review |
| 4 | Build the rule-based baseline and forecast snapshots. | Complete; ready for review |
| 5 | Prepare PO and DC model features and splits. | Complete; approved |
| 6 | Train and compare the four PO-level tasks. | Complete; approved |
| 7 | Train and compare the DC-level models against the baseline. | Complete; approved |
| 8 | Evaluate all models and generate charts and reports. | Complete; ready for review |

The Meta Model confirms that `revised_sta` is the **supplier-confirmed ship date**, not an arrival date. Three other approved design defaults:

1. **Which date counts?** For PO lateness, compare the first physical arrival to the PO line's original due date. For daily DC actuals, count each GRN's cases on its recorded business receipt date. A truck may arrive Monday while the warehouse records the receipt for Tuesday.
2. **Can a receipt have no PO?** Stock can be forecast before a PO exists. For this first synthetic dataset, each posted receipt must link to a PO line, so a planned arrival without a PO has to convert before it can produce a GRN. If the real warehouse accepts direct no-PO receipts, the model would need a different link for those receipts.
3. **What if last year had no fiscal week 53?** Compare the same fiscal week and weekday in the prior year. If there is no matching week 53, the proposed default is to show last-year comparison as unavailable, not zero and not a made-up match.

Keep unconfirmed residual cases only while explicitly open. The proposal uses repeatable stage cutoffs and 1-/7-day horizons where feasible; approve or adjust the cutoff schedule and capacity rules before implementing the affected phases.

To verify the existing lab from the project root in PowerShell after following the [Windows setup](../README.md#phase-1-set-up-on-windows):

```powershell
python main.py
python -m unittest discover -s tests
```

These commands verify the existing environment and tests, not the proposed design. Pause after each revised phase to explain the files and commands, show actual test output, and wait for approval before starting the next phase.

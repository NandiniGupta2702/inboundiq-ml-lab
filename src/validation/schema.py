"""One schema for both the CSV validator and the published dictionary."""

from dataclasses import dataclass

from src.utils.config import PROJECT_ROOT

DICTIONARY_PATH = PROJECT_ROOT / "docs" / "data_dictionary.md"


@dataclass(frozen=True)
class Field:
    name: str
    kind: str
    description: str
    nullable: bool
    reference: str


@dataclass(frozen=True)
class Table:
    grain: str
    primary_key: tuple[str, ...]
    fields: tuple[Field, ...]


def schema(grain, primary_key, columns):
    fields = []
    for line in columns.strip().splitlines():
        name, kind, description, *reference = line.strip().split("|")
        fields.append(Field(name, kind.rstrip("?"), description, kind.endswith("?"), reference[0] if reference else ""))
    return Table(grain, tuple(primary_key.split()), tuple(fields))


SOURCE_SCHEMAS = {
    "appointment_asns": schema("One link between a booking and a reported shipment portion.", "appointment_id asn_id", """
appointment_id|integer|Dock booking attached to this shipment.|dock_appointments.appointment_id
asn_id|integer|Reported shipment portion booked into the slot.|asns.asn_id
linked_at|timestamp|When both the dock booking and ASN relationship became observable.
"""),
    "asns": schema("One reported shipment portion for one PO line.", "asn_id", """
asn_id|integer|Identifier of the advance shipment notice (ASN).
shipment_id|text|Identifier of the physical shipment portion.
po_line_id|integer|Line the shipment fulfils.|purchase_order_lines.po_line_id
carrier_id|integer|Carrier selected by the supplier for this portion.|carriers.carrier_id
shipped_cases|integer|Cases dispatched in this portion.
shipment_date|date|Day the shipment left the supplier.|fiscal_calendar.calendar_date
eta|date|Estimated arrival date, not an actual receipt.|fiscal_calendar.calendar_date
distance_km|integer|Simulated route distance in kilometres.
available_at|timestamp|When the notice became visible.
"""),
    "carriers": schema("One carrier.", "carrier_id", """
carrier_id|integer|Carrier identifier.
carrier_name|text|Fictional carrier name.
carrier_type|text|Transport mode: Truck, Ocean, Air, or Rail.
reliability|fraction|Simulated carrier reliability used by the event generator.
"""),
    "categories": schema("One product category.", "category_id", """
category_id|integer|Product category identifier.
category_name|text|Product group name.
"""),
    "dc_capacity": schema("One daily receiving-capacity record per DC.", "capacity_id", """
capacity_id|integer|Daily capacity record identifier.
dc_id|integer|Facility whose capacity is measured.|distribution_centres.dc_id
capacity_date|date|Day the limit applies.|fiscal_calendar.calendar_date
cases_per_day|integer|Facility-wide daily receiving limit, in cases.
available_doors|integer|Number of operating dock doors.
available_at|timestamp|When the limit became visible.
staff_count|integer|Receiving labor scheduled for the day.
shifts|integer|Number of staffed receiving shifts.
cases_per_worker_shift|number|Standard throughput productivity assumption.
overtime_cases|integer|Additional receiving throughput available through overtime.
maintenance_flag|boolean|Whether planned maintenance reduced standard capacity.
actual_inbound_cases|integer|Posted actual receipt cases, for historical analysis only.
queued_cases|integer|Actual cases above standard throughput.
unprocessed_cases|integer|Actual cases above standard plus overtime throughput.
"""),
    "dc_category_chambers": schema("One chamber assignment for a DC and product category.", "dc_id category_id", """
dc_id|integer|Facility receiving the product category.|distribution_centres.dc_id
category_id|integer|Category routed to the chamber.|categories.category_id
chamber_id|integer|Chamber used by that category at this facility.|dc_chambers.chamber_id
"""),
    "dc_chamber_limits": schema("One daily limit for a chamber within a DC capacity record.", "capacity_id chamber_id", """
capacity_id|integer|Daily facility capacity record.|dc_capacity.capacity_id
chamber_id|integer|Chamber governed by this limit.|dc_chambers.chamber_id
cases_per_day|integer|Daily receiving limit for the chamber, in cases.
"""),
    "dc_chambers": schema("One chamber at one DC.", "chamber_id", """
chamber_id|integer|Chamber identifier.
dc_id|integer|Facility containing the chamber.|distribution_centres.dc_id
chamber_name|text|Storage environment: Ambient, Chilled, or Frozen.
chamber_capacity|integer|Nominal chamber limit in cases; daily receiving limits are separate.
"""),
    "dc_doors": schema("One dock door at one DC.", "door_id", """
door_id|integer|Dock door identifier.
dc_id|integer|Facility containing the door.|distribution_centres.dc_id
door_type|text|General or chilled receiving door.
"""),
    "distribution_centres": schema("One US distribution centre (DC).", "dc_id", """
dc_id|integer|Facility identifier.
dc_name|text|Fictional distribution centre name.
location|text|US city where the DC is based.
region|text|US operating region.
time_zone|text|IANA time zone used for local operation timestamps.
latitude|number|Fictional facility latitude.
longitude|number|Fictional facility longitude.
"""),
    "dock_appointments": schema("One dock appointment version, including each rebooking.", "appointment_id", """
appointment_id|integer|Booking version identifier.
dc_id|integer|Facility booked for receiving.|distribution_centres.dc_id
carrier_id|integer|Carrier bringing the shipment.|carriers.carrier_id
door_id|integer|Selected dock door at the facility.|dc_doors.door_id
appointment_date|date|Day the door is booked.|fiscal_calendar.calendar_date
slot_time|time|Local slot start in 24-hour HH:MM form.
appointment_status|text|Status at creation; use replacement links to determine supersession.
replaces_appointment_id|integer?|Previous booking if this is a rebooking.|dock_appointments.appointment_id
recommendation_id|integer?|Originating accepted recommendation, if any.|ai_recommendations.recommendation_id
available_at|timestamp|When the specific booking version became visible.
"""),
    "fiscal_calendar": schema("One US 4-5-4 retail calendar date.", "calendar_date", """
calendar_date|date|Date covered by the synthetic fiscal calendar.
fiscal_year|integer|US retail year, beginning on the Sunday closest to February 1.
fiscal_week|integer|US retail week number, including week 53 when applicable.
fiscal_period|integer|US 4-5-4 period (1 to 12); period 12 includes week 53.
day_of_week|integer|Local weekday: Monday is 1 and Sunday is 7.
holiday_name|text?|Holiday name where one is simulated.
holiday_flag|boolean|True on a simulated holiday, False otherwise.
"""),
    "goods_receipts": schema("One posted goods receipt (GRN), or partial receipt, for a PO line.", "grn_id", """
grn_id|integer|Goods receipt identifier.
po_line_id|integer|PO line against which the receipt posted.|purchase_order_lines.po_line_id
dc_id|integer|Facility posting the receipt.|distribution_centres.dc_id
receipt_date|date|Business receipt date used for DC daily actuals.|fiscal_calendar.calendar_date
asn_id|integer?|Shipment notice when a matching one is available.|asns.asn_id
shipment_id|text|Physical shipment portion identifier, even if an ASN is missing.
grn_qty|integer|Cases posted by this receipt; multiple receipts can share a shipment.
actual_arrival_at|timestamp|Physical arrival at the DC before posting.
unloaded_at|timestamp|Time unloading completed at the receiving dock.
posted_at|timestamp|When the GRN became available; do not use it as input before this time.
rejected_cases|integer|Cases rejected at receiving.
damaged|boolean|Whether the shipment portion included damaged goods.
"""),
    "inbound_plans": schema("One MABD baseline per DC, category and planned date with plan coverage.", "mabd_id", """
mabd_id|integer|Daily inbound plan identifier.
dc_id|integer|Destination facility.|distribution_centres.dc_id
category_id|integer|Product category planned.|categories.category_id
mabd|date|Business date named MABD in the Meta Model.|fiscal_calendar.calendar_date
planned_cases|integer|Sum of known planned lots in the date/category/DC group.
available_at|timestamp|When the plan became visible.
fiscal_week|integer|Fiscal week of MABD.
"""),
    "inventory_availability": schema("One simulated stock snapshot per selected DC, SKU and date.", "dc_id sku_id inventory_date", """
dc_id|integer|Facility holding the stock.|distribution_centres.dc_id
sku_id|integer|Product identifier for the stock.|skus.sku_id
inventory_date|date|End-of-day stock date.|fiscal_calendar.calendar_date
on_hand_cases|integer|Physical stock after receipts, demand, transfers and adjustments.
available_cases|integer|On-hand stock less current reservations.
reserved_cases|integer|Cases reserved for orders or promotions.
safety_stock_cases|integer|Target minimum stock level.
unmet_demand_cases|integer|Demand cases not fulfilled because inventory was unavailable.
shortage_cases|integer|Cases below the safety-stock target.
stockout_flag|integer|One when no available cases remain, otherwise zero.
"""),
    "ly_actuals": schema("One historical DC, category and date with known receipt coverage.", "ly_actual_id", """
ly_actual_id|integer|Historical daily actual identifier.
dc_id|integer|Facility that received the cases.|distribution_centres.dc_id
category_id|integer|Category received.|categories.category_id
prior_year_calendar_date|date|Recorded receipt day for prior-year alignment.|fiscal_calendar.calendar_date
received_cases|integer|Total posted GRN cases for that day; zero when covered with no receipts.
fiscal_year|integer|Week-year of the receipt date.
fiscal_week|integer|Week of the receipt date.
day_of_week|integer|ISO weekday for alignment; no invented match for an absent week 53.
"""),
    "planned_arrival_po_allocations": schema("One allocation of cases from a planned lot to a PO line.", "allocation_id", """
allocation_id|integer|Allocation identifier.
planned_arrival_id|integer|Planned lot from which the cases convert.|planned_arrivals.planned_arrival_id
po_line_id|integer|PO line covering the allocated cases.|purchase_order_lines.po_line_id
allocated_cases|integer|Cases that moved from the plan into the PO line.
available_at|timestamp|When the conversion became visible.
"""),
    "planned_arrivals": schema("One planned lot, including lots subsequently converted to a PO.", "planned_arrival_id", """
planned_arrival_id|integer|Planned lot identifier.
plan_id|integer|Replenishment plan that produced the lot.|replenishment_plans.plan_id
dc_id|integer|Expected receiving facility.|distribution_centres.dc_id
category_id|integer|Product category of the lot.|categories.category_id
planned_arrival_date|date|Expected receiving day without using shipment information.|fiscal_calendar.calendar_date
planned_cases|integer|Original lot size before allocations.
available_at|timestamp|When the lot became visible.
"""),
    "planner_categories": schema("One category owned by one planner.", "planner_id category_id", """
planner_id|integer|Planner responsible for the category.|planners.planner_id
category_id|integer|Category assigned to the planner.|categories.category_id
"""),
    "planners": schema("One planner or buyer.", "planner_id", """
planner_id|integer|Planner identifier.
planner_name|text|Fictional planner name.
"""),
    "purchase_order_lines": schema("One SKU line of a purchase order.", "po_line_id", """
po_line_id|integer|Purchase order line identifier.
po_id|integer|PO header containing the line.|purchase_orders.po_id
sku_id|integer|Item ordered.|skus.sku_id
category_id|integer|Item's product category.|categories.category_id
dc_id|integer|Expected receiving facility.|distribution_centres.dc_id
ordered_cases|integer|Cases requested on the line.
due_date|date|Original promised arrival date; used to label lateness.|fiscal_calendar.calendar_date
mabd_id|integer?|Matching daily MABD plan when present.|inbound_plans.mabd_id
closed_at|timestamp?|Last posting time after all simulated portions were received; blank if still open.
promotional_flag|boolean|Whether the PO line was raised for a promotional period.
urgent_flag|boolean|Whether the PO line used an expedited or emergency replenishment path.
"""),
    "purchase_orders": schema("One PO header, potentially containing several lines.", "po_id", """
po_id|integer|Purchase order identifier.
supplier_id|integer|Supplier that received the PO.|suppliers.supplier_id
planner_id|integer|Buyer responsible for the PO.|planners.planner_id
po_creation_date|date|Day the PO was recorded.|fiscal_calendar.calendar_date
"""),
    "replenishment_plans": schema("One replenishment plan from one planner for a DC and category.", "plan_id", """
plan_id|integer|Replenishment plan identifier.
dc_id|integer|Facility expected to receive the cases.|distribution_centres.dc_id
category_id|integer|Product category planned.|categories.category_id
planning_date|date|Date the plan was created.|fiscal_calendar.calendar_date
planned_cases|integer|Total planned quantity before lots are split.
planner_id|integer|Planner who owns the plan.|planners.planner_id
"""),
    "skus": schema("One stock keeping unit (SKU) and its physical and optimization attributes.", "sku_id", """
sku_id|integer|Identifier of a distinct product item.
category_id|integer|Product category of the item.|categories.category_id
sku_name|text|Fictional product name.
units_per_case|integer|Consumer units in one case.
cases_per_pallet|integer|Cases on one standard pallet.
weight_lb|number|Case gross weight in pounds.
volume_cuft|number|Case volume in cubic feet.
velocity|text|Fast, medium, slow, or seasonal sales class.
seasonality_class|text|SKU-specific stocking season.
shelf_life_days|integer|Nominal shelf life in days.
temperature_zone|text|Ambient, chilled, or frozen storage requirement.
handling_requirement|text|Required handling or temperature treatment.
introduced_at|date|First date the SKU is active.
discontinued_at|date?|Last lifecycle date; blank while active.
critical_stock_flag|boolean|Whether low availability is considered business critical.
promo_sensitive|boolean|Whether the item has seasonal or promotional sensitivity.
rescheduling_restriction_days|integer|Minimum notice before the planned date for rescheduling.
rescheduling_cost_usd|number|Illustrative per-case rescheduling cost in US dollars.
detention_cost_usd|number|Illustrative detention cost in US dollars.
"""),
    "supplier_acknowledgements": schema("One recorded supplier acknowledgement for a PO line.", "acknowledgement_id", """
acknowledgement_id|integer|Acknowledgement event identifier.
po_line_id|integer|Line acknowledged by the supplier.|purchase_order_lines.po_line_id
acknowledged_quantity|integer|Cases confirmed by the supplier.
acknowledgement_date|date|Day the supplier acknowledged the line.|fiscal_calendar.calendar_date
revised_sta|date|Supplier-confirmed ship date, not an arrival date.|fiscal_calendar.calendar_date
available_at|timestamp|When the acknowledgement became visible.
"""),
    "supplier_performance": schema("One supplier's observed performance in one completed month.", "supplier_performance_id", """
supplier_performance_id|integer|Monthly scorecard row identifier.
supplier_id|integer|Supplier measured.|suppliers.supplier_id
performance_period|date|First calendar day of the month in which the eligible PO lines closed.|fiscal_calendar.calendar_date
on_time_percentage|fraction|Share of closed lines first received by the original due date.
asn_percentage|fraction|Share of distinct received shipment portions on those lines with an ASN.
fill_rate|fraction|Cases received divided by cases ordered across those closed lines.
available_at|timestamp|First day after the month closes; earlier cutoffs cannot use the row.
average_delay_days|number|Mean first-arrival delay for the closed lines.
median_delay_days|number|Median first-arrival delay for the closed lines.
delay_std_days|number|Population variability in first-arrival delay.
early_percentage|fraction|Share of lines arriving before their due date.
late_percentage|fraction|Share of lines arriving after their due date.
cancellation_rate|fraction|Observed cancellation share for the supplier period.
split_shipment_rate|fraction|Observed share of lines shipped in multiple portions.
"""),
    "suppliers": schema("One fictional supplier and its dated warm-up scorecard.", "supplier_id", """
supplier_id|integer|Supplier identifier.
supplier_name|text|Fictional supplier name.
supplier_country|text|Country driving the simulated shipping route.
onboarded_at|date|First date the supplier is active in the simulation.
discontinued_at|date?|Last active date; blank while the supplier remains active.
historical_on_time_percentage|fraction?|Mean on-time score in eligible warm-up months.
historical_fill_rate|fraction?|Mean of the eligible warm-up monthly fill rates.
historical_asn_percentage|fraction?|Mean ASN coverage across eligible warm-up months.
supplier_reliability|fraction?|Warm-up on-time score used as the reliability indicator.
history_available_at|timestamp|Earliest cutoff at which the master scores are available.
"""),
    "supplier_simulator_parameters": schema("One private simulation profile per supplier.", "supplier_id", """
supplier_id|integer|Supplier whose fictional behavior is parameterized.|suppliers.supplier_id
archetype|text|Synthetic reliability pattern used only to generate events.
base_on_time_rate|fraction|Starting on-time probability for event generation.
base_fill_rate|fraction|Starting case-fill probability for event generation.
base_asn_rate|fraction|Starting ASN-coverage probability for event generation.
monthly_capacity|integer|Illustrative monthly production and order handling capacity.
seasonal_congestion_sensitivity|number|Supplier sensitivity to seasonal congestion.
flexibility_days|integer|Supplier's typical permissible rescheduling flexibility.
notice_period_days|integer|Minimum notice expected for an operational change.
rescheduling_cost_usd|number|Illustrative supplier rescheduling cost in US dollars.
cancellation_cost_usd|number|Illustrative cancellation cost in US dollars.
"""),
    "supplier_category_catalog": schema("One supplier-to-category sourcing relationship.", "supplier_id category_id", """
supplier_id|integer|Mapped supplier.|suppliers.supplier_id
category_id|integer|Product category sourced from the supplier.|categories.category_id
"""),
    "supplier_dc_mappings": schema("One supplier-to-destination relationship.", "supplier_id dc_id", """
supplier_id|integer|Mapped supplier.|suppliers.supplier_id
dc_id|integer|Distribution centre served.|distribution_centres.dc_id
"""),
    "supplier_profile_events": schema("One supplier onboarding or discontinuation event.", "supplier_event_id", """
supplier_event_id|integer|Supplier lifecycle event identifier.
supplier_id|integer|Supplier whose lifecycle changed.|suppliers.supplier_id
event_type|text|Onboarding or discontinuation.
available_at|date|When the lifecycle event became observable.|fiscal_calendar.calendar_date
"""),
    "supplier_origin_holidays": schema("One recurring supplier-origin holiday window.", "country holiday_name", """
country|text|Supplier-origin country.
holiday_name|text|Fictionalized production or shipping holiday period.
start_month|integer|First affected month.
end_month|integer|Last affected month.
"""),
    "disruptions": schema("One correlated regional or supplier disruption.", "disruption_id", """
disruption_id|integer|Disruption identifier.
disruption_type|text|Fictional weather, labor, port, supplier, or facility event.
region|text|US region or Global scope affected.
start_date|date|First affected date.|fiscal_calendar.calendar_date
end_date|date|Last affected date.|fiscal_calendar.calendar_date
severity|fraction|Simulated disruption severity.
affected_supplier_id|integer|Supplier associated with the event.|suppliers.supplier_id
"""),
    "physical_shipments": schema("One physical shipment portion, regardless of ASN visibility.", "physical_shipment_id", """
physical_shipment_id|integer|Physical movement identifier.
shipment_id|text|Stable physical shipment portion identifier.
po_line_id|integer|PO line fulfilled by this movement.|purchase_order_lines.po_line_id
carrier_id|integer|Carrier moving the shipment.|carriers.carrier_id
transport_mode|text|Truck, ocean, air, or rail.
shipped_cases|integer|Cases physically dispatched.
dispatch_date|date|Day the shipment left the origin.|fiscal_calendar.calendar_date
planned_arrival_date|date|Simulated target arrival date.|fiscal_calendar.calendar_date
physical_arrival_at|timestamp|Time freight physically reached the DC.
unloaded_at|timestamp|Time unloading completed.
distance_miles|integer|Route distance in US miles.
origin_country|text|Supplier country of origin.
disruption_flag|boolean|Whether a correlated disruption affected the route.
supplier_origin_holiday_flag|boolean|Whether origin holiday slowdown affected the route.
"""),
    "purchase_order_events": schema("One dated PO-line lifecycle event.", "event_id", """
event_id|integer|Lifecycle event identifier.
po_id|integer|PO header associated with the event.|purchase_orders.po_id
po_line_id|integer|PO line associated with the event.|purchase_order_lines.po_line_id
event_type|text|Created, acknowledged, cancelled, rejected, or status transition.
available_at|timestamp|When the event became observable.
quantity|integer|Quantity associated with this event.
reason|text|Fictional business explanation.
"""),
    "purchase_order_line_status": schema("One historical-cutoff status and balance per PO line.", "po_line_id", """
po_line_id|integer|PO line being summarized.|purchase_order_lines.po_line_id
status|text|Open, overdue, partial, completed, rejected, cancelled, or closed-short.
received_cases|integer|Cases posted by the historical cutoff.
cancelled_cases|integer|Cases cancelled by the historical cutoff.
remaining_open_cases|integer|Ordered quantity not received or cancelled.
as_of|timestamp|Cutoff at which the status and balance are known.
"""),
    "purchase_order_line_revisions": schema("One observed quantity or due-date revision.", "revision_id", """
revision_id|integer|Revision event identifier.
po_line_id|integer|PO line changed.|purchase_order_lines.po_line_id
event_type|text|Revision type.
available_at|timestamp|When the revision became observable.
quantity|integer|Revised quantity; original request remains on the PO line.
due_date|date|Revised due date.|fiscal_calendar.calendar_date
"""),
    "replenishment_plan_status": schema("One plan-lot conversion status and remaining balance.", "planned_arrival_id", """
planned_arrival_id|integer|Planned lot summarized.|planned_arrivals.planned_arrival_id
planned_cases|integer|Original planned quantity.
converted_cases|integer|Quantity allocated to purchase order lines.
remaining_cases|integer|Plan quantity not yet converted.
conversion_status|text|Unconverted, partially converted, or fully converted.
"""),
    "delivery_rescheduling_constraints": schema("One future delivery flexibility and cost record per PO line.", "po_line_id", """
po_line_id|integer|PO line affected.|purchase_order_lines.po_line_id
earliest_delivery_date|date|Earliest acceptable delivery date.|fiscal_calendar.calendar_date
latest_delivery_date|date|Latest acceptable delivery date.|fiscal_calendar.calendar_date
flexibility_days|integer|Supplier's typical rescheduling flexibility.
notice_period_days|integer|Minimum notice expected before a change.
critical_stock_flag|boolean|Whether this item has a critical-stock constraint.
promo_sensitive|boolean|Whether this PO line is promotion sensitive.
rescheduling_cost_usd|number|Illustrative per-case rescheduling cost.
cancellation_cost_usd|number|Illustrative cancellation cost.
detention_cost_usd|number|Illustrative detention cost.
overtime_cost_usd|number|Illustrative overtime cost.
available_at|date|When these constraints became known.|fiscal_calendar.calendar_date
"""),
    "dc_storage_capacity": schema("One daily physical storage-capacity snapshot per DC chamber.", "dc_id chamber_id capacity_date", """
dc_id|integer|Facility whose storage is measured.|distribution_centres.dc_id
chamber_id|integer|Ambient, chilled, or frozen storage chamber.|dc_chambers.chamber_id
capacity_date|date|Day the storage estimate applies.|fiscal_calendar.calendar_date
storage_capacity_cuft|number|Nominal physical capacity in cubic feet.
used_storage_cuft|number|Estimated occupied cubic feet.
available_storage_cuft|number|Unoccupied storage volume.
overflow_storage_cuft|number|Volume above nominal chamber capacity, staged outside assigned storage.
available_at|date|When the capacity snapshot became visible.|fiscal_calendar.calendar_date
"""),
    "appointment_events": schema("One dated booking, cancellation, or rescheduling event.", "appointment_event_id", """
appointment_event_id|integer|Appointment event identifier.
appointment_id|integer|Booking version changed.|dock_appointments.appointment_id
event_type|text|Booking, cancellation, successful or failed rescheduling, or shipment link.
available_at|timestamp|When the event became visible.
detail|text|Fictional event detail.
"""),
    "shipment_events": schema("One shipment notice or confirmation-combination event.", "shipment_event_id", """
shipment_event_id|integer|Shipment event identifier.
shipment_id|text|Physical movement affected.|physical_shipments.shipment_id
event_type|text|ASN and appointment presence or late-notice event.
available_at|timestamp|When the event became observable.
detail|text|Fictional event detail.
"""),
    "supplier_performance_detail": schema("One monthly supplier, category, SKU, and DC performance aggregate.", "supplier_id category_id sku_id dc_id performance_period", """
supplier_id|integer|Observed supplier.|suppliers.supplier_id
category_id|integer|Product category measured.|categories.category_id
sku_id|integer|Product measured.|skus.sku_id
dc_id|integer|Destination facility measured.|distribution_centres.dc_id
performance_period|date|Month in which eligible orders closed.|fiscal_calendar.calendar_date
lines|integer|Number of observed PO lines.
average_delay_days|number|Mean arrival delay in days.
on_time_percentage|fraction|Share on time or early.
fill_rate|fraction|Received cases divided by ordered cases.
available_at|timestamp|First availability after period close.
"""),
    "supplier_performance_rolling": schema("One supplier's as-of rolling performance window.", "supplier_id cutoff_date window_days", """
supplier_id|integer|Supplier measured.|suppliers.supplier_id
cutoff_date|date|Last day included in the observed window.|fiscal_calendar.calendar_date
window_days|integer|Window size: 7, 30, 90, 180, or 365 days.
line_count|integer|Closed line count in the window.
on_time_percentage|fraction|Share of observed lines on time or early.
fill_rate|fraction|Mean line fill rate.
average_delay_days|number|Mean delay in days.
median_delay_days|number|Median delay in days.
delay_std_days|number|Delay standard deviation.
available_at|timestamp|When this rolling snapshot became usable.
"""),
    "carrier_route_performance": schema("One monthly carrier and route performance aggregate.", "carrier_id transport_mode origin_country dc_id performance_period", """
carrier_id|integer|Carrier measured.|carriers.carrier_id
transport_mode|text|Truck, ocean, air, or rail.
origin_country|text|Supplier origin.
dc_id|integer|Destination facility.|distribution_centres.dc_id
performance_period|date|Month of physical arrival.|fiscal_calendar.calendar_date
shipment_count|integer|Observed shipment portions.
average_transit_days|number|Mean physical transit duration.
transit_std_days|number|Transit-duration standard deviation.
available_at|timestamp|First availability after period close.
"""),
    "daily_inbound_actuals": schema("One complete historical DC, category, and date receipt total.", "actual_id", """
actual_id|integer|Daily actual row identifier.
dc_id|integer|Receiving facility.|distribution_centres.dc_id
category_id|integer|Received product category.|categories.category_id
calendar_date|date|Historical receipt date.|fiscal_calendar.calendar_date
received_cases|integer|Posted cases, including zero-volume dates.
fiscal_year|integer|US 4-5-4 fiscal year.
fiscal_week|integer|US retail week including week 53.
day_of_week|integer|Local weekday, Monday is 1.
"""),
    "inventory_opening_balances": schema("One starting inventory and safety stock per DC and SKU.", "dc_id sku_id", """
dc_id|integer|Facility holding the stock.|distribution_centres.dc_id
sku_id|integer|Product held.|skus.sku_id
opening_date|date|Date the opening quantity becomes effective.|fiscal_calendar.calendar_date
opening_cases|integer|Fictional opening stock.
safety_stock_cases|integer|Target minimum stock level.
"""),
    "inventory_events": schema("One signed inventory movement in cases.", "inventory_event_id", """
inventory_event_id|integer|Inventory event identifier.
dc_id|integer|Facility affected.|distribution_centres.dc_id
sku_id|integer|Product affected.|skus.sku_id
event_date|date|Movement date.|fiscal_calendar.calendar_date
event_type|text|Receipt, demand, transfer, or adjustment.
quantity_cases|integer|Signed case movement; outflow events are negative.
"""),
    "future_receipt_ground_truth": schema("One future DC/category/date simulated actual, isolated from observed inputs.", "ground_truth_id", """
ground_truth_id|integer|Future ground-truth row identifier.
dc_id|integer|Receiving facility.|distribution_centres.dc_id
category_id|integer|Product category.|categories.category_id
receipt_date|date|Future simulated receipt date.|fiscal_calendar.calendar_date
planned_cases|integer|Visible planned quantity.
actual_received_cases|integer|Future outcome; use only as a label after its availability time.
available_at|date|Future time the ground truth is disclosed.|fiscal_calendar.calendar_date
information_class|text|Must remain marked ground_truth_only.
"""),
    "data_quality_exceptions": schema("One controlled invalid-data example, not injected into clean source tables.", "exception_id", """
exception_id|integer|Example identifier.
table_name|text|Target source table name.
field_name|text|Field that would be corrupted in a separate test fixture.
exception_type|text|Duplicate, missing, invalid reference, or inconsistent record.
description|text|Explanation; clean tables are not modified.
"""),
}


FORECAST_SCHEMAS = {
    "forecast_snapshots": schema("One stage-specific view of a target date and horizon at a cutoff.", "snapshot_id", """
snapshot_id|integer|Snapshot identifier.
forecast_created_at|timestamp|Exclusive cutoff in local time.
forecast_horizon|integer|Calendar days from cutoff to target.
forecast_date|date|Target receiving day.|fiscal_calendar.calendar_date
stage|text|Planning, confirmation, shipment, or dock; each adds eligible inputs.
"""),
    "inbound_forecasts": schema("One DC × forecast date × category × snapshot, including zero estimates.", "forecast_id", """
forecast_id|integer|Forecast identifier.
snapshot_id|integer|Information cutoff and stage.|forecast_snapshots.snapshot_id
dc_id|integer|Forecast DC.|distribution_centres.dc_id
category_id|integer|Product category.|categories.category_id
forecast_date|date|Target receiving day.|fiscal_calendar.calendar_date
forecast_created_at|timestamp|Exclusive information cutoff.
forecast_horizon|integer|Calendar days from cutoff to target.
planned_cases|integer|Visible unconverted planned cases assigned to target.
ordered_cases|integer|Remaining open, unconfirmed cases assigned to target.
acknowledged_cases|integer|Confirmed cases not already received or reserved in a visible shipment.
shipped_cases|integer|Visible shipped cases not yet received.
planned_estimate_cases|number|Planned portion after applying arrival confidence.
ordered_estimate_cases|number|Order portion after applying supplier confidence.
acknowledged_estimate_cases|number|Confirmed portion after applying supplier confidence.
shipped_estimate_cases|number|Shipment portion; counted at full weight.
raw_forecast_cases|number|Sum of expected cases across the four non-overlapping portions.
bias_adjustment_cases|number|Signed change from past raw forecast bias; zero without sufficient feedback.
forecast_cases|number|Raw expected cases plus bias adjustment.
confirmed_percentage|fraction|Acknowledged and shipped share of unadjusted expected cases.
run_rate|number|Posted cases per day over the trailing 28 calendar days known at cutoff.
latest_source_at|timestamp?|Latest contributing source timestamp including receipt run rate.
feedback_available_at|timestamp?|Latest accuracy timestamp used for recalibration.
"""),
    "capacity_breaches": schema("One overloaded facility or chamber for a dock snapshot and target date.", "exception_id", """
exception_id|integer|Breach identifier.
dc_id|integer|Overloaded facility.|distribution_centres.dc_id
exception_date|date|Affected receiving day.|fiscal_calendar.calendar_date
snapshot_id|integer|Dock snapshot that detects the overload.|forecast_snapshots.snapshot_id
capacity_id|integer|Capacity version visible at the cutoff.|dc_capacity.capacity_id
chamber_id|integer?|Affected chamber, or blank for facility-wide breach.|dc_chambers.chamber_id
forecast_cases|number|Sum of category forecasts in the affected scope.
available_capacity|integer|Visible facility or chamber limit in cases.
excess_cases|number|Forecast cases minus the visible limit, only when positive.
capacity_available_at|timestamp|When the capacity version became visible.
"""),
    "breach_categories": schema("One positive category contribution to a facility or chamber breach.", "exception_id category_id", """
exception_id|integer|Breach this category contributes to.|capacity_breaches.exception_id
category_id|integer|Contributing product category.|categories.category_id
forecast_cases|number|Forecast cases from this category in the affected scope.
"""),
    "ai_recommendations": schema("One rule-based suggestion for the largest contributing category of a breach.", "recommendation_id", """
recommendation_id|integer|Suggestion identifier.
exception_id|integer|Breach prompting the suggestion.|capacity_breaches.exception_id
owner_planner_id|integer?|Planner for the largest contributing category, when assigned.|planners.planner_id
action|text|Proposed action for human review.
owner|text|Responsible role.
impact|text|Cases to review; not a guaranteed reduction.
status|text|Suggestion status; no booking is changed by generating a suggestion.
"""),
    "forecast_accuracy": schema("One scored forecast for a covered, closed target day.", "accuracy_id", """
accuracy_id|integer|Score identifier.
forecast_id|integer|Forecast being scored.|inbound_forecasts.forecast_id
dc_id|integer|Matched receipt DC.|distribution_centres.dc_id
category_id|integer|Matched receipt category.|categories.category_id
forecast_date|date|Matched receipt business day.|fiscal_calendar.calendar_date
forecast_cases|number|Adjusted forecast cases.
actual_cases|integer|Total GRN cases on the matched covered day, zero if none posted.
lag_days|integer|Calendar days from cutoff to target, either 1 or 7.
mape|number?|Absolute percentage error as a ratio; undefined for zero actuals.
wmape|number?|Single-row absolute error over actual; aggregate using the ratio of sums.
mad|number|Single-row absolute deviation in cases.
bias|number|Signed error in cases, forecast minus actual.
evaluated_at|timestamp|Time both the target day and its posted GRN totals were available.
"""),
}
SCHEMAS = SOURCE_SCHEMAS | FORECAST_SCHEMAS


def render_dictionary():
    lines = [
        "# Linked inbound data dictionary",
        "",
        "This dictionary describes the validated source CSVs in `data/raw/` and six derived "
        "forecast CSVs in `data/processed/`. The synthetic generator also writes supplementary "
        "event, optimization-input, and future-ground-truth tables. "
        "A primary key (PK) identifies a row; a foreign key (FK) points to a row in a different table, "
        "or a different row in the same table. Blank fields are allowed only where noted.",
        "",
        "Types: dates use YYYY-MM-DD; timestamps are local to the simulated US facility "
        "and may include HH:MM:SS (a date alone means midnight). Fractions range from 0 to 1 "
        "(for example, 0.9 means 90%). Dates describing plans, due dates, ETAs and slots may be "
        "in the future; actual receipt outcomes may not. Inventory is for reporting only.",
    ]
    for name, definition in SCHEMAS.items():
        key = ", ".join(f"`{column}`" for column in definition.primary_key)
        lines.extend([
            "", f"## `{name}.csv`", "", f"**Grain:** {definition.grain}",
            "", f"**Primary key:** {key}", "",
            "| Column | Type | May be blank? | Foreign key | Meaning |",
            "| --- | --- | --- | --- | --- |",
        ])
        for field in definition.fields:
            ref = f"`{field.reference}`" if field.reference else "—"
            blank = "Yes" if field.nullable else "No"
            lines.append(f"| `{field.name}` | {field.kind} | {blank} | {ref} | {field.description} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    DICTIONARY_PATH.write_text(render_dictionary(), encoding="utf-8")
    print(f"Wrote {DICTIONARY_PATH}")

# InboundIQ ML Lab

InboundIQ ML Lab is a standalone learning project, not the production InboundIQ application. The original lab prepares fictional purchase orders (POs) for four prediction tasks: late or on time, days late, cases received, and transit duration. The revised goal adds a central forecast: **how many cases will arrive at each distribution centre (DC), on each day, for each product category, based on information known at the time of the forecast**.

**Status: revised Phase 8 — the lab can generate a final evaluation and charts.** See the [revised data architecture](docs/revised_data_architecture.md) and [data dictionary](docs/data_dictionary.md) for the linked tables and field meanings.

## What the revised lab will represent

- **Planning:** planners and buyers, replenishment plans, the daily MABD plan, and planned arrivals that do not yet have a PO.
- **Order to receipt:** supplier records, multi-line POs, and acknowledgements that confirm a quantity and ship date (`revised_sta`). Suppliers choose the carrier for each shipment reported in an ASN, and dock appointments schedule its arrival. Partial goods receipts (GRNs) record what the DC actually received.
- **DC operations and history:** doors, chambers and receiving capacity, plus prior-year receipts aligned by fiscal calendar and holidays. GRNs update the daily WMS inventory snapshot by DC and SKU. That snapshot is for reporting, not a forecast input.
- **Forecast outputs and feedback:** forecasts as of planning, confirmation, shipment and dock scheduling; capacity breaches, rule-based recommendations, and accuracy against posted receipts. Supplier performance weights confidence in open and acknowledged cases, and past accuracy can correct forecast bias. Both use only history available before the snapshot cutoff. Accepted dock recommendations create a replacement booking; suggestions alone do not change it.

Ordered, acknowledged and shipped cases are stages of the same flow, so the forecast must not simply add them together. The [three design defaults](docs/revised_data_architecture.md#revised-phases-and-design-defaults) explain which dates count, why a posted receipt links to a PO line in the first dataset, and what happens when last year had no fiscal week 53.

## Phase 1: Set up on Windows

Use Windows 10/11 with 64-bit Python 3.12. Open the project folder in your editor, then open a PowerShell terminal at the project root (the folder containing `main.py`).

```powershell
py -3.12 --version
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python main.py
```

A virtual environment is a local Python workspace. It keeps this project's libraries separate from other projects. Activation makes the terminal's `python` use that workspace; you may see `(.venv)` in your prompt. In a new terminal, activate the existing environment again instead of reinstalling everything.

If PowerShell says script execution is disabled, you can allow the activation script for the **current terminal only**, if local policy permits:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
```

If policy still blocks activation, use the virtual environment's Python directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
```

A successful check prints Python 3.12, each installed library's version, `OK` beside each required folder, and `Phase 1 check passed.` A missing library or folder is reported by name.

The optional automated checks exercise the environment check, generator and preprocessing without writing project datasets:

```powershell
python -m unittest discover -s tests
```

## Revised Phase 2: Generate the linked CSVs

From the project root in PowerShell with the Python 3.12 environment activated:

```powershell
python -m src.data_generation.generate_data
Get-ChildItem .\data\raw\*.csv
Import-Csv .\data\raw\purchase_order_lines.csv | Select-Object -First 5
Import-Csv .\data\raw\goods_receipts.csv | Select-Object -First 5
python -m unittest discover -s tests
```

If activation is blocked, use `.\.venv\Scripts\python.exe -m src.data_generation.generate_data`. The generator prints the file names and row counts. It rewrites the same named files on a rerun; the fixed seed gives the same dataset with the same code and dependencies. CSVs are local and ignored by Git.

**How to explore:** Pick a `po_id` in `purchase_orders.csv` and look up its rows in `purchase_order_lines.csv`. Now use a `po_line_id` to follow its acknowledgement, shipment notices and receipts. A PO line can have several shipments and receipts. A blank ASN link on a GRN means the receipt was recorded without a matching shipment notice; it does not mean zero cases shipped. A planned arrival may have no PO, or only part of its cases may appear in `planned_arrival_po_allocations.csv`.

| File | What it does |
| --- | --- |
| `src/data_generation/generate_data.py` | Uses NumPy and Pandas to generate linked plans, orders, bookings and receipts. Receipt history then supplies actual prior-year totals, supplier performance and WMS stock snapshots. |
| `src/utils/config.py` | Shares the output folder, seed and approximate PO header count. The transaction count spans several tables, not 50,000 rows in every file. |
| `tests/test_generate_data.py` | Checks identifiers, links, balances, event order, derived outputs and repeatability. This is a smoke test, not the full Phase 3 data-quality report. |

The synthetic fiscal calendar uses ISO weeks with 4-4-5 period grouping. An observed receipt date is kept separately from physical arrival and posting time. A truck can arrive before its dock slot, but a booked shipment is not received into stock before that slot. The generator adds no actual receipts on or after January 1, 2025, although planned arrivals, due dates and appointments can extend into the future. WMS stock is a receipt-only teaching snapshot for selected stocked SKUs; it does not simulate reservations or outbound movements and is not a forecast input.

**Scope:** The generator writes source data only. Phase 4 writes forecasts, and Phase 5 builds model inputs from the linked tables. The old flat CSV is no longer an input.

## Revised Phase 3: Validate the linked data

After generating the CSVs, run these commands from the project root in PowerShell:

```powershell
python -m src.validation.validate_data
Get-Content .\reports\data_quality_report.md
Import-Csv .\reports\data_quality_checks.csv | Where-Object Status -eq FAIL
python -m unittest discover -s tests
```

- `src/validation/validate_data.py` tests the files without changing them. A duplicate primary key means two records claim the same identity; a broken foreign key means a row points to a record that doesn't exist. The validator also checks event dates, quantities and totals against the original receipts. A failed check returns exit code 1 and still writes the reports.
- `src/validation/schema.py` describes each file's grain (what one row means), keys, types and allowed blanks. Run `python -m src.validation.schema` to regenerate [the data dictionary](docs/data_dictionary.md) after updating the schema.
- `tests/test_validate_data.py` checks known-good data and deliberately broken inputs. The reports are local and ignored by Git. Intentional missing ASNs, multiple partial receipts and long transit delays are explained separately from failures.

Phase 3 checks when source records became available. To check the actual forecasts, add `--forecast-dir` after running Phase 4.

## Data analysis and EDA

After validation succeeds and before running the Phase 4 baseline, run:

```powershell
python -m src.analysis.eda
```

The read-only analysis checks that the validation report is current and passing, then reads the source tables to summarize historical patterns, seasonality, supplier fulfillment, shipment delays, inventory, and capacity. It writes bar charts only and a consolidated report to `reports\eda\`; it does not change source data or create forecasts.

## Revised Phase 4: Forecast inbound cases without ML

From the project root in PowerShell with the virtual environment activated:

```powershell
python -m src.data_generation.generate_data
python -m src.forecasting.baseline
python -m src.validation.validate_data --forecast-dir
Import-Csv .\data\processed\inbound_forecasts.csv | Select-Object -First 5
python -m unittest discover -s tests
```

A **snapshot** is a saved view of what the planner could see at a cutoff. An ASN uploaded after that cutoff cannot change the saved forecast. By default, the target date is the 15th of each month from January 2023 through December 2025. For each target date, the lab saves forecasts **one and seven calendar days ahead**, with four views at each cutoff: **planning** (plans, open orders and history), **confirmation** (adds acknowledgements), **shipment** (adds ASNs and ETAs), and **dock** (adds bookings and capacity). This creates 288 snapshots and 17,280 DC/category forecast rows. Using the same cutoff for the four views lets you see what each extra source contributes.

**Count cases once.** If a line has 1,000 ordered, 900 acknowledged and 700 shipped, there are 700 shipped, 200 acknowledged but unshipped, and 100 still unconfirmed—not 2,600. If the last 100 are weighted at 50% and the first two portions at 100%, the estimate is 950. If 300 shipped cases are already received, only 400 of those 700 are still inbound. If that order came from a 1,200-case plan, only the 200 not allocated to the PO are additional planned cases.

The rule assigns each portion one date and a confidence weight. Dock slots override shipment ETAs when visible. For acknowledgements, the confirmed ship date gets a rough transit estimate (4 days for the simulated road countries, 21 elsewhere); unconfirmed orders use the original due date. Unbooked estimates on holidays move to the next non-holiday. A missed date does not become tomorrow's forecast without a new date: the cases may still be open, but the rule has no new evidence about when they'll arrive. Recent receipt activity weights no-PO plans. Supplier on-time, fill and ASN coverage scores weight orders and acknowledgements; without history the respective defaults are 75%, 85% and 85%. WMS inventory is not an input.

The CSV separates **raw forecast cases** from the **bias adjustment**. After four earlier scores for the same stage, horizon, DC and category, with positive total actual and raw cases, the lab scales the raw forecast by past actual cases divided by past raw estimates (limited to 0.75–1.25). Only accuracy available before the cutoff counts. Suggestions flag the highest-volume category for review when the dock-stage estimate exceeds known capacity; they never move a booking.

The baseline writes these local CSVs to `data/processed/`:

| File | What to look for |
| --- | --- |
| `forecast_snapshots.csv` | Which stage and cutoff a forecast used. |
| `inbound_forecasts.csv` | One row per DC, date, category and snapshot, with separate case buckets, weights reflected in the estimates, and feedback. |
| `capacity_breaches.csv` and `breach_categories.csv` | How many cases exceed a facility or chamber limit and which categories contribute. |
| `ai_recommendations.csv` | Suggested actions based on explicit rules, not a trained AI model. |
| `forecast_accuracy.csv` | Each covered forecast matched to posted GRNs for the same DC, category and date. Forecasts from January 1 onward have no known actuals and aren't scored. |

The CLI reports **dock-stage** results separately at 1 and 7 days so the same outcome is not counted four times. **WMAPE** is total absolute error divided by total actual cases; **MAPE** averages percentage errors only where actual cases were nonzero; **MAD** is the average absolute miss in cases; **signed bias** is forecast minus actual (positive means overforecast). The validator rebuilds the visible ledger and reconciles capacity and scores against the source data.

The exact accuracy and capacity results depend on the generated data and code version. The baseline command prints dock-stage accuracy; its forecast rows and matched actuals are saved in `data/processed/forecast_accuracy.csv`. The DC × date × category grid is sparse, planned cases may never turn into POs, and even an accurate arrival estimate can be a day off for a posted GRN. The [forecast diagnosis](docs/revised_data_architecture.md#phase-4-forecast-diagnosis) explains earlier comparisons and their data schedule.

## Revised Phase 5: Prepare features and targets without training

After generating the source data and running the Phase 4 baseline, run these from the project root in PowerShell:

```powershell
python -m src.preprocessing.feature_engineering
python -m src.validation.validate_data --features-dir
Import-Csv .\data\processed\ml_dc_inbound.csv | Select-Object -First 5
python -m unittest discover -s tests
```

A **feature** is something the planner could know when predicting. A **target** is the outcome learned later. For example, an order's due date can help predict lateness, but its actual arrival cannot. The optional `python -m src.preprocessing.clean_data` command checks types, keys, and links; it does not fill in missing history or learn across splits.

| CSV in `data/processed/` | What one row predicts | When and why |
| --- | --- | --- |
| `ml_delay_classification.csv` | Whether a PO line's first physical arrival was after the original due date | At PO creation, to flag a line for follow-up |
| `ml_delay_regression.csv` | How many days late a completed line was (zero if early/on time) | At PO creation, to estimate extra lead time |
| `ml_quantity_prediction.csv` | Total posted cases for a completed PO line | At the first visible acknowledgement; helps estimate stock |
| `ml_eta_prediction.csv` | Days from dispatch to physical arrival for one ASN shipment portion | When the dispatch notice is visible, to plan staffing and slots |
| `ml_dc_inbound.csv` | Posted case volume for one DC × target date × category × snapshot | At the snapshot cutoff, to plan receiving capacity |

PO features include ordered cases, planned lead time, due weekday, item/facility/planner/supplier identifiers, and the latest supplier scorecard **strictly before** prediction. Quantity adds acknowledgement quantities and confirmed ship timing; transit adds the shipment quantity, route distance, carrier and ETA. DC features include snapshot case buckets and confidence, baseline volume, calendar and holiday fields, fiscal prior-year volume, dock-visible capacity, recent daily receipt lags, trailing 7/28-day averages, and the prior same-weekday receipt. Receipt-history features use only the last fully completed date before each cutoff. See the [feature and split contract](docs/revised_data_architecture.md#phase-5-feature-and-split-contract) for exact distinctions and label coverage.

Each CSV carries a `split` column: **train** first, then **validation**, then **test**. Rows from the same PO or DC target date stay together, and boundary groups are dropped if a prediction or label is not ready before the next period starts. Audit timestamps, split labels and outcome columns are not model features; use the code's `TASKS` feature lists rather than passing every CSV column to a model. Later phases must fit encoders and imputers on training rows only.

## Revised Phase 6: Train and test the PO models

After Phase 5 has completed and its feature-data validation passes, run the four PowerShell commands below from the project root. They train CatBoost for each PO task; they do not regenerate the data or features.

```powershell
python -m src.models.delay_classification
python -m src.models.delay_regression
python -m src.models.quantity_prediction
python -m src.models.eta_prediction
```

**Training** learns from historical examples. **Inference** loads a trained model and makes predictions without learning anything new. After training, try any of these on rows from the held-out test period:

```powershell
python -m src.models.predict --task delay_classifier --n 5
python -m src.models.predict --task delay_regressor --n 5
python -m src.models.predict --task quantity_regressor --n 5
python -m src.models.predict --task eta_regressor --n 5
```

The CLI shows predicted and actual values side by side. For the classifier, `1` means late, `0` means on time or early, and `probability_late` is the model's score used at a fixed 0.50 decision threshold. The other commands predict days late, total received cases, and days in transit. For an arrival estimate, add predicted transit days to the dispatch date.

Each of the four PO trainers fits **CatBoost only** on the training rows. Validation results are reported, but there is no candidate-model selection. The trained CatBoost model is then evaluated once on the held-out chronological test rows; the test set is not used for fitting or selection. CatBoost reads category labels such as supplier IDs directly.

Each trainer writes a one-model score table (`*_comparison.csv`) and `*_feature_importance.csv` to `artifacts/evaluation_results/`, plus the trained CatBoost model as a `.joblib` file under `artifacts/models/`. The saved file includes the model, preprocessing and feature order; rerunning prediction does not retrain. These files are local and Git-ignored. Only load Joblib files you trust.

| Metric | How to read it |
| --- | --- |
| Accuracy / precision / recall / F1 | Accuracy counts all correct decisions. Precision asks how often a late alert was right. Recall asks how many genuinely late lines were flagged. F1 balances precision and recall. |
| Confusion matrix | True positives are correctly flagged late lines. A false positive flags an on-time line, costing follow-up effort; a false negative misses a late line, leaving less time to react. High recall is useful when missed delays cost more than follow-ups. |
| ROC-AUC / PR-AUC | These summarize how well the probabilities rank late lines over different thresholds. PR-AUC focuses on late-line precision and recall; it changes with the share of late lines. |
| MAE / RMSE / R² | MAE is the average miss in days or cases. RMSE penalizes large misses more. R² compares squared error with predicting the test mean; a negative value means worse than that reference. |
| WMAPE / signed bias | For received quantity, WMAPE is total absolute case error divided by total actual cases (multiply the CSV ratio by 100 for percent). Bias is the mean predicted minus actual cases per line; positive means overforecast. |

Feature importance measures how much a tree model's validation score drops when a column is shuffled. It tells you what the model relied on, not what caused an outcome.

## Revised Phase 7: Forecast posted DC volume with ML

After running the source generator, Phase 4 baseline and Phase 5 feature export, run these commands from the project root in PowerShell:

```powershell
python -m src.validation.validate_data --features-dir
python -m src.models.dc_inbound_forecast
python -m src.models.predict --task dc_inbound_forecaster --n 5
```

The prediction command shows the **selected model's prediction, the rule forecast, both CatBoost and Holt-Winters predictions, and actual posted cases** for the same held-out rows. Each row represents one DC × date × category × snapshot. The stage matters because a planning view has fewer facts than a shipment or dock view. The horizon matters because a forecast made seven days out has less recent information than one made the day before. CatBoost uses the Phase 5 feature allowlist and original chronological splits; Holt-Winters uses daily history visible before each prediction cutoff. No posted target-day receipts or actual arrival dates are model inputs.

The trainer compares only **CatBoost and Holt-Winters**; the Phase 4 rule forecast remains a non-selectable reference. CatBoost is trained once on supervised training rows, and its validation learning curve and native feature importance are saved. Holt-Winters uses an additive damped trend and weekly seasonality with fixed smoothing values (alpha 0.2, beta 0.05, gamma 0.1, damping 0.98); it is refit at each validation/test origin using complete daily history available before the cutoff. Both models use identical chronological validation and test rows with the same T-1/T-7 horizons and snapshot stages. Selection uses validation MAE only; the untouched test split reports MAE, RMSE, WMAPE, bias and fit time separately for both candidates and the rule.

The default forecast schedule samples the 15th of every month from January 2023 through December 2025, covering normal and November–December peak periods. Training and evaluation save both candidate artifacts and paired validation/test predictions, not just the selected model. The prediction CSV includes DC, date, category, stage, horizon, actual cases, rule forecast, both predictions and their errors. The model comparison also saves DC/category/horizon/season/spike slices, CatBoost learning and feature-importance data, Holt-Winters fitted components and fit diagnostics.

To create the detailed comparison report and charts without running PO-level models:

```powershell
python -m src.evaluation.run_all_evaluation --dc-inbound-only
```

Outputs include `reports/dc_inbound_evaluation_report.md` and figures for actual-vs-predicted values, side-by-side metrics and training time, error distributions, segment/season accuracy, CatBoost learning/importance and Holt-Winters components. The command trains only DC inbound artifacts if they are missing.

- **MAE** is the average absolute miss in cases per forecast row. **WMAPE** is total absolute misses divided by total actual cases; the CSV stores a ratio. Either can improve without making the model useful on busy days.
- A covered day with **zero posted cases is a real zero**, not missing data. Report all rows to count false volume on those days, and nonzero-only rows separately to see how often the model under- or overforecasts actual arrivals. The breakdown includes both populations by stage, horizon, and stage × horizon. A percentage error is undefined when the group has no actual volume.
- **Total signed bias** adds predicted minus actual cases over scored snapshot rows. Opposite errors can cancel, so check it alongside WMAPE and MAE. An overall result scores multiple snapshots of each outcome; it is not the total amount received by the warehouse. For an operational view, use one stage and horizon at a time.

Results from the earlier multi-candidate experiment are not comparable to the current CatBoost/Holt-Winters backtest and are intentionally not repeated here. Use the generated comparison report for the current run's measured results.

## Revised Phase 8: Review the final results

With the virtual environment active and Phase 5 datasets ready, run `python -m src.evaluation.run_all_evaluation --dc-inbound-only` for the detailed inbound comparison. It trains only the DC inbound models when their artifacts are missing. The full `python -m src.evaluation.run_all_evaluation` report also includes PO models; it reuses saved PO model artifacts and reports an error if one is missing rather than automatically training it.

Open `reports/final_evaluation_report.md` for the measured tables, limitations, next experiments, and a walkthrough you can use in a technical discussion. Three figures to start with:

- `reports/figures/delay_classifier_confusion_matrices.png`: count late orders caught and missed.
- `reports/figures/dc_models_actual_vs_predicted.png`: compare actual, CatBoost and Holt-Winters values for one DC/category.
- `reports/figures/dc_zero_vs_nonzero.png`: see why wins on volume days can disappear overall.

The charts use Matplotlib's headless Agg backend, so the commands save PNGs without opening windows. The generated report, figures, and models are local files, not included in Git. Notebooks are supplemental; use the command-line phases above for the current model-selection behavior.

### Fresh clone to first prediction (Windows PowerShell)

Run this from the repository root with Python 3.12 installed. Using the virtual environment's Python directly avoids needing PowerShell script activation.

Generated datasets, forecasts, reports, charts, and trained artifacts are local outputs and are excluded from Git. The commands below regenerate them from the fixed-seed source generator.

```powershell
py -3.12 -m venv .venv
$Python = ".\.venv\Scripts\python.exe"
& $Python -m pip install -r requirements.txt
& $Python main.py
& $Python -m src.data_generation.generate_data
& $Python -m src.validation.validate_data
& $Python -m src.analysis.eda
& $Python -m src.forecasting.baseline
& $Python -m src.validation.validate_data --forecast-dir
& $Python -m src.preprocessing.feature_engineering
& $Python -m src.validation.validate_data --features-dir
& $Python -m src.models.delay_classification
& $Python -m src.models.delay_regression
& $Python -m src.models.quantity_prediction
& $Python -m src.models.eta_prediction
& $Python -m src.models.dc_inbound_forecast
& $Python -m src.evaluation.run_all_evaluation
& $Python -m src.models.predict --task delay_classifier --n 5
& $Python -m src.models.predict --task dc_inbound_forecaster --n 5
& $Python -m unittest discover -s tests
```

EDA is optional; remove its command if you only want the modeling workflow. Stop and fix any command that reports an error before continuing. On later runs, skip the training commands to reload the existing `.joblib` files. Regenerate the models and evaluation CSVs together if you change the data or features.

## Where things live

| Folder | Role |
| --- | --- |
| `data/raw/` | Linked CSVs from the synthetic generator; regenerate with Phase 2. |
| `data/processed/` | Baseline, scoring and model input CSVs; regenerate with Phases 4-5. |
| `notebooks/` | Jupyter notebooks for exploration, feature engineering, and final model evaluation. |
| `src/data_generation/` | Produces fictional orders and shipments. |
| `src/forecasting/` | Allocates visible cases, creates snapshots, checks capacity and scores the baseline. |
| `src/preprocessing/` | Typed relational loading and chronological feature/target exports. |
| `src/models/` | Trains CatBoost-only PO models, compares DC inbound CatBoost and Holt-Winters, and loads saved models for inference. |
| `src/evaluation/` | Measures and compares how well the predictions work. |
| `src/visualization/` | Turns results and errors into charts. |
| `src/utils/` | Holds settings shared across the lab. |
| `src/validation/` | Validates the linked CSVs and documents their fields. |
| `artifacts/models/` | Stores locally trained models so they can be loaded without retraining. |
| `artifacts/evaluation_results/` | Stores locally calculated metrics and model comparison tables. |
| `reports/` | Holds locally generated data-quality findings, EDA and evaluation reports and figures. |
| `tests/` | Checks the setup, linked data, snapshots and feature exports. |

The Python files in the future-phase folders are placeholders. Empty output folders contain a `.gitkeep` file so Git includes the folder without including generated results.

### Revised folder plan

| Path | Planned role |
| --- | --- |
| `docs/` | Architecture and the data dictionary for the linked CSVs. |
| `data/raw/` | Separate CSVs for the linked source entities, replacing the old flat PO input. |
| `src/data_generation/`, `src/preprocessing/` | Evolve the existing generator and preprocessing entry points; no second competing pipeline. |
| `src/forecasting/` | New rule-based baseline and snapshots, independent of fitted models. |
| `data/processed/` | As-of snapshots, PO and DC feature tables, and derived outputs such as capacity breaches and forecast accuracy. |
| `src/models/`, `src/evaluation/`, `src/visualization/` | PO and DC model experiments, metrics and charts. |
| `artifacts/`, `reports/` | Saved models, metric results, data-quality reporting and charts. |

## What each setup file teaches

| File | What it does and why |
| --- | --- |
| `README.md` | Explains how to run the lab and what to learn in each phase. |
| `requirements.txt` | Lists exact versions of the direct dependencies. For example, `numpy==1.26.4` tells pip to install that version rather than the latest one. |
| `main.py` | Uses Python's standard library to check the Python version, import each dependency and verify the folders. For example, it checks the `scikit-learn` package using its import name, `sklearn`. Check setup first so a missing package doesn't interrupt your first experiment. |
| `src/utils/config.py` | Uses `pathlib` to define paths relative to the project. The generator uses its raw data path, PO header count and seed of 42 to reproduce the same fictional records. |
| `.gitignore` | Keeps local environments, caches, datasets and generated outputs out of version control. |
| `tests/test_environment.py` | Uses Python's built-in `unittest` to simulate a complete setup and missing items. It checks the script's response without needing to train a model. |

## What the libraries are for

| Library | Where we'll use it |
| --- | --- |
| pandas | Work with tables; for example, count orders by supplier. |
| NumPy | Work with numerical arrays and generate reproducible synthetic values. |
| scikit-learn | Provide model pipelines, data utilities and prediction-quality metrics. |
| CatBoost | Train the four PO models and the DC inbound feature-based candidate; it handles categories such as supplier IDs directly. |
| XGBoost | Remains installed for historical experiment compatibility; the current training commands do not use it. |
| Matplotlib | Draw charts, such as a histogram of delay days. |
| Seaborn | Build statistical charts, such as a plot comparing delay distributions by transport mode. |
| Joblib | Save and reload fitted models for later experiments. |
| Jupyter | Run and explain small steps in notebooks while inspecting their tables and plots. |

## Phase tracker

**Original lab:** Phase 1 (setup) is complete. Linked tables and snapshots replace the flat workflow.

| Revised phase | Status | What you'll learn |
| --- | --- | --- |
| 1. Inspect and propose | Approved | See how the connected entities address the gaps in the flat PO dataset. |
| 2. Generate relational data | Complete, approved | Inspect linked CSV tables produced from a fixed seed. |
| 3. Validate and document data | Complete, approved | Check dates, quantities and keys; read the data dictionary. |
| 4. Build baseline and snapshots | Complete, approved | Estimate inbound volumes without counting the same cases twice. |
| 5. Prepare model inputs | Complete, approved | Create PO and DC features from only what was known at each cutoff. |
| 6. Train and compare PO models | Complete, approved | Predict delay, days late, received cases and transit time. |
| 7. Train and compare DC models | Complete, approved | Forecast daily inbound cases by DC and category and compare to the baseline. |
| 8. Evaluate and report | Complete; ready for review | Measure errors on held-out data and explain the charts. |

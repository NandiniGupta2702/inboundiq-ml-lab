"""Shared settings for the lab; defining paths does not create any files."""

from pathlib import Path

# Start at this file and walk up to the project root, not the terminal's folder.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
MODELS_DIR = PROJECT_ROOT / "artifacts" / "models"
EVALUATION_RESULTS_DIR = PROJECT_ROOT / "artifacts" / "evaluation_results"
REPORTS_DIR = PROJECT_ROOT / "reports"

# Later phases will reuse this seed so repeated experiments are easier to compare.
RANDOM_SEED = 42
# A mean of about 1.7 lines per header gives roughly 200,000 historical PO lines.
N_PURCHASE_ORDERS = 120_000
N_SUPPLIERS = 100
N_CARRIERS = 24
N_SKUS = 600

REQUIRED_DIRECTORIES = (
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    NOTEBOOKS_DIR,
    PROJECT_ROOT / "src" / "data_generation",
    PROJECT_ROOT / "src" / "preprocessing",
    PROJECT_ROOT / "src" / "models",
    PROJECT_ROOT / "src" / "evaluation",
    PROJECT_ROOT / "src" / "visualization",
    PROJECT_ROOT / "src" / "utils",
    MODELS_DIR,
    EVALUATION_RESULTS_DIR,
    REPORTS_DIR,
)

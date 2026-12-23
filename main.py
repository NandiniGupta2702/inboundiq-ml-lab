"""Check that the lab is ready before we generate data or train models."""

import sys
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from src.utils.config import PROJECT_ROOT, REQUIRED_DIRECTORIES

# Each pair contains the pip package name and its Python import name.
LIBRARIES = (
    ("pandas", "pandas"),
    ("numpy", "numpy"),
    ("scikit-learn", "sklearn"),
    ("catboost", "catboost"),
    ("xgboost", "xgboost"),
    ("matplotlib", "matplotlib"),
    ("seaborn", "seaborn"),
    ("joblib", "joblib"),
    ("jupyter", "jupyter"),
)


def check_environment(project_root: Path, directories: tuple[Path, ...]) -> int:
    """Return 0 when everything is ready, or 1 when a check fails."""
    print("InboundIQ ML Lab - Phase 1 environment check")
    print(f"Python: {sys.version.split()[0]}")
    ready = True
    if sys.version_info[:2] != (3, 12):
        print("  Expected Python 3.12. See the setup instructions in README.md.")
        ready = False

    print("\nLibraries:")
    for package_name, module_name in LIBRARIES:
        try:
            installed_version = version(package_name)
            import_module(module_name)
        except PackageNotFoundError:
            print(f"  {package_name}: missing (install from requirements.txt)")
            ready = False
        except (ImportError, OSError) as error:
            print(f"  {package_name}: could not import ({error})")
            ready = False
        else:
            print(f"  {package_name}: {installed_version}")

    print("\nProject folders:")
    for directory in directories:
        exists = directory.is_dir()
        status = "OK" if exists else "MISSING"
        print(f"  {directory.relative_to(project_root).as_posix()}/: {status}")
        ready = ready and exists

    if ready:
        print("\nPhase 1 check passed. No data was generated and no models were trained.")
        return 0

    print("\nPhase 1 check failed. Fix the issues above and run python main.py again.")
    return 1


if __name__ == "__main__":
    raise SystemExit(check_environment(PROJECT_ROOT, REQUIRED_DIRECTORIES))

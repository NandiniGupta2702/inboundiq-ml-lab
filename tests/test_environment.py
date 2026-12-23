"""Tests for the readiness check without importing the ML libraries."""

import io
import unittest
from contextlib import redirect_stdout
from importlib.metadata import PackageNotFoundError
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from main import check_environment


class EnvironmentCheckTests(unittest.TestCase):
    def test_ready_when_libraries_import_and_folders_exist(self):
        with TemporaryDirectory() as temp, redirect_stdout(io.StringIO()) as output:
            root = Path(temp)
            raw = root / "raw"
            raw.mkdir()
            with (
                patch("main.version", return_value="1.0"),
                patch("main.import_module") as import_module,
                patch("main.sys.version_info", (3, 12)),
            ):
                result = check_environment(root, (raw,))

        self.assertEqual(result, 0)
        import_module.assert_any_call("sklearn")
        self.assertIn("scikit-learn: 1.0", output.getvalue())
        self.assertIn("raw/: OK", output.getvalue())

    def test_missing_package_and_folder_are_both_reported(self):
        with TemporaryDirectory() as temp, redirect_stdout(io.StringIO()) as output:
            root = Path(temp)
            with (
                patch("main.version", side_effect=PackageNotFoundError),
                patch("main.sys.version_info", (3, 12)),
            ):
                result = check_environment(root, (root / "missing",))

        self.assertEqual(result, 1)
        self.assertIn("pandas: missing", output.getvalue())
        self.assertIn("missing/: MISSING", output.getvalue())

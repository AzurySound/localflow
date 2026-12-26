from __future__ import annotations

import os

import pytest


@pytest.fixture(scope="session", autouse=True)
def _isolate_localflow_data_dir(tmp_path_factory):
    """Prevent any test from reading or polluting live %APPDATA%\\LocalFlow files."""
    prev = os.environ.get("LOCALFLOW_DATA_DIR")
    isolated = tmp_path_factory.mktemp("localflow_test_data")
    os.environ["LOCALFLOW_DATA_DIR"] = str(isolated)
    try:
        yield isolated
    finally:
        if prev is None:
            os.environ.pop("LOCALFLOW_DATA_DIR", None)
        else:
            os.environ["LOCALFLOW_DATA_DIR"] = prev


@pytest.fixture(scope="session", autouse=True)
def _ensure_qapplication(qapp):
    """Ensure pytest-qt initializes a QApplication before QCoreApplication-only tests."""
    return qapp

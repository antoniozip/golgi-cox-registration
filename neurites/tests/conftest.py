import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def pytest_collection_modifyitems(config, items):
    if os.environ.get("NEURITES_DATA") == "1":
        return
    skip = pytest.mark.skip(reason="needs the CZI archive: set NEURITES_DATA=1")
    for item in items:
        if "data" in item.keywords:
            item.add_marker(skip)

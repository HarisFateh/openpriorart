"""Regression tests for weekly manifest validation (no network or patent data)."""
import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "acquire_ep_weeks",
    Path(__file__).resolve().parents[1] / "scripts" / "acquire_ep_weeks.py",
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


@pytest.mark.parametrize(
    "filename,week",
    [
        ("EPRTBJV2026000049001001.zip", "2026-W49"),
        ("EPRTBJV2025000050001001.zip", "2025-W50"),
        ("EPRTBJV2026000001001001.zip", "2026-W01"),
    ],
)
def test_valid_week(filename, week):
    assert module.validate({"filename": filename}) == week


@pytest.mark.parametrize(
    "filename",
    [
        "EPRTBJV2026000000001001.zip",
        "EPRTBJV2026000054001001.zip",
        "../EPRTBJV2026000049001001.zip",
        "EP26177219NWA2.zip",
    ],
)
def test_invalid_week(filename):
    with pytest.raises(ValueError):
        module.validate({"filename": filename})


def test_public_endpoint():
    item = {
        "filename": "EPRTBJV2026000049001001.zip",
        "url": (
            "https://publication-bdds.apps.epo.org/bdds/bdds-bff-service/prod/"
            "api/public/products/32/delivery/3635/item/10691/download"
        ),
    }
    assert module.validate(item) == "2026-W49"
    with pytest.raises(ValueError):
        module.validate({**item, "url": "https://example.org/file.zip"})

from pathlib import Path

import pytest

from openpriorart.epo.parse import (
    expand_claim_ranges,
    is_dependent_claim,
    parse_categories,
    parse_ep_xml,
)

FIX = Path(__file__).parent / "fixtures"


def load(name: str) -> dict:
    return parse_ep_xml((FIX / name).read_bytes())


def test_a1_bibliographic_fields():
    rec = load("EP25211071NWA1.xml")
    assert rec["publication_id"] == "EP4659999A1"
    assert rec["kind"] == "A1"
    assert rec["publication_date"] == "2025-12-10"
    assert rec["application_number"] == "25211071.3"
    assert rec["filing_date"] == "2025-10-20"
    assert rec["titles"]["en"] == "INFLATABLE PRODUCT"
    assert rec["titles"]["de"] == "AUFBLASBARES PRODUKT"
    assert rec["ipc_main"] == ["F04B 45/04"]
    assert rec["priorities"] == [{"number": "202411111111", "date": "2024-10-21", "country": "CN"}]
    assert rec["applicants"] == ["Bestway Inflatables & Material Corp."]
    assert rec["is_euro_pct"] is False
    assert rec["has_full_text"] is True


def test_a1_claims_and_text():
    rec = load("EP25211071NWA1.xml")
    claims = rec["claims"]["en"]
    assert [c["num"] for c in claims] == [1, 2, 3]
    assert claims[0]["text"].startswith("An inflatable product, comprising: a side wall")
    assert "EPO" not in claims[2]["text"]  # page-break comments removed
    assert [c["independent"] for c in claims] == [True, False, False]
    assert rec["abstract"]["en"].startswith("An inflatable product")
    assert "TECHNICAL FIELD" in rec["description"]


def test_a1_search_report():
    srep = load("EP25211071NWA1.xml")["search_report"]
    assert srep["office"] == "EP"
    assert srep["date_produced"] == "2025-10-31"
    assert srep["date_mailed"] == "2025-11-10"
    assert srep["fields_searched"] == ["F04B", "A47C"]
    first, second = srep["citations"]
    assert first["type"] == "patent"
    assert first["dnum"] == "US2017254337A1"
    assert first["categories"] == ["A"]
    assert first["rel_claims"] == list(range(1, 12))
    assert first["passages"][1] == "* paragraph [0030] - paragraph [0042] *"
    assert second["categories"] == ["X", "Y"]  # two <category> elements
    assert second["rel_claims"] == [1, 3, 4]


def test_a3_search_report_only_with_npl():
    rec = load("EP25195136NWA3.xml")
    assert rec["claims"] == {}
    assert rec["has_full_text"] is False
    npl, pat = rec["search_report"]["citations"]
    assert npl["type"] == "npl"
    assert npl["doi"] == "10.1021/ja075704o"
    assert npl["refno"] == "XP055002033"
    assert npl["date"] == "2008-01-03"
    assert pat["categories"] == ["X", "Y"]  # "X,Y" in one element
    assert pat["rel_claims"] == [1, 2, 3, 14]


def test_b1_multilingual_claims_and_grant_citations():
    rec = load("EP21168122NWB1.xml")
    assert set(rec["claims"]) == {"en", "de"}
    assert rec["claims"]["en"][1]["independent"] is False
    assert rec["cited_in_grant"] == ["US-A- 5 404 316", "US-A1- 2013 332 836"]
    assert rec["search_report"] is None
    assert rec["applicants"] == ["Apple Inc."]


def test_euro_pct_bibliographic_only():
    rec = load("EP23702777NWA1.xml")
    assert rec["is_euro_pct"] is True
    assert rec["has_full_text"] is False
    assert rec["search_report"] is None


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("1-11", list(range(1, 12))),
        ("1, 3-4", [1, 3, 4]),
        ("14", [14]),
        ("1-3,14", [1, 2, 3, 14]),
        ("", []),
        ("all", []),
        ("5–7", [5, 6, 7]),
    ],
)
def test_expand_claim_ranges(raw, expected):
    assert expand_claim_ranges(raw) == expected


def test_parse_categories():
    assert parse_categories("X,Y") == ["X", "Y"]
    assert parse_categories("a") == ["A"]
    assert parse_categories("") == []


@pytest.mark.parametrize(
    "text, dependent",
    [
        ("The product according to claim 1, wherein", True),
        ("The method of claim 2, wherein", True),
        ("Use of the compound as claimed in any one of claims 1 to 3", True),
        ("An inflatable product, comprising a wall", False),
        ("A method comprising claiming a reward", False),
    ],
)
def test_is_dependent_claim(text, dependent):
    assert is_dependent_claim(text) is dependent


def test_rejects_non_ep_documents():
    with pytest.raises(ValueError):
        parse_ep_xml(b"<other/>")

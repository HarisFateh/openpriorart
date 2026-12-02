"""Parse one EPO ``ep-patent-document`` XML file (DTD v1.7) into a plain dict.

The EPO publishes every EP document in the "EP full-text data" bulk product as
XML. This module extracts the parts we need for prior-art retrieval:

* bibliographic data (numbers, dates, kind code, titles, classifications,
  parties, priorities)
* claims, per language, with a flag for independent claims
* abstract and description text
* the EPO search report (``search-report-data id="srepxml"``) with, for each
  citation, the category (X/Y/A/...), the claims it relates to and the
  relevant passages
* references cited in granted patents (``B560``), which carry no category

Only the XML is parsed; PDFs and images are never read.
"""

from __future__ import annotations

import re
from typing import Any

from lxml import etree

# Safe, tolerant parser: no DTD loading, no network, no entity expansion.
_PARSER = etree.XMLParser(
    load_dtd=False,
    no_network=True,
    resolve_entities=False,
    remove_comments=True,
    remove_pis=True,
    recover=True,
    huge_tree=True,
)

# Search-report categories defined by WIPO Standard ST.14.
SREP_CATEGORIES = set("XYAPEDLOT")

_DEPENDENT_RE = re.compile(
    r"\b(according to|as claimed in|as defined in|as recited in|as set forth in|"
    r"as in|of|in|by|to)\s+(any\s+(one\s+)?of\s+)?(the\s+)?(preceding\s+)?"
    r"claims?\s*\d",
    re.IGNORECASE,
)
_WS_RE = re.compile(r"\s+")


def _clean(text: str | None) -> str:
    return _WS_RE.sub(" ", text or "").strip()


def _text(el: etree._Element | None) -> str:
    if el is None:
        return ""
    return _clean(" ".join(el.itertext()))


def _first_text(root: etree._Element, path: str) -> str:
    return _text(root.find(path))


def _iso(value: str | None) -> str | None:
    """``"20251210"`` -> ``"2025-12-10"``; anything else is returned as-is (or None)."""
    value = (value or "").strip()
    if re.fullmatch(r"\d{8}", value):
        return f"{value[:4]}-{value[4:6]}-{value[6:]}"
    return value or None


def _date(root: etree._Element, path: str) -> str | None:
    return _iso(_first_text(root, path))


def expand_claim_ranges(raw: str) -> list[int]:
    """Turn a ``rel-claims`` string such as ``"1-3, 5, 7-8"`` into ``[1, 2, 3, 5, 7, 8]``.

    Unparseable fragments are ignored; the raw string is always kept elsewhere.
    """
    claims: set[int] = set()
    for part in re.split(r"[,;]", raw or ""):
        part = part.strip()
        m = re.fullmatch(r"(\d+)\s*[-–]\s*(\d+)", part)
        if m:
            lo, hi = int(m.group(1)), int(m.group(2))
            if 0 < lo <= hi <= 1000:
                claims.update(range(lo, hi + 1))
        elif part.isdigit():
            claims.add(int(part))
    return sorted(claims)


def parse_categories(raw: str) -> list[str]:
    """Return the ST.14 category letters found in a ``category`` string (e.g. ``"X,Y"``)."""
    return sorted({c for c in (raw or "").upper() if c in SREP_CATEGORIES})


def is_dependent_claim(text: str) -> bool:
    """Heuristic: a claim that refers to another claim by number is dependent."""
    return bool(_DEPENDENT_RE.search(text[:300]))


def _parse_claims(root: etree._Element) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for claims_el in root.findall("claims"):
        lang = claims_el.get("lang", "und")
        items = []
        for claim in claims_el.findall("claim"):
            text = _text(claim)
            num_raw = claim.get("num", "")
            num = int(num_raw) if num_raw.isdigit() else None
            items.append({"num": num, "text": text, "independent": not is_dependent_claim(text)})
        if items:
            out.setdefault(lang, []).extend(items)
    return out


def _parse_patcit(cit: etree._Element) -> dict[str, Any]:
    doc = cit.find("document-id")
    country = _first_text(doc, "country") if doc is not None else ""
    number = _first_text(doc, "doc-number") if doc is not None else ""
    kind = _first_text(doc, "kind") if doc is not None else ""
    return {
        "type": "patent",
        "dnum": cit.get("dnum") or f"{country}{number}{kind}",
        "country": country or None,
        "doc_number": number or None,
        "kind": kind or None,
        "applicant": (_first_text(doc, "name") or None) if doc is not None else None,
        "date": (_date(doc, "date")) if doc is not None else None,
    }


def _parse_nplcit(cit: etree._Element) -> dict[str, Any]:
    return {
        "type": "npl",
        "title": _first_text(cit, ".//atl") or None,
        "source": _first_text(cit, ".//sertitle") or None,
        "date": _date(cit, ".//pubdate"),
        "doi": _first_text(cit, ".//doi") or None,
        "refno": _first_text(cit, ".//refno") or None,
        "text": _text(cit)[:1000],
    }


def _parse_search_report(root: etree._Element) -> dict[str, Any] | None:
    srep = root.find("search-report-data[@id='srepxml']")
    if srep is None:
        return None
    citations = []
    for cit in srep.findall(".//srep-citations/citation"):
        ref_el = cit.find("patcit")
        ref = _parse_patcit(ref_el) if ref_el is not None else None
        if ref is None:
            npl_el = cit.find("nplcit")
            ref = _parse_nplcit(npl_el) if npl_el is not None else {"type": "other"}
        cat_raw = ",".join(_text(c) for c in cit.findall("category"))
        rel_raw = "; ".join(_text(r) for r in cit.findall("rel-claims"))
        citations.append(
            {
                "id": cit.get("id"),
                **ref,
                "category_raw": cat_raw,
                "categories": parse_categories(cat_raw),
                "rel_claims_raw": rel_raw,
                "rel_claims": expand_claim_ranges(rel_raw),
                "passages": [_text(p) for p in cit.findall(".//rel-passage/passage")],
            }
        )
    return {
        "office": srep.get("srep-office"),
        "type": srep.get("srep-type"),
        "date_produced": _iso(srep.get("date-produced")),
        "date_mailed": _date(srep, ".//date-search-report-mailed/date"),
        "fields_searched": [
            _text(t) for t in srep.findall(".//srep-fields-searched//classification-ipcr/text")
        ],
        "citations": citations,
    }


def _parse_titles(sdobi: etree._Element) -> dict[str, str]:
    titles: dict[str, str] = {}
    b540 = sdobi.find("B500/B540")
    if b540 is None:
        return titles
    lang = None
    for child in b540:
        if child.tag == "B541":
            lang = _text(child)
        elif child.tag == "B542" and lang:
            titles[lang] = _text(child)
            lang = None
    return titles


def _parse_bib(root: etree._Element) -> dict[str, Any]:
    sdobi = root.find("SDOBI")
    if sdobi is None:
        return {}
    ipc = [_text(t) for t in sdobi.findall("B500/B510EP/classification-ipcr/text")]
    cpc = [_text(t) for t in sdobi.findall("B500/B520EP//classification-cpc/text")]
    priorities = []
    b300 = sdobi.find("B300")
    if b300 is not None:
        nums = [_text(e) for e in b300.findall("B310")]
        dates = [_date(e, ".//date") or _text(e) for e in b300.findall("B320")]
        ctrys = [_text(e) for e in b300.findall("B330")]
        for i, num in enumerate(nums):
            priorities.append(
                {
                    "number": num,
                    "date": dates[i] if i < len(dates) else None,
                    "country": ctrys[i] if i < len(ctrys) else None,
                }
            )
    return {
        "application_number": _first_text(sdobi, "B200/B210") or None,
        "filing_date": _date(sdobi, "B200/B220/date"),
        "titles": _parse_titles(sdobi),
        "ipc": ipc,
        # "F04B  45/04  20060101AFI..." -> "F04B 45/04"
        "ipc_main": [" ".join(t.split()[:2]) for t in ipc],
        "cpc": cpc,
        "priorities": priorities,
        # B711 = applicant (A documents), B731 = proprietor (B documents)
        "applicants": [_text(e) for e in sdobi.findall("B700/B710/B711/snm")]
        + [_text(e) for e in sdobi.findall("B700/B730/B731/snm")],
        "inventors": [_text(e) for e in sdobi.findall("B700/B720/B721/snm")],
        "is_euro_pct": sdobi.find("B800/B860") is not None or sdobi.find("B800/B870") is not None,
        "cited_in_grant": [_text(e) for e in sdobi.findall("B500/B560/B561/text")],
        "cited_npl_in_grant": [_text(e) for e in sdobi.findall("B500/B560/B562/text")],
    }


def parse_ep_xml(data: bytes) -> dict[str, Any]:
    """Parse the bytes of one ``ep-patent-document`` XML file."""
    root = etree.fromstring(data, parser=_PARSER)
    if root is None or root.tag != "ep-patent-document":
        raise ValueError(f"not an ep-patent-document (root={getattr(root, 'tag', None)!r})")

    doc_number = root.get("doc-number", "")
    kind = root.get("kind", "")
    date_publ = root.get("date-publ", "")
    record: dict[str, Any] = {
        "publication_id": f"EP{doc_number}{kind}",
        "doc_number": doc_number,
        "kind": kind,
        "publication_date": _iso(date_publ),
        "lang": root.get("lang"),
        "dtd_version": root.get("dtd-version"),
    }
    record.update(_parse_bib(root))
    abstracts = {a.get("lang", "und"): _text(a) for a in root.findall("abstract")}
    record["abstract"] = abstracts
    desc = root.find("description")
    record["description"] = _text(desc) if desc is not None else ""
    record["claims"] = _parse_claims(root)
    record["search_report"] = _parse_search_report(root)
    record["has_full_text"] = bool(record["claims"] or record["description"])
    return record

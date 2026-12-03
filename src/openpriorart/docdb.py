"""Streaming DOCDB 2.5.9 backfile reader, initially validated against US sample structure."""
from __future__ import annotations

import hashlib
import io
import json
import zipfile

from lxml import etree

NS = "http://www.epo.org/exchange"


def local(tag):
    return tag.rsplit("}", 1)[-1] if isinstance(tag, str) else ""


def children(node, name):
    return [c for c in node if local(c.tag) == name] if node is not None else []


def child(node, name):
    return next(iter(children(node, name)), None)


def text(node):
    return " ".join("".join(node.itertext()).split()) if node is not None else ""


def identifier(node):
    doc = child(node, "document-id")
    return {k: text(child(doc, k)) for k in ("country", "doc-number", "kind", "date")}


def parse_document(node):
    attrs = dict(node.attrib)
    biblio = child(node, "bibliographic-data")
    country, number, kind = (attrs.get(k, "") for k in ("country", "doc-number", "kind"))
    if not country or not number or not kind:
        raise ValueError("Missing publication identity")
    refs = []
    for typ in ("publication-reference", "application-reference"):
        for ref in children(biblio, typ):
            refs.append({"type": typ, "format": ref.get("data-format"), **identifier(ref)})
    priorities = [
        {"format": p.get("data-format"), "sequence": p.get("sequence"),
         "active": text(child(p, "priority-active-indicator")), **identifier(p)}
        for p in children(child(biblio, "priority-claims"), "priority-claim")
    ]
    titles = [
        {"language": t.get("lang", "und"), "format": t.get("data-format"), "text": text(t)}
        for t in children(biblio, "invention-title")
    ]
    abstracts = [
        {"language": a.get("lang", "und"), "format": a.get("data-format"), "text": text(a),
         "source": a.get("abstract-source")}
        for a in children(node, "abstract")
    ]
    ipc = [
        text(child(c, "text"))
        for c in children(child(biblio, "classifications-ipcr"), "classification-ipcr")
    ]
    classifications = []
    for c in children(child(biblio, "patent-classifications"), "patent-classification"):
        scheme = child(c, "classification-scheme")
        classifications.append({
            "scheme": scheme.get("scheme") if scheme is not None else None,
            "office": scheme.get("office") if scheme is not None else None,
            "symbol": text(child(c, "classification-symbol")),
            "generating_office": text(child(c, "generating-office")),
            "value": text(child(c, "classification-value")),
        })
    citations = []
    for c in children(child(biblio, "references-cited"), "citation"):
        for p in c:
            typ = local(p.tag)
            if typ not in ("patcit", "nplcit"):
                continue
            citations.append({
                "type": typ, "sequence": c.get("sequence"), "phase": c.get("cited-phase"),
                "category": text(child(c, "category")), "dnum": p.get("dnum"),
                **identifier(p),
            })
    availability = [
        {"type": local(c.tag), **identifier(c)}
        for c in child(biblio, "dates-of-public-availability")
        if isinstance(c.tag, str)
    ] if child(biblio, "dates-of-public-availability") is not None else []
    return {
        "publication_id": country + number + kind, "country": country,
        "doc_number": number, "kind": kind, "doc_id": attrs.get("doc-id"),
        "family_id": attrs.get("family-id"), "publication_date": attrs.get("date-publ"),
        "last_exchange": attrs.get("date-of-last-exchange"),
        "representative": attrs.get("is-representative"),
        "language": text(child(biblio, "language-of-publication")),
        "attributes": attrs, "references": refs, "priorities": priorities,
        "titles": titles, "abstracts": abstracts, "ipc": ipc,
        "classifications": classifications, "citations": citations,
        "public_availability": availability,
    }


def source_record_id(archive_sha256, outer_member, xml_member, ordinal):
    """Identify a source occurrence, not a deduplicated publication."""
    key = json.dumps([archive_sha256, outer_member, xml_member, ordinal],
                     ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def iter_records(path):
    """Yield records from nested ZIPs; reject malformed XML rather than recover silently."""
    with zipfile.ZipFile(path) as outer:
        members = [n for n in outer.namelist() if n.startswith("Root/DOC/")
                   and n.lower().endswith(".zip")]
        if not members:
            raise ValueError("No nested DOCDB archives")
        for member in members:
            with zipfile.ZipFile(io.BytesIO(outer.read(member))) as inner:
                xmls = [n for n in inner.namelist() if n.lower().endswith(".xml")]
                if not xmls:
                    raise ValueError(f"No XML in {member}")
                for name in xmls:
                    with inner.open(name) as stream:
                        context = etree.iterparse(
                            stream, events=("start", "end"), resolve_entities=False,
                            load_dtd=False, no_network=True, recover=False, huge_tree=False,
                        )
                        expected = None
                        count = 0
                        for event, elem in context:
                            if event == "start" and elem.getparent() is None:
                                if elem.tag != f"{{{NS}}}exchange-documents":
                                    raise ValueError(f"Unexpected root in {name}")
                                expected = int(elem.get("no-of-documents", "-1"))
                            if event == "end" and elem.tag == f"{{{NS}}}exchange-document":
                                rec = parse_document(elem)
                                rec["source_member"] = name
                                count += 1
                                rec["source_outer_member"] = member
                                rec["record_ordinal"] = count
                                yield rec
                                elem.clear()
                                while elem.getprevious() is not None:
                                    del elem.getparent()[0]
                        if expected != count:
                            raise ValueError(f"{name}: declared {expected}, parsed {count}")

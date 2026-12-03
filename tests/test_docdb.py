"""Synthetic DOCDB reader tests."""
import io
import zipfile

import pytest

from openpriorart.docdb import iter_records, source_record_id

XML = b"""<exch:exchange-documents xmlns:exch="http://www.epo.org/exchange"
no-of-documents="1"><exch:exchange-document country="US" doc-number="123" kind="A1"
family-id="001"><exch:bibliographic-data>
<exch:invention-title lang="en">Synthetic title</exch:invention-title>
<exch:parties><name>OMIT ME</name></exch:parties>
</exch:bibliographic-data><exch:abstract lang="en"><exch:p>Test</exch:p>
</exch:abstract></exch:exchange-document></exch:exchange-documents>"""


def archive(tmp_path, xml):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as inner:
        inner.writestr("test.xml", xml)
    path = tmp_path / "test.zip"
    with zipfile.ZipFile(path, "w") as outer:
        outer.writestr("Root/DOC/test.zip", buf.getvalue())
    return path


def test_record(tmp_path):
    record, = list(iter_records(archive(tmp_path, XML)))
    assert record["publication_id"] == "US123A1"
    assert record["family_id"] == "001"
    assert record["abstracts"][0]["text"] == "Test"
    assert "OMIT ME" not in repr(record)


def test_count(tmp_path):
    xml = XML.replace(b'no-of-documents="1"', b'no-of-documents="2"')
    with pytest.raises(ValueError, match="declared 2, parsed 1"):
        list(iter_records(archive(tmp_path, xml)))


def test_shared_publication_identity(tmp_path):
    start = XML.index(b"<exch:exchange-document ")
    end = XML.index(b"</exch:exchange-document>") + len(b"</exch:exchange-document>")
    doc = XML[start:end]
    first = doc.replace(b'family-id="001"', b'family-id="001" doc-id="11"')
    second = doc.replace(b'family-id="001"', b'family-id="001" doc-id="12"')
    xml = XML[:start] + first + second + XML[end:]
    xml = xml.replace(b'no-of-documents="1"', b'no-of-documents="2"')
    records = list(iter_records(archive(tmp_path, xml)))
    assert records[0]["publication_id"] == records[1]["publication_id"]
    assert [r["doc_id"] for r in records] == ["11", "12"]
    assert [r["record_ordinal"] for r in records] == [1, 2]
    keys = [
        source_record_id("a" * 64, r["source_outer_member"],
                         r["source_member"], r["record_ordinal"])
        for r in records
    ]
    assert len(set(keys)) == 2
    assert keys[0] == source_record_id("a" * 64, "Root/DOC/test.zip", "test.xml", 1)
    assert keys[0] != source_record_id("b" * 64, "Root/DOC/test.zip", "test.xml", 1)

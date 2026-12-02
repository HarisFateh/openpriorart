import gzip
import io
import json
import zipfile
from pathlib import Path

from openpriorart.cli import main
from openpriorart.epo.bulk import iter_documents, list_documents

FIX = Path(__file__).parent / "fixtures"


def make_weekly_zip(path: Path) -> Path:
    """Build a miniature weekly delivery with the same layout as the EPO's."""
    with zipfile.ZipFile(path, "w") as outer:
        for xml in sorted(FIX.glob("*.xml")):
            stem = xml.stem  # e.g. EP25211071NWA1
            folder = "EP" + stem[-4:]  # e.g. EPNWA1
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w") as inner:
                inner.writestr(f"{stem}.xml", xml.read_bytes())
                inner.writestr("TOC.xml", "<toc/>")
                inner.writestr(f"{stem}.pdf", b"%PDF-1.4 fake")
            outer.writestr(f"DOC/{folder}/{stem}.zip", buf.getvalue())
        broken = io.BytesIO()
        with zipfile.ZipFile(broken, "w") as inner:
            inner.writestr("EP99999999NWA2.xml", "<ep-patent-document><unclosed>")
        outer.writestr("DOC/EPNWA2/EP99999999NWA2.zip", broken.getvalue())
    return path


def test_list_and_filter(tmp_path):
    weekly = make_weekly_zip(tmp_path / "week.zip")
    assert len(list_documents(weekly)) == 5
    assert {e.folder for e in list_documents(weekly, ["EPNWA1"])} == {"EPNWA1"}


def test_iter_documents_reads_xml_only(tmp_path):
    weekly = make_weekly_zip(tmp_path / "week.zip")
    recs = {r["source_member"].split("/")[-1]: r for r in iter_documents(weekly)}
    a1 = recs["EP25211071NWA1.zip"]
    assert a1["publication_id"] == "EP4659999A1"
    assert a1["source_folder"] == "EPNWA1"
    assert len(a1["search_report"]["citations"]) == 2


def test_iter_documents_survives_bad_xml(tmp_path):
    weekly = make_weekly_zip(tmp_path / "week.zip")
    recs = list(iter_documents(weekly, folders=["EPNWA2"]))
    assert len(recs) == 1
    # recover=True may parse it as an (empty) document or it may fail; never crash
    assert "error" in recs[0] or recs[0]["has_full_text"] is False


def test_cli_parse_week(tmp_path, capsys):
    weekly = make_weekly_zip(tmp_path / "week.zip")
    out = tmp_path / "out" / "week.jsonl.gz"
    assert main(["parse-week", str(weekly), "--out", str(out), "--no-description"]) == 0
    lines = gzip.open(out, "rt", encoding="utf-8").read().splitlines()
    assert len(lines) == 5
    assert all("description" not in json.loads(line) for line in lines)
    stats = json.loads((tmp_path / "out" / "week.stats.json").read_text())
    assert stats["documents"]["EPNWA1"] == 2
    assert stats["with_search_report"] == {"EPNWA1": 1, "EPNWA3": 1}
    assert stats["bibliographic_only"] == {"EPNWA1": 1}
    assert stats["citation_types"] == {"patent": 3, "npl": 1}

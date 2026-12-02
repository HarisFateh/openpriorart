"""Inspect one weekly EP full-text ZIP: the largest sample from several folders."""
import io
import re
import sys
import zipfile
from collections import Counter

outer = zipfile.ZipFile(sys.argv[1])
infos = outer.infolist()


def largest(folder):
    docs = [i for i in infos if f"/{folder}/" in i.filename and i.filename.endswith(".zip")]
    return max(docs, key=lambda i: i.file_size) if docs else None


def show(folder, chars=3000):
    info = largest(folder)
    if info is None:
        print(f"\n##### {folder}: no documents #####")
        return
    inner = zipfile.ZipFile(io.BytesIO(outer.read(info.filename)))
    print(f"\n##### {folder}: {info.filename} ({info.file_size:,} bytes zipped) #####")
    for f in inner.infolist():
        print(f"  {f.filename:50s} {f.file_size:>12,d} bytes")
    xml_name = next(n for n in inner.namelist() if n.lower().endswith(".xml") and "TOC" not in n)
    xml = inner.read(xml_name).decode("utf-8", errors="replace")
    tags = Counter(re.findall(r"<([a-zA-Z][\w\-]*)", xml))
    print(f"\nTags ({len(xml):,} chars):")
    print(", ".join(f"{t}({c})" for t, c in tags.most_common(80)))
    for label, pattern in [
        ("CLAIMS", r"<claims\b"),
        ("SEARCH REPORT", r"<(search-report-data|srep-[\w\-]+|ep-search-report)"),
        ("CITED REFERENCES (B560)", r"<B560\b"),
    ]:
        m = re.search(pattern, xml)
        print(f"\n--- {label} ---")
        print(xml[m.start(): m.start() + chars] if m else "(not found)")


for folder in ["EPNWA1", "EPNWA3", "EPNWB1"]:
    show(folder)
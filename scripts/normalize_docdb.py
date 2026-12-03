"""Normalize one DOCDB backfile partition into research Parquet tables.

No party names or raw XML published. Not a front-file update engine.
"""
import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from openpriorart.docdb import iter_records, source_record_id

S = pa.string()
SCHEMAS = {
    "publications": pa.schema([(k,S) for k in (
        "record_id","publication_id","country","doc_number","kind","doc_id","family_id",
        "publication_date","last_exchange","representative","language","source_member",
        "attributes_json","references_json","priorities_json","ipc_json",
        "classifications_json","public_availability_json","source_outer_member")] +
        [("record_ordinal", pa.int64())]),
    "texts": pa.schema([(k,S) for k in (
        "record_id","publication_id","language","type","format","source","text")]),
    "citations": pa.schema([(k,S) for k in (
        "record_id","publication_id","type","sequence","phase","category","dnum",
        "country","doc-number","kind","date")]),
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--expected",type=int,required=True)
    args = p.parse_args()
    if args.out.exists():
        p.error("Output exists; choose a fresh directory")
    temp = args.out.with_name(args.out.name+".partial")
    temp.mkdir(parents=True,exist_ok=False)
    buffers = {k:[] for k in SCHEMAS}
    writers = {}
    counts = Counter({k: 0 for k in SCHEMAS})
    kinds = Counter()
    langs = Counter()
    seen = set()
    started = time.perf_counter()
    digest = hashlib.sha256()
    with args.archive.open("rb") as fh:
        for chunk in iter(lambda:fh.read(1024*1024),b""):
            digest.update(chunk)
    archive_sha = digest.hexdigest()
    counts["repeated_publication_occurrences"] = 0

    def flush(k):
        if buffers[k]:
            table = pa.Table.from_pylist(buffers[k],schema=SCHEMAS[k])
            writers[k].write_table(table)
            counts[k] += len(table)
            buffers[k].clear()

    try:
        for k,schema in SCHEMAS.items():
            writers[k] = pq.ParquetWriter(temp/(k+".parquet"),schema,compression="zstd")
        for r in iter_records(args.archive):
            pid = r["publication_id"]
            if pid in seen:
                counts["repeated_publication_occurrences"] += 1
            seen.add(pid)
            rid = source_record_id(archive_sha, r["source_outer_member"],
                                   r["source_member"], r["record_ordinal"])
            r["record_id"] = rid
            kinds[r["kind"]] += 1
            counts["input_records"] += 1
            for key in ("titles","abstracts","citations"):
                counts["with_"+key] += bool(r[key])
            counts["missing_publication_date"] += not bool(r["publication_date"])
            counts["with_family"] += bool(r["family_id"])
            row = {k:r.get(k) for k in SCHEMAS["publications"].names}
            for k in ("attributes","references","priorities","ipc","classifications",
                      "public_availability"):
                row[k+"_json"] = json.dumps(r[k],ensure_ascii=False)
            buffers["publications"].append(row)
            for typ in ("titles","abstracts"):
                for entry in r[typ]:
                    buffers["texts"].append({"record_id":rid,"publication_id":pid,"type":typ,**entry})
                    langs[typ+":"+entry["language"]] += 1
            buffers["citations"].extend({"record_id":rid,"publication_id":pid,**c} for c in r["citations"])
            if counts["input_records"] % 500 == 0:
                for k in SCHEMAS:
                    flush(k)
            if counts["input_records"] % 5000 == 0:
                print(f"Processed {counts['input_records']} records",flush=True)
        for k in SCHEMAS:
            flush(k)
    finally:
        for writer in writers.values():
            writer.close()
    if counts["publications"] != args.expected or counts["input_records"] != args.expected:
        raise RuntimeError(f"Count mismatch: {dict(counts)}; incomplete stage retained")
    counts["distinct_publication_ids"] = len(seen)
    report = {"schema_version":2,"source":args.archive.name,"sha256":archive_sha,
              "expected":args.expected,"counts":dict(counts),"kinds":dict(kinds),
              "text_languages":dict(langs),"seconds":time.perf_counter()-started,
              "file_bytes":{p.name:p.stat().st_size for p in temp.glob("*.parquet")},
              "notes":"Source occurrences preserved; join by record_id, not publication_id. NPL citation text and structured party names omitted; no update semantics or schema validation."}
    (temp/"manifest.json").write_text(json.dumps(report,indent=2)+"\n")
    temp.rename(args.out)
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()

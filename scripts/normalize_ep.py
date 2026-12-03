"""Normalize parsed EP records into explicit Parquet tables.

Input is a parsed weekly JSONL.GZ. No external API or network access.
Run on a compute node; never publishes records or drops original data.
"""
import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

S = pa.string()
I = pa.int64()
B = pa.bool_()
L = pa.list_(S)
SCHEMAS = {
    "patents": pa.schema([("publication_id", S), ("application_number", S),
        ("publication_date", S), ("kind", S), ("language", S), ("source_folder", S),
        ("has_full_text", B), ("ipc", L), ("cpc", L), ("priorities_json", S),
        ("search_report_metadata_json", S)]),
    "texts": pa.schema([("publication_id", S), ("language", S), ("title", S),
        ("abstract", S), ("claims_text", S), ("description", S)]),
    "claims": pa.schema([("publication_id", S), ("language", S), ("claim_number", I),
        ("text", S), ("independent_heuristic", B)]),
    "citations": pa.schema([("publication_id", S), ("source", S), ("ordinal", I),
        ("type", S), ("cited_identifier", S), ("categories", L),
        ("related_claims", pa.list_(I)), ("passages", L), ("details_json", S)]),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("output directory already exists; choose a fresh path")
    temp = args.out.with_name(args.out.name + ".partial")
    temp.mkdir(parents=True, exist_ok=False)
    buffers = {k: [] for k in SCHEMAS}
    writers = {}
    counts = Counter()
    seen = set()
    language_counts = Counter()

    def flush(name):
        if buffers[name]:
            table = pa.Table.from_pylist(buffers[name], schema=SCHEMAS[name])
            writers[name].write_table(table)
            counts[name] += len(table)
            buffers[name].clear()

    try:
        for name, schema in SCHEMAS.items():
            writers[name] = pq.ParquetWriter(temp / (name + ".parquet"), schema,
                                             compression="zstd")
        with gzip.open(args.input, "rt", encoding="utf-8") as fh:
            for line in fh:
                rec = json.loads(line)
                counts["input_records"] += 1
                if "error" in rec:
                    counts["parser_errors"] += 1
                    continue
                pid = rec.get("publication_id")
                if not pid or not rec.get("doc_number") or not rec.get("kind"):
                    counts["missing_identity"] += 1
                    continue
                if pid in seen:
                    raise ValueError(f"duplicate publication ID: {pid}; investigate before deduplication")
                seen.add(pid)
                report = rec.get("search_report") or {}
                buffers["patents"].append(dict(publication_id=pid,
                    application_number=rec.get("application_number"),
                    publication_date=rec.get("publication_date"), kind=rec.get("kind"),
                    language=rec.get("lang"), source_folder=rec.get("source_folder"),
                    has_full_text=rec.get("has_full_text", False),
                    ipc=rec.get("ipc", []), cpc=rec.get("cpc", []),
                    priorities_json=json.dumps(rec.get("priorities", []), ensure_ascii=False),
                    search_report_metadata_json=json.dumps({k:v for k,v in report.items()
                                                            if k != "citations"}, ensure_ascii=False)))
                def langs(mapping):
                    return {str(k).lower():v for k,v in (mapping or {}).items()}
                titles, abstracts, claims = (langs(rec.get(k)) for k in ("titles","abstract","claims"))
                lang = (rec.get("lang") or "und").lower()
                desc = rec.get("description") or ""
                for l in sorted(set(titles)|set(abstracts)|set(claims)|({lang} if desc else set())):
                    claim_items = claims.get(l, [])
                    ct = "\n".join(c.get("text") or "" for c in claim_items)
                    row = dict(publication_id=pid, language=l, title=titles.get(l,""),
                               abstract=abstracts.get(l,""), claims_text=ct,
                               description=desc if l == lang else "")
                    if any(row[k].strip() for k in ("title","abstract","claims_text","description")):
                        buffers["texts"].append(row)
                        language_counts[l] += 1
                    for c in claim_items:
                        buffers["claims"].append(dict(publication_id=pid, language=l,
                            claim_number=c.get("num"), text=c.get("text") or "",
                            independent_heuristic=c.get("independent")))
                for i,c in enumerate(report.get("citations",[]),1):
                    buffers["citations"].append(dict(publication_id=pid, source="search_report",
                        ordinal=i,type=c.get("type"),cited_identifier=c.get("dnum") or c.get("doi"),
                        categories=c.get("categories",[]),related_claims=c.get("rel_claims",[]),
                        passages=c.get("passages",[]),details_json=json.dumps(c,ensure_ascii=False)))
                for key, typ in (("cited_in_grant","patent"),("cited_npl_in_grant","npl")):
                    for i,c in enumerate(rec.get(key,[]),1):
                        buffers["citations"].append(dict(publication_id=pid,source=key,
                            ordinal=i,type=typ,cited_identifier=c if typ=="patent" else None,
                            categories=[],related_claims=[],passages=[],
                            details_json=json.dumps({"raw":c},ensure_ascii=False)))
                if counts["input_records"] % 250 == 0:
                    for name in SCHEMAS:
                        flush(name)
        for name in SCHEMAS:
            flush(name)
    finally:
        for writer in writers.values():
            writer.close()
    assert counts["input_records"] == counts["patents"] + counts["parser_errors"] + counts["missing_identity"]
    report = {"source":args.input.name,"counts":dict(counts),
              "text_rows_by_language":dict(language_counts),
              "file_bytes":{p.name:p.stat().st_size for p in temp.glob("*.parquet")},
              "notes":["Publication IDs, not family IDs", "Claim independence is heuristic",
                       "Description language inferred from document language",
                       "Party names omitted from normalized tables; source JSONL unchanged"]}
    (temp/"manifest.json").write_text(json.dumps(report,indent=2)+"\n")
    temp.rename(args.out)
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()

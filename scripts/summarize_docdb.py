"""Summarize locally completed DOCDB schema-v2 manifests; no modifications."""
import argparse
import collections
import json
from pathlib import Path

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    a = p.parse_args()
    totals = collections.Counter()
    languages = collections.Counter()
    rows = []
    for path in sorted(a.root.glob("*/manifest.json")):
        m = json.loads(path.read_text())
        if m["schema_version"] != 2 or path.parent.name.endswith(".partial"):
            continue
        c = m["counts"]
        if c["publications"] != m["expected"] or c["input_records"] != m["expected"]:
            raise ValueError(f"Count mismatch: {path}")
        for name, size in m["file_bytes"].items():
            if (path.parent/name).stat().st_size != size:
                raise ValueError(f"Size mismatch: {path.parent/name}")
        totals.update(c)
        languages.update(m["text_languages"])
        rows.append({"partition":path.parent.name,"records":c["publications"],
                     "with_abstracts":c.get("with_abstracts",0),
                     "english_abstract_entries":m["text_languages"].get("abstracts:en",0),
                     "normalized_bytes":sum(m["file_bytes"].values())})
    print(json.dumps({"partitions":rows,"partition_count":len(rows),
                      "totals":dict(totals),"text_languages":dict(languages),
                      "normalized_bytes":sum(r["normalized_bytes"] for r in rows),
                      "note":"Local manifest inventory, not independent relational validation or backup verification. Counts are source occurrences, not globally unique patents."},indent=2))

if __name__=="__main__":
    main()

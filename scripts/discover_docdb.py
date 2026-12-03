"""Freeze DOCDB August 2026 public delivery metadata and check local archives.

Metadata only: never download archives or delete files.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

BASE = "https://publication-bdds.apps.epo.org/bdds/bdds-bff-service/prod/api/public/products/14"
PATTERN = re.compile(r"docdb_xml_bck_202634_(\d{3})_([A-Z])\.zip")


def manifest(data):
    if data["id"] != 14:
        raise ValueError("Unexpected product")
    delivery, = [d for d in data["deliveries"] if d["deliveryId"] == 3436]
    rows = []
    for item in delivery["items"]:
        name = item["itemName"]
        match = PATTERN.fullmatch(name)
        if not match or not 1 <= int(match[1]) <= 35:
            raise ValueError(f"Unexpected filename: {name}")
        checksum = item["fileChecksum"].lower()
        if not re.fullmatch(r"[a-f0-9]{40}", checksum):
            raise ValueError(f"Unexpected checksum format: {name}")
        iid = item["itemId"]
        if not isinstance(iid, int) or iid <= 0:
            raise ValueError("Invalid item ID")
        rows.append({
            "filename": name,
            "item_id": iid,
            "size_label": item["fileSize"],
            "publisher_checksum": checksum,
            "url": f"{BASE}/delivery/3436/item/{iid}/download",
        })
    if len(rows) != 170 or len({r["filename"] for r in rows}) != 170:
        raise ValueError("Unexpected inventory count or duplicate filenames")
    if len({r["item_id"] for r in rows}) != 170:
        raise ValueError("Duplicate item IDs")
    if {int(PATTERN.fullmatch(r["filename"])[1]) for r in rows} != set(range(1, 36)):
        raise ValueError("Missing archive groups")
    return sorted(rows, key=lambda r: r["filename"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--metadata", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--local-dir", type=Path, required=True)
    args = p.parse_args()
    rows = manifest(json.loads(args.metadata.read_text(encoding="utf-8")))
    result = []
    for row in rows:
        path = args.local_dir / row["filename"]
        if not path.is_file():
            continue
        sha1 = hashlib.sha1(usedforsecurity=False)
        sha256 = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                sha1.update(chunk)
                sha256.update(chunk)
        result.append({
            "filename": path.name, "bytes": path.stat().st_size,
            "sha1": sha1.hexdigest(), "sha256": sha256.hexdigest(),
            "publisher_match": sha1.hexdigest() == row["publisher_checksum"],
        })
    report = {"metadata_url": BASE, "delivery_id": 3436,
              "archive_count": len(rows), "archives": rows, "local_checks": result,
              "checksum_note": "SHA-1 interpretation tested on local files; SHA-256 retained."}
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(json.dumps({"archive_count": len(rows), "local_checks": result}, indent=2))
    if not result or not all(r["publisher_match"] for r in result):
        raise SystemExit("Local checksum verification incomplete or failed")


if __name__ == "__main__":
    main()

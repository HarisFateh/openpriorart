"""Bounded DOCDB acquisition batch; preserve all raw archives and outputs."""
import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

BASE = "https://publication-bdds.apps.epo.org/bdds/bdds-bff-service/prod/api/public/products/14"
PATTERN = re.compile(r"docdb_xml_bck_202634_(\d{3}_[A-Z])\.zip")


def run(*args):
    subprocess.run(args, check=True)


def checksum(path):
    digest = hashlib.sha1(usedforsecurity=False)
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate(dest, archive, expected):
    import pyarrow.parquet as pq
    m = json.loads((dest / "manifest.json").read_text())
    if m["schema_version"] != 2 or m["source"] != archive.name or m["expected"] != expected:
        raise ValueError("Manifest identity mismatch")
    with archive.open("rb") as fh:
        if hashlib.file_digest(fh, "sha256").hexdigest() != m["sha256"]:
            raise ValueError("Archive SHA256 mismatch")
    for table in ("publications", "texts", "citations"):
        path = dest / f"{table}.parquet"
        if path.stat().st_size != m["file_bytes"][path.name]:
            raise ValueError(f"File size mismatch: {path}")
    ids = pq.read_table(dest / "publications.parquet", columns=["record_id"])
    keys = set(ids["record_id"].to_pylist())
    if len(ids) != expected or len(keys) != expected or None in keys:
        raise ValueError("Invalid publication identity counts")
    for table in ("texts", "citations"):
        count = 0
        for batch in pq.ParquetFile(dest / f"{table}.parquet").iter_batches(
            batch_size=100000, columns=["record_id"]
        ):
            values = batch.column(0).to_pylist()
            if any(v not in keys for v in values):
                raise ValueError(f"Orphan row in {table}")
            count += len(values)
        if count != m["counts"].get(table, 0):
            raise ValueError(f"Row count mismatch: {table}")
    del ids, keys

    print(f"Validated {dest.name}: {expected} records", flush=True)


def source_expected(archive, part):
    with zipfile.ZipFile(archive) as z:
        header = z.read(f"Root/DOC/statistics_202634_{part}.csv").decode("utf-8-sig").splitlines()[0].split(",")
    if header[:3] != ["DOCA095", "202634", "DOCDB-202634"]:
        raise ValueError("Unexpected source statistics header")
    expected = int(header[3])
    if expected <= 0:
        raise ValueError("Invalid expected count")
    return expected


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--bucket", required=True)
    p.add_argument("--limit", type=int, default=3)
    p.add_argument("--repair-only", action="store_true", help="Validate and back up existing outputs only")
    args = p.parse_args()
    if not 1 <= args.limit <= 5:
        p.error("Limit must be 1–5 new partitions per batch")
    root = args.root
    raw = root / "data/raw/epo/docdb/backfile/2026-08"
    out = root / "data/processed/docdb_v2/backfile/2026-08"
    inventory = json.loads((root / "manifests/docdb/backfile_2026_08.json").read_text())
    rows = inventory["archives"]
    if inventory["delivery_id"] != 3436 or len(rows) != 170:
        raise ValueError("Unexpected manifest")
    names = set()
    for r in rows:
        name = r["filename"]
        if not PATTERN.fullmatch(name) or name in names:
            raise ValueError("Invalid archive inventory")
        names.add(name)
        if not re.fullmatch(r"[a-f0-9]{40}", r["publisher_checksum"]):
            raise ValueError("Invalid checksum")
        if not isinstance(r["item_id"], int) or r["url"] != (
            f"{BASE}/delivery/3436/item/{r['item_id']}/download"
        ):
            raise ValueError("Invalid download URL")
    done = 0
    for r in sorted(rows, key=lambda x: x["filename"]):
        part = PATTERN.fullmatch(r["filename"])[1]
        dest = out / part
        archive = raw / r["filename"]
        remote = f"{args.bucket}/processed/docdb_v2/backfile/2026-08/{part}"
        if dest.exists():
            m = json.loads((dest / "manifest.json").read_text())
            if m["schema_version"] != 2 or m["source"] != archive.name:
                raise ValueError(f"Unexpected existing output: {dest}")
            if checksum(archive) != r["publisher_checksum"]:
                raise ValueError(f"Publisher checksum mismatch: {archive}")
            validate(dest, archive, source_expected(archive, part))
            # Existing partitions must pass validation before backup.
            run("rclone", "copy", str(dest), remote)
            run("rclone", "check", str(dest), remote, "--one-way", "--download")
            continue
        if args.repair_only:
            continue
        if done >= args.limit:
            break
        if dest.with_name(dest.name + ".partial").exists():
            raise RuntimeError(f"Incomplete output: {dest}")
        # du reflects local project usage, not the shared filesystem capacity.
        usage = int(subprocess.check_output(
            ["du", "-s", "-B1", str(root.parent)], text=True
        ).split()[0])
        if usage > 180 * 1024**3 or shutil.disk_usage(root).free < 20 * 1024**3:
            raise RuntimeError("Storage safety threshold reached")
        if not archive.exists():
            partial = archive.with_suffix(".zip.part")
            run("curl", "--fail", "--location", "--retry", "5", "--retry-delay", "10",
                "--continue-at", "-", "--output", str(partial), r["url"])
            if checksum(partial) != r["publisher_checksum"]:
                raise ValueError(f"Publisher checksum mismatch: {partial}")
            partial.rename(archive)
        if checksum(archive) != r["publisher_checksum"]:
            raise ValueError(f"Publisher checksum mismatch: {archive}")
        run("unzip", "-tq", str(archive))
        with zipfile.ZipFile(archive) as z:
            header = z.read(f"Root/DOC/statistics_202634_{part}.csv").decode("utf-8-sig").splitlines()[0].split(",")
            if header[:3] != ["DOCA095", "202634", "DOCDB-202634"]:
                raise ValueError("Unexpected source statistics header")
            expected = int(header[3])
            if expected <= 0:
                raise ValueError("Invalid expected count")
        run(sys.executable, str(Path(__file__).with_name("normalize_docdb.py")),
            str(archive), "--out", str(dest), "--expected", str(expected))
        validate(dest, archive, expected)
        run("rclone", "copy", str(dest), remote)
        run("rclone", "check", str(dest), remote, "--one-way", "--download")
        done += 1
        print(f"Completed and backed up {part}: {expected} records", flush=True)
    print(f"New partitions completed: {done}", flush=True)


if __name__ == "__main__":
    main()

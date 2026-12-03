"""Process explicitly supplied public EPO weekly ZIP deliveries sequentially.

Run on a suitable compute allocation with network access or use --local-only.
No guessed delivery IDs, no credentials, no raw archive deletion.
Each completed week receives a provenance manifest; incomplete staging is retained.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

REPO = Path(__file__).resolve().parents[1]
NAME = re.compile(r"EPRTBJV(\d{4})0000(\d{3})001001\.zip")
ENDPOINT = re.compile(r"/bdds/bdds-bff-service/prod/api/public/products/32/delivery/\d+/item/\d+/download")


def run(*args, env=None):
    subprocess.run([str(x) for x in args], check=True, env=env)


def digest(path):
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def validate(item):
    filename = item["filename"]
    match = NAME.fullmatch(filename)
    if not match or not 1 <= int(match[2]) <= 53:
        raise ValueError(f"Unsupported weekly filename: {filename}")
    week = f"{match[1]}-W{int(match[2]):02d}"
    url = item.get("url")
    if url:
        u = urlparse(url)
        if (u.scheme != "https" or u.netloc != "publication-bdds.apps.epo.org"
                or u.query or u.fragment or not ENDPOINT.fullmatch(u.path)):
            raise ValueError("Expected public BDDS product 32 download endpoint")
    return week


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--local-only", action="store_true")
    args = p.parse_args()
    items = json.loads(args.manifest.read_text())
    weeks = [validate(item) for item in items]
    if len(weeks) != len(set(weeks)):
        p.error("Duplicate weeks in input manifest")
    rawdir = args.root/"data/raw/epo/fulltext"
    outdir = args.root/"data/processed/epo/weekly"
    rawdir.mkdir(parents=True, exist_ok=True)
    outdir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO/"src") + os.pathsep + env.get("PYTHONPATH","")
    for item, week in zip(items,weeks):
        final = outdir/week
        if final.exists():
            if not (final/"provenance.json").is_file():
                raise RuntimeError(f"Unverified existing output: {final}")
            previous = json.loads((final/"provenance.json").read_text())
            if previous["filename"] != item["filename"] or previous.get("url") != item.get("url"):
                raise RuntimeError(f"Manifest conflict: {week}")
            print(f"Already completed: {week}",flush=True)
            continue
        stage = outdir/(week+".partial")
        if stage.exists():
            raise RuntimeError(f"Inspect incomplete stage before retry: {stage}")
        archive = rawdir/item["filename"]
        started = time.perf_counter()
        if not archive.exists():
            if args.local_only or not item.get("url"):
                raise FileNotFoundError(archive)
            if shutil.disk_usage(rawdir).free < 20*1024**3:
                raise RuntimeError("Less than 20 GiB filesystem free; also check project quota")
            part = archive.with_suffix(".zip.part")
            run("curl","--fail","--location","--retry","5","--retry-delay","10",
                "--continue-at","-","--output",part,item["url"])
            run("unzip","-tq",part)
            part.rename(archive)
        else:
            run("unzip","-tq",archive)
        sha = digest(archive)
        if item.get("sha256") and sha != item["sha256"]:
            raise RuntimeError(f"Checksum mismatch: {archive.name}")
        stage.mkdir()
        parsed = stage/(week+".jsonl.gz")
        run(sys.executable,"-m","openpriorart.cli","parse-week",archive,
            "--out",parsed,env=env)
        stats = json.loads((stage/(week+".stats.json")).read_text())
        if not sum(stats["documents"].values()) or sum(stats["errors"].values()):
            raise RuntimeError(f"Empty or failed parse: {week}; retained for inspection")
        run("gzip","-t",parsed)
        run(sys.executable,REPO/"scripts/normalize_ep.py",parsed,"--out",stage/"parquet")
        normalized = json.loads((stage/"parquet/manifest.json").read_text())
        counts = normalized["counts"]
        if counts["patents"] != sum(stats["documents"].values()):
            raise RuntimeError("Publication count mismatch")
        if counts.get("parser_errors",0) or counts.get("missing_identity",0):
            raise RuntimeError("Normalization reported rejected records")
        report = {"week":week,"filename":archive.name,"url":item.get("url"),
                  "raw_sha256":sha,"raw_bytes":archive.stat().st_size,
                  "parsed_sha256":digest(parsed),"counts":counts,
                  "file_bytes":normalized["file_bytes"],
                  "seconds":time.perf_counter()-started}
        (stage/"provenance.json").write_text(json.dumps(report,indent=2)+"\n")
        stage.rename(final)
        print(json.dumps(report,indent=2),flush=True)


if __name__ == "__main__":
    main()

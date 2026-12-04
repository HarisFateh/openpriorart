"""Back up local DOCDB raw archives to private Allas, verifying publisher SHA1 and downloaded remote bytes. Never delete."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--bucket",required=True)
    a = p.parse_args()
    inventory = json.loads((a.root/"manifests/docdb/backfile_2026_08.json").read_text())
    raw = a.root/"data/raw/epo/docdb/backfile/2026-08"
    remote = a.bucket.rstrip("/")+"/raw/epo/docdb/backfile/2026-08"
    verified = []
    for row in inventory["archives"]:
        name = row["filename"]
        if Path(name).name != name or not name.endswith(".zip"):
            raise ValueError("Invalid archive filename")
        path = raw/name
        if not path.is_file():
            continue
        with path.open("rb") as fh:
            sha = hashlib.file_digest(fh,lambda:hashlib.sha1(usedforsecurity=False)).hexdigest()
        if sha != row["publisher_checksum"]:
            raise ValueError(f"Publisher SHA1 mismatch: {name}")
        subprocess.run(["rclone","copyto",str(path),remote+"/"+name,"--immutable"],check=True)
        subprocess.run(["rclone","check",str(raw),remote,"--include","/"+name,
                        "--one-way","--download"],check=True)
        verified.append({"file":name,"bytes":path.stat().st_size,"publisher_sha1":sha})
    if not verified:
        raise ValueError("No archives verified")
    print(json.dumps({"verified_archives":len(verified),"bytes":sum(r["bytes"] for r in verified),
                      "archives":verified,"note":"Remote content check passed; no restore-to-local test or deletion performed."},indent=2))
if __name__=="__main__":
    main()

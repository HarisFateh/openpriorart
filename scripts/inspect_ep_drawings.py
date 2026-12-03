"""Inventory drawing candidates in an EP weekly ZIP without extracting files."""
import argparse
import collections
import io
import json
import pathlib
import zipfile


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=pathlib.Path)
    p.add_argument("--limit", type=int, default=12)
    args = p.parse_args()
    if not 1 <= args.limit <= 50:
        p.error("Limit must be 1–50")
    extensions = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".gif", ".svg", ".pdf", ".bmp"}
    counts = collections.Counter()
    examples = []
    with zipfile.ZipFile(args.archive) as z:
        members = [i for i in z.infolist() if i.filename.lower().endswith(".zip")]
        sample = members[:args.limit]
        for member in sample:
            if member.file_size > 128 * 1024**2:
                examples.append({"outer": member.filename, "skipped": "size limit"})
                continue
            with zipfile.ZipFile(io.BytesIO(z.read(member))) as inner:
                for i in inner.infolist():
                    ext = pathlib.PurePosixPath(i.filename).suffix.lower()
                    if ext in extensions:
                        counts[ext] += 1
                        if len(examples) < 30:
                            examples.append({"outer": member.filename, "inner": i.filename,
                                             "bytes": i.file_size})
        print(json.dumps({"archive": args.archive.name, "nested_zip_count": len(members),
                          "sampled_nested_zips": len(sample), "candidate_counts": dict(counts),
                          "examples": examples,
                          "note": "File-extension inventory only; not verified patent figures."}, indent=2))


if __name__ == "__main__":
    main()

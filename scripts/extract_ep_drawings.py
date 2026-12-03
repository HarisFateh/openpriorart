"""Extract a bounded pilot of XML-linked EP drawing images with provenance."""
import argparse
import collections
import hashlib
import io
import json
import re
import warnings
import zipfile
from pathlib import Path, PurePosixPath

from lxml import etree
from PIL import Image, ImageOps

def local(node):
    return etree.QName(node).localname if isinstance(node.tag, str) else ""

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--limit", type=int, default=200)
    p.add_argument("--offset", type=int, default=0)
    a = p.parse_args()
    if a.offset < 0:
        p.error("Offset must be nonnegative")
    if not 1 <= a.limit <= 1000:
        p.error("Limit must be 1–1000 nested archives")
    if a.out.exists():
        p.error("Output exists")
    stage = a.out.with_name(a.out.name + ".partial")
    stage.mkdir(parents=True, exist_ok=False)
    (stage / "images").mkdir()
    with a.archive.open("rb") as fh:
        archive_sha = hashlib.file_digest(fh, "sha256").hexdigest()
    counts = collections.Counter()
    pubs = set()
    rows = []
    errors = []
    Image.MAX_IMAGE_PIXELS = 40_000_000
    warnings.simplefilter("error", Image.DecompressionBombWarning)
    with zipfile.ZipFile(a.archive) as z:
        members = [x for x in z.infolist() if x.filename.startswith("DOC/") and x.filename.lower().endswith(".zip")]
        for outer in members[a.offset:a.offset+a.limit]:
            counts["sampled_archives"] += 1
            if outer.file_size > 128*1024**2:
                counts["skipped_large_archives"] += 1
                continue
            with zipfile.ZipFile(io.BytesIO(z.read(outer))) as inner:
                names = collections.defaultdict(list)
                for x in inner.infolist():
                    names[PurePosixPath(x.filename).name].append(x)
                for x in inner.infolist():
                    if not x.filename.lower().endswith(".xml") or x.file_size > 32*1024**2:
                        continue
                    try:
                        root = etree.fromstring(inner.read(x), etree.XMLParser(
                            resolve_entities=False, no_network=True, load_dtd=False))
                    except etree.XMLSyntaxError as exc:
                        counts["xml_errors"] += 1
                        if len(errors)<20:
                            errors.append({"outer":outer.filename,"xml":x.filename,"error":str(exc)})
                        continue
                    if local(root) != "ep-patent-document":
                        continue
                    pid = "".join(root.get(k,"") for k in ("country","doc-number","kind"))
                    if not re.fullmatch(r"EP[0-9]+[A-Z][0-9]?", pid):
                        counts["invalid_publication"] += 1
                        continue
                    counts["patent_xml"] += 1
                    for ordinal, node in enumerate(root.iter()):
                        if local(node) != "img":
                            continue
                        ancestors = list(node.iterancestors())
                        if not ancestors or local(ancestors[0]) != "figure" or not any(local(n)=="drawings" for n in ancestors):
                            continue
                        counts["drawing_references"] += 1
                        ref = node.get("file","")
                        matches = names.get(PurePosixPath(ref).name, [])
                        if len(matches) != 1 or matches[0].file_size > 32*1024**2:
                            counts["missing_ambiguous_or_large"] += 1
                            continue
                        member = matches[0]
                        if PurePosixPath(member.filename).suffix.lower() not in {".tif",".tiff",".png",".jpg",".jpeg",".gif"}:
                            counts["unsupported_format"] += 1
                            continue
                        try:
                            raw = inner.read(member)
                            with Image.open(io.BytesIO(raw)) as im:
                                if getattr(im,"n_frames",1) != 1:
                                    counts["multipage_skipped"] += 1
                                    continue
                                image = ImageOps.exif_transpose(im).convert("RGBA")
                                width,height = image.size
                                canvas = Image.new("RGBA",image.size,"white")
                                canvas.alpha_composite(image)
                                canvas = canvas.convert("RGB")
                                canvas.thumbnail((1600,1600),Image.Resampling.LANCZOS)
                                rid = hashlib.sha256(json.dumps([archive_sha,outer.filename,x.filename,ordinal,member.filename],separators=(",",":")).encode()).hexdigest()
                                filename = "images/"+rid+".png"
                                canvas.save(stage/filename)
                                png_sha = hashlib.sha256((stage/filename).read_bytes()).hexdigest()
                        except (OSError,ValueError,Image.DecompressionBombError,Image.DecompressionBombWarning) as exc:
                            counts["image_errors"] += 1
                            if len(errors)<20:
                                errors.append({"outer":outer.filename,"member":member.filename,"error":str(exc)})
                            continue
                        rows.append({"drawing_id":rid,"publication_id":pid,
                                     "publication_date":root.get("date-publ"),
                                     "xml_id":root.get("id"),"outer_member":outer.filename,
                                     "xml_member":x.filename,"xml_ordinal":ordinal,
                                     "figure_attributes":dict(ancestors[0].attrib),
                                     "image_member":member.filename,"source_sha256":hashlib.sha256(raw).hexdigest(),
                                     "png_sha256":png_sha,"path":filename,"original_size":[width,height],
                                     "normalized_size":list(canvas.size)})
                        pubs.add(pid)
    if not rows:
        raise RuntimeError("No drawing images extracted")
    if len({r["drawing_id"] for r in rows}) != len(rows):
        raise RuntimeError("Duplicate drawing identity")
    with (stage/"drawings.jsonl").open("w") as fh:
        for row in rows:
            fh.write(json.dumps(row,ensure_ascii=False)+"\n")
    report={"archive":a.archive.name,"archive_sha256":archive_sha,"nested_archives":len(members),
            "offset":a.offset,"limit":a.limit,"counts":dict(counts),"extracted_drawings":len(rows),"distinct_publications":len(pubs),
            "distinct_source_image_hashes":len({r["source_sha256"] for r in rows}),
            "png_bytes":sum((stage/r["path"]).stat().st_size for r in rows),
            "examples":rows[:3],"errors_sample":errors,
            "note":"Bounded ordered archive sample, not representative. Only XML drawing figure references; single-page images. Publication-text joins and visual relevance not yet validated."}
    (stage/"manifest.json").write_text(json.dumps(report,indent=2)+"\n")
    stage.rename(a.out)
    print(json.dumps(report,indent=2))

if __name__=="__main__":
    main()

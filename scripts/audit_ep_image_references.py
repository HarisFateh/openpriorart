"""Read-only XML/image reference audit for a bounded EP weekly archive sample."""
import argparse
import collections
import io
import json
from pathlib import PurePosixPath
import zipfile

from lxml import etree


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive")
    p.add_argument("--limit", type=int, default=30)
    a = p.parse_args()
    if not 1 <= a.limit <= 100:
        p.error("Limit must be 1–100")
    counts = collections.Counter()
    examples = []
    skipped = 0
    with zipfile.ZipFile(a.archive) as z:
        members = [i for i in z.infolist() if i.filename.startswith("DOC/") and i.filename.lower().endswith(".zip")]
        for outer in members[:a.limit]:
            if outer.file_size > 128 * 1024**2:
                skipped += 1
                continue
            with zipfile.ZipFile(io.BytesIO(z.read(outer))) as inner:
                images = collections.defaultdict(list)
                for item in inner.infolist():
                    name = PurePosixPath(item.filename).name
                    if PurePosixPath(name).suffix.lower() in {".tif",".tiff",".png",".jpg",".jpeg",".gif"}:
                        images[name].append(item.filename)
                for item in inner.infolist():
                    if not item.filename.lower().endswith(".xml") or item.file_size > 32*1024**2:
                        continue
                    parser = etree.XMLParser(resolve_entities=False, no_network=True, load_dtd=False)
                    try:
                        root = etree.fromstring(inner.read(item), parser)
                    except etree.XMLSyntaxError:
                        counts["xml_parse_error"] += 1
                        continue
                    if etree.QName(root).localname != "ep-patent-document":
                        continue
                    counts["patent_xml"] += 1
                    for node in root.iter():
                        if not isinstance(node.tag, str):
                            continue
                        for attr, value in node.attrib.items():
                            name = PurePosixPath(value).name
                            if name not in images:
                                continue
                            context = [etree.QName(n).localname for n in node.iterancestors() if isinstance(n.tag,str)]
                            tag = etree.QName(node).localname
                            counts["references"] += 1
                            counts["context:" + "/".join(reversed(context[:4])) + "/" + tag] += 1
                            if len(examples) < 50:
                                examples.append({"outer":outer.filename,"xml":item.filename,
                                                 "root_attributes":dict(root.attrib),
                                                 "tag":tag,"attribute":attr,"value":value,
                                                 "ancestors":context,"matched_members":images[name]})
    print(json.dumps({"archive":a.archive,"sampled":min(a.limit,len(members)),
                      "skipped_large":skipped,"counts":dict(counts),"examples":examples,
                      "note":"Reference audit only; figure identity and publication linkage require review."},indent=2))


if __name__ == "__main__":
    main()

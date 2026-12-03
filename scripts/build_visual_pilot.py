"""Build direct visual index; evaluate transformed-image recovery and publication joins."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import faiss
import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image, ImageOps
from transformers import AutoImageProcessor, AutoModel

MODEL = "facebook/dinov2-base"
REV = "f9e44c814b77203eaa57a6bdbbd535f21ede1415"

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--publications", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--test-limit", type=int, default=200)
    a = p.parse_args()
    if a.test_limit < 1:
        p.error("Test limit must be positive")
    if a.out.exists():
        p.error("Output exists")
    stage = a.out.with_name(a.out.name+".partial")
    stage.mkdir(parents=True, exist_ok=False)
    rows = [json.loads(x) for x in (a.data/"drawings.jsonl").read_text().splitlines()]
    manifest = json.loads((a.data/"manifest.json").read_text())
    if len(rows) != manifest["extracted_drawings"] or len({r["drawing_id"] for r in rows}) != len(rows):
        raise ValueError("Drawing manifest mismatch")
    pubs = set(pq.read_table(a.publications, columns=["publication_id"]).column(0).to_pylist())
    missing = sorted({r["publication_id"] for r in rows} - pubs)
    if missing:
        raise ValueError(f"Unmatched publication IDs: {missing}")
    def read_image(r):
        path = a.data/r["path"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != r["png_sha256"]:
            raise ValueError(f"Image hash mismatch: {path}")
        with Image.open(path) as im:
            return im.convert("RGB")
    processor = AutoImageProcessor.from_pretrained(MODEL, revision=REV, local_files_only=True)
    model = AutoModel.from_pretrained(MODEL, revision=REV, local_files_only=True,
                                      use_safetensors=True).to("cuda").eval()
    def embed(imgs):
        vectors = []
        for i in range(0,len(imgs),16):
            # White square padding avoids center-crop loss of drawing edges.
            batch = [ImageOps.pad(im,(224,224),color="white") for im in imgs[i:i+16]]
            inputs = processor(images=batch,return_tensors="pt",do_resize=False,
                               do_center_crop=False).to("cuda")
            with torch.inference_mode():
                h = model(**inputs).last_hidden_state[:,0].float()
                vectors.append(torch.nn.functional.normalize(h,dim=1).cpu().numpy())
        v = np.ascontiguousarray(np.concatenate(vectors),dtype=np.float32)
        if not np.isfinite(v).all() or not np.allclose(np.linalg.norm(v,axis=1),1,atol=1e-4):
            raise ValueError("Invalid image embeddings")
        return v
    torch.cuda.synchronize()
    start = time.perf_counter()
    chunks = []
    for i in range(0,len(rows),16):
        chunks.append(embed([read_image(r) for r in rows[i:i+16]]))
    v = np.ascontiguousarray(np.concatenate(chunks),dtype=np.float32)
    torch.cuda.synchronize()
    seconds = time.perf_counter()-start
    ix = faiss.IndexFlatIP(v.shape[1])
    ix.add(v)
    selected = np.random.default_rng(42).choice(len(rows), min(a.test_limit,len(rows)), replace=False)
    images = [read_image(rows[int(i)]) for i in selected]
    tests = {}
    for name, transformed in [
        ("resize_half",[im.resize((max(1,im.width//2),max(1,im.height//2))) for im in images]),
        ("rotation_10",[im.rotate(10,expand=True,fillcolor="white") for im in images]),
    ]:
        scores, hits = ix.search(embed(transformed), min(5,len(rows)))
        tests[name] = {"hit_at_1":float(np.mean(hits[:,0]==selected)),
                       "hit_at_5":float(np.mean(np.any(hits==selected[:,None],axis=1)))}
    scores,hits = ix.search(v[:5],min(6,len(rows)))
    examples = []
    for i in range(min(5,len(rows))):
        neighbors = [{"drawing_id":rows[j]["drawing_id"],"publication_id":rows[j]["publication_id"],
                      "score":float(s)} for j,s in zip(hits[i],scores[i]) if j>=0 and j!=i][:5]
        examples.append({"drawing_id":rows[i]["drawing_id"],"publication_id":rows[i]["publication_id"],
                         "neighbors":neighbors})
    faiss.write_index(ix,str(stage/"drawings.faiss"))
    (stage/"drawings.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
    report = {"model":MODEL,"revision":REV,"vectors":ix.ntotal,"dimensions":ix.d,
              "publication_join":"passed","distinct_publications":len({r["publication_id"] for r in rows}),
              "index_embedding_seconds":seconds,"test_images":len(selected),"image_transform_tests":tests,"examples":examples,
              "note":"Transformed copies of indexed images test instance recovery only; no independent relevance or family-level evaluation."}
    (stage/"manifest.json").write_text(json.dumps(report,indent=2)+"\n")
    stage.rename(a.out)
    print(json.dumps(report,indent=2))

if __name__=="__main__":
    main()

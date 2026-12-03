"""Search a trusted local DINOv2 drawing index using an authorized image."""
import argparse
import json
from pathlib import Path
import time

import faiss
import numpy as np
import torch
from PIL import Image, ImageOps
from transformers import AutoImageProcessor, AutoModel
from build_visual_pilot import MODEL, REV

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index",type=Path,required=True)
    p.add_argument("--image",type=Path,required=True)
    p.add_argument("--top-k",type=int,default=5)
    p.add_argument("--exclude-publication")
    a = p.parse_args()
    if not 1 <= a.top_k <= 100:
        p.error("Invalid top-k")
    m = json.loads((a.index/"manifest.json").read_text())
    if (m["model"],m["revision"]) != (MODEL,REV):
        raise ValueError("Encoder mismatch")
    rows = [json.loads(x) for x in (a.index/"drawings.jsonl").read_text().splitlines()]
    ix = faiss.read_index(str(a.index/"drawings.faiss"))
    if ix.ntotal != len(rows) or ix.ntotal != m["vectors"] or ix.d != m["dimensions"]:
        raise ValueError("Index mapping mismatch")
    processor = AutoImageProcessor.from_pretrained(MODEL,revision=REV,local_files_only=True)
    model = AutoModel.from_pretrained(MODEL,revision=REV,local_files_only=True,use_safetensors=True).to("cuda").eval()
    with Image.open(a.image) as im:
        image = ImageOps.pad(ImageOps.exif_transpose(im).convert("RGB"),(224,224),color="white")
    inputs = processor(images=[image],return_tensors="pt",do_resize=False,do_center_crop=False).to("cuda")
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.inference_mode():
        h = model(**inputs).last_hidden_state[:,0].float()
        q = np.ascontiguousarray(torch.nn.functional.normalize(h,dim=1).cpu().numpy(),dtype=np.float32)
    elapsed = time.perf_counter()-start
    if not np.isfinite(q).all():
        raise ValueError("Nonfinite query embedding")
    t = time.perf_counter()
    scores, ids = ix.search(q,ix.ntotal)
    search_seconds = time.perf_counter()-t
    seen = set()
    hits = []
    for score,i in zip(scores[0],ids[0]):
        if i < 0:
            continue
        r = rows[int(i)]
        pid = r["publication_id"]
        if pid == a.exclude_publication or pid in seen:
            continue
        seen.add(pid)
        hits.append({"publication_id":pid,"drawing_id":r["drawing_id"],"path":r["path"],
                     "figure_attributes":r["figure_attributes"],"cosine":float(score)})
        if len(hits) == a.top_k:
            break
    print(json.dumps({"vectors":ix.ntotal,"excluded_publication":a.exclude_publication,
                      "encoding_seconds":elapsed,"search_seconds":search_seconds,"hits":hits,
                      "note":"Grouped by publication, not family; visual similarity is not judged relevance."},indent=2))

if __name__=="__main__":
    main()

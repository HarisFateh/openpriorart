"""First local EPO semantic retrieval prototype.

Build on GPU; search on CPU or GPU. English technical-text views only.
Title-only records are not indexed. No legal prior-art or family assessment.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

MODEL = "mpi-inno-comp/paecter"
REV = "8fee86cd06a47589b0e57428c48d03261fdcc0cc"
VIEWS = {"abstract": ["title", "abstract"], "claims": ["title", "claims_text"],
         "combined": ["title", "abstract", "claims_text"]}


def load(device):
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REV, local_files_only=True)
    model = AutoModel.from_pretrained(MODEL, revision=REV, local_files_only=True).to(device).eval()
    return tokenizer, model


def encode(texts, tokenizer, model, device, batch):
    result = []
    for i in range(0, len(texts), batch):
        inputs = tokenizer(texts[i:i+batch], padding=True, truncation=True,
                           max_length=512, return_tensors="pt").to(device)
        with torch.inference_mode():
            hidden = model(**inputs).last_hidden_state
            mask = inputs.attention_mask.unsqueeze(-1)
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
            result.append(torch.nn.functional.normalize(pooled, dim=1).float().cpu().numpy())
    vectors = np.ascontiguousarray(np.concatenate(result), dtype=np.float32)
    if not np.isfinite(vectors).all():
        raise ValueError("Nonfinite embeddings")
    return vectors


def build(args):
    if args.batch_size < 1:
        raise ValueError("batch size must be positive")
    if args.out.exists():
        raise ValueError("Output exists; choose a fresh directory")
    temp = args.out.with_name(args.out.name + ".partial")
    temp.mkdir(parents=True, exist_ok=False)
    frame = pd.read_parquet(args.data / "texts.parquet",
                            columns=["publication_id","language","title","abstract","claims_text"])
    frame = frame.fillna("")
    frame = frame[frame.language == "en"].copy()
    if frame.publication_id.duplicated().any():
        raise ValueError("Duplicate English publication IDs")
    frame = frame.sort_values("publication_id")
    for field in ("title","abstract","claims_text"):
        frame[field] = frame[field].str.strip()
    audit = {field:int(frame[field].ne("").sum()) for field in ("title","abstract","claims_text")}
    tokenizer, model = load(args.device)
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    with open(args.data/"texts.parquet","rb") as fh:
        digest = hashlib.file_digest(fh,"sha256").hexdigest()
    manifest = {"model":MODEL,"revision":REV,"max_length":512,"pooling":"mean",
                "language":"en","batch_size":args.batch_size,"device":args.device,
                "source":args.data.name,"source_text_sha256":digest,
                "english_rows":len(frame),"nonempty_fields":audit,"views":{}}
    for view, fields in VIEWS.items():
        subset = frame[frame[fields[1:]].ne("").any(axis=1)]
        if subset.empty:
            raise ValueError(f"No technical text for {view}")
        start = time.perf_counter()
        vectors = encode(subset[fields].agg(" ".join,axis=1).tolist(),
                         tokenizer,model,args.device,args.batch_size)
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        faiss.write_index(index,str(temp/(view+".faiss")))
        (temp/(view+"_ids.json")).write_text(json.dumps(subset.publication_id.tolist()))
        manifest["views"][view] = {"documents":len(subset),"dimensions":vectors.shape[1],
                                  "seconds":time.perf_counter()-start}
        print(view,manifest["views"][view],flush=True)
    frame[["publication_id","title","abstract"]].to_parquet(temp/"display.parquet",index=False)
    manifest["peak_gpu_memory_gib"] = (torch.cuda.max_memory_allocated()/1024**3
                                       if args.device=="cuda" else None)
    (temp/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    temp.rename(args.out)
    print(json.dumps(manifest,indent=2))


class SearchEngine:
    """Load model and trusted local indexes once; reuse for subsequent queries."""

    def __init__(self, path, device="cpu"):
        self.device = device
        self.manifest = json.loads((path/"manifest.json").read_text())
        if self.manifest["revision"] != REV:
            raise ValueError("Model revision mismatch")
        self.tokenizer, self.model = load(device)
        self.indexes = {}
        for view in VIEWS:
            index = faiss.read_index(str(path/(view+".faiss")))
            ids = json.loads((path/(view+"_ids.json")).read_text())
            if len(ids) != index.ntotal or len(set(ids)) != len(ids):
                raise ValueError("Index/ID mismatch")
            self.indexes[view] = (index, ids)
        self.display = pd.read_parquet(path/"display.parquet").set_index("publication_id")

    def search(self, query, top_k=10, mode="multi"):
        if not query.strip() or len(query) > 16000:
            raise ValueError("Query must contain 1–16000 characters")
        if not 1 <= top_k <= 100:
            raise ValueError("top-k must be between 1 and 100")
        if mode not in ("multi", *VIEWS):
            raise ValueError("Unknown search mode")
        start = time.perf_counter()
        q = encode([query],self.tokenizer,self.model,self.device,1)
        scores, evidence = {}, {}
        for view in (VIEWS if mode=="multi" else [mode]):
            index, ids = self.indexes[view]
            distances, indices = index.search(q,min(index.ntotal,max(100,top_k)))
            for rank,(score,i) in enumerate(zip(distances[0],indices[0]),1):
                if i < 0:
                    continue
                pid = ids[int(i)]
                scores[pid] = scores.get(pid,0.)+1/(60+rank)
                evidence.setdefault(pid,{})[view] = {"rank":rank,"cosine":float(score)}
        results = []
        for pid in sorted(scores,key=lambda p:(-scores[p],p))[:top_k]:
            row = self.display.loc[pid]
            results.append({"publication_id":pid,"title":row.title,
                            "abstract_excerpt":row.abstract[:350],
                            "rrf_score":scores[pid],"views":evidence[pid]})
        return {"query":query,"mode":mode,"results":results,
                "elapsed_seconds":time.perf_counter()-start,
                "note":"Exploratory English semantic search, not novelty or legal assessment."}


def search(args):
    engine = SearchEngine(args.index,args.device)
    print(json.dumps(engine.search(args.query,args.top_k,args.mode),
                     indent=2,ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command",required=True)
    p = sub.add_parser("build")
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--batch-size",type=int,default=32)
    p.add_argument("--device",choices=["cuda","cpu"],default="cuda")
    p.set_defaults(func=build)
    p = sub.add_parser("search")
    p.add_argument("--index",type=Path,required=True)
    p.add_argument("--query",required=True)
    p.add_argument("--top-k",type=int,default=10)
    p.add_argument("--device",choices=["cuda","cpu"],default="cpu")
    p.add_argument("--mode",choices=["multi",*VIEWS],default="multi")
    p.set_defaults(func=search)
    args = parser.parse_args()
    args.func(args)


if __name__=="__main__":
    main()

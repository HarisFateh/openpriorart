"""Search compatible exact DOCDB shards, grouping across shards by family."""
import argparse
import json
import time
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
import torch
from search_ep import MODEL, REV, load, encode


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index", type=Path, action="append", required=True)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--query", action="append", required=True)
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--threads", type=int, default=8)
    a = p.parse_args()
    if not 1 <= a.top_k <= 100 or a.threads < 1:
        p.error("Invalid top-k or threads")
    faiss.omp_set_num_threads(a.threads)
    torch.set_num_threads(a.threads)
    shards = []
    used_parts = set()
    rng = np.random.default_rng(42)
    for path in a.index:
        m = json.loads((path/"manifest.json").read_text())
        if (m["model"],m["revision"],m["pooling"],m["max_length"],m["dimensions"]) != (
            MODEL,REV,"float32_mean_l2",512,1024):
            raise ValueError(f"Incompatible encoder: {path}")
        ix = faiss.read_index(str(path/"abstracts.faiss"))
        if not isinstance(ix,faiss.IndexFlatIP):
            raise ValueError("Exact inner-product indexes required")
        df = pd.read_parquet(path/"abstracts.parquet")
        if ix.ntotal != len(df) or ix.ntotal != m["vectors"] or ix.d != 1024:
            raise ValueError(f"Mapping mismatch: {path}")
        sample = ix.reconstruct_batch(rng.choice(ix.ntotal,min(1024,ix.ntotal),replace=False).astype("int64"))
        if not np.isfinite(sample).all() or not np.allclose(np.linalg.norm(sample,axis=1),1,atol=1e-4):
            raise ValueError(f"Invalid vectors: {path}")
        for part in m["parts"]:
            name = part["partition"]
            if name in used_parts:
                raise ValueError(f"Overlapping source partition: {name}")
            used_parts.add(name)
            source = a.data_root/name
            sm = json.loads((source/"manifest.json").read_text())
            if sm["sha256"] != part["archive_sha256"]:
                raise ValueError("Source archive mismatch")
        if set(df.partition) != {part["partition"] for part in m["parts"] if part["english_abstract_rows"] > 0}:
            raise ValueError("Partition mapping mismatch")
        shards.append((path,ix,df))
    # Resolve metadata once per source partition; keep one family per record.
    families = {}
    for name in sorted(used_parts):
        source = a.data_root/name
        wanted = set()
        for _,_,df in shards:
            wanted.update(df.loc[df.partition == name,"record_id"])
        meta = pd.read_parquet(source/"publications.parquet",columns=["record_id","family_id","publication_date"])
        sub = meta[meta.record_id.isin(wanted)]
        if sub.record_id.duplicated().any() or set(sub.record_id) != wanted:
            raise ValueError(f"Metadata join failed: {name}")
        for rid,family,date in sub.itertuples(index=False,name=None):
            families[rid] = (str(family) if pd.notna(family) and str(family).strip() not in ("","0") else None,
                             str(date) if pd.notna(date) else None)
    tok,model = load("cpu")
    warm = encode(["Patent retrieval warm-up"],tok,model,"cpu",1)
    for _,ix,_ in shards:
        ix.search(warm,10)
    results = []
    for query in a.query:
        t = time.perf_counter()
        q = encode([query],tok,model,"cpu",1)
        encoded = time.perf_counter()
        depth = 1000
        # Expand candidate depth until sufficient distinct results and no unseen
        # candidate can outrank the last returned result (ties also expanded).
        while True:
            candidates = []
            bounds = []
            for shard_no,(path,ix,df) in enumerate(shards):
                k = min(depth,ix.ntotal)
                scores,ids = ix.search(q,k)
                candidates.extend((float(s),shard_no,int(i)) for s,i in zip(scores[0],ids[0]) if i>=0)
                if k < ix.ntotal:
                    bounds.append(float(scores[0,-1]))
            candidates.sort(key=lambda x:(-x[0],x[1],x[2]))
            seen = set()
            hits = []
            for score,shard_no,i in candidates:
                path,_,df = shards[shard_no]
                r = df.iloc[i]
                family,date = families[r.record_id]
                key = ("family",family) if family else ("publication",r.publication_id)
                if key in seen:
                    continue
                seen.add(key)
                hits.append({"publication_id":r.publication_id,"record_id":r.record_id,
                             "family_id":family,"publication_date":date,"partition":r.partition,
                             "shard":path.name,"score":score,"abstract":r.text[:600]})
                if len(hits)==a.top_k:
                    break
            if not bounds or (len(hits)==a.top_k and hits[-1]["score"]>max(bounds)):
                complete = True
                break
            if depth>=16000:
                complete = False
                break
            depth *= 2
        results.append({"query":query,"encoding_seconds":encoded-t,
                        "search_and_group_seconds":time.perf_counter()-encoded,
                        "candidate_depth_per_shard":depth,"top_k_complete":complete,"hits":hits})
    print(json.dumps({"vectors":sum(ix.ntotal for _,ix,_ in shards),
                      "shards":[{"name":p.name,"vectors":ix.ntotal} for p,ix,_ in shards],
                      "results":results,"note":"Exact cosine merging with bounded adaptive candidate depth; missing family IDs fall back to publication grouping. No legal relevance assessment."},indent=2))


if __name__=="__main__":
    main()

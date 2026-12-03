"""Experimental feature-to-claim retrieval, with one result per publication.

Explicit user-supplied features. Exact maximum passage similarity for every
feature in each publication. No calibrated disclosure or novelty judgments.
"""
import argparse
import json
import time
from pathlib import Path

import faiss
import numpy as np
import pandas as pd

from search_ep import REV, encode, load


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index",type=Path,required=True)
    p.add_argument("--feature",action="append",required=True)
    p.add_argument("--top-k",type=int,default=5)
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    args=p.parse_args()
    features=[f.strip() for f in args.feature]
    if not 2<=len(features)<=20 or any(not f or len(f)>2000 for f in features):
        p.error("Supply 2–20 nonempty features, maximum 2000 characters each")
    if len(set(features))!=len(features) or not 1<=args.top_k<=100:
        p.error("Features must be unique; top-k must be 1–100")
    meta=json.loads((args.index/"manifest.json").read_text())
    if meta["revision"]!=REV:
        raise ValueError("Model revision mismatch")
    index=faiss.read_index(str(args.index/"claims.faiss"))
    rows=pd.read_parquet(args.index/"passages.parquet")
    if len(rows)!=index.ntotal or index.ntotal==0:
        raise ValueError("Passage/index count mismatch")
    if rows.publication_id.isna().any():
        raise ValueError("Missing publication identity")
    tokenizer,model=load(args.device)
    started=time.perf_counter()
    q=encode(features,tokenizer,model,args.device,16)
    # Exact complete ranking for each feature. Intended for the current small
    # weekly index only; later use candidate generation and restricted scoring.
    distances,indices=index.search(q,index.ntotal)
    pubids=rows.publication_id.to_numpy()
    best={}
    for f,(scores,ids) in enumerate(zip(distances,indices)):
        for score,i in zip(scores,ids):
            if i<0:
                continue
            pid=pubids[i]
            matches=best.setdefault(pid,{})
            if f not in matches:
                matches[f]=(float(score),int(i))
    ranked=[]
    for pid,matches in best.items():
        if len(matches)!=len(features):
            raise RuntimeError("Incomplete feature scoring")
        sims=[matches[f][0] for f in range(len(features))]
        mean=float(np.mean(sims))
        weakest=min(sims)
        # Untuned baseline: reward overall similarity and weakest feature.
        score=0.5*mean+0.5*weakest
        ranked.append((score,pid,mean,weakest))
    ranked.sort(key=lambda x:(-x[0],x[1]))
    result=[]
    for score,pid,mean,weakest in ranked[:args.top_k]:
        evidence=[]
        for f,feature in enumerate(features):
            similarity,i=best[pid][f]
            row=rows.iloc[i]
            evidence.append({"feature":feature,"cosine":similarity,
                "claim_number":None if pd.isna(row.claim_number) else int(row.claim_number),
                "token_start":int(row.token_start),"token_end":int(row.token_end),
                "passage":row.text})
        result.append({"publication_id":pid,"ranking_score":score,
                       "mean_similarity":mean,"minimum_similarity":weakest,
                       "evidence":evidence})
    print(json.dumps({"features":features,"publications_scored":len(best),
        "passages_scored_per_feature":index.ntotal,
        "elapsed_seconds":time.perf_counter()-started,"results":result,
        "note":"Uncalibrated similarity heuristic; independent feature matches may be in different claims. Not proof of disclosure, feature coverage, or novelty."},
        indent=2,ensure_ascii=False))


if __name__=="__main__":
    main()

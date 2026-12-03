"""Retrieve evidence passages from the experimental claim index."""
import argparse
import json
from pathlib import Path

import faiss
import pandas as pd

from search_ep import REV, encode, load


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index",type=Path,required=True)
    p.add_argument("--query",required=True)
    p.add_argument("--top-k",type=int,default=10)
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    args = p.parse_args()
    if not args.query.strip() or not 1 <= args.top_k <= 100:
        p.error("Nonempty query and top-k 1–100 required")
    meta=json.loads((args.index/"manifest.json").read_text())
    if meta["revision"]!=REV:
        raise ValueError("Model revision mismatch")
    index=faiss.read_index(str(args.index/"claims.faiss"))
    passages=pd.read_parquet(args.index/"passages.parquet")
    if len(passages)!=index.ntotal:
        raise ValueError("Passage/index mismatch")
    tokenizer,model=load(args.device)
    q=encode([args.query],tokenizer,model,args.device,1)
    scores,ids=index.search(q,min(args.top_k,index.ntotal))
    results=[]
    for score,i in zip(scores[0],ids[0]):
        if i<0:
            continue
        row=passages.iloc[int(i)]
        results.append({"publication_id":row.publication_id,
                        "claim_number":None if pd.isna(row.claim_number) else int(row.claim_number),
                        "token_start":int(row.token_start),"token_end":int(row.token_end),
                        "cosine":float(score),"passage":row.text})
    print(json.dumps({"query":args.query,"results":results,
                      "note":"Retrieved claim text, not a finding of feature coverage or legal relevance."},
                     indent=2,ensure_ascii=False))


if __name__=="__main__":
    main()

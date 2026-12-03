"""Cross-encoder reranking pilot on fixed, seeded DAPFAM query sample."""
import argparse
import json
import os
import time
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from evaluate import evaluate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--paecter-depth", type=int, default=500)
    parser.add_argument("--bge-depth", type=int, default=100)
    parser.add_argument("--bm25-depth", type=int, default=100)
    parser.add_argument("--snapshot", required=True)
    args = parser.parse_args()
    if args.limit < 0 or args.batch_size < 1:
        parser.error("limit must be nonnegative and batch size positive")
    depths = (args.paecter_depth, args.bge_depth, args.bm25_depth)
    if any(d < 0 or d > 1000 for d in depths) or not any(depths):
        parser.error("depths must be between zero and 1000, with at least one positive")
    root = Path(os.environ["OPA_ROOT"])
    data = root / "data/benchmarks/dapfam"
    source = root / "results/dapfam/candidate_depth"
    output = root / "results/dapfam" / f"rerank_p{depths[0]}_b{depths[1]}_l{depths[2]}_n{args.limit}"
    output.mkdir(parents=True, exist_ok=True)
    def texts(file, key):
        frame = pd.read_parquet(data / file, columns=[key,"title_en","abstract_en"])
        return dict(zip(frame[key], frame.title_en.fillna("")+" "+frame.abstract_en.fillna("")))
    documents = texts("corpus.parquet","relevant_id")
    queries = texts("queries.parquet","query_id")
    qids = sorted(queries)
    if args.limit:
        qids = sorted(np.random.default_rng(42).choice(qids, min(args.limit,len(qids)), replace=False).tolist())
    truth = defaultdict(set)
    domains = {name: defaultdict(set) for name in ("IN","OUT")}
    for row in pd.read_parquet(data/"qrels_all.parquet").itertuples(index=False):
        if row.relevance_score > 0 and row.query_id != row.relevant_id:
            truth[row.query_id].add(row.relevant_id)
            if row.domain_rel in domains:
                domains[row.domain_rel][row.query_id].add(row.relevant_id)
    sources = {}
    for name in ("paecter","bge-m3","bm25"):
        frame = pd.read_parquet(source/f"{name}_rankings.parquet")
        frame = frame[frame.query_id.isin(qids)].sort_values(["query_id","rank"])
        sources[name] = frame.groupby("query_id").relevant_id.apply(list).to_dict()
        assert all(len(sources[name][q]) >= 1000 for q in qids)
    tokenizer = AutoTokenizer.from_pretrained(args.snapshot, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(args.snapshot, local_files_only=True).to("cuda").eval()
    torch.cuda.reset_peak_memory_stats()
    rankings = {name:{} for name in ("paecter","cross_encoder","paecter_cross_rrf")}
    records = []
    sizes, coverages = [], []
    start = time.perf_counter()
    for i, q in enumerate(qids, 1):
        p = sources["paecter"][q]
        candidates = sorted(set(p[:depths[0]]) | set(sources["bge-m3"][q][:depths[1]]) | set(sources["bm25"][q][:depths[2]]))
        assert q not in candidates and truth[q]
        sizes.append(len(candidates))
        coverages.append(len(set(candidates)&truth[q])/len(truth[q]))
        scores = []
        for j in range(0,len(candidates),args.batch_size):
            batch = candidates[j:j+args.batch_size]
            inputs = tokenizer([queries[q]]*len(batch), [documents[d] for d in batch],
                               padding=True,truncation=True,max_length=512,return_tensors="pt").to("cuda")
            with torch.inference_mode():
                logits = model(**inputs).logits.reshape(-1).float().cpu().numpy()
            assert len(logits)==len(batch) and np.isfinite(logits).all()
            scores.extend(zip(batch, logits.tolist()))
        scores.sort(key=lambda pair:(-pair[1],pair[0]))
        cross = [d for d,s in scores]
        # Fixed equal-weight fusion within the scored candidate universe.
        p_rank = {d:r for r,d in enumerate(p,1)}
        cross_rank = {d:r for r,d in enumerate(cross,1)}
        fused = sorted(cross,key=lambda d:(-(1/(60+cross_rank[d])+(1/(60+p_rank[d]) if d in p_rank else 0)),d))
        rankings["paecter"][q] = p[:100]
        rankings["cross_encoder"][q] = cross[:100]
        rankings["paecter_cross_rrf"][q] = fused[:100]
        records.extend((q,d,r,s) for r,(d,s) in enumerate(scores,1))
        if i%10==0 or i==len(qids):
            print(f"Queries {i}/{len(qids)} | pairs {sum(sizes)} | pairs/s {sum(sizes)/(time.perf_counter()-start):.2f}",flush=True)
    elapsed = time.perf_counter()-start
    metrics = {name:evaluate(r,truth,domains) for name,r in rankings.items()}
    report = {"model":"BAAI/bge-reranker-v2-m3","snapshot":Path(args.snapshot).name,
              "query_count":len(qids),"seed":42,"depths":depths,"batch_size":args.batch_size,
              "max_length":512,"mean_candidates":float(np.mean(sizes)),
              "union_coverage":float(np.mean(coverages)),"pairs":sum(sizes),"seconds":elapsed,
              "pairs_per_second":sum(sizes)/elapsed,
              "peak_gpu_memory_gib":torch.cuda.max_memory_allocated()/1024**3,"metrics":metrics}
    pd.DataFrame(records,columns=["query_id","relevant_id","rank","score"]).to_parquet(output/"candidate_scores.parquet",index=False)
    (output/"metrics.json").write_text(json.dumps(report,indent=2))
    (output/"query_ids.json").write_text(json.dumps(qids))
    columns=["Hit@3","Hit@10","Recall@100","nDCG@10","nDCG@100","MRR@100","OUT_Recall@100"]
    table=pd.DataFrame(metrics).T[columns]
    table.to_csv(output/"comparison.csv",index_label="method")
    print(table.to_string())
    print(json.dumps({k:v for k,v in report.items() if k!="metrics"},indent=2))
    print("Saved:",output)


if __name__=="__main__":
    main()

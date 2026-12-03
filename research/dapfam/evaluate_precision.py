"""Compare BF16 candidate with existing FP32 embeddings on identical DAPFAM IDs."""
import json
import os
from collections import defaultdict
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
from evaluate import dense, evaluate

root = Path(os.environ["OPA_ROOT"])
data = root / "data/benchmarks/dapfam"
cids = pd.read_parquet(data / "corpus.parquet", columns=["relevant_id"]).relevant_id.tolist()
qids = pd.read_parquet(data / "queries.parquet", columns=["query_id"]).query_id.tolist()
truth = defaultdict(set)
domains = {d: defaultdict(set) for d in ("IN", "OUT")}
for r in pd.read_parquet(data / "qrels_all.parquet").itertuples(index=False):
    if r.relevance_score > 0 and r.query_id != r.relevant_id:
        truth[r.query_id].add(r.relevant_id)
        if r.domain_rel in domains:
            domains[r.domain_rel][r.query_id].add(r.relevant_id)
faiss.omp_set_num_threads(4)
names = ["paecter_title_abstract_claims", "paecter_title_abstract_claims_bfloat16"]
rankings = [dense(root, name, cids, qids) for name in names]
metrics = [evaluate(r, truth, domains) for r in rankings]
report = {"models": dict(zip(names, metrics)),
          "ndcg100_delta": metrics[1]["nDCG@100"] - metrics[0]["nDCG@100"],
          "mean_top100_overlap": float(np.mean([
              len(set(rankings[0][q]) & set(rankings[1][q])) / 100 for q in qids
          ])),
          "note": "Exploratory same-query evaluation, not independent held-out validation."}
out = root / "results/dapfam/precision_comparison.json"
with out.open("x") as f:
    json.dump(report, f, indent=2)
print(json.dumps(report, indent=2))

"""Evaluate three PaECTER text views and fixed two-view fusion.

Full corpus, same queries and evaluation as the original exploratory baseline.
No tuning on labels; no claim-passage retrieval in this experiment.
"""
import json
import os
from pathlib import Path
from collections import defaultdict

import faiss
import numpy as np
import pandas as pd
import evaluate as base


def main():
    root = Path(os.environ["OPA_ROOT"])
    data = root / "data/benchmarks/dapfam"
    cids = pd.read_parquet(data/"corpus.parquet",columns=["relevant_id"]).relevant_id.tolist()
    qids = pd.read_parquet(data/"queries.parquet",columns=["query_id"]).query_id.tolist()
    assert len(cids)==len(set(cids))==45336
    assert len(qids)==len(set(qids))==1247
    truth = defaultdict(set)
    domains = {d:defaultdict(set) for d in ("IN","OUT")}
    for row in pd.read_parquet(data/"qrels_all.parquet").itertuples(index=False):
        if row.relevance_score > 0 and row.query_id != row.relevant_id:
            truth[row.query_id].add(row.relevant_id)
            if row.domain_rel in domains:
                domains[row.domain_rel][row.query_id].add(row.relevant_id)
    faiss.omp_set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK","4")))
    base.K=100
    names={"title_abstract":"paecter","title_claims":"paecter_title_claims",
           "title_abstract_claims":"paecter_title_abstract_claims"}
    rankings={}
    for view, name in names.items():
        metadata=json.loads((root/"embeddings/dapfam"/name/"metadata.json").read_text())
        assert metadata["text_view"]==view and not metadata["pilot"]
        rankings[view]=base.dense(root,name,cids,qids)
    a,c,ac=(rankings[v] for v in names)
    rankings["rrf_abstract_claims"]=base.fuse(a,c)
    rankings["rrf_all_views"]=base.fuse(a,c,ac)
    metrics={name:base.evaluate(r,truth,domains) for name,r in rankings.items()}
    coverage=float(np.mean([len((set(a[q])|set(c[q])|set(ac[q]))&truth[q])/len(truth[q])
                            for q in qids if truth[q]]))
    output=root/"results/dapfam/text_views"
    output.mkdir(parents=True,exist_ok=True)
    for name,r in rankings.items():
        pd.DataFrame([(q,d,i) for q,docs in r.items() for i,d in enumerate(docs,1)],
                     columns=["query_id","relevant_id","rank"]).to_parquet(output/f"{name}_rankings.parquet",index=False)
    columns=["Hit@3","Hit@10","Recall@100","nDCG@10","nDCG@100","MRR@100","IN_Recall@100","OUT_Recall@100"]
    table=pd.DataFrame(metrics).T[columns]
    table.to_csv(output/"comparison.csv",index_label="method")
    (output/"metrics.json").write_text(json.dumps({"union_coverage":coverage,"metrics":metrics,
        "max_length":512,"note":"All views are truncated document representations, not claim passages."},indent=2))
    print(table.to_string())
    print("Three-view candidate union coverage:",coverage)
    print("Saved:",output)


if __name__=="__main__":
    main()

"""Measure candidate coverage versus depth without re-encoding patents.

Run on a CPU compute node. Uses the existing exact dense and BM25 implementations.
Outputs aggregate CSV only; full candidate IDs remain in the research workspace.
"""
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import faiss
import evaluate as base

DEPTHS = (10, 50, 100, 200, 500, 1000)


def main():
    root = Path(os.environ["OPA_ROOT"])
    data = root / "data/benchmarks/dapfam"
    c = pd.read_parquet(data / "corpus.parquet", columns=["relevant_id", "title_en", "abstract_en"])
    q = pd.read_parquet(data / "queries.parquet", columns=["query_id", "title_en", "abstract_en"])
    cids, qids = c.relevant_id.tolist(), q.query_id.tolist()
    assert len(cids) == len(set(cids)) == 45336
    assert len(qids) == len(set(qids)) == 1247
    truth = defaultdict(set)
    domains = {name: defaultdict(set) for name in ("IN", "OUT")}
    for row in pd.read_parquet(data / "qrels_all.parquet").itertuples(index=False):
        if row.relevance_score > 0 and row.query_id != row.relevant_id:
            truth[row.query_id].add(row.relevant_id)
            if row.domain_rel in domains:
                domains[row.domain_rel][row.query_id].add(row.relevant_id)
    base.K = max(DEPTHS)
    faiss.omp_set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    p = base.dense(root, "paecter", cids, qids)
    b = base.dense(root, "bge-m3", cids, qids)
    text = lambda f: (f.title_en.fillna("") + " " + f.abstract_en.fillna("")).tolist()
    l = base.bm25(text(c), text(q), cids, qids)
    sources = {"paecter": [p], "bge-m3": [b], "bm25": [l],
               "union_paecter_bge": [p,b], "union_paecter_bm25": [p,l],
               "union_all": [p,b,l]}
    rows = []
    for depth in DEPTHS:
        for name, rankings in sources.items():
            values = defaultdict(list)
            for qid in qids:
                candidates = set().union(*(set(r[qid][:depth]) for r in rankings))
                assert qid not in candidates
                values["mean_candidates"].append(len(candidates))
                target = truth[qid]
                if target:
                    values["coverage"].append(len(candidates & target) / len(target))
                    values["hit"].append(float(bool(candidates & target)))
                    for domain, mapping in domains.items():
                        if mapping[qid]:
                            values[domain + "_coverage"].append(len(candidates & mapping[qid]) / len(mapping[qid]))
            rows.append({"depth_per_source": depth, "method": name,
                         **{key: float(np.mean(v)) for key,v in values.items()}})
    output = root / "results/dapfam/candidate_depth"
    output.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(output / "coverage.csv", index=False)
    for name, ranking in (("paecter",p), ("bge-m3",b), ("bm25",l)):
        pd.DataFrame([(qid,doc,i) for qid,docs in ranking.items() for i,doc in enumerate(docs,1)],
                     columns=["query_id","relevant_id","rank"]).to_parquet(output / f"{name}_rankings.parquet",index=False)
    (output / "protocol.json").write_text(json.dumps({"depths": DEPTHS, "text_view": "title_abstract",
        "self_excluded": True, "macro_averaged": True, "queries": len(qids),
        "note": "Union coverage is unordered and is not recall at the per-source cutoff."}, indent=2))
    print(table.to_string(index=False, float_format=lambda x: f"{x:.6f}"))
    print("Saved:", output)


if __name__ == "__main__":
    main()

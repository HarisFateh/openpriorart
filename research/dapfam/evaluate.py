"""Reconstructed exact retrieval, BM25 and RRF evaluation; run on CPU."""
import json
import os
from collections import defaultdict
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

K = 100


def dense(root, model, corpus_ids, query_ids):
    path = root / "embeddings/dapfam" / model
    cids = json.loads((path / "corpus_ids.json").read_text())
    qids = json.loads((path / "queries_ids.json").read_text())
    assert cids == corpus_ids and qids == query_ids
    corpus = np.ascontiguousarray(np.load(path / "corpus_vectors.npy"), dtype=np.float32)
    queries = np.ascontiguousarray(np.load(path / "queries_vectors.npy"), dtype=np.float32)
    assert len(corpus) == len(cids) and len(queries) == len(qids)
    assert np.isfinite(corpus).all() and np.isfinite(queries).all()
    faiss.normalize_L2(corpus)
    faiss.normalize_L2(queries)
    index = faiss.IndexFlatIP(corpus.shape[1])
    index.add(corpus)
    _, neighbors = index.search(queries, K+1)
    return {q: [cids[j] for j in row if j >= 0 and cids[j] != q][:K]
            for q, row in zip(qids, neighbors)}


def bm25(corpus, queries, cids, qids):
    vec = CountVectorizer(lowercase=True, token_pattern=r"(?u)\b\w+\b", dtype=np.float32)
    x = vec.fit_transform(corpus).tocsr()
    x.sort_indices()
    lengths = np.asarray(x.sum(axis=1)).ravel()
    n = len(cids)
    df = np.bincount(x.indices, minlength=x.shape[1])
    idf = np.log1p((n-df+0.5)/(df+0.5))
    rows = np.repeat(np.arange(n), np.diff(x.indptr))
    tf = x.data.copy()
    norm = 1.2*(0.25+0.75*lengths/lengths.mean())
    x.data = (idf[x.indices]*tf*2.2/(tf+norm[rows])).astype(np.float32)
    x = x.tocsc()
    q = vec.transform(queries).tocsr()
    q.data[:] = 1
    lookup = {d:i for i,d in enumerate(cids)}
    result = {}
    for i, qid in enumerate(qids):
        scores = (x @ q[i].T).toarray().ravel()
        if qid in lookup:
            scores[lookup[qid]] = -np.inf
        order = np.argsort(-scores, kind="stable")[:K]
        result[qid] = [cids[j] for j in order if np.isfinite(scores[j])]
    return result


def fuse(*sources):
    result = {}
    for q in sources[0]:
        scores = defaultdict(float)
        for source in sources:
            for rank, doc in enumerate(source[q], 1):
                scores[doc] += 1/(60+rank)
        result[q] = sorted(scores, key=lambda d: (-scores[d], d))[:K]
    return result


def evaluate(rankings, truth, domains):
    values = defaultdict(list)
    for q, ranking in rankings.items():
        relevant = truth[q]
        if not relevant:
            continue
        for k in (1,3,5,10,20,50,100):
            docs = ranking[:k]
            hits = len(set(docs)&relevant)
            values[f"Recall@{k}"].append(hits/len(relevant))
            values[f"Precision@{k}"].append(hits/k)
            values[f"Hit@{k}"].append(float(hits>0))
            dcg = sum(1/np.log2(i+2) for i,d in enumerate(docs) if d in relevant)
            ideal = sum(1/np.log2(i+2) for i in range(min(k,len(relevant))))
            values[f"nDCG@{k}"].append(dcg/ideal)
            values[f"MRR@{k}"].append(next((1/(i+1) for i,d in enumerate(docs) if d in relevant),0))
            for domain, mapping in domains.items():
                target = mapping[q]
                if target:
                    values[f"{domain}_Recall@{k}"].append(len(set(docs)&target)/len(target))
    return {name:float(np.mean(v)) for name,v in values.items()}


def main():
    root = Path(os.environ["OPA_ROOT"])
    data = root / "data/benchmarks/dapfam"
    c = pd.read_parquet(data / "corpus.parquet", columns=["relevant_id","title_en","abstract_en"])
    q = pd.read_parquet(data / "queries.parquet", columns=["query_id","title_en","abstract_en"])
    cids, qids = c.relevant_id.tolist(), q.query_id.tolist()
    assert len(cids) == len(set(cids)) == 45336
    assert len(qids) == len(set(qids)) == 1247
    truth = defaultdict(set)
    domains = {d:defaultdict(set) for d in ("IN","OUT")}
    for row in pd.read_parquet(data / "qrels_all.parquet").itertuples(index=False):
        if row.relevance_score > 0 and row.query_id != row.relevant_id:
            truth[row.query_id].add(row.relevant_id)
            if row.domain_rel in domains:
                domains[row.domain_rel][row.query_id].add(row.relevant_id)
    faiss.omp_set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK","4")))
    p = dense(root,"paecter",cids,qids)
    b = dense(root,"bge-m3",cids,qids)
    text = lambda f: (f.title_en.fillna("")+" "+f.abstract_en.fillna("")).tolist()
    l = bm25(text(c),text(q),cids,qids)
    methods = {"paecter":p,"bge-m3":b,"bm25":l,"rrf_paecter_bge":fuse(p,b),
               "rrf_bm25_paecter":fuse(l,p),"rrf_bm25_bge":fuse(l,b),"rrf_all":fuse(l,p,b)}
    coverage = np.mean([len((set(p[i])|set(b[i])|set(l[i]))&truth[i])/len(truth[i])
                        for i in qids if truth[i]])
    output = root / "results/dapfam/reconstructed"
    output.mkdir(parents=True,exist_ok=True)
    metrics = {name:evaluate(r,truth,domains) for name,r in methods.items()}
    for name,r in methods.items():
        pd.DataFrame([(qid,d,i) for qid,docs in r.items() for i,d in enumerate(docs,1)],
                     columns=["query_id","relevant_id","rank"]).to_parquet(output/f"{name}_rankings.parquet",index=False)
    report = {"oracle_candidate_union_recall":float(coverage),"metrics":metrics}
    (output/"metrics.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()

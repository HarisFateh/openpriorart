"""Query existing DOCDB abstract index without regenerating vectors."""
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
    p.add_argument("--index", type=Path, required=True)
    p.add_argument("--query", action="append", required=True)
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--data-root", type=Path, help="Enable DOCDB family grouping using source metadata")
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    if not 1 <= a.top_k <= 100 or a.threads < 1:
        p.error("Invalid top-k or thread count")
    faiss.omp_set_num_threads(a.threads)
    torch.set_num_threads(a.threads)
    m = json.loads((a.index / "manifest.json").read_text())
    if m["model"] != MODEL or m["revision"] != REV:
        raise ValueError("Encoder mismatch")
    ix = faiss.read_index(str(a.index / "abstracts.faiss"))
    df = pd.read_parquet(a.index / "abstracts.parquet")
    if ix.ntotal != len(df) or ix.ntotal != m["vectors"] or ix.d != m["dimensions"]:
        raise ValueError("Index mapping mismatch")
    rng = np.random.default_rng(42)
    sample = ix.reconstruct_batch(rng.choice(ix.ntotal, min(1024, ix.ntotal), replace=False).astype("int64"))
    if not np.isfinite(sample).all() or not np.allclose(np.linalg.norm(sample, axis=1), 1, atol=1e-4):
        raise ValueError("Invalid sampled vectors")
    families = {}
    if a.data_root:
        for part in m["parts"]:
            name = part["partition"]
            source = a.data_root / name
            manifest = json.loads((source / "manifest.json").read_text())
            if manifest["sha256"] != part["archive_sha256"]:
                raise ValueError("Source archive mismatch")
            meta = pd.read_parquet(source / "publications.parquet",
                                   columns=["record_id", "family_id"])
            wanted = set(df.loc[df.partition == name, "record_id"])
            subset = meta[meta.record_id.isin(wanted)]
            if subset.record_id.duplicated().any() or set(subset.record_id) != wanted:
                raise ValueError("Incomplete or ambiguous source mapping")
            families.update(zip(subset.record_id, subset.family_id))
    tok, model = load("cpu")
    encode(["Patent retrieval warm-up"], tok, model, "cpu", 1)
    ix.search(sample[:1], 10)
    results = []
    for query in a.query:
        t = time.perf_counter()
        q = encode([query], tok, model, "cpu", 1)
        encoded = time.perf_counter()
        scores, ids = ix.search(q, min(ix.ntotal, max(1000, a.top_k)))
        searched = time.perf_counter()
        rows = []
        seen = set()
        for score, idx in zip(scores[0], ids[0]):
            if idx < 0:
                continue
            r = df.iloc[int(idx)]
            family = families.get(r.record_id)
            family = str(family) if pd.notna(family) and str(family).strip() not in ("", "0") else None
            key = ("family", family) if family else ("publication", r.publication_id)
            if key in seen:
                continue
            seen.add(key)
            rows.append({"publication_id": r.publication_id, "record_id": r.record_id,
                         "partition": r.partition, "family_id": family, "score": float(score), "abstract": r.text[:600]})
            if len(rows) == a.top_k:
                break
        results.append({"query": query, "encoding_seconds": encoded-t,
                        "search_seconds": searched-encoded, "hits": rows})
    print(json.dumps({"vectors": ix.ntotal, "sample_norm_check": "passed",
                      "query_precision": "float32", "family_grouping": bool(a.data_root),
                      "candidate_depth": min(ix.ntotal, max(1000, a.top_k)), "results": results,
                      "note": "Qualitative search only; no legal or relevance assessment."}, indent=2))


if __name__ == "__main__":
    main()

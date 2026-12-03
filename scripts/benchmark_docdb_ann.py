"""Compare exact retrieval with FP16 scalar-quantized IVF on existing DOCDB vectors."""
import argparse
import json
import time
from pathlib import Path

import faiss
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--threads", type=int, default=8)
    a = p.parse_args()
    if a.threads < 1:
        p.error("Invalid threads")
    if a.out.exists():
        p.error("Output exists")
    stage = a.out.with_name(a.out.name + ".partial")
    stage.mkdir(parents=True, exist_ok=False)
    faiss.omp_set_num_threads(a.threads)
    source = a.index / "abstracts.faiss"
    exact = faiss.read_index(str(source))
    rng = np.random.default_rng(42)
    # Test query vectors are synthetic mixtures of two corpus vectors.
    # This tests ANN fidelity to exact search, not patent relevance.
    ids = rng.choice(exact.ntotal, 400, replace=False).astype("int64")
    v = exact.reconstruct_batch(ids)
    q = np.ascontiguousarray(v[:200] + v[200:], dtype=np.float32)
    faiss.normalize_L2(q)
    ivf = faiss.IndexIVFScalarQuantizer(
        faiss.IndexFlatIP(exact.d), exact.d, 1024,
        faiss.ScalarQuantizer.QT_fp16, faiss.METRIC_INNER_PRODUCT)
    ivf.cp.niter = 15
    ivf.cp.seed = 42
    train_ids = rng.choice(exact.ntotal, min(50000, exact.ntotal), replace=False).astype("int64")
    start = time.perf_counter()
    ivf.train(exact.reconstruct_batch(train_ids))
    for i in range(0, exact.ntotal, 8192):
        ivf.add(exact.reconstruct_n(i, min(8192, exact.ntotal-i)))
    build_seconds = time.perf_counter()-start
    assert ivf.ntotal == exact.ntotal
    def measure(index):
        index.search(q[:5], 10)
        t = time.perf_counter()
        _, hits = index.search(q, 100)
        return hits, time.perf_counter()-t
    truth, elapsed = measure(exact)
    runs = []
    for probes in (8, 16, 32, 64, 128):
        ivf.nprobe = probes
        hits, seconds = measure(ivf)
        overlap = [len(set(x) & (set(y)-{-1}))/100 for x,y in zip(truth,hits)]
        runs.append({"nprobe":probes,"mean_top100_overlap":float(np.mean(overlap)),
                     "batch_seconds":seconds})
    path = stage / "abstracts_ivfsq16.faiss"
    faiss.write_index(ivf, str(path))
    report = {"vectors":exact.ntotal,"dimensions":exact.d,"threads":a.threads,
              "query_count":len(q),"nlist":1024,"build_seconds":build_seconds,
              "exact_batch_seconds":elapsed,"exact_bytes":source.stat().st_size,
              "compressed_bytes":path.stat().st_size,"runs":runs,
              "note":"Synthetic mixtures of corpus embeddings; ANN fidelity only. Batch timing, not single-query latency."}
    (stage / "manifest.json").write_text(json.dumps(report,indent=2)+"\n")
    stage.rename(a.out)
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()

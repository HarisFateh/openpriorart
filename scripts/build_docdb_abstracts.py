"""Build a bounded English DOCDB abstract index from completed schema-v2 partitions."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

from search_ep import MODEL, REV


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, action="append", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=64)
    args = p.parse_args()
    if args.batch_size < 1:
        p.error("Invalid batch size")
    if args.out.exists():
        p.error("Output already exists")
    stage = args.out.with_name(args.out.name + ".partial")
    stage.mkdir(parents=True, exist_ok=False)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REV, local_files_only=True)
    model = AutoModel.from_pretrained(MODEL, revision=REV, local_files_only=True,
                                      use_safetensors=True).to(
        device="cuda", dtype=torch.bfloat16).eval()
    index = faiss.IndexFlatIP(1024)
    parts = []
    mappings = []
    start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    for path in args.data:
        m = json.loads((path / "manifest.json").read_text())
        if m["schema_version"] != 2:
            raise ValueError("Expected schema v2")
        frame = pd.read_parquet(path / "texts.parquet",
                                columns=["record_id", "publication_id", "language", "type", "text"])
        a = frame[(frame.language == "en") & (frame.type == "abstracts")].copy()
        a = a[a.text.fillna("").str.strip().ne("")].reset_index(drop=True)
        a["partition"] = path.name
        a["source_text_row"] = a.index
        for i in range(0, len(a), args.batch_size):
            inputs = tokenizer(a.text.iloc[i:i+args.batch_size].tolist(),
                               padding=True, truncation=True, max_length=512,
                               return_tensors="pt").to("cuda")
            with torch.inference_mode():
                h = model(**inputs).last_hidden_state.float()
                mask = inputs.attention_mask.unsqueeze(-1)
                v = torch.nn.functional.normalize(
                    (h * mask).sum(1) / mask.sum(1).clamp(min=1), dim=1)
                arr = np.ascontiguousarray(v.cpu().numpy(), dtype=np.float32)
            if not np.isfinite(arr).all():
                raise ValueError("Nonfinite vectors")
            index.add(arr)
            if i % (args.batch_size * 128) == 0:
                print(path.name, i, "/", len(a), flush=True)
        mappings.append(a[["record_id", "publication_id", "partition", "source_text_row", "text"]])
        with (path / "texts.parquet").open("rb") as fh:
            digest = hashlib.file_digest(fh, "sha256").hexdigest()
        parts.append({"partition": path.name, "archive_sha256": m["sha256"],
                      "texts_sha256": digest, "english_abstract_rows": len(a)})
        del frame, a
    if not index.ntotal:
        raise ValueError("Empty index")
    mapping = pd.concat(mappings, ignore_index=True)
    assert len(mapping) == index.ntotal
    mapping.to_parquet(stage / "abstracts.parquet", index=False)
    faiss.write_index(index, str(stage / "abstracts.faiss"))
    report = {"model": MODEL, "revision": REV, "precision": "bfloat16",
              "stored_precision": "float32", "pooling": "float32_mean_l2",
              "batch_size": args.batch_size, "max_length": 512,
              "vectors": index.ntotal, "dimensions": index.d,
              "distinct_record_ids": int(mapping.record_id.nunique()),
              "parts": parts, "seconds": time.perf_counter() - start,
              "peak_gpu_memory_gib": torch.cuda.max_memory_allocated() / 1024**3,
              "note": "English nonempty abstract entries only; exact index, no relevance evaluation."}
    (stage / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    stage.rename(args.out)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

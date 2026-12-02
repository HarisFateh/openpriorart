"""Reconstructed title/abstract encoder; run on GPU with cached snapshots."""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

MODELS = {
    "paecter": ("mpi-inno-comp/paecter", "8fee86cd06a47589b0e57428c48d03261fdcc0cc", "mean"),
    "bge-m3": ("BAAI/bge-m3", "5617a9f61b028005a4858fdac845db406aefb181", "cls"),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    root = Path(os.environ["OPA_ROOT"])
    model_id, revision, pooling = MODELS[args.model]
    output = root / "embeddings/dapfam" / (args.model + (f"_pilot_{args.limit}" if args.limit else ""))
    output.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, local_files_only=True)
    model = AutoModel.from_pretrained(model_id, revision=revision, local_files_only=True).to("cuda").eval()
    torch.cuda.reset_peak_memory_stats()
    report = {"model": model_id, "revision": revision, "pooling": pooling,
              "batch_size": args.batch_size, "max_length": 512, "pilot": bool(args.limit),
              "precision": "float32", "text_view": "title_abstract", "torch_version": torch.__version__}
    for label, key in [("corpus", "relevant_id"), ("queries", "query_id")]:
        frame = pd.read_parquet(root / "data/benchmarks/dapfam" / f"{label}.parquet",
                                columns=[key, "title_en", "abstract_en"])
        if args.limit:
            frame = frame.head(args.limit)
        texts = (frame.title_en.fillna("") + " " + frame.abstract_en.fillna("")).tolist()
        start = time.perf_counter()
        vectors = []
        for i in range(0, len(texts), args.batch_size):
            inputs = tokenizer(texts[i:i+args.batch_size], padding=True, truncation=True,
                               max_length=512, return_tensors="pt").to("cuda")
            with torch.inference_mode():
                hidden = model(**inputs).last_hidden_state
                if pooling == "mean":
                    mask = inputs.attention_mask.unsqueeze(-1)
                    value = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
                else:
                    value = hidden[:, 0]
                vectors.append(torch.nn.functional.normalize(value, dim=1).float().cpu().numpy())
        array = np.concatenate(vectors)
        elapsed = time.perf_counter() - start
        np.save(output / f"{label}_vectors.npy", array)
        (output / f"{label}_ids.json").write_text(json.dumps(frame[key].astype(str).tolist()))
        report[label] = {"documents": len(texts), "dimensions": array.shape[1], "seconds": elapsed,
                         "documents_per_second": len(texts)/elapsed}
    report["peak_gpu_memory_gib"] = torch.cuda.max_memory_allocated() / 1024**3
    (output / "metadata.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

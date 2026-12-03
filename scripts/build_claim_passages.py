"""Prepare a claim-passage retrieval experiment from normalized EP data.

Creates a separate English passage index; never modifies validated document indexes.
Uses the existing pinned PaECTER encoder. Run only on permitted research data.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import faiss
import pandas as pd
import torch

from search_ep import MODEL, REV, encode, load


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--limit", type=int, default=0, help="Limit claims for a pilot; zero means all")
    args = p.parse_args()
    if args.batch_size < 1 or args.limit < 0:
        p.error("Invalid batch size or limit")
    if args.out.exists():
        p.error("Output exists; choose a fresh directory")
    temp = args.out.with_name(args.out.name + ".partial")
    temp.mkdir(parents=True, exist_ok=False)
    source = args.data / "claims.parquet"
    frame = pd.read_parquet(source)
    frame = frame[frame.language.eq("en") & frame.text.fillna("").str.strip().ne("")].copy()
    frame = frame.sort_values(["publication_id", "claim_number"], kind="stable")
    if args.limit:
        frame = frame.head(args.limit)
    if frame.empty:
        raise ValueError("No eligible claims")
    tokenizer, model = load(args.device)
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    # Token windows use the actual encoder tokenizer and reserve special-token space.
    size = 512 - tokenizer.num_special_tokens_to_add(pair=False)
    stride = size - 64
    rows, texts = [], []
    index = None
    started = time.perf_counter()

    def flush():
        nonlocal index
        if not texts:
            return
        vectors = encode(texts, tokenizer, model, args.device, args.batch_size)
        if index is None:
            index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        texts.clear()

    for ordinal, row in enumerate(frame.itertuples(index=False)):
        ids = tokenizer.encode(row.text, add_special_tokens=False, truncation=False,
                               verbose=False)
        for offset in range(0, len(ids), stride):
            chunk = ids[offset:offset+size]
            text = tokenizer.decode(chunk, skip_special_tokens=True)
            rows.append({"publication_id":row.publication_id,
                         "claim_number":None if pd.isna(row.claim_number) else int(row.claim_number),
                         "claim_row":ordinal, "token_start":offset,
                         "token_end":offset+len(chunk), "text":text})
            texts.append(text)
            if len(texts) >= args.batch_size:
                flush()
            if offset+size >= len(ids):
                break
        if (ordinal+1) % 5000 == 0:
            print(f"Processed {ordinal+1} claims; {len(rows)} passages", flush=True)
    flush()
    if index is None or index.ntotal != len(rows):
        raise RuntimeError("Passage/index count mismatch")
    faiss.write_index(index, str(temp/"claims.faiss"))
    pd.DataFrame(rows).to_parquet(temp/"passages.parquet", index=False)
    with source.open("rb") as fh:
        digest = hashlib.file_digest(fh, "sha256").hexdigest()
    report = {"model":MODEL, "revision":REV, "language":"en",
              "source":args.data.name,"source_sha256":digest,
              "claims":len(frame),"publications":int(frame.publication_id.nunique()),
              "passages":len(rows),"dimensions":index.d,"max_length":512,
              "token_window":size,"overlap":64,"pilot":bool(args.limit),
              "seconds":time.perf_counter()-started,
              "peak_gpu_memory_gib":torch.cuda.max_memory_allocated()/1024**3
                  if args.device=="cuda" else None,
              "notes":"Token windows decoded then re-tokenized by the encoder; offsets refer to original claim tokens. Exact cosine search; no relevance evaluation."}
    (temp/"manifest.json").write_text(json.dumps(report,indent=2)+"\n")
    temp.rename(args.out)
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()

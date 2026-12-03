"""Pinned PaECTER inference portability test with synthetic text only."""
import gc
import json
import time

import torch
from transformers import AutoModel, AutoTokenizer


MODEL = "mpi-inno-comp/paecter"
REV = "8fee86cd06a47589b0e57428c48d03261fdcc0cc"


def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REV, local_files_only=True)
    torch.manual_seed(42)
    # Invented technical descriptions, not patent records.
    texts = [
        f"A synthetic apparatus number {i} uses " +
        ("a temperature sensor and feedback controller. " if i % 2 else
         "a wireless transceiver and error correction circuit. ") * 100
        for i in range(64)
    ]
    inputs = tokenizer(texts, padding="max_length", truncation=True, max_length=512,
                       return_tensors="pt").to("cuda")
    vectors = {}
    results = {}
    for precision in ("float32", "bfloat16"):
        model = AutoModel.from_pretrained(
            MODEL, revision=REV, local_files_only=True, use_safetensors=True,
        ).to(device="cuda", dtype=getattr(torch, precision)).eval()

        def encode():
            hidden = model(**inputs).last_hidden_state.float()
            mask = inputs.attention_mask.unsqueeze(-1)
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
            return torch.nn.functional.normalize(pooled, dim=1)

        with torch.inference_mode():
            for _ in range(3):
                encode()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            for _ in range(20):
                output = encode()
            torch.cuda.synchronize()
            seconds = time.perf_counter() - start
            assert torch.isfinite(output).all().item()
            vectors[precision] = output.cpu()
        results[precision] = {
            "seconds": seconds, "sequences_per_second": 1280 / seconds,
            "peak_gpu_memory_gib": torch.cuda.max_memory_allocated() / 1024**3,
            "shape": list(output.shape),
        }
        del model, output
        gc.collect()
        torch.cuda.empty_cache()

    a, b = vectors["float32"], vectors["bfloat16"]
    cosine = (a * b).sum(dim=1)
    print(json.dumps({
        "model": MODEL, "revision": REV, "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__, "batch_size": 64, "sequence_length": 512,
        "iterations": 20, "results": results,
        "mean_paired_cosine": cosine.mean().item(),
        "min_paired_cosine": cosine.min().item(),
        "max_absolute_embedding_difference": (a-b).abs().max().item(),
        "note": "Synthetic repeated inputs; no retrieval relevance measurement.",
        "status": "passed",
    }, indent=2))


if __name__ == "__main__":
    main()

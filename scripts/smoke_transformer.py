"""Synthetic Transformer inference smoke test; no pretrained weights or data."""
import json
import time

import torch
from transformers import BertConfig, BertModel

torch.manual_seed(42)
assert torch.cuda.is_available()
config = BertConfig(vocab_size=30522, hidden_size=256, num_hidden_layers=4,
                    num_attention_heads=4, intermediate_size=1024)
model = BertModel(config).cuda().eval()
tokens = torch.randint(0, config.vocab_size, (32, 512), device="cuda")
mask = torch.ones_like(tokens)
with torch.inference_mode():
    for _ in range(3):
        model(input_ids=tokens, attention_mask=mask)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for _ in range(20):
        output = model(input_ids=tokens, attention_mask=mask).last_hidden_state
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
assert torch.isfinite(output).all().item()
print(json.dumps({
    "device": torch.cuda.get_device_name(0),
    "torch": torch.__version__,
    "parameters": sum(p.numel() for p in model.parameters()),
    "batch_size": 32, "sequence_length": 512, "iterations": 20,
    "sequences_processed": 640, "seconds": elapsed,
    "sequences_per_second": 640 / elapsed,
    "output_shape": list(output.shape),
    "peak_gpu_memory_gib": torch.cuda.max_memory_allocated() / 1024**3,
    "status": "passed",
}, indent=2))

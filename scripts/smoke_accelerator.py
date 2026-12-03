"""Synthetic PyTorch portability test; contains no patent or personal data."""
import json
import torch

if not torch.cuda.is_available():
    raise SystemExit("No accelerator visible; run on an allocated GPU compute node")
torch.manual_seed(42)
a=torch.randn(512,512)
b=torch.randn(512,512)
expected=a@b
actual=(a.to("cuda")@b.to("cuda")).cpu()
torch.testing.assert_close(actual,expected,rtol=1e-3,atol=1e-3)
print(json.dumps({"torch":torch.__version__,"hip":torch.version.hip,
                  "cuda":torch.version.cuda,"devices":torch.cuda.device_count(),
                  "device_name":torch.cuda.get_device_name(0),
                  "synthetic_matmul":"passed"},indent=2))

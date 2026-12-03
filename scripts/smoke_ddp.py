"""Single-node two-device synthetic DDP training and gradient synchronization."""
import json
import os
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from transformers import BertConfig, BertModel

def main():
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    dist.init_process_group("nccl")
    try:
        torch.manual_seed(42)
        model = BertModel(BertConfig(vocab_size=8192, hidden_size=256,
            num_hidden_layers=4, num_attention_heads=4, intermediate_size=1024), add_pooling_layer=False).cuda()
        model = DistributedDataParallel(model, device_ids=[local])
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
        torch.manual_seed(100 + dist.get_rank())
        target = torch.linspace(-1, 1, 256, device="cuda")
        losses = []
        initial = next(model.parameters()).detach().clone()
        for _ in range(10):
            tokens = torch.randint(0, 8192, (8, 128), device="cuda")
            opt.zero_grad(set_to_none=True)
            out = model(input_ids=tokens).last_hidden_state
            loss = (out[:, 0, :].float() - target).square().mean()
            loss.backward()
            assert all(p.grad is not None for p in model.parameters())
            opt.step()
            losses.append(loss.item())
        assert all(torch.isfinite(torch.tensor(losses)))
        changed = (next(model.parameters()).detach() - initial).abs().max().item()
        assert changed > 0
        vector = torch.cat([p.detach().flatten() for p in model.parameters()])
        gathered = [torch.empty_like(vector) for _ in range(dist.get_world_size())]
        dist.all_gather(gathered, vector)
        delta = max((x - gathered[0]).abs().max().item() for x in gathered)
        assert delta < 1e-6
        if dist.get_rank() == 0:
            print(json.dumps({"world_size": dist.get_world_size(), "steps": 10,
                "device": torch.cuda.get_device_name(local),
                "rank0_losses": losses, "parameter_max_difference": delta, "embedding_max_update": changed,
                "status": "passed"}, indent=2))
    finally:
        dist.destroy_process_group()

if __name__ == "__main__":
    main()

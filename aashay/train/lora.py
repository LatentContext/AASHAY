"""Minimal LoRA (no peft dependency, same idea as lm_rerank.py).  Base weights stay frozen fp16; A/B are fp32 and trainable."""
import torch, torch.nn as nn
TARGETS = ("query_key_value", "dense", "dense_h_to_4h", "dense_4h_to_h", "q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2")
class LoRA(nn.Module):
    def __init__(self, base, r=32, alpha=64, dropout=0.0):
        super().__init__(); self.base = base; self.s = alpha / r; dev = base.weight.device; self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.A = nn.Parameter(torch.randn(base.in_features, r, device=dev) * 0.01); self.B = nn.Parameter(torch.zeros(r, base.out_features, device=dev))
    def forward(self, x):
        y = self.base(x); return y + ((self.drop(x).float() @ self.A) @ self.B * self.s).to(y.dtype)
def add_lora(model, r=32, alpha=64, dropout=0.0):
    n = 0
    for mod in list(model.modules()):
        for name, ch in list(mod.named_children()):
            if isinstance(ch, nn.Linear) and name in TARGETS and "lm_head" not in name:
                setattr(mod, name, LoRA(ch, r, alpha, dropout)); n += 1
    return n
def lora_state(model): return {k: v.detach().cpu() for k, v in model.state_dict().items() if k.endswith(".A") or k.endswith(".B")}
def lora_params(model): return [p for n, p in model.named_parameters() if n.endswith(".A") or n.endswith(".B")]

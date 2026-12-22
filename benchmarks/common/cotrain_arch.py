"""4-layer causal-masked PyTorch Transformer architecture for Phase-1/Phase-2 co-training benchmark."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from causal_wm import AttachedSheafHandle, attach_to_model


@dataclass(frozen=True)
class CoTrainArmResult:
    arm: str
    params: int
    test_acc: float
    ood_acc: float
    anchor_acc: float
    anchor_drift: float
    base_sha256_ok: bool
    pre_test_acc: float | None = None
    pre_ood_acc: float | None = None


def binary_acc(logits: torch.Tensor, y: torch.Tensor) -> float:
    return float(((logits >= 0.0).float() == (y >= 0.5).float()).float().mean().item())


class _CausalBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int) -> None:
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=0.0, batch_first=True)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t_len = x.shape[1]
        mask = torch.triu(torch.full((t_len, t_len), float("-inf"), device=x.device, dtype=x.dtype), 1)
        h = self.ln1(x)
        x = x + self.attn(h, h, h, attn_mask=mask, need_weights=False)[0]
        out: torch.Tensor = x + self.ffn(self.ln2(x))
        return out


class CausalSeqTransformer(nn.Module):
    """4-layer causal-masked Transformer with `.layers` ModuleList for 1-line attach_to_model()."""

    def __init__(self, d_in: int = 16, d_model: int = 64, n_heads: int = 4, d_ff: int = 128) -> None:
        super().__init__()
        self.in_proj = nn.Linear(d_in, d_model)
        self.layers = nn.ModuleList([_CausalBlock(d_model, n_heads, d_ff) for _ in range(4)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        for blk in self.layers:
            h = blk(h)
        out: torch.Tensor = self.head(self.ln_f(h[:, -1]))
        return out

    def forward_from_layer(self, h: torch.Tensor, start_idx: int) -> torch.Tensor:
        for blk in self.layers[start_idx:]:
            h = blk(h)
        out: torch.Tensor = self.head(self.ln_f(h[:, -1]))
        return out


def count_params(mod: nn.Module) -> int:
    return sum(p.numel() for p in mod.parameters())


def build_matched_models(
    d_in: int, d_model: int, device: torch.device, seed: int
) -> tuple[CausalSeqTransformer, CausalSeqTransformer, AttachedSheafHandle, int, int]:
    """Build parameter-matched Vanilla & CausalSheaf Transformers with params_vanilla >= params_sheaf."""
    torch.manual_seed(seed)
    sheaf_m = CausalSeqTransformer(d_in=d_in, d_model=d_model, n_heads=4, d_ff=128).to(device)
    handle = attach_to_model(
        sheaf_m, layer_idx=2, freeze_base=False, n_slots=4, d_slot=64, fast_rank=16, k_min=4, k_max=4
    )
    with torch.no_grad():
        handle.sheaf.gate.fill_(0.25)
    p_sheaf = count_params(sheaf_m) + count_params(handle.sheaf)
    d_ff_v = 128
    while True:
        torch.manual_seed(seed)
        van_m = CausalSeqTransformer(d_in=d_in, d_model=d_model, n_heads=4, d_ff=d_ff_v).to(device)
        p_van = count_params(van_m)
        if p_van >= p_sheaf:
            return van_m, sheaf_m, handle, p_van, p_sheaf
        d_ff_v += 16

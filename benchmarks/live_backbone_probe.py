"""Opt-in probe hooking CausalSheafLayer into a tiny real Transformer backbone (<= 1.5 GB).

Run manually (NOT imported by pytest; zero hard dependency on `transformers` in pyproject.toml):
    uv run python benchmarks/live_backbone_probe.py --model distilgpt2 --device auto --shots 8
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import time
from typing import Any

import torch
import torch.nn as nn

from causal_wm import CausalSheafLayer


def _select_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _find_middle_block(model: nn.Module) -> nn.Module:
    for path in (("transformer", "h"), ("model", "layers"), ("gpt_neox", "layers")):
        cur: Any = model
        for attr in path:
            cur = getattr(cur, attr, None)
            if cur is None:
                break
        if isinstance(cur, nn.ModuleList) and len(cur) > 0:
            return cur[len(cur) // 2]
    raise RuntimeError("Could not locate Transformer block list on loaded backbone.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Probe CausalSheafLayer on a tiny HF causal LM (<= 1.5 GB).")
    parser.add_argument(
        "--model", default="distilgpt2",
        help="Small open HF model ID (e.g. distilgpt2, HuggingFaceTB/SmolLM2-360M, Qwen/Qwen2.5-0.5B).",
    )
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "mps", "cuda"))
    parser.add_argument("--shots", type=int, default=8)
    args = parser.parse_args()

    if importlib.util.find_spec("transformers") is None:
        print("Optional dependency 'transformers' is not installed. Install via: uv pip install transformers")
        return 0

    transformers = importlib.import_module("transformers")
    dev = _select_device(args.device)
    print(f"Loading tiny backbone '{args.model}' on device={dev} ...")
    tok = transformers.AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model: nn.Module = transformers.AutoModelForCausalLM.from_pretrained(args.model).to(dev)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False

    cfg = getattr(model, "config", None)
    d_model = int(getattr(cfg, "hidden_size", getattr(cfg, "n_embd", 768)))
    sheaf = CausalSheafLayer(
        d_model=d_model, n_slots=32, d_slot=16, action_dim=0, fast_rank=8, k_min=2, k_max=12
    ).to(dev)

    prompts = [
        "Cause: switch turned on. Effect: lamp illuminates.",
        "Cause: ice heated above zero. Effect: water melts.",
    ]
    batch = tok(prompts, return_tensors="pt", padding=True).to(dev)
    with torch.no_grad():
        base_logits: torch.Tensor = model(**batch).logits

    captured: list[torch.Tensor] = []

    def _hook(_mod: nn.Module, _inp: tuple[Any, ...], output: Any) -> Any:
        h = output[0] if isinstance(output, tuple) else output
        captured.append(h.detach())
        out = sheaf(h)
        return (out.hidden_states, *output[1:]) if isinstance(output, tuple) else out.hidden_states

    handle = _find_middle_block(model).register_forward_hook(_hook)
    try:
        with torch.no_grad():
            t0 = time.perf_counter()
            sheaf_logits: torch.Tensor = model(**batch).logits
            latency_ms = (time.perf_counter() - t0) * 1000.0
    finally:
        handle.remove()

    max_diff = float((sheaf_logits - base_logits).abs().max().item())
    h_mid = captured[0].reshape(-1, d_model)
    k = min(args.shots, max(h_mid.shape[0] - 2, 4))
    sup_h = h_mid[:k]
    nxt_h = sup_h + 0.1 * torch.roll(sup_h, shifts=1, dims=-1)
    anc_h = h_mid[k : k + 2] if h_mid.shape[0] >= k + 2 else h_mid[:2]
    stats = sheaf.adapt_few_shot(sup_h, None, nxt_h, anchor_h=anc_h, steps=25)

    print(f"model={args.model} device={dev} d_model={d_model}")
    print(f"zero_gate_max_logit_diff={max_diff:.2e} forward_latency_ms={latency_ms:.2f}")
    print(f"few_shot({k}): loss {stats['loss_before']:.4f} -> {stats['loss_after']:.4f} "
          f"anchor_drift={stats['anchor_drift']:.2e} rolled_back={stats['rolled_back']} "
          f"sha256_ok={sheaf.transition.verify_base_integrity()} "
          f"spawned_confounders={stats['spawned_confounders']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

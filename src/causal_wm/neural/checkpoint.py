"""Portable checkpoint save/load and few-shot adaptation dispatcher for CausalSheafLayer."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

import causal_wm.neural.cycle_bridge as cb
from causal_wm.neural.equilibration import pow2_col_equilibrated_tikhonov, pow2_row_equilibrate


def to_linalg64(t: torch.Tensor) -> torch.Tensor:
    """Cast tensor to float64 safely; offload to CPU on MPS (which lacks float64)."""
    base = t.detach().cpu() if t.device.type == "mps" else t.detach()
    return base.to(dtype=torch.float64)


def nullspace_basis(anchor_x: torch.Tensor, ridge: float = 1e-4) -> torch.Tensor | None:
    """Precompute right-singular row basis [keep, d_in] of anchor_x ONCE in FP64 (eigh fallback)."""
    if anchor_x.numel() == 0:
        return None
    h64 = to_linalg64(anchor_x.reshape(-1, anchor_x.shape[-1]))
    if not bool(torch.isfinite(h64).all()):
        return None
    h_eq, _ = pow2_row_equilibrate(h64)
    try:
        _, svals, vh = torch.linalg.svd(h_eq, full_matrices=False)
    except RuntimeError:
        evals, evecs = torch.linalg.eigh(h_eq.T @ h_eq)
        svals, vh = evals.clamp_min(0.0).sqrt().flip(0), evecs.T.flip(0)
    if svals.numel() == 0 or float(svals[0].item()) < ridge:
        return None
    keep = int((svals > float(svals[0].item()) * 1e-4 + ridge).sum().item())
    return vh[:keep] if keep > 0 else None


def tikhonov_projector(anchor_x: torch.Tensor, mu: float = 1e4) -> torch.Tensor:
    """Power-of-2 column-equilibrated FP64 Tikhonov Gram inverse rescuing full-rank anchors."""
    return pow2_col_equilibrated_tikhonov(to_linalg64(anchor_x.reshape(-1, anchor_x.shape[-1])), mu=mu)


def write_adapter_sidecar(sheaf: Any, block_path: str, block_index: int, adapter_dir: str | Path) -> Path:
    """Persist sidecar checkpoint + manifest JSON without mutating base model shards."""
    out_dir = Path(adapter_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_sheaf_checkpoint(sheaf, out_dir / "causal_sheaf_adapter.pt")
    manifest = {
        "block_path": block_path, "block_index": block_index, "d_model": sheaf.d_model,
        "base_sha256": sheaf.transition.base_sha256, "sheaf_kwargs": sheaf._cfg,
    }
    (out_dir / "causal_sheaf_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return out_dir


def read_adapter_manifest(adapter_dir: str | Path) -> dict[str, Any]:
    return dict(json.loads((Path(adapter_dir) / "causal_sheaf_manifest.json").read_text("utf-8")))


def extract_block_hidden(output: Any) -> tuple[torch.Tensor | None, str]:
    if isinstance(output, torch.Tensor): return output, "tensor"  # noqa: E701
    if isinstance(output, tuple) and output and isinstance(output[0], torch.Tensor): return output[0], "tuple"  # noqa: E701
    lhs = getattr(output, "last_hidden_state", None)
    return (lhs, "model_output") if isinstance(lhs, torch.Tensor) else (None, "none")


def save_sheaf_checkpoint(layer: Any, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    dt = str(layer.gate.dtype).replace("torch.", "")
    torch.save({"config": layer._cfg, "dtype": dt, "state_dict": layer.state_dict()}, p)
    return p


def load_sheaf_checkpoint(cls: type[Any], path: str | Path, map_location: str | torch.device = "cpu") -> Any:
    """Reload portable CausalSheafLayer preserving dtype, SHA-256 & synthesized confounders."""
    ckpt = torch.load(Path(path), map_location=map_location, weights_only=False)
    layer, dt_name = cls(**ckpt["config"]), ckpt.get("dtype")
    if isinstance(dt_name, str) and hasattr(torch, dt_name):
        layer = layer.to(dtype=getattr(torch, dt_name))
    layer.load_state_dict(ckpt["state_dict"])
    return layer.to(device=map_location)


def run_sheaf_few_shot(
    layer: Any, support_h: torch.Tensor, support_a: torch.Tensor | None, next_h: torch.Tensor,
    anchor_h: torch.Tensor | None, anchor_a: torch.Tensor | None, steps: int, anchor_tol: float,
    mode: str = "slot",
) -> dict[str, float | int | bool]:
    if mode not in ("slot", "hidden"):
        raise ValueError(f"Unknown adapt_few_shot mode '{mode}'; expected 'slot' or 'hidden'.")
    s_h = support_h.unsqueeze(1) if support_h.ndim == 2 else support_h
    n_h = next_h.unsqueeze(1) if next_h.ndim == 2 else next_h
    a3 = (
        None if (anchor_h is None or not anchor_h.numel())
        else (anchor_h.unsqueeze(1) if anchor_h.ndim == 2 else anchor_h)
    )
    if mode == "hidden":
        from causal_wm.neural.hidden_adapt import run_hidden_few_shot
        return run_hidden_few_shot(layer, s_h, support_a, n_h, a3, anchor_a, steps, anchor_tol)
    s_act = support_a[:, -1:] if (support_a is not None and support_a.ndim == 3) else support_a
    layer.transition.regime_gate.active.fill_(False)
    with torch.no_grad():
        s_cur, s_nxt = layer.grounder(s_h)[:, -1], layer.grounder(n_h)[:, -1]
        sal = (s_nxt - s_cur).norm(dim=-1).mean(dim=0)
        top_idx = torch.topk(sal, k=layer.router.select_k_active(sal)).indices
        layer._last_adapt_idx, nxt_act = top_idx.detach().clone(), s_nxt[:, top_idx]
        tx = cb.concat_action_to_slots(s_cur[:, top_idx].unsqueeze(1), s_act, layer.action_dim)[:, 0]
        a_tx = (
            cb.concat_action_to_slots(layer.grounder(a3)[:, :, top_idx, :], anchor_a, layer.action_dim)
            .reshape(-1, len(top_idx), tx.shape[-1])
            if a3 is not None else None
        )
    stats: dict[str, float | int | bool] = dict(
        layer.transition.adapt_few_shot(tx, nxt_act, anchor_x=a_tx, steps=steps, anchor_tol=anchor_tol)
    )
    n_spawn = 0
    if layer.synth_enabled:
        with torch.no_grad():
            anc_ref = None if a3 is None else layer(a3, action_emb=anchor_a, compute_losses=False).hidden_states
            synth_snap = layer.synthesizer.get_extra_state()
            n_spawn, _ = layer.synthesizer.inspect_and_synthesize(nxt_act - layer.transition(tx), top_idx)
            if n_spawn > 0 and a3 is not None and anc_ref is not None:
                anc_now = layer(a3, action_emb=anchor_a, compute_losses=False).hidden_states
                if float((anc_now - anc_ref).abs().max().item()) > anchor_tol:
                    layer.synthesizer.set_extra_state(synth_snap); n_spawn = 0  # noqa: E702
    stats["spawned_confounders"] = n_spawn
    return stats

"""Layer resolution, tuple unwrapping, saved-list stacking & chunked OOM-safe NDIF tracing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

_LAYER_PATHS = (
    ("model", "layers"), ("model", "language_model", "layers"), ("language_model", "model", "layers"),
    ("transformer", "h"), ("gpt_neox", "layers"), ("model", "decoder", "layers"),
)


@dataclass(frozen=True)
class NDIFTransitionResult:
    """Metadata and extracted (h_l, h_{l+1}) residual-stream tensors from one NDIF session."""

    status: str
    model_id: str
    layer_pair: tuple[int, int] | None
    h_l: torch.Tensor | None
    h_next: torch.Tensor | None
    has_credentials: bool
    nnsight_installed: bool
    detail: str
    available_models: list[str] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status, "model_id": self.model_id, "layer_pair": self.layer_pair,
            "h_l_shape": None if self.h_l is None else list(self.h_l.shape),
            "h_next_shape": None if self.h_next is None else list(self.h_next.shape),
            "has_credentials": self.has_credentials, "nnsight_installed": self.nnsight_installed,
            "detail": self.detail, "available_models": self.available_models,
        }


def resolve_layers(lm: Any) -> Any:
    """Locate transformer block list on nnsight model across HF & MoE architectures."""
    for path in _LAYER_PATHS:
        cur: Any = lm
        for attr in path:
            cur = getattr(cur, attr, None)
            if cur is None:
                break
        if cur is not None:
            return cur
    raise AttributeError("Could not locate transformer layers on LanguageModel.")


def unwrap_proxy(val: Any) -> torch.Tensor:
    """Unwrap nnsight proxy (.value) and tuple/list layer output into FP32 CPU tensor."""
    val = val.value if hasattr(val, "value") else val
    val = val[0] if isinstance(val, (tuple, list)) else val
    t: torch.Tensor = val
    return t.detach().cpu().to(dtype=torch.float32)


def stack_saved_list(saved: Any) -> torch.Tensor:
    """Unwrap a saved list of per-prompt pooled tensors into an (N, D) FP32 CPU tensor."""
    val = saved.value if hasattr(saved, "value") else saved
    if isinstance(val, (list, tuple)):
        rows = []
        for item in val:
            t = unwrap_proxy(item)
            rows.append(t.squeeze(0) if t.ndim == 2 and t.shape[0] == 1 else t.reshape(-1))
        return torch.stack(rows, dim=0)
    return unwrap_proxy(val)


def trace_prompt_chunks(
    ns: Any, lm: Any, layers: Any, eff: int, prompts: list[str], pooling: str, batch_size: int = 16
) -> tuple[torch.Tensor, torch.Tensor]:
    """Length-sort prompts into chunks and auto-split on CUDA/OOM errors (restoring order)."""
    n = len(prompts)
    order = sorted(range(n), key=lambda i: len(prompts[i]))
    step = n if (batch_size <= 0 or batch_size >= n) else batch_size
    queue: list[list[int]] = [order[i : i + step] for i in range(0, n, step)]
    out_l: list[torch.Tensor | None] = [None] * n
    out_n: list[torch.Tensor | None] = [None] * n
    while queue:
        idxs = queue.pop(0)
        try:
            bl, bn = [], []
            with lm.trace(remote=True) as tracer:
                for idx in idxs:
                    with tracer.invoke(prompts[idx]):
                        rl, rn = layers[eff].output, layers[eff + 1].output
                        tl = rl[0] if isinstance(rl, tuple) else rl
                        tn = rn[0] if isinstance(rn, tuple) else rn
                        if pooling == "mean":
                            pl = tl.mean(dim=1) if tl.ndim == 3 else tl.mean(dim=0)
                            pn = tn.mean(dim=1) if tn.ndim == 3 else tn.mean(dim=0)
                        else:
                            pl = tl[:, -1, :] if tl.ndim == 3 else tl[-1]
                            pn = tn[:, -1, :] if tn.ndim == 3 else tn[-1]
                        bl.append(pl.detach()); bn.append(pn.detach())  # noqa: E702
                if callable(getattr(ns, "save", None)):
                    sl, sn = ns.save(bl), ns.save(bn)
                else:
                    sl, sn = [t.save() for t in bl], [t.save() for t in bn]
            hl_c, hn_c = stack_saved_list(sl), stack_saved_list(sn)
            for pos, orig_i in enumerate(idxs):
                out_l[orig_i], out_n[orig_i] = hl_c[pos], hn_c[pos]
        except Exception as exc:
            msg = str(exc).lower()
            if len(idxs) > 1 and ("out of memory" in msg or "cuda" in msg):
                mid = len(idxs) // 2
                queue = [idxs[:mid], idxs[mid:], *queue]
                continue
            raise
    return torch.stack([t for t in out_l if t is not None], 0), torch.stack([t for t in out_n if t is not None], 0)

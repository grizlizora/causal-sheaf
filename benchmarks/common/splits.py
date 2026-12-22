"""Shared BenchmarkSplit dataclass, deterministic token hashing, WAV summary & dry-run fixtures."""

from __future__ import annotations

import hashlib
import struct
import wave
from dataclasses import dataclass
from pathlib import Path

import torch


@dataclass(frozen=True)
class BenchmarkSplit:
    """Modality-agnostic feature split with explicit train/test IDs for leakage auditing."""

    train_x: torch.Tensor
    train_y: torch.Tensor
    support_x: torch.Tensor
    support_y: torch.Tensor
    test_x: torch.Tensor
    test_y: torch.Tensor
    ood_x: torch.Tensor
    ood_y: torch.Tensor
    anchor_x: torch.Tensor
    train_ids: tuple[str, ...]
    test_ids: tuple[str, ...]
    task_type: str = "binary"


def hash_tokens(texts: list[str], d_model: int = 24) -> torch.Tensor:
    """Deterministic lightweight token-hash projection for offline feature mode."""
    out = torch.zeros((len(texts), d_model), dtype=torch.float32)
    for row_i, txt in enumerate(texts):
        for tok in txt.lower().replace(",", " ").split():
            h = int.from_bytes(hashlib.blake2b(tok.encode(), digest_size=4).digest(), "little")
            out[row_i, h % d_model] += 1.0 if (h & 1) else -1.0
    res: torch.Tensor = out / out.norm(dim=-1, keepdim=True).clamp_min(1.0)
    return res


def build_dry_shift_split(
    prefix: str, seed: int, shots: int, d: int = 24, task_type: str = "binary"
) -> BenchmarkSplit:
    """Deterministic regime-shift split (orthogonal anchor vs shifted causal subspace)."""
    g = torch.Generator().manual_seed(seed)
    tr_x = torch.zeros(40, d)
    tr_x[:, :8] = torch.randn(40, 8, generator=g)
    w_anc = torch.randn(8, 1, generator=g)
    tr_y = ((tr_x[:, :8] @ w_anc) > 0).float() if task_type == "binary" else (tr_x[:, :8] @ w_anc)
    w_new = torch.randn(d - 8, 1, generator=g) * 0.8
    sup_x, te_x, ood_x = torch.zeros(shots, d), torch.zeros(48, d), torch.zeros(32, d)
    sup_x[:, 8:] = torch.randn(shots, d - 8, generator=g)
    te_x[:, 8:] = torch.randn(48, d - 8, generator=g)
    ood_x[:, 8:] = torch.randn(32, d - 8, generator=g) * 1.15
    if task_type == "binary":
        sup_y = ((sup_x[:, 8:] @ w_new) > 0).float()
        te_y = ((te_x[:, 8:] @ w_new) > 0).float()
        ood_y = ((ood_x[:, 8:] @ w_new) > 0).float()
    else:
        sup_y = sup_x[:, 8:] @ w_new + 0.02 * torch.randn(shots, 1, generator=g)
        te_y, ood_y = te_x[:, 8:] @ w_new, ood_x[:, 8:] @ w_new
    tr_ids = tuple(f"{prefix}_tr_{i}" for i in range(40))
    te_ids = tuple(f"{prefix}_te_{i}" for i in range(48))
    return BenchmarkSplit(tr_x, tr_y, sup_x, sup_y, te_x, te_y, ood_x, ood_y, tr_x[:6], tr_ids, te_ids, task_type)


def wav_energy_summary(path: Path, d: int = 24) -> list[float] | None:
    """Extract deterministic d-band amplitude summary from a 8/16/32-bit mono or multi-channel WAV."""
    if not path.is_file():
        return None
    try:
        with wave.open(str(path), "rb") as wf:
            sw, ch = wf.getsampwidth(), max(wf.getnchannels(), 1)
            raw = wf.readframes(min(wf.getnframes(), 4096))
    except (wave.Error, OSError):
        return None
    if sw not in (1, 2, 4) or len(raw) < sw * ch * d:
        return None
    fmt, scale, offset = {1: ("B", 128.0, 128), 2: ("h", 32768.0, 0), 4: ("i", 2147483648.0, 0)}[sw]
    n_vals = (len(raw) // (sw * ch)) * ch
    samples = struct.unpack(f"<{n_vals}{fmt}", raw[: n_vals * sw])
    mono = [sum(abs(samples[i + c] - offset) for c in range(ch)) / (scale * ch) for i in range(0, n_vals, ch)]
    step = max(1, len(mono) // d)
    return [sum(mono[i * step : (i + 1) * step]) / float(step) for i in range(d)]

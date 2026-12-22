"""Local file parsers (with distinct OOD splits) for Photo/2D, Video & Audio benchmarks (0 GPL)."""

from __future__ import annotations

import csv
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

from benchmarks.common.grid_features import load_causal_arc_nested_json
from benchmarks.common.splits import BenchmarkSplit, hash_tokens, wav_energy_summary

TextEncoder = Callable[[list[str]], torch.Tensor]


def _clevrer_label(raw_ans: Any) -> float | None:
    if raw_ans is None:
        return None
    ans = str(raw_ans).strip().lower()
    if ans in ("correct", "yes", "true", "1"):
        return 1.0
    return 0.0 if ans in ("wrong", "no", "false", "0") else None


def load_causal_arc_local(
    data_dir: Path, shots: int, max_samples: int | None = None
) -> BenchmarkSplit | None:
    """Parse CausalARC static JSONL or nested 2D-grid JSON (0 GPL code, 0 exec/eval)."""
    return load_causal_arc_nested_json(data_dir, shots, max_samples=max_samples)


def load_clevrer_local(
    data_dir: Path, shots: int, text_encoder: TextEncoder | None = None, max_samples: int | None = None
) -> BenchmarkSplit | None:
    """Parse & merge CLEVRER JSON(s), binary `q["choices"]` / `q["answer"]` only; CF -> OOD."""
    enc = hash_tokens if text_encoder is None else text_encoder
    raw: list[dict[str, Any]] = []
    for f in (sorted(data_dir.glob("*.json")) if data_dir.exists() else []):
        if f.is_file() and isinstance((chunk := json.loads(f.read_text(encoding="utf-8"))), list):
            raw.extend(e for e in chunk if isinstance(e, dict))
    if not raw:
        return None
    std_s: dict[str, list[tuple[str, float]]] = {}
    cf_s: dict[str, list[tuple[str, float]]] = {}
    for idx, entry in enumerate(raw):
        sid = str(entry.get("scene_index") if entry.get("scene_index") is not None else entry.get("video_id", idx))
        for q in (entry["questions"] if isinstance(entry.get("questions"), list) else [entry]):
            qt = str(q.get("question_type", "descriptive")).lower()
            qtxt = str(q.get("question", q.get("prompt", "")))
            bucket = cf_s if "counterfactual" in qt else std_s
            choices = q.get("choices")
            if isinstance(choices, list) and choices:
                for ch in choices:
                    if isinstance(ch, dict) and (lbl := _clevrer_label(ch.get("answer"))) is not None:
                        bucket.setdefault(sid, []).append((f"{qt} {qtxt} {ch.get('choice', '')}", lbl))
            elif (lbl := _clevrer_label(q.get("answer", q.get("label")))) is not None:
                bucket.setdefault(sid, []).append((f"{qt} {qtxt}", lbl))
    sids = sorted(std_s.keys())
    if len(sids) < 3:
        return None
    cut = max(1, int(0.55 * len(sids)))
    tr_ids, te_sids = sids[:cut], sids[cut:]
    tr_it, te_it = [it for s in tr_ids for it in std_s[s]], [it for s in te_sids for it in std_s[s]]
    ood_it = [it for s in sorted(cf_s.keys()) if s not in set(tr_ids) for it in cf_s[s]]
    if len(ood_it) < 2 and len(te_it) >= shots + 6:
        mid = shots + max(2, (len(te_it) - shots) // 2)
        ood_it, te_it = te_it[mid:], te_it[:mid]
    if max_samples is not None:
        tr_it, te_it, ood_it = tr_it[:max_samples], te_it[: max(shots + 4, max_samples)], ood_it[:max_samples]
    if len(tr_it) < 6 or len(te_it) < shots + 2 or len(ood_it) < 2:
        return None
    tr_x, tr_y = enc([t for t, _ in tr_it]), torch.tensor([[y] for _, y in tr_it], dtype=torch.float32)
    te_x, te_y = enc([t for t, _ in te_it]), torch.tensor([[y] for _, y in te_it], dtype=torch.float32)
    ood_x, ood_y = enc([t for t, _ in ood_it]), torch.tensor([[y] for _, y in ood_it], dtype=torch.float32)
    return BenchmarkSplit(
        tr_x, tr_y, te_x[:shots], te_y[:shots], te_x[shots:], te_y[shots:],
        ood_x, ood_y, tr_x[:6], tuple(tr_ids), tuple(te_sids), "binary",
    )


def load_esc50_local(data_dir: Path, shots: int, max_samples: int | None = None) -> BenchmarkSplit | None:
    """Parse ESC-50 `esc50.csv` + required `audio/*.wav` (zero category/filename label leakage)."""
    csv_path = data_dir / "esc50.csv"
    csv_path = csv_path if csv_path.is_file() else (data_dir / "meta" / "esc50.csv")
    if not csv_path.is_file():
        return None
    with csv_path.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    tr_r = [r for r in rows if int(r.get("fold", 1)) <= 3]
    te_r, ood_r = [r for r in rows if int(r.get("fold", 1)) == 4], [r for r in rows if int(r.get("fold", 1)) >= 5]
    if max_samples is not None:
        tr_r, te_r, ood_r = tr_r[:max_samples], te_r[: max(shots + 4, max_samples)], ood_r[:max_samples]
    if len(tr_r) < 6 or len(te_r) < shots + 2 or len(ood_r) < 2:
        return None

    def _featurize(rs: list[dict[str, str]]) -> tuple[torch.Tensor, torch.Tensor, list[str]] | None:
        vecs, ys, ids = [], [], []
        for r in rs:
            fname = r.get("filename", "").strip()
            if not fname or (wv := wav_energy_summary(data_dir / "audio" / fname)) is None:
                return None
            vecs.append(wv)
            ys.append([float(int(r.get("target", 0)) % 2)])
            ids.append(fname)
        return torch.tensor(vecs, dtype=torch.float32), torch.tensor(ys, dtype=torch.float32), ids

    tr_f, te_f, ood_f = _featurize(tr_r), _featurize(te_r), _featurize(ood_r)
    if tr_f is None or te_f is None or ood_f is None:
        return None
    return BenchmarkSplit(
        tr_f[0], tr_f[1], te_f[0][:shots], te_f[1][:shots], te_f[0][shots:], te_f[1][shots:],
        ood_f[0], ood_f[1], tr_f[0][:6], tuple(tr_f[2]), tuple(te_f[2] + ood_f[2]), "binary",
    )

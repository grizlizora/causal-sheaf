"""CausalARC static JSONL & nested 2D integer-grid `.json` loader (0 exec/eval, 0 GPL)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import torch

from benchmarks.common.splits import BenchmarkSplit


def _is_grid(obj: Any) -> bool:
    return (
        isinstance(obj, list) and bool(obj)
        and all(isinstance(r, list) and bool(r) and all(isinstance(v, (int, float)) for v in r) for r in obj)
    )


def _grid_features_24(grid: list[list[int]]) -> list[float]:
    h, w = len(grid), len(grid[0])
    total = float(max(h * w, 1))
    hist, row_nz, col_nz = [0.0] * 10, [0.0] * h, [0.0] * w
    nz, sr, sc, b_nz, b_tot, i_nz, i_tot = 0, 0.0, 0.0, 0, 0, 0, 0
    for r in range(h):
        for c in range(w):
            v = int(grid[r][c])
            hist[min(max(v, 0), 9)] += 1.0
            is_b = r in (0, h - 1) or c in (0, w - 1)
            b_tot += int(is_b)
            i_tot += int(not is_b)
            if v != 0:
                nz, sr, sc = nz + 1, sr + r / float(max(h - 1, 1)), sc + c / float(max(w - 1, 1))
                row_nz[r] += 1.0
                col_nz[c] += 1.0
                b_nz += int(is_b)
                i_nz += int(not is_b)
    hist = [c / total for c in hist]
    rm, cm = sum(row_nz) / float(h), sum(col_nz) / float(w)
    r_std = math.sqrt(sum((x - rm) ** 2 for x in row_nz) / float(h)) / float(max(w, 1))
    c_std = math.sqrt(sum((x - cm) ** 2 for x in col_nz) / float(w)) / float(max(h, 1))
    hsym = sum(1.0 for r in range(h) for c in range(w) if grid[r][c] == grid[r][w - 1 - c]) / total
    vsym = sum(1.0 for r in range(h) for c in range(w) if grid[r][c] == grid[h - 1 - r][c]) / total
    uniq = sum(1.0 for c in hist if c > 0.0) / 10.0
    return [
        h / 30.0, w / 30.0, nz / total, *hist, sr / float(max(nz, 1)), sc / float(max(nz, 1)),
        r_std, c_std, b_nz / float(max(b_tot, 1)), i_nz / float(max(i_tot, 1)), hsym, vsym, uniq,
        (h * w) / 900.0, float(max(max(row) for row in grid)) / 9.0,
    ]


def _grid_target(grid: list[list[int]]) -> float:
    total = float(max(len(grid) * len(grid[0]), 1))
    nz = sum(1.0 for row in grid for v in row if int(v) != 0)
    energy = sum(float(min(max(int(v), 0), 9)) for row in grid for v in row) / (9.0 * total)
    return (nz / total) + energy


def _finalize_arc_split(
    by_id: dict[str, list[tuple[list[float], float]]], shots: int, max_samples: int | None
) -> BenchmarkSplit | None:
    sids = sorted(by_id.keys())
    if len(sids) < 3:
        return None
    c1, c2 = max(1, int(0.5 * len(sids))), max(2, int(0.75 * len(sids)))
    tr_r = [it for m in sids[:c1] for it in by_id[m]]
    te_r, ood_r = [it for m in sids[c1:c2] for it in by_id[m]], [it for m in sids[c2:] for it in by_id[m]]
    if max_samples is not None:
        tr_r, te_r, ood_r = tr_r[:max_samples], te_r[: max(shots + 4, max_samples)], ood_r[:max_samples]
    if len(tr_r) < 6 or len(te_r) < shots + 2 or len(ood_r) < 2:
        return None

    def _xy(rs: list[tuple[list[float], float]]) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.tensor([x for x, _ in rs], dtype=torch.float32), torch.tensor([[y] for _, y in rs])

    tr_x, tr_y = _xy(tr_r)
    te_x, te_y = _xy(te_r)
    ood_x, ood_y = _xy(ood_r)
    return BenchmarkSplit(
        tr_x, tr_y, te_x[:shots], te_y[:shots], te_x[shots:], te_y[shots:],
        ood_x, ood_y, tr_x[:6], tuple(sids[:c1]), tuple(sids[c1:]), "regression",
    )


def load_causal_arc_nested_json(
    data_dir: Path, shots: int, max_samples: int | None = None
) -> BenchmarkSplit | None:
    """Load CausalARC static JSONL or nested 2D-grid JSONs strictly as numeric data (0 exec/eval)."""
    if not data_dir.exists():
        return None
    cand = data_dir / "causal_arc.jsonl"
    j_path = cand if cand.is_file() else next(iter(sorted(data_dir.glob("*.jsonl"))), None)
    by_scm: dict[str, list[tuple[list[float], float]]] = {}
    if j_path is not None and j_path.is_file():
        for line in j_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            raw = r.get("features", r.get("input"))
            vals = ([float(v) for v in raw] if isinstance(raw, list) else [0.0]) + [0.0] * 24
            by_scm.setdefault(str(r.get("model_id") or r.get("scm_id") or "0"), []).append(
                (vals[:24], float(r.get("label", 0.0)))
            )
        return _finalize_arc_split(by_scm, shots, max_samples)
    files = [
        p for p in sorted(data_dir.rglob("*.json"))
        if p.is_file() and ".cache" not in p.parts and ".ipynb_checkpoints" not in p.parts
        and not p.name.endswith("_solutions.json")
    ]
    for p in files:
        raw = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            continue
        for scm_id, entry in raw.items():
            if not isinstance(entry, dict):
                continue
            uid = f"{p.stem}:{scm_id}"
            for sec in ("train", "test"):
                raw_items = entry.get(sec)
                items: list[Any] = raw_items if isinstance(raw_items, list) else []
                for ex in items:
                    if isinstance(ex, dict) and _is_grid(ex.get("input")) and _is_grid(ex.get("output")):
                        pair = (_grid_features_24(ex["input"]), _grid_target(ex["output"]))
                        by_scm.setdefault(uid, []).append(pair)
    return _finalize_arc_split(by_scm, shots, max_samples)

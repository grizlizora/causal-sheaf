"""Local file parsers (with strict ID & OOD separation) for CLADDER & Corr2Cause text benchmarks."""

from __future__ import annotations

import csv
import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

from benchmarks.common.splits import BenchmarkSplit, hash_tokens

TextEncoder = Callable[[list[str]], torch.Tensor]


def is_cladder_ood(r: dict[str, Any]) -> bool:
    raw_m = r.get("meta")
    meta: dict[str, Any] = raw_m if isinstance(raw_m, dict) else {}
    sens = str(r.get("sensical", meta.get("sensical", ""))).lower()
    diff = str(r.get("difficulty", meta.get("difficulty", ""))).lower()
    try:
        rung = int(r.get("rung") or meta.get("rung") or 1)
    except (TypeError, ValueError):
        rung = 1
    return sens in ("anticommonsense", "nonsensical") or diff == "hard" or rung >= 3


def load_cladder_local(
    data_dir: Path, shots: int, text_encoder: TextEncoder | None = None, max_samples: int | None = None
) -> BenchmarkSplit | None:
    """Parse CLADDER JSON or HF CSV with disjoint story_id train/test/OOD slices."""
    enc = hash_tokens if text_encoder is None else text_encoder
    cand = data_dir / "cladder-v1-q-balanced.json"
    j_path = cand if cand.is_file() else next(iter(sorted(data_dir.glob("*.json"))), None)
    rows: list[dict[str, Any]] = []
    if j_path is not None and j_path.is_file():
        loaded = json.loads(j_path.read_text(encoding="utf-8"))
        rows = loaded if isinstance(loaded, list) else []
    elif data_dir.exists():
        csvs = [p for p in sorted(data_dir.rglob("*.csv")) if p.is_file() and ".cache" not in p.parts]
        if csvs:
            with csvs[0].open(encoding="utf-8", newline="") as fh:
                rows = list(csv.DictReader(fh))
    if len(rows) < shots + 12:
        return None
    by_story: dict[str, list[dict[str, Any]]] = {}
    for i, r in enumerate(rows):
        by_story.setdefault(str(r.get("story_id") or r.get("graph_id") or i), []).append(r)
    sids = sorted(by_story.keys())
    cut = max(1, int(0.55 * len(sids)))
    tr_r = [r for s in sids[:cut] for r in by_story[s]]
    ev_r = [r for s in sids[cut:] for r in by_story[s]]
    ood_r, te_r = [r for r in ev_r if is_cladder_ood(r)], [r for r in ev_r if not is_cladder_ood(r)]
    if len(ood_r) < 2 or len(te_r) < shots + 2:
        ev_sids = sids[cut:]
        mid = max(1, int(0.65 * len(ev_sids)))
        te_r = [r for s in ev_sids[:mid] for r in by_story[s]]
        ood_r = [r for s in ev_sids[mid:] for r in by_story[s]]
    if max_samples is not None:
        tr_r, te_r, ood_r = tr_r[:max_samples], te_r[: max(shots + 4, max_samples)], ood_r[:max_samples]
    if len(tr_r) < 6 or len(te_r) < shots + 2 or len(ood_r) < 2:
        return None

    def _xy(rs: list[dict[str, Any]]) -> tuple[torch.Tensor, torch.Tensor]:
        txts = [str(r.get("prompt", r.get("question", ""))) for r in rs]
        ys = [[float(str(r.get("label", "")).strip().lower() in ("yes", "1", "true"))] for r in rs]
        return enc(txts), torch.tensor(ys, dtype=torch.float32)

    tr_x, tr_y = _xy(tr_r)
    te_x, te_y = _xy(te_r)
    ood_x, ood_y = _xy(ood_r)
    return BenchmarkSplit(
        tr_x, tr_y, te_x[:shots], te_y[:shots], te_x[shots:], te_y[shots:],
        ood_x, ood_y, tr_x[:6], tuple(sids[:cut]), tuple(sids[cut:]), "binary",
    )


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _c2c_uid(r: dict[str, str]) -> str:
    rid = (r.get("id") or "").strip()
    if rid:
        return rid
    txt = (r.get("input") or f"{r.get('premise', '')} {r.get('hypothesis', '')}").strip().lower()
    return hashlib.blake2b(txt.encode(), digest_size=8).hexdigest()


def load_corr2cause_local(
    data_dir: Path, shots: int, text_encoder: TextEncoder | None = None, max_samples: int | None = None
) -> BenchmarkSplit | None:
    """Parse Corr2Cause dev/test + test-only OOD refactor/paraphrase CSVs with genuine row UIDs."""
    enc = hash_tokens if text_encoder is None else text_encoder
    dev_p, te_p = data_dir / "dev.csv", data_dir / "test.csv"
    if not (dev_p.is_file() and te_p.is_file()):
        return None
    tr_r, te_r = _read_csv(dev_p), _read_csv(te_p)
    tr_uids = {_c2c_uid(r) for r in tr_r}
    cands = sorted(list(data_dir.glob("*paraphrase*.csv")) + list(data_dir.glob("*refactor*.csv")))
    ood_files = [p for p in cands if "dev" not in p.name.lower() and "train" not in p.name.lower()]
    ood_files.sort(key=lambda p: (0 if "test" in p.name.lower() else 1, p.name))
    ood_r = [r for r in _read_csv(ood_files[0]) if _c2c_uid(r) not in tr_uids] if ood_files else []
    if len(ood_r) < 2 and len(te_r) >= shots + 6:
        mid = shots + max(2, (len(te_r) - shots) // 2)
        ood_r, te_r = te_r[mid:], te_r[:mid]
    if max_samples is not None:
        tr_r, te_r, ood_r = tr_r[:max_samples], te_r[: max(shots + 4, max_samples)], ood_r[:max_samples]
    if len(tr_r) < 6 or len(te_r) < shots + 2 or len(ood_r) < 2:
        return None

    def _xy(rs: list[dict[str, str]]) -> tuple[torch.Tensor, torch.Tensor]:
        txts = [r.get("input", f"{r.get('premise', '')} {r.get('hypothesis', '')}") for r in rs]
        ys = [[float(str(r.get("label", "0")).strip().lower() in ("1", "yes", "true"))] for r in rs]
        return enc(txts), torch.tensor(ys, dtype=torch.float32)

    tr_x, tr_y = _xy(tr_r)
    te_x, te_y = _xy(te_r)
    ood_x, ood_y = _xy(ood_r)
    return BenchmarkSplit(
        tr_x, tr_y, te_x[:shots], te_y[:shots], te_x[shots:], te_y[shots:], ood_x, ood_y,
        tr_x[:6], tuple(_c2c_uid(r) for r in tr_r), tuple(_c2c_uid(r) for r in te_r + ood_r), "binary",
    )

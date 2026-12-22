"""Real external CPU benchmark data loaders: Asia (BNLearn), Sachs (Science 2005) & UCI Optical Digits."""

from __future__ import annotations

import csv
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from benchmarks.common.reporting import assert_disjoint_ids

ASIA_NODES = ("asia", "tub", "smoke", "lung", "bronc", "either", "xray", "dysp")
SACHS_COLS = ("praf", "pmek", "plcg", "PIP2", "PIP3", "p44/42", "pakts473", "PKA", "PKC", "P38", "pjnk")
SACHS_EDGES_17: tuple[tuple[str, str], ...] = (
    ("plcg", "PIP2"), ("plcg", "PKC"), ("PIP3", "plcg"), ("PIP3", "PIP2"), ("PIP2", "PKC"),
    ("PKC", "praf"), ("PKC", "pmek"), ("PKC", "pjnk"), ("PKC", "P38"),
    ("PKA", "praf"), ("PKA", "pmek"), ("PKA", "p44/42"), ("PKA", "pakts473"), ("PKA", "pjnk"), ("PKA", "P38"),
    ("praf", "pmek"), ("pmek", "p44/42"),
)
# Sachs et al. (2005) 9 experimental regimes (counts sum to 7466): obs (1755) + 7 chemical interventions.
SACHS_REGIMES: tuple[tuple[str, int, int | None], ...] = (
    ("cd3cd28_obs", 853, None), ("cd3cd28_icam2_obs", 902, None),
    ("aktinhib_do_akt", 911, 6), ("g0076_do_pkc", 723, 8), ("psitect_do_pip2", 810, 3),
    ("u0126_do_mek", 799, 1), ("ly_do_pip3", 848, 4), ("pma_do_pkc", 913, 8), ("b2camp_do_pka", 707, 7),
)
_SACHS_URL = (
    "https://raw.githubusercontent.com/FenTechSolutions/CausalDiscoveryToolbox/master/"
    "cdt/data/resources/cyto_full_data.csv"
)
_UCI_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/optdigits/optdigits.tes"


@dataclass(frozen=True)
class SachsDataset:
    obs_x: np.ndarray
    regimes: dict[str, tuple[np.ndarray, int]]
    cols: tuple[str, ...]
    edges: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class UCIDigitsDataset:
    x: torch.Tensor
    y: torch.Tensor
    sample_ids: tuple[str, ...]


def _asia_probs(v: np.ndarray) -> np.ndarray:
    a, t, s, lg, b, e = v[0], v[1], v[2], v[3], v[4], v[5]
    pd = 0.90 if (e and b) else (0.70 if e else (0.80 if b else 0.10))
    return np.array([
        0.01, 0.05 if a else 0.01, 0.50, 0.10 if s else 0.01, 0.60 if s else 0.30,
        1.0 if (t or lg) else 0.0, 0.98 if e else 0.05, pd,
    ], dtype=np.float64)


def exact_asia_do_prob(target: int, do_node: int, do_val: int) -> float:
    """Exact analytical P(target=1 | do(do_node=do_val)) over all 2^8 states of Asia."""
    total = 0.0
    for mask in range(256):
        v = np.array([(mask >> i) & 1 for i in range(8)], dtype=np.int64)
        if v[do_node] != do_val:
            continue
        ps = _asia_probs(v)
        p = float(np.prod([ps[i] if v[i] == 1 else (1.0 - ps[i]) for i in range(8) if i != do_node]))
        total += p if v[target] == 1 else 0.0
    return float(total)


def sample_asia(n: int, seed: int, do_node: int | None = None, do_val: int = 1) -> np.ndarray:
    """Forward ancestral sampler from exact BNLearn Asia CPTs with optional Pearl do(do_node=do_val)."""
    rng, f = np.random.default_rng(seed), float(do_val)
    a = np.full(n, f) if do_node == 0 else (rng.random(n) < 0.01).astype(float)
    t = np.full(n, f) if do_node == 1 else (rng.random(n) < np.where(a > 0.5, 0.05, 0.01)).astype(float)
    s = np.full(n, f) if do_node == 2 else (rng.random(n) < 0.50).astype(float)
    lg = np.full(n, f) if do_node == 3 else (rng.random(n) < np.where(s > 0.5, 0.10, 0.01)).astype(float)
    b = np.full(n, f) if do_node == 4 else (rng.random(n) < np.where(s > 0.5, 0.60, 0.30)).astype(float)
    e = np.full(n, f) if do_node == 5 else ((t > 0.5) | (lg > 0.5)).astype(float)
    x = np.full(n, f) if do_node == 6 else (rng.random(n) < np.where(e > 0.5, 0.98, 0.05)).astype(float)
    pd = np.where((e > 0.5) & (b > 0.5), 0.90, np.where(e > 0.5, 0.70, np.where(b > 0.5, 0.80, 0.10)))
    d = np.full(n, f) if do_node == 7 else (rng.random(n) < pd).astype(float)
    return np.stack((a, t, s, lg, b, e, x, d), axis=1)


def _fetch_cached(url: str, dest: Path, offline: bool) -> Path | None:
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    if offline:
        return None
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "causal-wm/0.1"})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            dest.write_bytes(r.read())
    except OSError:
        return None
    return dest if dest.is_file() and dest.stat().st_size > 0 else None


def load_sachs_real(cache_dir: Path, offline: bool = False) -> SachsDataset | None:
    """Load real Sachs (Science 2005) 11-protein cytometry CSV; returns None (MISSING_DATA) if unavailable."""
    fp = _fetch_cached(_SACHS_URL, cache_dir / "sachs" / "cyto_full_data.csv", offline=offline)
    if fp is None:
        return None
    with fp.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    if not rows or tuple(c.strip() for c in rows[0]) != SACHS_COLS:
        raise ValueError(f"Unexpected Sachs header: {rows[0] if rows else 'empty'}")
    arr = np.log1p(np.asarray([[float(v) for v in r] for r in rows[1:] if len(r) == 11], dtype=np.float64))
    mu, sd = arr[:1755].mean(axis=0, keepdims=True), np.maximum(arr[:1755].std(axis=0, keepdims=True), 1e-6)
    norm, regimes, pos = (arr - mu) / sd, {}, 0
    for name, count, int_idx in SACHS_REGIMES:
        chunk, pos = norm[pos : pos + count], pos + count
        if int_idx is not None and len(chunk) >= 32:
            regimes[name] = (chunk, int_idx)
    return SachsDataset(norm[:1755], regimes, SACHS_COLS, SACHS_EDGES_17)


def load_uci_digits_real(cache_dir: Path, offline: bool = False) -> UCIDigitsDataset | None:
    """Load real UCI Optical Digits optdigits.tes (1797 8x8 handwritten digits); None if unavailable."""
    fp = _fetch_cached(_UCI_URL, cache_dir / "uci_digits" / "optdigits.tes", offline=offline)
    if fp is None:
        return None
    rows = [[p.strip() for p in ln.split(",") if p.strip()] for ln in fp.read_text("utf-8").splitlines()]
    valid = [(i, r) for i, r in enumerate(rows) if len(r) == 65]
    if len(valid) < 1000:
        return None
    xs = [[float(v) / 16.0 for v in r[:64]] for _, r in valid]
    ys, ids = [int(r[64]) for _, r in valid], tuple(f"uci_optdigits_{i}" for i, _ in valid)
    assert_disjoint_ids([i for i, y in zip(ids, ys, strict=True) if y < 8],
                        [i for i, y in zip(ids, ys, strict=True) if y >= 8])
    return UCIDigitsDataset(torch.tensor(xs, dtype=torch.float32), torch.tensor(ys, dtype=torch.long), ids)

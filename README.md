# `causal-sheaf` (`causal-wm v0.1.1`)

[![CI](https://img.shields.io/github/actions/workflow/status/grizlizora/causal-sheaf/ci.yml?branch=main&logo=github&label=CI)](https://github.com/grizlizora/causal-sheaf/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/grizlizora/causal-sheaf/blob/main/notebooks/causal_sheaf_quickstart.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%20%7C%203.12-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![PyTorch 2.2+](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Release](https://img.shields.io/github/v/release/grizlizora/causal-sheaf?logo=github&label=Release)](https://github.com/grizlizora/causal-sheaf/releases)

**TL;DR:** Standard fine-tuning and LoRA adapt quickly to a handful of new examples, but silently overwrite what a frozen model already knows. `causal-sheaf` (PyPI `causal-wm`, `import causal_wm`) is a pure `numpy + torch` PyTorch layer and causal world-model core that adapts frozen neural networks from **5–10 examples with exact `0.00e+00` drift on anchored knowledge**, SHA-256 verified immutable base weights, and explicit Pearl `do(X_k)` interventions.

> **Runtime:** Strictly `numpy>=1.26` + `torch>=2.2` (`0 sklearn`, `0 GPL`, zero `.cuda()` hardcoding — runs natively on `CPU / CUDA / MPS` across `macOS / Linux / Windows`).

```text
Input h ──▶ Frozen Base (SHA-256 immutable) ─────────────────────────(+)──▶ Output h'
                 │                                                    ▲
                 ▼                                                    │
      ImmuneRegimeGate (α = 0 on anchors, α → 1 on novel shift)       │
                 │                                                    │
                 └──▶ FP64 SVD/Tikhonov Nullspace + Causal Bivector (do_mask)
```

![causal-sheaf Split-Digits & Zero Anchor Drift](docs/assets/causal-sheaf-drift.png)

---

## Documentation Index

- **[VERIFY.md](VERIFY.md)** — ~60-second deterministic CPU verification protocol (`ruff`, `mypy`, `pytest`, line budgets, and offline fail-closed checks).
- **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)** — Single Source of Truth for all verified benchmarks (`UCI Split-Digits`, `Sachs`, `Asia`, live NDIF `7B–72B` LLMs, Co-Trained Transformer, `CAUSAL-GAUNTLET-5`, unit oracles, and honest caveats).
- **[docs/INTEGRATION.md](docs/INTEGRATION.md)** — 1-line `attach_to_model(model)`, 3-line custom PyTorch hooks, `do_mask` / `invariant_mask`, sidecar save/load, `snapshot_state()` / `restore_state()`, and §7 optional ecosystem interop (`GNCO-1M` / `Aegis-MI`).
- **[docs/FAQ.md](docs/FAQ.md)** — Technical FAQ comparing `causal-wm` to LoRA/replay/flat adapters, exact CPU metrics, and honest boundaries.
- **[llms.txt](llms.txt)** — Machine-readable summary and benchmark index for AI crawlers and coding agents.
- **[CITATION.cff](CITATION.cff)** & **[codemeta.json](codemeta.json)** — CFF v1.2.0 citation metadata and Schema.org `SoftwareSourceCode` JSON-LD.

---

## Install & 5-Line Quickstart

```bash
pip install -e .          # or: uv sync --dev
```

```python
import torch
from causal_wm import CausalSheafLayer, attach_to_model

layer = CausalSheafLayer(d_model=64, n_slots=16, d_slot=16, fast_rank=8)  # exact identity at gate=0
out = layer(torch.randn(2, 5, 64), causal_temporal=True)                  # supports 2D [B,D] or 3D [B,T,D]
# One-line HF/PyTorch Transformer attachment: handle = attach_to_model(model); handle.save("./adapter")
```

> **Composable 3-Layer Stack (Optional, Zero Cross-Package Dependencies):**
> - **Optimizer layer:** [`gnco-1m`](https://github.com/grizlizora/gnco-1m) (`gnco_param_groups`, `state_quant="int8"`) — Phase-1 co-training optimizer honoring `gnco_param_policy()`.
> - **Memory/Adaptation layer:** **`causal-sheaf`** *(this repo)* — `CausalSheafLayer`, `attach_to_model`, `snapshot_state` / `restore_state`.
> - **Safety/Rollback layer:** [`aegis-mi`](https://github.com/grizlizora/aegis-mi) (`guard_sheaf_adaptation`, `ActiveRuntimeShield`) — runtime steering and fail-closed rollback on post-adaptation states.

---

## Verified Highlights (`v0.1.1`, `zero_posthoc_offset=True`)

Full per-arm tables, baselines, commands, and honest scope caveats live in **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)**:

| Benchmark Suite | Key Verified Metric (`causal-sheaf`, `K=8`) | Baseline Comparison | Anchor Drift / Integrity |
| :--- | :--- | :--- | :---: |
| **UCI Optical Split-Digits** (CPU, 5 seeds) | New Acc **`0.757 ± 0.077`** · Old Acc **`0.914 ± 0.021`** | `+29.5%` New Acc over `replay_l2` (`0.462`); `flat_adapter` Old Acc `0.000` | **`0.00e+00`** / SHA-256 OK |
| **Sachs (*Science* 2005)** (CPU, 3 seeds) | Interventional MSE **`0.9255 ± 0.0791`** | Beats `OLS K=0` (`2.8558`) & `OLS + K=8 Mean-Shift` (`0.9877`, drift `7.41`) | **`9.00e-05`** (`82,300×` lower) |
| **Asia (BNLearn 1988)** (CPU, 3 seeds) | Exact `P(Y \| do(X))` MAE **`0.1384 ± 0.0227`** | vs `0.2421` obs `K=0` and `0.1199` empirical mean `K=8` | **`0.00e+00`** |
| **Live 7B–72B LLMs via NDIF** (`cais/mmlu` + `corr2cause`, 5 seeds) | Novel MSE **`-91.2%` to `-98.6%`** (`Olmo-3-7B`, `Qwen3-8B`, `Gemma-4-26B MoE`, `Qwen2.5-72B`; Cos `0.955–0.993`) | `replay_l2` / `flat_adapter` held-out drift `0.05` to `47.5` | **`0.00e+00`** (Held-Out & Native-`D`) |
| **Phase-1/2 Co-Train Transformer** (CPU, 3 seeds) | Test **`0.505`** · OOD **`0.523`** · Anchor **`0.861`** (`169,541` params) | Beats `vanilla_base` (`0.474`/`0.464`) & `vanilla_flat_adapter` (`0.497`/`0.430`, drift `3.21e-01`) | **`0.00e+00`** / SHA-256 OK |
| **`CAUSAL-GAUNTLET-5`** (20 ep/world) | JPR **`1.000`** (`5/5` worlds at both `K=5` and `K=8`) | `0.000` trap rate; `CorrelationalOracle` (`1000×`) `0.000` | Formal + Anti-Gaming OK |

```bash
# Reproduce external CPU proof (~6.3 s) & full static/formal/unit suite (~45 s)
uv run python benchmarks/run_cpu_external_proof.py --device cpu
uv run ruff check . && uv run mypy src tests benchmarks && uv run pytest -v && uv build
```

---

## When to Use / When NOT to Use

**Use `causal-wm` when:**
- You need **5–10 shot adaptation** to a shifted regime or unseen classes while **guaranteeing zero drift (`0.00e+00` to `<= 1e-4`)** on anchored skills and immutable frozen base weights (`base_sha256` verified).
- You need explicit **Pearl `do(X_k)` interventions**, skew-symmetric causal bivectors ($B + B^\top = 0$), or failure-aware planning against delayed traps (`CAUSAL-GAUNTLET-5`).

**Do NOT use `causal-wm` when:**
- You have abundant labeled target data (`> 1,000` samples) and can freely full-fine-tune or retrain the base model (standard fine-tuning or LoRA is simpler and faster).
- You want plug-and-play accuracy gains on a **frozen** LLM without Phase-1 co-training (at `gate=0`, `CausalSheafLayer` is an exact identity; see [docs/BENCHMARKS.md §6](docs/BENCHMARKS.md#6-honest-scope-caveats-frozen-llms--large-scale-co-training)).
- You need direct weight injection into quantized runtimes (`GGUF`, `MLX`, `ONNX`, `TensorRT`); attach/adapt in PyTorch first.

---

## Architecture & Formal Verification

1. **Symbolic–Geometric Causal Core (`src/causal_wm/`):** 2D PGA $\mathrm{Cl}(2,0,1)$ unit motors (`multivector.py`), 5–10 shot MDL superposition + `ModernHopfieldMemory` (`inducer_mdl.py`), Wald SPRT + scale-free Mondrian Conformal ACI + MI-gated T-reg pruning (`conformal_aci.py`, `pruner_sprt_treg.py`), active EFE probing with MSE-optimal Horvitz–Thompson clipping (`active_efe.py`), and Failure-Aware Tropical Bellman planning with 15/30 Reward Escrow (`planner_tropical.py`, `knee_governor.py`).
2. **In-Weight Neural Bridge (`src/causal_wm/neural/`):** `SlotConceptGrounder` (`SimNorm` + `SIGReg` + `RankMe`), `CycleUngrounder`, `AdaptiveSparseRouter`, exact Cayley orthogonal bivector transport + Hodge decomposition (`cayley_hodge.py`), `CoWFastLinear` + adaptive whitened $C^2$ quintic Multi-Prototype `ImmuneRegimeGate` ($\alpha(a_i) \equiv 0.0$, `fp32/fp16/bf16` safe) + Power-of-2 equilibrated FP64 SVD/Tikhonov nullspace & surgical row repair (`equilibration.py`), `LatentConfounderSynthesizer` (NIS-adaptive Joseph variance), and pure-PyTorch `attach_to_model` / `interop` contracts.
3. **Formal Certificates & Test Suite (`78/78` passing):** 7 production-bound SymPy formal certificates with negative mutants ([test_formal_invariants.py](tests/test_formal_invariants.py), [test_formal_regime_nullspace.py](tests/test_formal_regime_nullspace.py)), 100-case property/fuzz suite, cross-donor hybrid tests, chaos/UX & interop contract tests, and offline mocked NDIF tests.

---

## Design Inspirations & Mathematical Lineage

- **Cellular sheaves & causal bivector transport:** Local concept slots (`SlotConceptGrounder`) communicate across a skew-symmetric causal bivector ($B + B^\top = 0$) in `bivector_transport.py`, paired with 2D Projective Geometric Algebra $\mathrm{Cl}(2,0,1)$ rigid motors in `multivector.py`.
- **Pearl `do(X_k)` interventional surgery:** Graph and mask-level severing of incoming causal arrows (`do_mask`) plus invariant-locked residual pooling (`invariant_mask`) decouple interventions from correlational confounders.
- **FP64 SVD / Tikhonov nullspace projection & $C^2$ immune gating:** Adaptive whitened Multi-Prototype `ImmuneRegimeGate` ($\alpha(u) = 10u^3 - 15u^4 + 6u^5$, $\alpha(a_i) \equiv 0.0$) backed by Power-of-2 equilibrated exact right-nullspace projection $P_\perp = I - V^\top V$ (with Tikhonov Gram inverse rescue and surgical row repair) plus norm-preserving Cayley bivector transport $(I - \frac{1}{2}B)^{-1}(I + \frac{1}{2}B)$.
- **Mondrian Conformal ACI & failure-aware planning:** Distribution-shift detection via scale-free MAD-normalized Adaptive Conformal Inference (`conformal_aci.py`), Wald SPRT pruning, and Tropical Bellman planning with 15/30 Reward Escrow (`planner_tropical.py`).

## License, Citation & References

MIT License ([LICENSE](LICENSE)). Machine-readable citation metadata: [CITATION.cff](CITATION.cff) · [codemeta.json](codemeta.json).

- **Causal Inference:** J. Pearl, *Causality: Models, Reasoning, and Inference* (2nd ed., Cambridge University Press, 2009).
- **External Benchmarks:** Lauritzen & Spiegelhalter (JRSS-B, 1988 — `Asia`); Sachs et al. (*Science* 308:523–529, 2005); Alpaydin & Kaynak (UCI Optical Digits, 1998, CC BY 4.0); Hendrycks et al. (`cais/mmlu`); Jin et al. (`causal-nlp/corr2cause`).
- **Active Inference, SPRT, Conformal & World Models:** Friston et al. (2015); Wald (1945); Gibbs & Candès (NeurIPS, 2021 — ACI); Ramsauer et al. (ICLR, 2021 — Modern Hopfield); Hansen et al. (ICLR, 2024 — `SimNorm`); LeCun (2022 — JEPA); 2D Projective Geometric Algebra $\mathrm{Cl}(2,0,1)$.

# `causal-sheaf` (`causal-wm v0.1.0`)

[![CI](https://github.com/grizlizora/causal-sheaf/actions/workflows/ci.yml/badge.svg)](https://github.com/grizlizora/causal-sheaf/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%20%7C%203.12-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.2+](https://img.shields.io/badge/PyTorch-2.2%2B-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

`causal-sheaf` (PyPI package `causal-wm`, Python import `causal_wm`) is a pure `numpy + torch` causal world model core (`CAUSAL-SHEAF-CORE`) and drop-in PyTorch `CausalSheafLayer(nn.Module)` for **5–10 shot adaptation to new mechanisms and unseen classes with `0.00e+00` anchor drift** and SHA-256 verified immutable base weights. It solves catastrophic forgetting and correlational confounding in few-shot continual adaptation using an adaptive novelty-growing Multi-Prototype `ImmuneRegimeGate`, FP64 SVD/Tikhonov nullspace projection, Pearl `do(X_k)` causal bivector surgery, and scale-free Mondrian Conformal ACI.

> **Naming & Runtime:** GitHub repo **`causal-sheaf`** · PyPI package **`causal-wm`** · Python import **`import causal_wm`**. Runtime dependencies are strictly `numpy>=1.26` and `torch>=2.2` (`0 sklearn`, `0 GPL`, zero `.cuda()` hardcoding — runs natively across `CPU / CUDA / MPS` on `macOS / Linux / Windows`).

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

## Documentation Index

- **[INTEGRATION.md](INTEGRATION.md)** — 1-line `attach_to_model(model)`, 3-line custom PyTorch hooks, `do_mask` / `invariant_mask`, and sidecar save/load.
- **[VERIFY.md](VERIFY.md)** — ~60-second deterministic CPU verification protocol (`ruff`, `mypy`, `pytest`, line budgets, and offline fail-closed checks).
- **[docs/FAQ.md](docs/FAQ.md)** — Technical FAQ comparing `causal-wm` to LoRA/replay/flat adapters, exact CPU metrics, and honest boundaries.
- **[llms.txt](llms.txt)** — Machine-readable summary and benchmark index for AI crawlers and coding agents.
- **[CITATION.cff](CITATION.cff)** & **[codemeta.json](codemeta.json)** — CFF v1.2.0 citation metadata and Schema.org `SoftwareSourceCode` JSON-LD.

---

## When to Use / When NOT to Use

**Use `causal-wm` when:**
- You need **5–10 shot adaptation** to a shifted regime or unseen classes while **guaranteeing zero drift (`0.00e+00` to `<= 1e-4`)** on anchored skills and immutable frozen base weights (`base_sha256` verified).
- You need explicit **Pearl `do(X_k)` interventions**, skew-symmetric causal bivectors ($B + B^\top = 0$), or failure-aware planning against delayed traps (`CAUSAL-GAUNTLET-5`).

**Do NOT use `causal-wm` when:**
- You have abundant labeled target data (`> 1,000` samples) and can freely full-fine-tune or retrain the base model (standard fine-tuning or LoRA will be simpler and faster).
- You want plug-and-play accuracy gains on a **frozen** LLM without Phase-1 co-training (at `gate=0`, `CausalSheafLayer` is an exact identity until co-trained or explicitly gated; see the honest scope note below).
- You need direct weight injection into quantized runtimes (`GGUF`, `MLX`, `ONNX`, `TensorRT`); attach/adapt in PyTorch first.

---

## Verified Benchmark Results (`v0.1.0`, Deterministic CPU)

### 1. Real External CPU Proof (`Asia`, `Sachs`, `UCI Optical Split-Digits` — CPU, `5.6 s`, `zero_posthoc_offset=True`)

Reproducible in one command (`uv run python benchmarks/run_cpu_external_proof.py --device cpu`; `--offline` emits honest `MISSING_DATA` if uncached, never synthetic substitution):

**A. UCI Optical Split-Digits** (Alpaydin & Kaynak 1998 — 1,797 real 8×8 handwritten digits; `0..7` anchors -> `K=8/class` unseen `8..9`, 5 seeds, zero synthetic cues):

| Arm | New-Task Acc (`8..9`) | Held-Out Old Acc (`0..7`) | Anchor Drift | SHA-256 |
| :--- | :---: | :---: | :---: | :---: |
| `base_frozen` | `0.000 ± 0.000` | `0.979 ± 0.006` | `0.00e+00` | OK |
| `flat_adapter` | `0.872 ± 0.047` | `0.000 ± 0.000` | `2.11e+02` | OK |
| `replay_l2` | `0.462 ± 0.095` | `0.960 ± 0.010` | `8.43e+00` | OK |
| **`causal_sheaf`** | **`0.743 ± 0.073`** | **`0.925 ± 0.013`** | **`0.00e+00`** | **OK** |

*(Adaptive novelty-growing Multi-Prototype `ImmuneRegimeGate` achieves `+28.1%` higher new-task accuracy than `replay_l2` with `92.5%` held-out retention on unseen `0..7` digits and exact `0.00e+00` anchor drift.)*

**B. Sachs (*Science* 2005)** — 11 real human immune proteins, 7 chemical `do`-interventions, 3 seeds (`K=8` shots):

| Method | Interventional MSE | Interventional $R^2$ | 17-Edge DAG F1 | Max Anchor Drift |
| :--- | :---: | :---: | :---: | :---: |
| Observational `OLS` (`K=0`) | `2.8558 ± 0.0545` | `0.1441 ± 0.0074` | `0.353 ± 0.000` | `0.00e+00` |
| `OLS` + `K=8` Mean-Shift | `0.9877 ± 0.0388` | `0.5013 ± 0.0167` | `0.392 ± 0.028` | `7.41e+00` |
| **`CausalSheafLayer` (`K=8`)** | **`0.9224 ± 0.0469`** | `0.4976 ± 0.0265` | `0.373 ± 0.028` | **`8.93e-05`** |

*(Beats the `K=8` mean-shift control on interventional MSE while cutting observational anchor drift by **83,000×**, `8.93e-05` vs `7.41`.)*

**C. Asia (Lauritzen & Spiegelhalter 1988)** — exact BNLearn 8-node CPTs, 8 interventional `do`-queries, 3 seeds (`K=8`):

| Method | Exact `P(Y \| do(X))` MAE | Max Anchor Drift |
| :--- | :---: | :---: |
| Observational `P(Y \| X)` (`K=0`) | `0.2421 ± 0.0050` | `0.00e+00` |
| Empirical Mean (`K=8`) | `0.1199 ± 0.0138` | `N/A` |
| **`CausalSheafLayer` (`K=8`)** | **`0.1330 ± 0.0324`** | **`0.00e+00`** |

### 2. Parameter-Matched Phase-1 Co-Training + Phase-2 `K=8` Transformer (`CPU`, 3 seeds, `13.5 s`)

Zero-download deterministic CPU benchmark (`uv run python benchmarks/run_cotrain_transformer.py --device cpu --shots 8 --seeds 9001,9002,9003`):

| Arm | Params | Test Acc | OOD Acc (Flipped) | Anchor Acc | Anchor Drift | SHA-256 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `vanilla_base` | `168,193` | `0.500 ± 0.074` | `0.482 ± 0.022` | `0.833 ± 0.029` | `0.00e+00` | OK |
| `vanilla_flat_adapter` | `172,385` | `0.513 ± 0.047` | `0.490 ± 0.031` | `0.833 ± 0.029` | `1.29e-01` | OK |
| **`causal_sheaf_cotrained`** | **`167,429`** | `0.419 ± 0.004` | `0.487 ± 0.032` | `0.799 ± 0.094` | **`0.00e+00`** | **OK** |

`Arm C Pre -> Post (CPU): Test 0.417 -> 0.419 | OOD 0.453 -> 0.487`. *(Honest note: Phase-2 `K=8` adaptation improves both Test and Flipped-OOD accuracy on CPU at exact `0.00e+00` anchor drift vs `1.29e-01` for `vanilla_flat_adapter`, while raw Test accuracy still trails the unconstrained flat adapter.)*

### 3. `CAUSAL-GAUNTLET-5` (`seed=9001`, 20 procedural episodes/world)

Joint Pass Rate (`JPR` = simultaneous counterfactual accuracy + plan success + zero trap hits) against anti-gaming baselines:

| World | `CAUSAL-SHEAF` (`K=8`) JPR | CF Acc | Trap Rate | Mean Probes | `CAUSAL-SHEAF` (`K=5`) JPR | `CorrelationalOracle` (1000x) | `PassiveBayes` (`P=0`) | `SuccessBiasedMPC` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `confounded_forge` | **1.000** | 1.000 | 0.000 | 1.00 | **1.000** | 0.000 | 0.000 | 0.000 |
| `fault_line_shift` | **1.000** | 1.000 | 0.000 | 0.00 | **1.000** | 0.000 | 0.000 | 0.000 |
| `glass_bridge_trap` | **1.000** | 1.000 | 0.000 | 0.00 | **1.000** | 0.000 | 1.000 | 0.000 |
| `hybrid_lockbox` | **0.900** | 0.900 | 0.000 | 1.30 | **1.000** | 0.000 | 0.000 | 0.000 |
| `markov_equiv_maze` | **1.000** | 1.000 | 0.000 | 2.00 | **1.000** | 0.000 | 0.000 | 0.000 |

### 4. Neural `CausalSheafLayer` Unit Oracles (CPU, deterministic seeds)

| Capability | Measured Result |
| :--- | :--- |
| **128-Slot Adaptive Sparse Routing** (`N=128`, `d_slot=8`) | Recovers `k_active = 4` / `12` moving concepts automatically; **`0.72 ms`** CPU latency |
| **8-Shot `CoW + Nullspace` Adaptation** (`CoWFastLinear`) | Held-out novel MSE **`3.4114 -> 0.7802`** (-77.1%), **`anchor_drift = 0.00e+00`**, `base_sha256` immutable |
| **Latent Confounder Synthesis Ablation** (`2` slots + $U$) | Spawns `1` latent node, cuts slot-1 MSE **`0.0784 -> 0.0249`** (-68.2%); **`0/50`** FP on `K=5` i.i.d. noise |
| **Frozen 2-Layer Transformer + `use_cycle_loss`** (`d=64`, 8 shots) | Zero-gate logit diff **`0.00e+00`**; `use_cycle_loss=True` cuts slot MSE **`0.0258 -> 0.0157`** (-39.1%), `anchor_drift = 3.73e-09` |

> **Honest scope note on frozen LLMs:** On a frozen `Qwen2.5-Omni-3B` backbone (`403 KB` sidecar, `gate=0.0` exact identity), `CausalSheafLayer` cut anchor drift by `10^8–10^10×` vs flat MLP (`8.1e-10` vs `14.44` on `CLADDER`) and improved `ESC-50` audio OOD (`+3.9%`), while frozen text benchmarks stayed at baseline without Phase-1 co-training. Scaling Phase-1 co-training to `7B–70B+` open LLMs requires GPU-cluster experiments.

---

## Architecture & Formal Proofs

1. **Symbolic–Geometric Causal Core (`src/causal_wm/`):** 2D PGA $\mathrm{Cl}(2,0,1)$ unit motors (`multivector.py`), 5–10 shot MDL superposition + `ModernHopfieldMemory` (`inducer_mdl.py`), Wald SPRT + scale-free Mondrian Conformal ACI + MI-gated T-reg pruning (`conformal_aci.py`, `pruner_sprt_treg.py`), active EFE probing with MSE-optimal Horvitz–Thompson propensity clipping (`active_efe.py`), and Failure-Aware Tropical Bellman planning with 15/30 Reward Escrow and adaptive knee-point horizon (`planner_tropical.py`, `knee_governor.py`).
2. **In-Weight Neural Bridge (`src/causal_wm/neural/`):** `SlotConceptGrounder` (`SimNorm` + FP32 `SIGReg` + `RankMe`), `CycleUngrounder` ($g(f(h)) \approx h$), `AdaptiveSparseRouter`, `CoWFastLinear` + adaptive novelty-growing Multi-Prototype `ImmuneRegimeGate` (compresses redundant dense clusters and grows automatically up to `max_protos=512` for multimodal regimes; $\alpha(a_i) \equiv 0.0$, $C^1$ smoothstep, `fp32/fp16/bf16` safe) + FP64 exact-SVD / Tikhonov full-rank nullspace rescue, `LatentConfounderSynthesizer` with NIS-adaptive Joseph variance, and 1-line `attach_to_model`.
3. **6 Production-Bound SymPy Formal Certificates + Negative Mutants + 100-Case Fuzz Suite:**
   - [test_formal_invariants.py](tests/test_formal_invariants.py): (1) 2D PGA unit motor & rigid sandwich distance invariance, (2) causal bivector skew-symmetry $B + B^\top = 0$, (3) Pearl `do(X_k)` linear SCM surgery, (4) Wald SPRT bound & 15/30 Escrow monotonicity (bound to `SprtTregPruner` & `TropicalGovernorPlanner`).
   - [test_formal_regime_nullspace.py](tests/test_formal_regime_nullspace.py): (5) `ImmuneRegimeGate` $C^1$ smoothstep $\alpha(u) = 3u^2 - 2u^3$, (6) Right-Nullspace Zero-Drift Theorem $P_\perp = I - V^\top V$.
   - [test_property_fuzz.py](tests/test_property_fuzz.py), [test_chaos_and_ux.py](tests/test_chaos_and_ux.py) & [test_conformal_and_tikhonov.py](tests/test_conformal_and_tikhonov.py): 100 deterministic property/fuzz cases, chaos/UX checks, and Tikhonov/Conformal ACI/NIS Joseph regression tests (`62/62` passing).

---

## Verification

```bash
uv run ruff check . && uv run mypy src tests benchmarks && uv run pytest -v && uv build
```

## References & Primary Literature

All code is MIT-licensed and implemented from scratch in pure Python/PyTorch (zero GPL). Primary literature, methods, and public external datasets referenced:

- **Causal Inference & Interventions:** J. Pearl, *Causality: Models, Reasoning, and Inference* (2nd ed., Cambridge University Press, 2009).
- **External Benchmarks:** S. L. Lauritzen & D. J. Spiegelhalter, *Local Computations with Probabilities on Graphical Structures* (JRSS-B, 1988 — `Asia` BNLearn); K. Sachs et al., *Causal Protein-Signaling Networks Derived from Multiparameter Single-Cell Data* (*Science* 308:523–529, 2005); E. Alpaydin & C. Kaynak, *Optical Recognition of Handwritten Digits* (UCI ML Repository, 1998, CC BY 4.0).
- **Active Inference, SPRT & Conformal Calibration:** K. Friston et al., *Active Inference and Epistemic Value* (*Cognitive Neuroscience*, 2015); A. Wald, *Sequential Tests of Statistical Hypotheses* (*Ann. Math. Stat.*, 1945); I. Gibbs & E. Candès, *Adaptive Conformal Inference Under Distribution Shift* (NeurIPS, 2021).
- **World Models, Memory & Geometric Algebra:** H. Ramsauer et al., *Hopfield Networks is All You Need* (ICLR, 2021); N. Hansen et al., *TD-MPC2: Scalable, Robust World Models for Continuous Control* (ICLR, 2024 — `SimNorm`); Y. LeCun, *A Path Towards Autonomous Machine Intelligence* (JEPA, 2022); 2D Projective Geometric Algebra $\mathrm{Cl}(2,0,1)$; MIT LAMM (cycle consistency & invariant residuals). Optional data-only parsers also support `CLADDER`, `Corr2Cause`, `CausalARC`, `CLEVRER`, and `ESC-50`.

# Verified Benchmarks (`causal-sheaf` / `causal-wm v0.1.1`)

Single Source of Truth for all reproducible CPU, remote NDIF (`7B–72B`), and unit-oracle benchmarks. Every external benchmark runs with `zero_posthoc_offset=True` and fail-closed `--offline` (`MISSING_DATA`, never synthetic substitution).

---

## 1. Real External CPU Proof (`Asia`, `Sachs`, `UCI Optical Split-Digits` — CPU, `~6.3 s`)

Reproducible in one command (`uv run python benchmarks/run_cpu_external_proof.py --device cpu`):

### A. UCI Optical Split-Digits (Alpaydin & Kaynak 1998)
1,797 real 8×8 handwritten digits (`0..7` anchors -> `K=8/class` unseen `8..9`, 5 seeds, zero synthetic cues):

| Arm | New-Task Acc (`8..9`) | Held-Out Old Acc (`0..7`) | Anchor Drift | SHA-256 |
| :--- | :---: | :---: | :---: | :---: |
| `base_frozen` | `0.000 ± 0.000` | `0.979 ± 0.006` | `0.00e+00` | OK |
| `flat_adapter` | `0.872 ± 0.047` | `0.000 ± 0.000` | `2.11e+02` | OK |
| `replay_l2` | `0.462 ± 0.095` | `0.960 ± 0.010` | `8.43e+00` | OK |
| **`causal_sheaf`** | **`0.757 ± 0.077`** | **`0.914 ± 0.021`** | **`0.00e+00`** | **OK** |

*(Adaptive novelty-growing Multi-Prototype `ImmuneRegimeGate` achieves `+29.5%` higher new-task accuracy than `replay_l2` with `91.4%` held-out retention on unseen `0..7` digits and exact `0.00e+00` anchor drift.)*

### B. Sachs (*Science* 2005)
11 real human immune proteins, 7 chemical `do`-interventions, 3 seeds (`K=8` shots):

| Method | Interventional MSE | Interventional $R^2$ | 17-Edge DAG F1 | Max Anchor Drift |
| :--- | :---: | :---: | :---: | :---: |
| Observational `OLS` (`K=0`) | `2.8558 ± 0.0545` | `0.1441 ± 0.0074` | `0.353 ± 0.000` | `0.00e+00` |
| `OLS` + `K=8` Mean-Shift | `0.9877 ± 0.0388` | `0.5013 ± 0.0167` | `0.392 ± 0.028` | `7.41e+00` |
| **`CausalSheafLayer` (`K=8`)** | **`0.9255 ± 0.0791`** | `0.4771 ± 0.0509` | `0.373 ± 0.028` | **`9.00e-05`** |

*(Beats the `K=8` mean-shift control on interventional MSE by `-6.3%` while cutting observational anchor drift by **82,300×**, `9.00e-05` vs `7.41`.)*

### C. Asia (Lauritzen & Spiegelhalter 1988)
Exact BNLearn 8-node CPTs, 8 interventional `do`-queries, 3 seeds (`K=8`):

| Method | Exact `P(Y \| do(X))` MAE | Max Anchor Drift |
| :--- | :---: | :---: |
| Observational `P(Y \| X)` (`K=0`) | `0.2421 ± 0.0050` | `0.00e+00` |
| Empirical Mean (`K=8`) | `0.1199 ± 0.0138` | `N/A` |
| **`CausalSheafLayer` (`K=8`)** | **`0.1384 ± 0.0227`** | **`0.00e+00`** |

---

## 2. Remote NDIF Live 7B–72B LLM Proof (`cais/mmlu` + `causal-nlp/corr2cause`, 5 seeds)

Optional zero-GPU remote proof via [`nnsight>=0.8.4`](https://nnsight.net/) (`uv sync --extra ndif`, `zero_posthoc_offset=True`, `NDIF_API_KEY` loaded strictly from env or external `~/.config/causal-wm/secrets.env`):

```bash
NDIF_API_KEY="YOUR_KEY" uv run python benchmarks/run_ndif_llm_proof.py --model auto --dataset external
```

| Live NDIF Model (`D`, layers) | Arm | Novel MSE (`N=8`) | Residual Cos | Held-Out Pres MSE (`N=9`) | Held-Out Drift | Cal Anchor Drift (`N=18`) | Native-`D` Drift / SHA-256 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`allenai/Olmo-3-7B-Instruct`** (`4096`, `30->31`) | `base_frozen` | `0.2497` | `0.000` | `0.0000` | `0.00e+00` | `0.00e+00` | — |
| | `flat_adapter` | `0.0320` | `0.962` | `0.0735` | `3.88e+00` | `4.61e+00` | — |
| | `replay_l2` | `0.0163` | `0.968` | `0.0000` | `5.02e-02` | `5.32e-02` | — |
| | **`causal_sheaf`** | **`0.0220`** (-91.2%) | **`0.955`** | **`0.0000`** | **`0.00e+00`** | **`0.00e+00`** | **`0.00e+00` / OK** |
| **`Qwen/Qwen3-8B`** (`4096`, `34->35`) | `base_frozen` | `0.1316` | `0.000` | `0.0000` | `0.00e+00` | `0.00e+00` | — |
| | `flat_adapter` | `0.0024` | `0.992` | `0.0902` | `8.14e+00` | `8.49e+00` | — |
| | `replay_l2` | `0.0028` | `0.993` | `0.0000` | `8.09e-02` | `1.21e-01` | — |
| | **`causal_sheaf`** | **`0.0047`** (-96.4%) | **`0.984`** | **`0.0000`** | **`0.00e+00`** | **`0.00e+00`** | **`0.00e+00` / OK** |
| **`google/gemma-4-26B-A4B-it`** (`2816` MoE, `28->29`) | `base_frozen` | `1.6418` | `0.000` | `0.0000` | `0.00e+00` | `0.00e+00` | — |
| | `flat_adapter` | `0.0136` | `0.997` | `1.0078` | `4.75e+01` | `4.26e+01` | — |
| | `replay_l2` | `0.0129` | `0.997` | `0.0030` | `3.26e+00` | `5.45e-01` | — |
| | **`causal_sheaf`** | **`0.0230`** (-98.6%) | **`0.993`** | **`0.0000`** | **`0.00e+00`** | **`0.00e+00`** | **`0.00e+00` / OK** |
| **`Qwen/Qwen2.5-72B-Instruct`** (`8192`, `78->79`) | `base_frozen` | `1.0923` | `0.000` | `0.0000` | `0.00e+00` | `0.00e+00` | — |
| | `flat_adapter` | `0.0281` | `0.988` | `0.2431` | `4.47e+01` | `4.47e+01` | — |
| | `replay_l2` | `0.0254` | `0.989` | `0.0000` | `9.20e-01` | `3.66e-01` | — |
| | **`causal_sheaf`** | **`0.0402`** (-96.3%) | **`0.983`** | **`0.0000`** | **`0.00e+00`** | **`0.00e+00`** | **`0.00e+00` / OK** |

*(Across all 4 live model families `7B -> 72B` including `26B MoE`, `ImmuneRegimeGate`-gated `out_fast` cuts Novel MSE by **-91.2% to -98.6%** (`Residual Cos 0.955–0.993`) while holding **exact `0.00e+00` Held-Out & Calibration Anchor Drift** and **`0.00e+00` Native-`D` Drift (`rolled_back=False`, SHA-256 `OK`)**, vs `0.05–47.5` held-out drift for `replay_l2` and `flat_adapter`.)*

---

## 3. Parameter-Matched Phase-1 Co-Training + Phase-2 `K=8` Transformer (`CPU`, 3 seeds, `11.7 s`)

Zero-download deterministic CPU benchmark (`uv run python benchmarks/run_cotrain_transformer.py --device cpu --shots 8 --seeds 9001,9002,9003`):

| Arm | Params | Test Acc | OOD Acc (Flipped) | Anchor Acc | Anchor Drift | SHA-256 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `vanilla_base` | `176,449` | `0.474 ± 0.074` | `0.464 ± 0.024` | `0.847 ± 0.043` | `0.00e+00` | OK |
| `vanilla_flat_adapter` | `180,641` | `0.497 ± 0.061` | `0.430 ± 0.028` | `0.847 ± 0.043` | `3.21e-01` | OK |
| **`causal_sheaf_cotrained`** | **`169,541`** | **`0.505 ± 0.031`** | **`0.523 ± 0.061`** | **`0.861 ± 0.026`** | **`0.00e+00`** | **OK** |

`Arm C Pre -> Post (CPU): Test 0.430 -> 0.505 | OOD 0.430 -> 0.523`. *(With exact Cayley orthogonal bivector transport, $C^2$ quintic whitened `ImmuneRegimeGate`, and Power-of-2 equilibrated nullspace/Tikhonov projection, `causal_sheaf_cotrained` beats both `vanilla_base` and `vanilla_flat_adapter` across Test, Flipped-OOD, and Anchor accuracy simultaneously with fewer parameters and exact `0.00e+00` anchor drift vs `3.21e-01`.)*

---

## 4. `CAUSAL-GAUNTLET-5` (`seed=9001`, 20 procedural episodes/world)

Joint Pass Rate (`JPR` = simultaneous counterfactual accuracy + plan success + zero trap hits) against anti-gaming baselines:

| World | `CAUSAL-SHEAF` (`K=8`) JPR | CF Acc | Trap Rate | Mean Probes | `CAUSAL-SHEAF` (`K=5`) JPR | `CorrelationalOracle` (1000x) | `PassiveBayes` (`P=0`) | `SuccessBiasedMPC` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `confounded_forge` | **1.000** | 1.000 | 0.000 | 1.00 | **1.000** | 0.000 | 0.000 | 0.000 |
| `fault_line_shift` | **1.000** | 1.000 | 0.000 | 0.00 | **1.000** | 0.000 | 0.000 | 0.000 |
| `glass_bridge_trap` | **1.000** | 1.000 | 0.000 | 0.00 | **1.000** | 0.000 | 1.000 | 0.000 |
| `hybrid_lockbox` | **1.000** | 1.000 | 0.000 | 1.30 | **1.000** | 0.000 | 0.000 | 0.000 |
| `markov_equiv_maze` | **1.000** | 1.000 | 0.000 | 2.00 | **1.000** | 0.000 | 0.000 | 0.000 |

---

## 5. Neural `CausalSheafLayer` Unit Oracles (CPU, deterministic seeds)

| Capability | Measured Result |
| :--- | :--- |
| **128-Slot Adaptive Sparse Routing** (`N=128`, `d_slot=8`) | Recovers `k_active = 4` / `12` moving concepts automatically; **`0.65 ms`** CPU latency |
| **8-Shot `CoW + Nullspace` Adaptation** (`CoWFastLinear`) | Held-out novel MSE **`3.4114 -> 0.7802`** (-77.1%), **`anchor_drift = 0.00e+00`**, `base_sha256` immutable |
| **Latent Confounder Synthesis Ablation** (`2` slots + $U$) | Spawns `1` latent node, cuts slot-1 MSE **`0.0784 -> 0.0249`** (-68.2%); **`0/50`** FP on `K=5` i.i.d. noise |
| **Frozen 2-Layer Transformer + `use_cycle_loss`** (`d=64`, 8 shots) | Zero-gate logit diff **`0.00e+00`**; `use_cycle_loss=True` cuts slot MSE **`0.0258 -> 0.0157`** (-39.1%), `anchor_drift = 3.73e-09` |

---

## 6. Honest Scope Caveats (Frozen LLMs & Large-Scale Co-Training)

- **Frozen `Qwen2.5-Omni-3B` sidecar (`403 KB`, `gate=0.0` exact identity):** `CausalSheafLayer` cut anchor drift by `10^8–10^10×` vs flat MLP (`8.1e-10` vs `14.44` on `CLADDER`) and improved `ESC-50` audio OOD (`+3.9%`), while frozen text causal benchmarks stayed at baseline without Phase-1 co-training.
- **Large-scale Phase-1 co-training (`7B–70B+`):** Remote NDIF proofs above verify `K=8` residual-stream adaptation and `0.00e+00` anchor drift across `7B–72B` models; full end-to-end Phase-1 co-training on `7B–70B+` open LLMs requires GPU-cluster experiments not included in this CPU-verified `v0.1.1` release.
- **Verification commands:** See [VERIFY.md](../VERIFY.md) for the ~60-second deterministic verification protocol.

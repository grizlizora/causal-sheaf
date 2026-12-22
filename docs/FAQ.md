# Frequently Asked Questions (`causal-sheaf` / `causal-wm` v0.1.1)

## 1. What does `causal-sheaf` (`causal-wm`) actually do?

`causal-sheaf` provides a pure `numpy + torch` causal world model core (`CAUSAL-SHEAF-CORE`) and a drop-in PyTorch module (`CausalSheafLayer`) for **5–10 shot adaptation to new mechanisms or unseen classes without forgetting anchored skills**. It enforces `0.00e+00` anchor drift and SHA-256 base-weight immutability using an adaptive novelty-growing Multi-Prototype `ImmuneRegimeGate` paired with FP64 SVD/Tikhonov nullspace projection. On the symbolic-geometric side, it supports Pearl `do(X_k)` interventions, skew-symmetric causal bivectors ($B + B^\top = 0$), scale-free Mondrian Conformal ACI shift detection, and failure-aware tropical planning.

## 2. How can I verify every claim locally on a CPU laptop in ~60 seconds?

Clone the repository and run the full static, formal, unit, and external CPU benchmark suite with zero GPU or API keys:

```bash
git clone https://github.com/grizlizora/causal-sheaf && cd causal-sheaf
uv sync --dev
uv run ruff check . && uv run mypy src tests benchmarks && uv run pytest -v
uv run python benchmarks/run_cpu_external_proof.py --device cpu
uv run python benchmarks/run_cotrain_transformer.py --device cpu --shots 8 --seeds 9001,9002,9003
```

All `71/71` tests (including 6 SymPy formal certificates, 100 fuzz cases, and interop contract tests) and the external CPU proof (`Asia`, `Sachs`, `UCI Optical Split-Digits`) run deterministically on CPU. See [VERIFY.md](../VERIFY.md) for the full fail-closed `--offline` verification protocol and [docs/BENCHMARKS.md](BENCHMARKS.md) for all benchmark tables.

## 3. How does `CausalSheafLayer` compare honestly to LoRA, replay buffers, or flat adapters?

Standard flat adapters and unconstrained LoRA adapt fast to `K=8` shots (`0.872` new-task accuracy on `UCI Optical Split-Digits`) but catastrophically overwrite prior classes (`0.000` held-out old accuracy, `2.11e+02` anchor drift). L2 replay preserves old classes (`0.960`) but suppresses new-task learning (`0.462` new-task accuracy, `8.43e+00` drift). `CausalSheafLayer` achieves `0.737 ± 0.065` new-task accuracy (`+27.5%` over `replay_l2`) with `0.920 ± 0.011` held-out old accuracy and exact `0.00e+00` anchor drift; however, if you have `> 1,000` labeled samples and do not need strict zero-forgetting guarantees, standard fine-tuning or LoRA is simpler and faster.

## 4. What external, third-party benchmark numbers are verified right now?

All external benchmarks run with `zero_posthoc_offset=True` and fail-closed `--offline` (`MISSING_DATA`, never synthetic substitution):

- **UCI Optical Split-Digits** (`0..7` anchors -> `K=8/class` unseen `8..9`, 5 seeds): `0.737 ± 0.065` New-Task Acc, `0.920 ± 0.011` Held-Out Old Acc, `0.00e+00` Anchor Drift.
- **Sachs (*Science* 2005)** (11 human immune proteins, 7 chemical `do`-regimes, 3 seeds, `K=8`): `0.9635 ± 0.0672` Interventional MSE (beating both `OLS K=0` at `2.8558` and `OLS + K=8 Mean-Shift` at `0.9877`) with `8.93e-05` max anchor drift (83,000× lower than `OLS + Mean-Shift` at `7.41e+00`).
- **Asia (BNLearn 1988)** (exact 8-node CPTs, 8 `do`-queries, 3 seeds, `K=8`): `0.1325 ± 0.0297` `P(Y | do(X))` MAE with `0.00e+00` anchor drift (vs `0.2421` observational `K=0` and `0.1199` empirical mean `K=8`).
- **Live 7B–72B LLMs via NDIF** (official `cais/mmlu` anchors + `causal-nlp/corr2cause` causal shift, 5 seeds, `K=8`): reduces Novel MSE by `-91.2%` on `allenai/Olmo-3-7B-Instruct` (`D=4096`, Cos `0.955`), `-96.4%` on `Qwen/Qwen3-8B` (`D=4096`, Cos `0.984`), `-98.6%` on `google/gemma-4-26B-A4B-it` (`D=2816` MoE, Cos `0.993`), and `-96.3%` on `Qwen/Qwen2.5-72B-Instruct` (`D=8192`, Cos `0.983`) with **exact `0.00e+00` held-out & calibration anchor drift on all 4 models**, vs `0.05–47.5` drift for `replay_l2` and `flat_adapter`.

## 5. How does `ImmuneRegimeGate` keep anchor drift at `0.00e+00` without collapsing plasticity?

`ImmuneRegimeGate` builds an adaptive novelty-growing prototype coreset from anchor and support states (compressing dense redundant clusters and automatically growing up to `max_protos=512` for multimodal domains). It computes nearest-prototype relative energy $r(x) = d_A(x) / (d_A(x) + d_S(x) + \varepsilon)$ and applies a compactly supported $C^1$ smoothstep $\alpha(u) = 3u^2 - 2u^3$ calibrated so $\alpha(a_i) \equiv 0.0$ on all anchors in `fp32`, `fp16`, and `bf16`. When anchors and support overlap closely, adaptation falls back to FP64 exact-SVD right-nullspace projection (with Tikhonov Gram inverse rescue when `N_anc >= d_in`) plus a strict `anchor_tol` rollback guard.

## 6. How do I attach `CausalSheafLayer` to an existing PyTorch or HuggingFace Transformer?

Use the 1-line helper `attach_to_model(model)`, which auto-discovers the Transformer block list, freezes base weights, matches device and dtype (`fp32`/`fp16`/`bf16`), and initializes at `gate = 0` (exact logit identity):

```python
from causal_wm import attach_to_model, load_augmented_model

handle = attach_to_model(model)                 # exact identity at init
handle.save("./my_causal_sidecar")              # saves small sidecar, zero base-shard mutation
```

See [docs/INTEGRATION.md](INTEGRATION.md) for custom 3-line hooks, `adapt_few_shot(..., mode="hidden"|"slot")`, `do_mask` / `invariant_mask`, `snapshot_state()` / `restore_state()`, and §7 optional ecosystem interop (`GNCO-1M` / `Aegis-MI`).

## 7. What are the honest limitations of `v0.1.1`?

On a frozen `Qwen2.5-Omni-3B` backbone (`403 KB` sidecar), `CausalSheafLayer` cut anchor drift by `10^8–10^10×` vs flat MLP and improved `ESC-50` audio OOD (`+3.9%`), but frozen text causal benchmarks stayed at baseline because the backbone was not Phase-1 co-trained to read the sheaf residual. Large-scale Phase-1 co-training on `7B–70B+` open LLMs requires GPU-cluster runs not included in this CPU-verified `v0.1.1` release. Additionally, quantized runtimes (`GGUF`, `MLX`, `ONNX`, `TensorRT`) are not directly patched—attach and adapt in PyTorch first.

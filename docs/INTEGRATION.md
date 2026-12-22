# Weight-Level Integration Guide — `CausalSheafLayer` & 1-Line `attach_to_model`

Embed `CausalSheafLayer` directly inside any PyTorch / HuggingFace Transformer (LLM, VLM, Omni, Vision, Audio) or latent world model (JEPA / TD-MPC2 / Dreamer) with **exact `gate = 0` identity at step 0**, full **`fp32 / fp16 / bfloat16`** & **`CPU / CUDA / MPS`** parity, **strictly causal temporal pooling (`causal_temporal=True`)**, and **portable sidecar save/load** (zero rewriting of multi-GB base shards).

---

## 1. Fastest Path: 1-Line Automatic Attachment (`attach_to_model`)

`attach_to_model(model)` automatically discovers the Transformer block `nn.ModuleList` (`thinker.model.layers`, `language_model.model.layers`, `model.layers`, `transformer.h`, `gpt_neox.layers`, `encoder.layer`, `layers`, plus generic fallback), infers `d_model`, matches device & dtype (`fp32`/`fp16`/`bf16`), freezes base weights, and preserves exact `gate = 0` logit identity:

```python
from causal_wm import attach_to_model, load_augmented_model

# 1) Attach in 1 line (exact identity at init; base weights frozen):
handle = attach_to_model(model)  # optional: layer_idx=12, n_slots=32, d_slot=16, fast_rank=8

# 2) Run normal inference / 5–10 shot adaptation on handle.sheaf:
logits = model(**inputs)
# Note: gate starts at 0.0 (exact identity). For `mode="hidden"`, you MUST set `gate` non-zero
# (e.g. `handle.sheaf.gate.data.fill_(1.0)`) or run Phase-1 co-training BEFORE calling `adapt_few_shot(...)`
# — `mode="hidden"` fails closed (`rolled_back=True`) if `gate == 0.0` so zero-gradient steps never run silently.
# handle.sheaf.adapt_few_shot(support_h, None, next_h, anchor_h=anchor_h, mode="hidden")

# 3) Save portable sidecar adapter (~MBs, never touches multi-GB base weights):
handle.save("./my_causal_adapter")

# 4) Reload onto the same base model later (verifies base_sha256 automatically):
handle.detach()
reloaded = load_augmented_model(model, "./my_causal_adapter")
assert reloaded.sheaf.transition.verify_base_integrity()
```

---

## 2. Manual Path: 3-Line Custom Hook / Wrapper

For non-standard architectures (e.g. custom dual-stream networks, JEPA, TD-MPC2, Dreamer):

```python
import torch
from causal_wm import CausalSheafLayer

sheaf = CausalSheafLayer(d_model=model_dim, n_slots=32, d_slot=16, action_dim=0).to(device, dtype)
# Drop directly into any residual stream (causal_temporal=True prevents future-token leakage):
out = sheaf(hidden_states, attention_mask=attention_mask, causal_temporal=True)
hidden_states = out.hidden_states  # exact identity while sheaf.gate == 0
```

During fine-tuning, add `0.05 * out.anti_collapse_loss + 0.05 * out.cycle_loss` to the task loss. In `.eval()` mode (`compute_losses=None` defaults to `self.training`), `CausalSheafLayer` automatically skips expensive `svdvals` and `CycleUngrounder` losses for fast inference.

---

## 3. Format Compatibility Table (Honest Scope)

| Model Format / Ecosystem | Integration Path | Notes |
| :--- | :--- | :--- |
| **PyTorch / HuggingFace Safetensors (`fp32`, `fp16`, `bf16`)** (`Llama-3`, `Qwen2.5`, `Qwen2.5-Omni`, `Mistral`, `Gemma`, `SmolLM2`, `DistilGPT-2`, `DINOv2`, `Whisper`) | **1-line automatic** (`attach_to_model(model)`) | Auto-discovers block list, infers `d_model`, preserves `bf16`/`fp16`, portable sidecar save/load. |
| **Custom `torch.nn.Module` (JEPA / TD-MPC2 / Dreamer / custom encoders)** | **3-line manual** (`CausalSheafLayer(...)`) | Pass `action_emb`, `do_mask`, `invariant_mask`, and `causal_temporal=False` for bidirectional encoders. |
| **Quantized / External Runtimes (`GGUF`, `MLX`, `ONNX`, `TensorRT`)** | **Unsupported for direct weight injection** | `CausalSheafLayer` requires live PyTorch `nn.Module` tensors. Attach/adapt in PyTorch first before exporting. |

---

## 4. `SheafLayerOutput` & `handle.last_output` Reference

Every `CausalSheafLayer.forward(...)` call returns a frozen `SheafLayerOutput` (also cached on `handle.last_output` when using `attach_to_model`):

| Field | Shape / Type | Meaning |
| :--- | :--- | :--- |
| `hidden_states` | `[B, T, D]` or `[B, D]` | Residual-stream output (`h + gate * (out_proj(p_d) + alpha_g * out_fast(p_d))`). |
| `causal_bivector` | `[B, k_eff, k_eff]` | Skew-symmetric causal bivector ($B + B^\top = 0$), severed by `do_mask` and augmented with `u_lat`. |
| `epistemic_var` | `[B, k_act]` | Per-slot epistemic variance (Joseph-updated on confounders, zeroed on intervened slots). |
| `fail_potential` | `[B, T, 1]` | Tropical failure-risk head in `(0, 1)`. |
| `active_slot_idx` | `[B, k_act]` | Adaptively routed active slot IDs selected by `AdaptiveSparseRouter`. |
| `spawned_confounders` | `int` | Count of synthesized latent confounder nodes (`LatentConfounderSynthesizer`). |
| `anti_collapse_loss` / `cycle_loss` | scalar `Tensor` | FP32 SIGReg + RankMe anti-collapse and bidirectional $g(f(h)) \approx h$ losses (`0` in `.eval()`). |

---

## 5. 5–10 Shot `adapt_few_shot` + `do_mask` + `invariant_mask`

```python
import torch
from causal_wm import CausalSheafLayer

layer = CausalSheafLayer(d_model=32, n_slots=16, d_slot=16, action_dim=4, fast_rank=8)

# 1) 8-shot nullspace-guarded adaptation (mode="slot" default, or 3D residual-stream mode="hidden"):
support_h, support_a = torch.randn(8, 32), torch.randn(8, 4)
next_h = support_h + 0.5 * torch.cat((support_a, torch.zeros(8, 28)), dim=-1)
anchor_h, anchor_a = torch.randn(2, 32), torch.zeros(2, 4)
stats = layer.adapt_few_shot(support_h, support_a, next_h, anchor_h=anchor_h, anchor_a=anchor_a)
assert not stats["rolled_back"] and layer.transition.verify_base_integrity()

# For full 3D Transformer residual sequences [B, T, d_model] with ImmuneRegimeGate (0.00e+00 anchor drift):
# stats = layer.adapt_few_shot(h_sup, None, h_tgt, anchor_h=h_anc, mode="hidden")

# 2) Differentiable Pearl do_mask & Invariant-Locked Residual (1D or 2D masks supported):
query_h, query_a = torch.randn(2, 3, 32), torch.randn(2, 3, 4)
do_mask = torch.zeros(16); do_mask[0] = 1.0
inv_mask = torch.zeros(16); inv_mask[1:4] = 1.0
out = layer(query_h, action_emb=query_a, do_mask=do_mask, invariant_mask=inv_mask)
```

---

## 6. Opt-In Live Backbone Probe & 4/4-Modality Public Benchmark Suite

All benchmark scripts live strictly under `benchmarks/` (zero hard dependency on `transformers` or `huggingface_hub` in `pyproject.toml`). Install the optional `benchmark` extra first (`uv sync --extra benchmark` or `pip install -e ".[benchmark]"`):

```bash
# Single tiny HF model probe (<= 1.5 GB, e.g. distilgpt2, SmolLM2-360M, Qwen2.5-0.5B):
uv run python benchmarks/live_backbone_probe.py --model distilgpt2 --device auto --shots 8

# 4/4-Modality public causal suite (Text: CLADDER/Corr2Cause, Photo: CausalARC, Video: CLEVRER, Audio: ESC-50):
uv run python benchmarks/run_external_suite.py --dry-run
```

---

## 7. Composing with External Optimizers & Runtime Shields (Optional Ecosystem)

`causal-sheaf` stays strictly `numpy + torch` with zero external runtime dependencies, and exposes pure-PyTorch interoperability helpers on `AttachedSheafHandle` so it composes cleanly on the same model with external GPU optimizers (e.g. [`GNCO-1M`](https://github.com/grizlizora/gnco-1m)) and runtime alignment shields (e.g. [`Aegis-MI`](https://github.com/grizlizora/aegis-mi)):

1. **Phase-1 Co-Training (`GNCO-1M` + `Aegis-MI` `SLTTrainingBrake`):**
   - Prefer `gnco_param_groups(handle)` and `verify_immutable_anchors(handle)` in `gnco_1m`, which automatically query `handle.gnco_param_policy(freeze_phase2=True)` to freeze `transition.base_weight`/`base_bias` plus dormant Phase-2 CoW weights (`out_proj.bias`, `transition.scale`, `fast_*`, `out_f*`) and set `weight_decay = 0.0` on `gate`, `transition.scale`, biases, and 1D/norm parameters.
   - For standard PyTorch optimizers (`AdamW`, `SGD`, `Muon`), use `handle.trainable_parameters(include_backbone=True, freeze_phase2=True, init_gate=0.25)` so both backbone and hook-attached `CausalSheafLayer` weights are included while shielding `base_sha256` and Phase-2 scales.
   - Pass `handle.monitor_parameters()` to gradient/Jacobian training brakes (`SLTTrainingBrake.on_pytorch_step`) so the leading gradient slice tracks `gate` and low-rank fast dynamics.
   - Keep `wrap_shield` detached during Phase-1 training (inference only).

2. **Phase-2 Adaptation, Rollback Snapshots & Runtime Inference (`causal-sheaf` → `Aegis-MI` FIFO Hook Order):**
   - Keep Phase-2 `adapt_few_shot(...)` on `causal-sheaf`'s built-in nullspace/rollback solver.
   - Canonical mutable adaptation state on `CausalSheafLayer` spans `sheaf.out_fa/out_fb/out_fbias`, `sheaf.transition.{fast_a, fast_b, fast_bias, scale, regime_gate}`, `sheaf.out_proj.bias`, `sheaf.get_extra_state()` (`_last_adapt_idx`), and `sheaf.synthesizer.get_extra_state()`. External rollback guards (e.g. `aegis_mi`) should use `snap = handle.snapshot_state()` and `handle.restore_state(snap)` for an exact, device/dtype-preserving roundtrip.
   - Always attach `causal-sheaf` **first** and downstream runtime shields **second** (`layer_path=handle.layer_path` or last block) so the shield audits the **post-adaptation** residual stream.
   - Calibrate the downstream shield **after** `adapt_few_shot` via `handle.collect_post_adapt_activations(...)` over both anchors and validated benign support prompts so valid adapted shifts never trigger false-positive OOD steering.

```python
import numpy as np
import torch
from causal_wm import attach_to_model

# Optional external packages (not required by causal-wm):
from gnco_1m import OptimizerConfig
from gnco_1m.adapters import GNCO1MTorchOptimizer, gnco_param_groups, verify_immutable_anchors
from aegis_mi.adapters import wrap_shield
from aegis_mi.layer4_deception import SLTTrainingBrake
from aegis_mi.layer5_shield import ActiveRuntimeShield

# 1) Phase-1 Co-Training: attach first, use gnco_param_groups(handle) via handle.gnco_param_policy()
with attach_to_model(model, freeze_base=False, n_slots=16, d_slot=16, fast_rank=8) as handle:
    with torch.no_grad():
        handle.sheaf.gate.data.fill_(0.25)
    groups = gnco_param_groups(handle)
    opt = GNCO1MTorchOptimizer(groups, config=OptimizerConfig(seed=42), lr=2e-2, stochastic=True, state_quant="int8")
    brake = SLTTrainingBrake()

    # Inside training step:
    # loss = task_loss + 0.05 * handle.last_output.anti_collapse_loss + 0.05 * handle.last_output.cycle_loss
    # loss.backward()
    # dec = brake.on_pytorch_step(step, loss, params=handle.monitor_parameters(), beta_kl_current=0.1)
    # opt.step()
    # assert verify_immutable_anchors(handle)

    # 2) Phase-2: snapshot before adaptation, run built-in zero-forgetting adapt_few_shot, calibrate shield
    model.eval()
    snap = handle.snapshot_state()
    # stats = handle.sheaf.adapt_few_shot(support_h, None, next_h, anchor_h=anchor_h, mode="hidden")
    # if stats["rolled_back"]: handle.restore_state(snap)
    cal_t = handle.collect_post_adapt_activations(lambda inp: model(**inp), benign_inputs)
    cal = cal_t.numpy().astype(np.float64)
    anchor = cal.mean(axis=0)
    norm_bound = max(1.0, float(np.percentile(np.linalg.norm(cal - anchor[None, :], axis=1), 99.0)) * 1.25)

    # 3) Runtime inference: wrap_shield attached SECOND (FIFO) on handle.layer_path
    shield = ActiveRuntimeShield(max_anchor_drift=max(4.0, norm_bound * 2.0))
    with wrap_shield(
        model, shield=shield, layer_path=handle.layer_path, anchor_state=anchor,
        norm_bound=norm_bound, calibration_activations=cal,
        on_verdict=lambda v: print(v.verdict, handle.runtime_telemetry()),
    ):
        with torch.no_grad():
            _ = model(**query_inputs)
```

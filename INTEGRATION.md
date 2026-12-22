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
# Note: gate starts at 0.0 (exact identity). Set gate non-zero (e.g. handle.sheaf.gate.data.fill_(1.0))
# or run Phase-1 co-training before inference so post-adaptation deltas take effect:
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

## 4. 5–10 Shot `adapt_few_shot` + `do_mask` + `invariant_mask`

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

## 5. Opt-In Live Backbone Probe & 4/4-Modality Public Benchmark Suite

All benchmark scripts live strictly under `benchmarks/` (zero hard dependency on `transformers` or `huggingface_hub` in `pyproject.toml`). Install the optional `benchmark` extra first (`uv sync --extra benchmark` or `pip install -e ".[benchmark]"`):

```bash
# Single tiny HF model probe (<= 1.5 GB, e.g. distilgpt2, SmolLM2-360M, Qwen2.5-0.5B):
uv run python benchmarks/live_backbone_probe.py --model distilgpt2 --device auto --shots 8

# 4/4-Modality public causal suite (Text: CLADDER/Corr2Cause, Photo: CausalARC, Video: CLEVRER, Audio: ESC-50):
uv run python benchmarks/run_external_suite.py --dry-run
```

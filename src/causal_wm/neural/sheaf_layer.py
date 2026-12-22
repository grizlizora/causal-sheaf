"""Drop-in CausalSheafLayer(nn.Module): live bivector/epistemic wiring, bf16/MPS & C^1 Immune Gate."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

import causal_wm.neural.bivector_transport as bt
import causal_wm.neural.checkpoint as ckpt
import causal_wm.neural.cycle_bridge as cb
from causal_wm.neural.confounder_synth import LatentConfounderSynthesizer
from causal_wm.neural.cow_adapter import CoWFastLinear
from causal_wm.neural.slot_grounder import SlotConceptGrounder, anti_collapse_loss
from causal_wm.neural.sparse_router import AdaptiveSparseRouter


@dataclass(frozen=True)
class SheafLayerOutput:
    """Structured output returned by CausalSheafLayer.forward()."""
    hidden_states: torch.Tensor
    causal_bivector: torch.Tensor
    epistemic_var: torch.Tensor
    fail_potential: torch.Tensor
    active_slot_idx: torch.Tensor
    spawned_confounders: int
    anti_collapse_loss: torch.Tensor
    cycle_loss: torch.Tensor


class CausalSheafLayer(nn.Module):
    """Drop-in PyTorch causal sheaf layer (identity at init via zero gate, 5-10 shot CoW)."""
    def __init__(
        self, d_model: int, n_slots: int = 16, d_slot: int = 16, action_dim: int = 0,
        fast_rank: int = 8, k_min: int = 2, k_max: int = 16, synth_enabled: bool = True,
        use_cycle_loss: bool = True,
    ) -> None:
        super().__init__()
        self._cfg: dict[str, Any] = dict(
            d_model=d_model, n_slots=n_slots, d_slot=d_slot, action_dim=action_dim, fast_rank=fast_rank,
            k_min=k_min, k_max=k_max, synth_enabled=synth_enabled, use_cycle_loss=use_cycle_loss,
        )
        self.d_model, self.n_slots, self.d_slot, self.action_dim = d_model, n_slots, d_slot, action_dim
        self.synth_enabled, self.use_cycle_loss = synth_enabled, use_cycle_loss
        self.grounder = SlotConceptGrounder(d_model, n_slots, d_slot)
        self.ungrounder = cb.CycleUngrounder(d_model, n_slots, d_slot)
        self.router = AdaptiveSparseRouter(k_min=k_min, k_max=min(k_max, n_slots))
        self.transition = CoWFastLinear(d_slot + action_dim, d_slot, rank=fast_rank, persistence_init=True)
        self.biv_q, self.biv_k = nn.Linear(d_slot, d_slot, bias=False), nn.Linear(d_slot, d_slot, bias=False)
        self.var_head, self.fail_head = nn.Linear(d_slot, 1), nn.Linear(d_slot, 1)
        self.out_proj, self.gate = nn.Linear(d_slot, d_model), nn.Parameter(torch.zeros(1, dtype=torch.float32))
        self.out_fa, self.out_fb, self.out_fbias = bt.init_out_fast(d_model, d_slot, fast_rank)
        self.synthesizer, self._last_adapt_idx = LatentConfounderSynthesizer(), None

    def get_extra_state(self) -> dict[str, Any]:
        return {"idx": None if self._last_adapt_idx is None else self._last_adapt_idx.detach().cpu()}
    def set_extra_state(self, state: dict[str, Any]) -> None:
        if isinstance(state, dict) and "idx" in state:
            self._last_adapt_idx = None if state["idx"] is None else state["idx"].detach().clone()
    def gnco_param_policy(self, freeze_phase2: bool = True) -> dict[str, dict[str, Any]]:
        from causal_wm.neural.interop_state import sheaf_gnco_param_policy
        return sheaf_gnco_param_policy(self, freeze_phase2=freeze_phase2)
    def save_checkpoint(self, path: str | Path) -> Path: return ckpt.save_sheaf_checkpoint(self, path)
    @classmethod
    def from_checkpoint(cls, path: str | Path, map_location: str | torch.device = "cpu") -> CausalSheafLayer:
        return ckpt.load_sheaf_checkpoint(cls, path, map_location=map_location)  # type: ignore[no-any-return]

    def forward(
        self, hidden_states: torch.Tensor, action_emb: torch.Tensor | None = None,
        do_mask: torch.Tensor | None = None, slot_saliency: torch.Tensor | None = None,
        invariant_mask: torch.Tensor | None = None, causal_temporal: bool = True,
        attention_mask: torch.Tensor | None = None, compute_losses: bool | None = None,
    ) -> SheafLayerOutput:
        sq2 = hidden_states.ndim == 2; h3 = hidden_states.unsqueeze(1) if sq2 else hidden_states  # noqa: E702
        slots = self.grounder(h3, causal_temporal=causal_temporal, attention_mask=attention_mask)
        do_loss, zero = (self.training if compute_losses is None else compute_losses), h3.new_zeros(())
        ac_loss = anti_collapse_loss(slots) if do_loss else zero
        cyc = zero if not (do_loss and self.use_cycle_loss) else cb.cycle_consistency_loss(
            h3, slots, self.ungrounder, self.grounder
        )
        tok_sal = self.grounder.causal_token_saliency(h3)
        if causal_temporal and slot_saliency is None:
            idx_t = torch.topk(tok_sal, k=min(self.router.k_max, self.n_slots), dim=-1).indices
            active = torch.gather(slots, 2, idx_t.unsqueeze(-1).expand(-1, -1, -1, self.d_slot))
            k_act = self.router.select_k_active(tok_sal[:, -1].mean(dim=0))
        else:
            sal = self.grounder.slot_saliency(h3, slots) if slot_saliency is None else slot_saliency
            active, a_idx, k_act = self.router(slots, sal)
            idx_t = a_idx.unsqueeze(1).expand(-1, slots.shape[1], -1)
        gx = bt.gate_features(self, h3, action_emb)
        next_act = self.transition(cb.concat_action_to_slots(active, action_emb, self.action_dim), gx)
        biv_t, coupled, epist_t, m_t = bt.coupled_bivector_transport(self, active, next_act, idx_t, do_mask)
        n_spawn = self.synthesizer.spawned_count if self.synth_enabled else 0
        if n_spawn > 0:
            epist_t = bt.apply_synth_epistemic(self, epist_t, idx_t, m_t)
        a_idx, biv_l, ep_l = idx_t[:, -1, :k_act], biv_t[:, -1, :k_act, :k_act], epist_t[:, -1, :k_act]
        if n_spawn > 0:
            biv_l = self.synthesizer.augment_bivector(biv_l, a_idx, None if m_t is None else m_t[:, -1, :k_act])
        p_d, p_n = bt.pool_coupled_residual(
            tok_sal, active, coupled, epist_t, m_t, idx_t, self.n_slots, invariant_mask
        )
        dh = bt.project_output_delta(self, p_d, gx)
        fp = torch.sigmoid(self.fail_head(p_n.to(self.fail_head.weight)))
        oh = (h3 + dh.to(h3)).squeeze(1) if sq2 else (h3 + dh.to(h3))
        return SheafLayerOutput(oh, biv_l, ep_l, fp, a_idx, n_spawn, ac_loss, cyc)

    def predict_next_slots(
        self, hidden_states: torch.Tensor, action_emb: torch.Tensor | None = None,
        observed_residual: torch.Tensor | None = None, observed_slot: int = 0,
    ) -> torch.Tensor:
        h3 = hidden_states.unsqueeze(1) if hidden_states.ndim == 2 else hidden_states
        slots = self.grounder(h3)
        if self._last_adapt_idx is not None:
            cur_idx = self._last_adapt_idx.to(device=slots.device)
            active = slots[:, :, cur_idx, :]
        else:
            active, cur_idx, _ = self.router(slots, self.grounder.slot_saliency(h3, slots))
        tx = cb.concat_action_to_slots(active, action_emb, self.action_dim)
        pred: torch.Tensor = self.transition(tx, bt.gate_features(self, h3, action_emb))
        if self.synth_enabled and self.synthesizer.spawned_count > 0 and observed_residual is not None:
            corr = self.synthesizer.predict_correction(observed_residual, observed_slot, cur_idx)
            return pred + (corr.unsqueeze(1) if corr.ndim == 3 and pred.ndim == 4 else corr)
        return pred

    def adapt_few_shot(
        self, support_h: torch.Tensor, support_a: torch.Tensor | None, next_h: torch.Tensor,
        anchor_h: torch.Tensor | None = None, anchor_a: torch.Tensor | None = None,
        steps: int = 30, anchor_tol: float = 1e-4, mode: str = "slot",
    ) -> dict[str, float | int | bool]:
        a = (self, support_h, support_a, next_h, anchor_h, anchor_a, steps, anchor_tol, mode)
        return ckpt.run_sheaf_few_shot(*a)

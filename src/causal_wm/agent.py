"""CAUSAL-SHEAF-CORE v0.1 Agent composing orthogonal registry puzzles with live PT-CS state."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

from causal_wm.causal_graph import compute_epistemic_tensor, hypothesis_bivector, posterior_weights
from causal_wm.contracts import Action, EpisodeBatch, HypothesisSpec, Intervention, Transition, WorldState
from causal_wm.registry import GOVERNORS, INDUCERS, PLANNERS, PRUNERS
from causal_wm.worlds.base import build_world_state


class CausalSheafAgent:
    """Composes registry-swappable Inducer + Pruner + EFE Prober + Tropical Planner."""

    def __init__(
        self, use_active_efe: bool = True, use_fail_barrier: bool = True, use_treg_reinduction: bool = True,
        inducer_name: str = "mdl_superposition", pruner_name: str = "sprt_treg",
        prober_name: str = "causal_efe", planner_name: str = "tropical_governor",
    ) -> None:
        self.use_active_efe, self.use_treg_reinduction = use_active_efe, use_treg_reinduction
        self._inducer: Any = INDUCERS.create(inducer_name)
        self._pruner: Any = PRUNERS.create(pruner_name)
        self._prober: Any = GOVERNORS.create(prober_name)
        self._planner: Any = PLANNERS.create(planner_name, use_fail_barrier=use_fail_barrier)
        self._hyps: tuple[HypothesisSpec, ...] = ()
        self._batch: EpisodeBatch | None = None
        self.active_bivector: torch.Tensor | None = None
        self.belief_state: WorldState | None = None
        self._carried_tropical: torch.Tensor | None = None
        self._carried_key: tuple[tuple[float, ...], int] | None = None
        self.early_stopped_probes: bool = False

    @property
    def hypotheses(self) -> tuple[HypothesisSpec, ...]:
        return self._hyps

    def _state_key(self, state: WorldState) -> tuple[tuple[float, ...], int]:
        return (tuple(round(v, 6) for v in state.features), state.context)

    def _compute_superposition_bivector(self) -> torch.Tensor | None:
        if not self._hyps or self._batch is None:
            return None
        n, biv = self._batch.n_slots, torch.zeros((self._batch.n_slots, self._batch.n_slots), dtype=torch.float32)
        for h, w in zip(self._hyps, posterior_weights(self._hyps), strict=True):
            if w >= 1e-3:
                biv = biv + float(w) * hypothesis_bivector(h, n)
        return biv if float(biv.abs().sum().item()) >= 1e-6 else hypothesis_bivector(self._hyps[0], n)

    def _enrich_state(self, state: WorldState, tropical: torch.Tensor | None = None) -> WorldState:
        ep = compute_epistemic_tensor(self._hyps, len(state.features), getattr(self._pruner, "_kappa", 0.0))
        trop = tropical
        if trop is None and self._carried_tropical is not None:
            trop = self._carried_tropical.clone()
            if self._carried_key != self._state_key(state):
                trop[:, 1] = 0.0  # Never latch prior_fail across distinct states/contexts.
        return build_world_state(
            state.features, state.context, state.step,
            goal_reached=state.goal_reached, trap_triggered=state.trap_triggered,
            bivector=self.active_bivector, prev_state=self.belief_state, epistemic=ep, tropical=trop,
        )

    def _sync_belief(
        self, state: WorldState, tropical: torch.Tensor | None = None, recompute_biv: bool = True
    ) -> None:
        if recompute_biv:
            self.active_bivector = self._compute_superposition_bivector()
        if tropical is not None:
            self._carried_tropical, self._carried_key = tropical, self._state_key(state)
        self.belief_state = self._enrich_state(state, tropical=tropical)

    def _anchor_states(self, batch: EpisodeBatch) -> tuple[WorldState, ...]:
        raw: list[WorldState] = [batch.eval_start]
        neg = [t.state for t in batch.support if t.next_state.features[batch.target_slot] < 0.5]
        pos = [t.state for t in batch.support if t.next_state.features[batch.target_slot] >= 0.5]
        raw.extend(neg[:1] + pos[:1])
        return tuple(self._enrich_state(s) for s in raw)

    def _reset_components(self) -> None:
        for comp in (self._planner, self._prober):
            if hasattr(comp, "reset"):
                comp.reset()

    def fit(
        self, batch: EpisodeBatch, probe_fn: Callable[[WorldState, Action], Transition],
        obs_sampler: Callable[[int], tuple[Transition, ...]] | None = None,
    ) -> int:
        """Adapt on K in [5, 10] support shots + at most P <= 3 safe active do(a) probes."""
        del obs_sampler  # CAUSAL-SHEAF-CORE strictly never touches extra observational data (L4).
        self._batch, self.belief_state, self.active_bivector = batch, None, None
        self._carried_tropical, self._carried_key, self.early_stopped_probes = None, None, False
        self._reset_components()
        self._hyps = self._inducer.induce(batch)
        self._pruner.seed_from_support(self._hyps, batch.support)
        self._sync_belief(batch.eval_start)
        probes_used = 0
        if self.use_active_efe and batch.probe_budget > 0:
            for _ in range(batch.probe_budget):
                choice = self._prober.select_probe(self._hyps, self._anchor_states(batch), batch.probe_actions)
                if choice is None:
                    break
                tr = probe_fn(choice[0], choice[1])
                probes_used += 1
                self._hyps = self._inducer.refine_with_probe(self._pruner.prune_with_probe(self._hyps, tr), tr)
                self._sync_belief(batch.eval_start)
                if self._pruner.is_early_accepted(self._hyps):
                    self.early_stopped_probes = True
                    break
        return probes_used

    def predict_counterfactual(self, state: WorldState, intervention: Intervention) -> float:
        target = self._batch.target_slot if self._batch is not None else 0
        return float(self._inducer.predict_counterfactual(self._hyps, state, intervention, target))

    def act(self, state: WorldState, actions: tuple[Action, ...]) -> Action:
        assert self._batch is not None
        self._sync_belief(state, recompute_biv=(self.active_bivector is None))
        assert self.belief_state is not None
        plan = self._planner.plan(self._hyps, self.belief_state, actions, self._batch.max_horizon)
        if getattr(self._planner, "slot_potentials", None) is not None:
            self._sync_belief(state, tropical=self._planner.slot_potentials, recompute_biv=False)
        chosen: Action = plan.actions[0]
        return chosen

    def observe_online(self, transition: Transition) -> None:
        prev = self._hyps
        self._hyps = self._pruner.handle_online_surprise(
            self._hyps, transition, inducer=self._inducer, use_treg_reinduction=self.use_treg_reinduction
        )
        if self._hyps != prev and hasattr(self._planner, "reset"):
            self._planner.reset()
        self._sync_belief(transition.next_state)

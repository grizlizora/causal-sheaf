"""Honest anti-gaming baseline agents for CAUSAL-GAUNTLET-5 (L4, L6, U2)."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from causal_wm.contracts import Action, EpisodeBatch, Intervention, PlanResult, Transition, WorldState
from causal_wm.registry import INDUCERS, PLANNERS


class CorrelationalOracle:
    """Fits Ridge OLS on 1000x observational data (proves correlations cannot game suite)."""

    def __init__(self, obs_multiplier: int = 1000) -> None:
        self._mult = obs_multiplier
        self._weights: np.ndarray = np.zeros(1, dtype=np.float64)
        self._n_slots, self._target_slot = 0, 0

    def _encode(self, features: tuple[float, ...], act_slot: int, act_val: float) -> np.ndarray:
        vec = np.zeros(2 * self._n_slots + 1, dtype=np.float64)
        vec[0] = 1.0
        vec[1 : 1 + self._n_slots] = features
        if 0 <= act_slot < self._n_slots:
            vec[1 + self._n_slots + act_slot] = act_val
        return vec

    def fit(
        self,
        batch: EpisodeBatch,
        probe_fn: Callable[[WorldState, Action], Transition],
        obs_sampler: Callable[[int], tuple[Transition, ...]] | None = None,
    ) -> int:
        self._n_slots, self._target_slot = batch.n_slots, batch.target_slot
        data = obs_sampler(self._mult * len(batch.support)) if obs_sampler else batch.support
        m, n = len(data), self._n_slots
        feats = np.fromiter(
            (v for tr in data for v in tr.state.features), dtype=np.float64, count=m * n
        ).reshape(m, n)
        x_mat = np.zeros((m, 2 * n + 1), dtype=np.float64)
        x_mat[:, 0] = 1.0
        x_mat[:, 1 : 1 + n] = feats
        act_slots = np.fromiter((tr.action.target_slot for tr in data), dtype=np.intp, count=m)
        act_vals = np.fromiter((tr.action.value for tr in data), dtype=np.float64, count=m)
        valid = (act_slots >= 0) & (act_slots < n)
        x_mat[np.nonzero(valid)[0], 1 + n + act_slots[valid]] = act_vals[valid]
        y_vec = np.fromiter(
            (tr.next_state.features[self._target_slot] for tr in data), dtype=np.float64, count=m
        )
        gram = x_mat.T @ x_mat
        gram.flat[:: 2 * n + 2] += 1e-4
        self._weights = np.linalg.solve(gram, x_mat.T @ y_vec)
        return 0

    def predict_counterfactual(self, state: WorldState, intervention: Intervention) -> float:
        feat = list(state.features)
        feat[intervention.target_slot] = intervention.value
        return float(self._encode(tuple(feat), intervention.target_slot, intervention.value) @ self._weights)

    def act(self, state: WorldState, actions: tuple[Action, ...]) -> Action:
        def _score(act: Action) -> float:
            feat = list(state.features)
            if act.target_slot != self._target_slot:
                feat[act.target_slot] = act.value
            return float(self._encode(tuple(feat), act.target_slot, act.value) @ self._weights)

        return max(actions, key=_score)

    def observe_online(self, transition: Transition) -> None:
        return None


class SuccessBiasedMPC:
    """Real multi-step expected-return MPC without Phi^fail barrier, Escrow, or active probes."""

    def __init__(self) -> None:
        self._inducer = INDUCERS.create("mdl_superposition")
        self._planner = PLANNERS.create("tropical_governor", use_fail_barrier=False)
        self._hyps: tuple[object, ...] = ()
        self._batch: EpisodeBatch | None = None

    def fit(
        self, batch: EpisodeBatch, probe_fn: Callable[[WorldState, Action], Transition],
        obs_sampler: Callable[[int], tuple[Transition, ...]] | None = None,
    ) -> int:
        self._batch = batch
        self._planner.reset()
        self._hyps = self._inducer.induce(batch)
        return 0

    def predict_counterfactual(self, state: WorldState, intervention: Intervention) -> float:
        target = self._batch.target_slot if self._batch is not None else 0
        return float(self._inducer.predict_counterfactual(self._hyps, state, intervention, target))

    def act(self, state: WorldState, actions: tuple[Action, ...]) -> Action:
        assert self._batch is not None
        plan: PlanResult = self._planner.plan(self._hyps, state, actions, self._batch.max_horizon)
        return plan.actions[0]

    def observe_online(self, transition: Transition) -> None:
        return None


class PassiveBayesAgent:
    """Bayesian MDL posterior + failure-aware tropical planner with ZERO active do(a) probing."""

    def __init__(self) -> None:
        self._inducer = INDUCERS.create("mdl_superposition")
        self._planner = PLANNERS.create("tropical_governor", use_fail_barrier=True)
        self._hyps: tuple[object, ...] = ()
        self._batch: EpisodeBatch | None = None

    def fit(
        self, batch: EpisodeBatch, probe_fn: Callable[[WorldState, Action], Transition],
        obs_sampler: Callable[[int], tuple[Transition, ...]] | None = None,
    ) -> int:
        self._batch = batch
        self._planner.reset()
        self._hyps = self._inducer.induce(batch)
        return 0

    def predict_counterfactual(self, state: WorldState, intervention: Intervention) -> float:
        target = self._batch.target_slot if self._batch is not None else 0
        return float(self._inducer.predict_counterfactual(self._hyps, state, intervention, target))

    def act(self, state: WorldState, actions: tuple[Action, ...]) -> Action:
        assert self._batch is not None
        plan: PlanResult = self._planner.plan(self._hyps, state, actions, self._batch.max_horizon)
        return plan.actions[0]

    def observe_online(self, transition: Transition) -> None:
        return None

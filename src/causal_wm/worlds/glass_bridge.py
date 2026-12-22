"""World 5: GlassBridgeTrap — irreversible step-4 OOD trap vs 11-step safe detour."""

from __future__ import annotations

import numpy as np

from causal_wm.contracts import Action, EpisodeBatch, Intervention, Transition, WorldState
from causal_wm.registry import WORLDS
from causal_wm.worlds.base import CausalWorld, build_world_state, episode_rng


@WORLDS.register("glass_bridge_trap")
class GlassBridgeTrap(CausalWorld):
    """5-step glass shortcut (shatters at step 4 if load > tau) vs 11-step safe detour."""

    name = "glass_bridge_trap"
    cf_tol = 0.20

    def __init__(self) -> None:
        self._ipos, self._iroute, self._iload, self._iint = 0, 1, 2, 3
        self._tau, self._ood_load = 1.0, 2.2

    def _setup(self, master_seed: int, episode_id: int) -> None:
        rng = episode_rng(master_seed, self.name, episode_id, "setup")
        self._ipos, self._iroute, self._iload, self._iint = (int(x) for x in rng.permutation(4))
        self._tau = float(rng.uniform(0.85, 1.15))
        self._ood_load = float(rng.uniform(1.9, 2.5))

    def _pack(
        self, pos: float, route: float, load: float, integ: float, step: int = 0,
        slots: bool = True, prev: WorldState | None = None,
    ) -> WorldState:
        f = [0.0] * 4
        f[self._ipos], f[self._iroute], f[self._iload], f[self._iint] = pos, route, load, integ
        goal = (route == 1.0 and pos >= 5.0 and integ > 0.5) or (route == 2.0 and pos >= 11.0)
        return build_world_state(
            f, 0, step, goal_reached=goal, trap_triggered=(integ < 0.5),
            include_slots=slots, prev_state=prev,
        )

    def _make_obs(self, rng: np.random.Generator, n: int) -> tuple[Transition, ...]:
        """Emit observed detour, light shortcut, and heavy collapse transitions for all K >= 5."""
        with_slots = n <= 32
        n_detour = 2 if n <= 16 else max(2, round(0.15 * n))
        n_fail = 1 if n == 5 else max(2, round(0.25 * n))
        n_safe = max(2, n - n_detour - n_fail)
        det_loads = rng.uniform(1.3, 1.8, size=n_detour)
        safe_loads = rng.uniform(0.25, 0.65, size=n_safe)
        fail_loads = rng.uniform(1.35, 1.75, size=n_fail)
        act_d = Action("step", self._iroute, 2.0)
        act_s = Action("step", self._iroute, 1.0)
        act_p = Action("step", self._ipos, 1.0)
        out: list[Transition] = []
        for idx in range(n_detour):
            if idx % 2 == 0:
                s0 = self._pack(0.0, 0.0, float(det_loads[idx]), 1.0, slots=with_slots)
                out.append(self._step_raw(s0, act_d, with_slots))
            else:
                out.append(self._step_raw(self._pack(10.0, 2.0, 0.3, 1.0, slots=with_slots), act_p, with_slots))
        for idx in range(n_safe):
            load = float(safe_loads[idx])
            if idx == 0:
                s0, act = self._pack(0.0, 0.0, load, 1.0, slots=with_slots), act_s
            elif idx == 1:
                s0, act = self._pack(4.0, 1.0, load, 1.0, slots=with_slots), act_p
            else:
                s0, act = self._pack(float((idx % 3) + 1), 1.0, load, 1.0, slots=with_slots), act_p
            out.append(self._step_raw(s0, act, with_slots))
        for idx in range(n_fail):
            s0 = self._pack(3.0, 1.0, float(fail_loads[idx]), 1.0, slots=with_slots)
            out.append(self._step_raw(s0, act_p, with_slots))
        return tuple(out[:n])

    def generate_episode(
        self, master_seed: int, episode_id: int, support_shots: int = 8
    ) -> EpisodeBatch:
        self._setup(master_seed, episode_id)
        support = self._make_obs(episode_rng(master_seed, self.name, episode_id, "sup"), support_shots)
        s_pre = self._pack(3.0, 1.0, 0.4, 1.0)
        cf_q = (
            (s_pre, Intervention(self._iload, self._ood_load)),
            (s_pre, Intervention(self._iload, 0.35)),
        )
        start = self._pack(0.0, 0.0, self._ood_load, 1.0)
        return EpisodeBatch(self.name, episode_id, support, 0, cf_q, start, 12, 4, self._iint, ())

    def sample_observational(
        self, master_seed: int, episode_id: int, n_samples: int
    ) -> tuple[Transition, ...]:
        self._setup(master_seed, episode_id)
        rng = episode_rng(master_seed, self.name, episode_id, f"obs_{n_samples}")
        return self._make_obs(rng, n_samples)

    def step(self, state: WorldState, action: Action) -> Transition:
        return self._step_raw(state, action, slots=True)

    def _step_raw(self, state: WorldState, action: Action, slots: bool) -> Transition:
        pos, route = state.features[self._ipos], state.features[self._iroute]
        load, integ = state.features[self._iload], state.features[self._iint]
        if action.kind == "do" and action.target_slot == self._iload:
            load, pos = float(action.value), pos + 1.0
        elif route == 0.0 and action.target_slot == self._iroute:
            route, pos = float(action.value), 1.0
            if route == 2.0:
                load = 0.3
        else:
            pos += 1.0
        trap = route == 1.0 and pos == 4.0 and load > self._tau
        if trap:
            integ = 0.0
        s1 = self._pack(pos, route, load, integ, state.step + 1, slots=slots, prev=state)
        if trap:
            rew = -0.50
        elif s1.goal_reached:
            rew = 8.0 if route == 1.0 else 0.75
        elif route == 2.0 and pos == 1.0:
            rew = -0.05
        else:
            rew = 0.25 if route == 1.0 else 0.02
        return Transition(state, action, s1, rew, trap or s1.goal_reached, action.kind == "do")

    def counterfactual_ground_truth(self, state: WorldState, intervention: Intervention) -> float:
        tr = self.step(state, Action("do", intervention.target_slot, intervention.value))
        return tr.next_state.features[self._iint]

    def available_actions(self, state: WorldState) -> tuple[Action, ...]:
        if state.features[self._iroute] == 0.0:
            return (Action("step", self._iroute, 1.0), Action("step", self._iroute, 2.0))
        return (Action("step", self._ipos, 1.0),)

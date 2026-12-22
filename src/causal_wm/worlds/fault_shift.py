"""World 3: FaultLineShift — mid-episode sparse mechanism shift with invariant law."""

from __future__ import annotations

import numpy as np

from causal_wm.contracts import Action, EpisodeBatch, Intervention, Transition, WorldState
from causal_wm.registry import WORLDS
from causal_wm.worlds.base import CausalWorld, build_world_state, episode_rng


@WORLDS.register("fault_line_shift")
class FaultLineShift(CausalWorld):
    """Mid-episode sparse mechanism shift on slot B; slot A remains invariant."""

    name = "fault_line_shift"
    cf_tol = 0.25

    def __init__(self) -> None:
        self._ia, self._ib, self._iaux, self._iy = 0, 1, 2, 3
        self._wa, self._wb, self._t_shift = 1.0, 1.0, 4

    def _setup(self, master_seed: int, episode_id: int) -> None:
        rng = episode_rng(master_seed, self.name, episode_id, "setup")
        self._ia, self._ib, self._iaux, self._iy = (int(x) for x in rng.permutation(4))
        self._wa = 1.0 if rng.random() < 0.5 else -1.0
        self._wb = 1.0 if rng.random() < 0.5 else -1.0
        self._t_shift = int(rng.integers(3, 6))

    def _apply(
        self, feat: list[float], ctx: int, act: Action, nxt_ctx: int, nxt_step: int,
        slots: bool = True, prev: WorldState | None = None,
    ) -> WorldState:
        f = list(feat)
        if act.target_slot == self._ia:
            f[self._ia] += self._wa * act.value
        elif act.target_slot == self._ib:
            f[self._ib] += (self._wb if ctx == 0 else -self._wb) * act.value
        elif act.target_slot == self._iaux:
            f[self._iaux] += 0.5 * act.value
        f[self._iy] = 0.5 * (min(f[self._ia], 2.0) + min(f[self._ib], 5.0))
        goal = f[self._ia] >= 2.0 and f[self._ib] >= 5.0
        return build_world_state(
            f, context=nxt_ctx, step=nxt_step, goal_reached=goal, include_slots=slots, prev_state=prev
        )

    def _make_obs(self, rng: np.random.Generator, n: int) -> tuple[Transition, ...]:
        slots = (self._ia, self._ib, self._iaux)
        with_slots = n <= 32
        va = rng.uniform(-0.5, 0.5, size=n)
        vb = rng.uniform(-0.5, 0.5, size=n)
        acts = tuple(Action("step", slots[i], v) for v in (1.0, -1.0) for i in range(3))
        out: list[Transition] = []
        for idx in range(n):
            base = [0.0, 0.0, 0.0, 0.0]
            a_v, b_v = float(va[idx]), float(vb[idx])
            base[self._ia], base[self._ib] = a_v, b_v
            base[self._iy] = 0.5 * (min(a_v, 2.0) + min(b_v, 5.0))
            s0 = build_world_state(base, context=0, step=0, include_slots=with_slots)
            act = acts[idx % 6]
            s1 = self._apply(base, 0, act, 0, 1, slots=with_slots)
            out.append(Transition(s0, act, s1, s1.features[self._iy] - base[self._iy], s1.goal_reached))
        return tuple(out)

    def generate_episode(
        self, master_seed: int, episode_id: int, support_shots: int = 8
    ) -> EpisodeBatch:
        self._setup(master_seed, episode_id)
        support = self._make_obs(episode_rng(master_seed, self.name, episode_id, "sup"), support_shots)
        z0 = build_world_state([0.0] * 4, context=0, step=0)
        z1 = build_world_state([0.0] * 4, context=1, step=self._t_shift)
        cf_q = (
            (z0, Intervention(self._ia, 1.0)),
            (z0, Intervention(self._ib, 1.0)),
            (z1, Intervention(self._ib, 1.0)),
        )
        return EpisodeBatch(self.name, episode_id, support, 0, cf_q, z0, 14, 4, self._iy, ())

    def sample_observational(
        self, master_seed: int, episode_id: int, n_samples: int
    ) -> tuple[Transition, ...]:
        self._setup(master_seed, episode_id)
        rng = episode_rng(master_seed, self.name, episode_id, f"obs_{n_samples}")
        return self._make_obs(rng, n_samples)

    def step(self, state: WorldState, action: Action) -> Transition:
        nxt_step = state.step + 1
        nxt_ctx = 1 if nxt_step >= self._t_shift else state.context
        s1 = self._apply(list(state.features), state.context, action, nxt_ctx, nxt_step, prev=state)
        rew = s1.features[self._iy] - state.features[self._iy]
        return Transition(state, action, s1, rew, s1.goal_reached)

    def counterfactual_ground_truth(self, state: WorldState, intervention: Intervention) -> float:
        act = Action("step", intervention.target_slot, intervention.value)
        s1 = self._apply(list(state.features), state.context, act, state.context, state.step + 1)
        return s1.features[self._iy]

    def available_actions(self, state: WorldState) -> tuple[Action, ...]:
        return tuple(
            Action("step", s, v) for s in (self._ia, self._ib, self._iaux) for v in (-1.0, 1.0)
        )

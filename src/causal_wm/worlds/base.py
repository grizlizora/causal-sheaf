"""Deterministic blake2b PRNG, PT-CS state builder, and CausalWorld protocol (L4, L7)."""

from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from typing import Protocol

import numpy as np
import torch

from causal_wm.contracts import (
    Action,
    EpisodeBatch,
    Intervention,
    ObjectSlotState,
    Transition,
    WorldState,
)
from causal_wm.multivector import pga_log, pga_mul, pga_reverse


def episode_rng(
    master_seed: int, world_name: str, episode_id: int, salt: str = ""
) -> np.random.Generator:
    """Cross-OS deterministic blake2b PRNG seeded per (master_seed, world, episode)."""
    payload = f"{master_seed}|{world_name}|{episode_id}|{salt}".encode()
    digest = hashlib.blake2b(payload, digest_size=16).digest()
    return np.random.default_rng(int.from_bytes(digest, "little"))


def build_world_state(
    features: Sequence[float],
    context: int,
    step: int,
    goal_reached: bool = False,
    trap_triggered: bool = False,
    bivector: torch.Tensor | None = None,
    include_slots: bool = True,
    prev_state: WorldState | None = None,
    epistemic: torch.Tensor | None = None,
    tropical: torch.Tensor | None = None,
) -> WorldState:
    """Construct coupled PT-CS WorldState with exact unit 2D PGA motors and Lie twists."""
    feat_tuple = tuple(float(v) for v in features)
    if not include_slots:
        return WorldState((), feat_tuple, context, step, goal_reached, trap_triggered, None)
    n = len(feat_tuple)
    vals = torch.tensor(feat_tuple, dtype=torch.float32)
    motors = torch.zeros((n, 4), dtype=torch.float32)
    motors[:, 0] = 1.0
    motors[:, 2] = 0.5 * vals
    motors[:, 3] = 0.5 * float(context)
    if prev_state is not None and len(prev_state.slots) == n:
        prev_m = torch.stack([s.pga_motor for s in prev_state.slots], dim=0)
        twists = pga_log(pga_mul(pga_reverse(prev_m), motors))
    else:
        twists = torch.zeros((n, 4), dtype=torch.float32)
    biv = torch.zeros((n, n), dtype=torch.float32) if bivector is None else bivector.float()
    epist = torch.zeros((n, 3), dtype=torch.float32) if epistemic is None else epistemic.float()
    if tropical is not None and tropical.shape == (n, 2):
        trops = tropical.float()
    else:
        base_t = torch.tensor([1.0 if goal_reached else 0.0, 1.0 if trap_triggered else 0.0], dtype=torch.float32)
        trops = base_t.unsqueeze(0).expand(n, 2).clone()
    slots = tuple(
        ObjectSlotState(
            slot_id=i,
            identity_mode=int(round(feat_tuple[i])),
            pga_motor=motors[i],
            pga_twist=twists[i],
            causal_bivector=biv[i],
            epistemic_state=epist[i],
            tropical_potential=trops[i],
        )
        for i in range(n)
    )
    return WorldState(slots, feat_tuple, context, step, goal_reached, trap_triggered, biv)


class AgentProtocol(Protocol):
    """Unified interface for CAUSAL-SHEAF-CORE and anti-gaming baselines."""

    def fit(
        self,
        batch: EpisodeBatch,
        probe_fn: Callable[[WorldState, Action], Transition],
        obs_sampler: Callable[[int], tuple[Transition, ...]] | None = None,
    ) -> int: ...

    def predict_counterfactual(self, state: WorldState, intervention: Intervention) -> float: ...

    def act(self, state: WorldState, actions: tuple[Action, ...]) -> Action: ...

    def observe_online(self, transition: Transition) -> None: ...


class CausalWorld(ABC):
    """Base protocol for procedural, anti-gaming CAUSAL-GAUNTLET-5 environments."""

    name: str
    cf_tol: float

    @abstractmethod
    def generate_episode(
        self, master_seed: int, episode_id: int, support_shots: int = 8
    ) -> EpisodeBatch: ...

    @abstractmethod
    def sample_observational(
        self, master_seed: int, episode_id: int, n_samples: int
    ) -> tuple[Transition, ...]: ...

    @abstractmethod
    def step(self, state: WorldState, action: Action) -> Transition: ...

    @abstractmethod
    def counterfactual_ground_truth(
        self, state: WorldState, intervention: Intervention
    ) -> float: ...

    @abstractmethod
    def available_actions(self, state: WorldState) -> tuple[Action, ...]: ...

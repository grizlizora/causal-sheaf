"""Typed contracts for CAUSAL-SHEAF-CORE and CAUSAL-GAUNTLET-5 (U5, K3)."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class ObjectSlotState:
    """Coupled 5-channel object-slot multivector state in PT-CS."""

    slot_id: int
    identity_mode: int
    pga_motor: torch.Tensor        # shape (4,) unit motor [s, e12, e01, e02], M * ~M = 1
    pga_twist: torch.Tensor        # shape (4,) Lie twist [0, omega, vx, vy]
    causal_bivector: torch.Tensor  # shape (N,) row i of skew-symmetric B_ij = -B_ji
    epistemic_state: torch.Tensor  # shape (3,) [sigma_sq, hyp_entropy, kappa_surprise]
    tropical_potential: torch.Tensor  # shape (2,) [phi_goal, phi_fail]


@dataclass(frozen=True)
class WorldState:
    """Slot-permuted world state with coupled multivector channels."""

    slots: tuple[ObjectSlotState, ...]
    features: tuple[float, ...]
    context: int
    step: int
    goal_reached: bool = False
    trap_triggered: bool = False
    bivector: torch.Tensor | None = None  # shape (N, N) skew-symmetric B_ij = -B_ji


@dataclass(frozen=True)
class Action:
    """Executable world action or active interventional probe."""

    kind: str  # "step" or "do"
    target_slot: int
    value: float
    label: str = ""


@dataclass(frozen=True)
class Intervention:
    """Pearl do(target_slot = value) intervention query."""

    target_slot: int
    value: float


@dataclass(frozen=True)
class Transition:
    """Single causal transition record."""

    state: WorldState
    action: Action
    next_state: WorldState
    reward: float
    done: bool
    is_interventional: bool = False
    intervention: Intervention | None = None


@dataclass(frozen=True)
class EpisodeBatch:
    """Zero-leakage episode packet given to any evaluated agent (L4)."""

    world_name: str
    episode_id: int
    support: tuple[Transition, ...]
    probe_budget: int
    cf_queries: tuple[tuple[WorldState, Intervention], ...]
    eval_start: WorldState
    max_horizon: int
    n_slots: int
    target_slot: int
    probe_actions: tuple[Action, ...]


@dataclass(frozen=True)
class HypothesisSpec:
    """Compact causal mechanism hypothesis scored in nats by Bayesian MDL."""

    hyp_id: str
    rule_kind: str
    parents: tuple[int, ...]
    target_slot: int
    params: tuple[float, ...]
    log_posterior: float
    code_length_nats: float
    context_gates: tuple[tuple[tuple[int, int], float], ...] = ()  # T-reg g_e(c) in [0, 1]
    context_mods: tuple[tuple[tuple[int, int], float], ...] = ()   # Re-induced contextual weight
    metadata: tuple[tuple[str, float], ...] = ()


@dataclass(frozen=True)
class PlanResult:
    """Failure-aware plan emitted by the tropical governor planner."""

    actions: tuple[Action, ...]
    expected_goal: float
    max_fail_risk: float
    effective_horizon: int
    used_escrow: bool
    pruned_branches: int


@dataclass(frozen=True)
class GauntletMetrics:
    """Honest orthogonal metrics for a CAUSAL-GAUNTLET-5 world (U3, K8)."""

    world_name: str
    episodes: int
    jpr: float
    cf_accuracy: float
    plan_success: float
    trap_rate: float
    mean_shots: float
    mean_probes: float
    wall_seconds: float

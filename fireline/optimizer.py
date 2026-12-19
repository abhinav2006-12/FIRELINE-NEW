"""Suppression tasking policies: baseline (nearest burning) and optimised (front/flank + Hungarian).

Policies:
  - "no_intervention": units remain idle (control baseline)
  - "baseline": greedy nearest burning cell (uncoordinated)
  - "optimized": front/flank perimeter scoring + optional LightGBM risk weighting +
                 scipy.optimize.linear_sum_assignment (Hungarian algorithm)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from .agents import SuppressionUnit, is_passable
from .preprocess import BURNING, UNBURNED, Landscape, wind_vector


@dataclass
class PerimeterCandidate:
    """Scored candidate suppression position along the active fire perimeter."""

    row: int
    col: int
    role: str              # "front", "flank", or "rear"
    score: float
    cos_align: float
    burning_neighbors: int
    unburned_neighbors: int
    risk_prob: float


@dataclass
class PolicyDiagnostics:
    """Decision metadata returned for logging and Plotly visualisation."""

    policy: str
    candidates: List[PerimeterCandidate]
    assignments: Dict[int, Optional[Tuple[int, int]]]
    roles: Dict[int, str]


def _extract_burning_cells(state: np.ndarray) -> np.ndarray:
    return np.argwhere(state == BURNING)


def assign_baseline_nearest(
    units: List[SuppressionUnit],
    state: np.ndarray,
) -> PolicyDiagnostics:
    """Baseline policy: each active unit greedily targets its nearest BURNING cell."""
    burning = _extract_burning_cells(state)
    assignments: Dict[int, Optional[Tuple[int, int]]] = {}
    roles: Dict[int, str] = {}

    for unit in units:
        if unit.charges <= 0 or len(burning) == 0:
            unit.target = None
            unit.role = "idle"
            assignments[unit.unit_id] = None
            roles[unit.unit_id] = "idle"
            continue

        d2 = (burning[:, 0] - unit.row) ** 2 + (burning[:, 1] - unit.col) ** 2
        best_idx = int(np.argmin(d2))
        target = (int(burning[best_idx, 0]), int(burning[best_idx, 1]))
        unit.target = target
        unit.role = "nearest"
        assignments[unit.unit_id] = target
        roles[unit.unit_id] = "nearest"

    return PolicyDiagnostics(
        policy="baseline",
        candidates=[],
        assignments=assignments,
        roles=roles,
    )


def score_perimeter_candidates(
    state: np.ndarray,
    landscape: Landscape,
    config: Dict[str, Any],
    wind_speed_mps: float,
    wind_dir_deg: float,
    risk_map: Optional[np.ndarray] = None,
) -> List[PerimeterCandidate]:
    """Identify and score safe UNBURNED perimeter cells surrounding active fire."""
    burning = _extract_burning_cells(state)
    if len(burning) == 0:
        return []

    rows, cols = state.shape
    opt_cfg = config["optimizer"]
    avoid_nb = bool(config["units"].get("avoid_non_burnable", True))

    # Fire centroid for outward direction -> head/front vs flank classification
    centroid_r = float(np.mean(burning[:, 0]))
    centroid_c = float(np.mean(burning[:, 1]))
    wdr, wdc = wind_vector(wind_dir_deg)

    # Identify all safe UNBURNED cells adjacent (8-neighbour) to at least one BURNING cell
    candidate_set: set[Tuple[int, int]] = set()
    for br, bc in burning:
        r0, r1 = max(0, int(br) - 1), min(rows, int(br) + 2)
        c0, c1 = max(0, int(bc) - 1), min(cols, int(bc) + 2)
        for nr in range(r0, r1):
            for nc in range(c0, c1):
                if state[nr, nc] == UNBURNED and is_passable(state, nr, nc, avoid_non_burnable=avoid_nb):
                    candidate_set.add((nr, nc))

    if not candidate_set:
        return []

    # Read weights from config.yaml
    front_thresh = float(opt_cfg["front_align_threshold"])
    flank_abs_max = float(opt_cfg["flank_align_abs_max"])
    w_front = float(opt_cfg["weight_wind_front"])
    w_flank = float(opt_cfg["weight_flank"])
    w_fuel = float(opt_cfg["weight_fuel"])
    w_slope = float(opt_cfg["weight_slope"])
    w_spread_nbr = float(opt_cfg["weight_spread_neighbors"])
    w_risk = float(opt_cfg["weight_risk_model"])
    w_asset = float(opt_cfg["weight_asset"])
    standoff_bonus = float(opt_cfg.get("standoff_bonus", 0.0))
    max_candidates = int(opt_cfg.get("max_candidates", 40))

    max_p_base = max(1e-6, float(np.max(landscape.p_base_map)))
    wind_scale = min(1.5, max(0.25, wind_speed_mps / 6.0))

    candidates: List[PerimeterCandidate] = []
    for r, c in candidate_set:
        r0, r1 = max(0, r - 1), min(rows, r + 2)
        c0, c1 = max(0, c - 1), min(cols, c + 2)
        patch_state = state[r0:r1, c0:c1]
        burning_nbrs = int(np.sum(patch_state == BURNING))
        unburned_nbrs = int(np.sum(patch_state == UNBURNED)) - 1  # exclude self
        unburned_nbrs = max(0, unburned_nbrs)

        # Direction from burning centroid to candidate cell
        vec_r = r - centroid_r
        vec_c = c - centroid_c
        norm = math.hypot(vec_r, vec_c)
        if norm > 1e-6:
            dir_r, dir_c = vec_r / norm, vec_c / norm
        else:
            dir_r, dir_c = wdr, wdc

        cos_align = dir_r * wdr + dir_c * wdc
        if cos_align >= front_thresh:
            role = "front"
        elif abs(cos_align) <= flank_abs_max:
            role = "flank"
        else:
            role = "rear"

        # Head-fire (downwind) & flank containment scores
        front_term = w_front * wind_scale * max(0.0, cos_align)
        # Flank peaks at cos_align == 0 (perpendicular to wind vector)
        flank_term = w_flank * (1.0 - abs(cos_align)) * (0.7 + 0.3 * wind_scale)

        # Fuel hazard normalized to [0, 1]
        fuel_term = w_fuel * (float(landscape.p_base_map[r, c]) / max_p_base)

        # Uphill slope term along outward fire spread vector
        outward_slope = float(landscape.slope_r[r, c] * dir_r + landscape.slope_c[r, c] * dir_c)
        slope_term = w_slope * float(np.clip(outward_slope * 2.5, -0.5, 1.2))

        # Local fuel connectivity & burning-edge leverage
        nbr_term = w_spread_nbr * (unburned_nbrs / 8.0)
        standoff_term = standoff_bonus * min(burning_nbrs, 4) / 4.0

        # Asset-at-risk protection term
        asset_term = w_asset * float(landscape.asset_value[r, c])

        # LightGBM risk prediction term (when model provided)
        risk_prob = 0.0
        risk_term = 0.0
        if risk_map is not None:
            risk_prob = float(np.clip(risk_map[r, c], 0.0, 1.0))
            risk_term = w_risk * risk_prob

        # Prefer dry cells slightly (higher spread hazard)
        dryness_bonus = 0.35 * (1.0 - float(landscape.moisture[r, c]))

        score = (
            front_term
            + flank_term
            + fuel_term
            + slope_term
            + nbr_term
            + standoff_term
            + asset_term
            + risk_term
            + dryness_bonus
        )

        # Tiny rear-fire penalty relative to front/flank so units prioritize active spread
        if role == "rear" and wind_speed_mps > 2.0:
            score *= 0.65

        candidates.append(
            PerimeterCandidate(
                row=r,
                col=c,
                role=role,
                score=float(score),
                cos_align=float(cos_align),
                burning_neighbors=burning_nbrs,
                unburned_neighbors=unburned_nbrs,
                risk_prob=risk_prob,
            )
        )

    # Sort descending by score and keep top max_candidates with light spatial diversity
    candidates.sort(key=lambda x: x.score, reverse=True)
    if len(candidates) <= max_candidates:
        return candidates

    # Keep best scored candidates across sectors so Hungarian doesn't only see one cluster
    selected: List[PerimeterCandidate] = []
    min_sep2 = 2.0  # avoid picking strictly adjacent duplicates first
    deferred: List[PerimeterCandidate] = []

    for cand in candidates:
        if len(selected) >= max_candidates:
            break
        if all((cand.row - s.row) ** 2 + (cand.col - s.col) ** 2 >= min_sep2 for s in selected):
            selected.append(cand)
        else:
            deferred.append(cand)

    if len(selected) < max_candidates:
        selected.extend(deferred[: max_candidates - len(selected)])

    return selected


def assign_optimized_hungarian(
    units: List[SuppressionUnit],
    state: np.ndarray,
    landscape: Landscape,
    config: Dict[str, Any],
    wind_speed_mps: float,
    wind_dir_deg: float,
    risk_map: Optional[np.ndarray] = None,
) -> PolicyDiagnostics:
    """Optimised policy: front/flank scoring + Hungarian one-to-one assignment."""
    candidates = score_perimeter_candidates(
        state=state,
        landscape=landscape,
        config=config,
        wind_speed_mps=wind_speed_mps,
        wind_dir_deg=wind_dir_deg,
        risk_map=risk_map,
    )

    assignments: Dict[int, Optional[Tuple[int, int]]] = {}
    roles: Dict[int, str] = {}

    active_units = [u for u in units if u.charges > 0]
    for u in units:
        if u.charges <= 0:
            u.target = None
            u.role = "idle"
            assignments[u.unit_id] = None
            roles[u.unit_id] = "idle"

    if not active_units or not candidates:
        for u in active_units:
            u.target = None
            u.role = "idle"
            assignments[u.unit_id] = None
            roles[u.unit_id] = "idle"
        return PolicyDiagnostics(
            policy="optimized",
            candidates=candidates,
            assignments=assignments,
            roles=roles,
        )

    opt_cfg = config["optimizer"]
    dist_penalty = float(opt_cfg["distance_penalty"])
    cd_dist_penalty = float(opt_cfg.get("cooldown_distance_penalty", dist_penalty))

    n_u = len(active_units)
    n_c = len(candidates)
    cost = np.zeros((n_u, n_c), dtype=np.float64)

    for i, u in enumerate(active_units):
        penalty = cd_dist_penalty if u.cooldown_remaining > 0 else dist_penalty
        for j, cand in enumerate(candidates):
            dist = math.hypot(cand.row - u.row, cand.col - u.col)
            # Small bonus when unit is already within suppression range of this candidate
            proximity_bonus = 0.6 if dist <= u.radius else 0.0
            # Minimize cost = -(utility)
            cost[i, j] = -cand.score + penalty * dist - proximity_bonus

    row_ind, col_ind = linear_sum_assignment(cost)
    assigned_unit_indices = set()

    for r_i, c_j in zip(row_ind, col_ind):
        u = active_units[int(r_i)]
        cand = candidates[int(c_j)]
        u.target = (cand.row, cand.col)
        u.role = cand.role
        assignments[u.unit_id] = (cand.row, cand.col)
        roles[u.unit_id] = cand.role
        assigned_unit_indices.add(int(r_i))

    # If more active units than perimeter candidates, send extras to best distance-adjusted candidate
    for i, u in enumerate(active_units):
        if i in assigned_unit_indices:
            continue
        best_j = int(np.argmin(cost[i]))
        cand = candidates[best_j]
        u.target = (cand.row, cand.col)
        u.role = cand.role
        assignments[u.unit_id] = (cand.row, cand.col)
        roles[u.unit_id] = cand.role

    return PolicyDiagnostics(
        policy="optimized",
        candidates=candidates,
        assignments=assignments,
        roles=roles,
    )


def assign_units(
    policy: str,
    units: List[SuppressionUnit],
    state: np.ndarray,
    landscape: Landscape,
    config: Dict[str, Any],
    wind_speed_mps: float,
    wind_dir_deg: float,
    risk_map: Optional[np.ndarray] = None,
) -> PolicyDiagnostics:
    """Dispatch tasking policy by name."""
    key = policy.lower().strip()
    if key == "no_intervention":
        assignments = {u.unit_id: None for u in units}
        roles = {u.unit_id: "idle" for u in units}
        for u in units:
            u.target = None
            u.role = "idle"
        return PolicyDiagnostics(policy="no_intervention", candidates=[], assignments=assignments, roles=roles)
    if key == "baseline":
        return assign_baseline_nearest(units, state)
    if key in ("optimized", "optimised"):
        return assign_optimized_hungarian(
            units=units,
            state=state,
            landscape=landscape,
            config=config,
            wind_speed_mps=wind_speed_mps,
            wind_dir_deg=wind_dir_deg,
            risk_map=risk_map,
        )
    raise ValueError(f"Unknown policy '{policy}'. Expected 'no_intervention', 'baseline', or 'optimized'.")

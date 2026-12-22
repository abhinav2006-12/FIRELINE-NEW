"""Probabilistic suppression optimizer for the Blackout mission.

Reuses Fireline's `SuppressionUnit`, safe BFS movement, and suppression rules with
the exact heterogeneous fleet from `data/blackout/core_reference/resources.csv`
(U1–U6), without modifying `config.yaml` or `fireline/`.

Scoring rule for safe candidate cell (r, c):
  utility = w_new * (0.6 * P(new_affected_3) + 0.4 * P(new_affected_6)) * (0.5 + asset_value)
          + w_burn * P(burning_now) * (1 - P(burning_now))  # near-perimeter safety leverage
          + w_unc * P(new_affected_6) * 4 * P(new_affected_6) * (1 - P(new_affected_6))  # scout/pre-position
          - travel_cost * dist
          - cooldown_penalty * dist (when cooling down)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from fireline.agents import (
    SuppressionUnit,
    apply_suppression,
    evacuate_if_burning,
    find_safe_next_position,
    units_summary,
)
from fireline.preprocess import BURNED, BURNING, NON_BURNABLE, SUPPRESSED, UNBURNED, Landscape, wind_vector
from fireline.simulator import NEIGHBOR_DC, NEIGHBOR_DIST, NEIGHBOR_DR, _step_ca_kernel

from .data import cell_id_to_rc, rc_to_cell_id
from .forecast import CheckpointForecast


@dataclass
class BlackoutUnitMove:
    unit_id: str
    start_rc: Tuple[int, int]
    start_cell: str
    target_rc: Optional[Tuple[int, int]]
    target_cell: Optional[str]
    next_rc: Tuple[int, int]
    next_cell: str
    role: str
    score: float
    charges_remaining: int
    cooldown_steps: int


def create_blackout_units(
    resources_df: pd.DataFrame,
    step_minutes: int = 10,
    cell_size_m: float = 100.0,
    radius_cells: float = 1.5,
) -> Tuple[List[SuppressionUnit], List[str]]:
    """Create heterogeneous SuppressionUnit fleet from `core_reference/resources.csv`."""
    units: List[SuppressionUnit] = []
    unit_names: List[str] = []
    for idx, row in enumerate(resources_df.itertuples(index=False)):
        r, c = cell_id_to_rc(row.start_cell)
        speed_cells = max(1, int(round((float(row.speed_m_per_min) * step_minutes) / cell_size_m)))
        cd_steps = max(0, int(math.ceil(float(row.cooldown_min) / step_minutes)))
        cap = max(0, int(row.capacity_cells))
        units.append(
            SuppressionUnit(
                unit_id=idx,
                row=r,
                col=c,
                speed=speed_cells,
                max_charges=cap,
                charges=cap,
                radius=float(radius_cells),
                cooldown=cd_steps,
            )
        )
        unit_names.append(str(row.unit_id))
    return units, unit_names


def assign_probabilistic_targets(
    units: List[SuppressionUnit],
    unit_names: List[str],
    forecast: CheckpointForecast,
    landscape: Landscape,
    max_candidates: int = 48,
    w_new: float = 4.2,
    w_burn_edge: float = 1.1,
    w_uncertainty: float = 1.35,
    dist_penalty: float = 0.08,
    cd_dist_penalty: float = 0.04,
    burning_safety_thresh: float = 0.55,
) -> List[BlackoutUnitMove]:
    """Assign heterogeneous units to safe high-value / high-uncertainty cells via Hungarian."""
    rows, cols = landscape.shape
    p_b = forecast.p_burning_now
    p_n3 = forecast.p_new_affected_3
    p_n6 = forecast.p_new_affected_6
    asset = landscape.asset_value
    burnable = landscape.fuel != 0

    # Candidate mask: safe cells (low P(burning_now)), burnable, non-trivial spread threat or uncertainty
    safe_mask = burnable & (p_b < burning_safety_thresh)
    threat = 0.60 * p_n3 + 0.40 * p_n6
    unc_new = 4.0 * p_n6 * (1.0 - p_n6)
    expected_burn_val = w_new * threat * (0.50 + asset)
    # Scout/pre-position bonus where probability is meaningful AND confidence is low
    scout_bonus = w_uncertainty * p_n6 * unc_new
    edge_bonus = w_burn_edge * (4.0 * p_b * (1.0 - p_b)) * np.clip(p_n3 + 0.15, 0.0, 1.0)
    cell_score = np.where(safe_mask, expected_burn_val + scout_bonus + edge_bonus, -1e9)

    flat_idx = np.argsort(cell_score.ravel())[::-1]
    cands: List[Tuple[int, int, float, str]] = []
    min_sep2 = 4.0  # keep spatial diversity across flanks/front
    for fi in flat_idx:
        if len(cands) >= max_candidates:
            break
        r, c = divmod(int(fi), cols)
        sc = float(cell_score[r, c])
        if sc <= 0.01:
            break
        if any((r - pr) ** 2 + (c - pc) ** 2 < min_sep2 for pr, pc, _, _ in cands):
            continue
        role = "scout" if (scout_bonus[r, c] > expected_burn_val[r, c] * 0.45) else "contain"
        cands.append((r, c, sc, role))

    moves: List[BlackoutUnitMove] = []
    active = [(i, u) for i, u in enumerate(units) if u.charges > 0]

    # Pre-build pseudo-passability map from P(burning_now) so units route around probable active fire
    pseudo_state = np.full((rows, cols), UNBURNED, dtype=np.int32)
    pseudo_state[landscape.fuel == 0] = NON_BURNABLE
    pseudo_state[p_b >= burning_safety_thresh] = BURNING

    assigned: Dict[int, Tuple[int, int, float, str]] = {}
    if active and cands:
        cost = np.zeros((len(active), len(cands)), dtype=np.float64)
        for ai, (_, u) in enumerate(active):
            dp = cd_dist_penalty if u.cooldown_remaining > 0 else dist_penalty
            for cj, (cr, cc, sc, _) in enumerate(cands):
                dist = math.hypot(cr - u.row, cc - u.col)
                cost[ai, cj] = -sc + dp * dist
        r_ind, c_ind = linear_sum_assignment(cost)
        for ri, cj in zip(r_ind, c_ind):
            u_idx = active[int(ri)][0]
            assigned[u_idx] = cands[int(cj)]

    for i, u in enumerate(units):
        name = unit_names[i] if i < len(unit_names) else f"U{i+1}"
        sr, sc = u.row, u.col
        if i in assigned:
            tr, tc, tsc, role = assigned[i]
            u.target = (tr, tc)
            u.role = role
            nr, nc = find_safe_next_position(
                state=pseudo_state,
                start=(sr, sc),
                goal=(tr, tc),
                max_steps=u.speed,
                avoid_non_burnable=True,
            )
            moves.append(
                BlackoutUnitMove(
                    unit_id=name,
                    start_rc=(sr, sc),
                    start_cell=rc_to_cell_id(sr, sc),
                    target_rc=(tr, tc),
                    target_cell=rc_to_cell_id(tr, tc),
                    next_rc=(nr, nc),
                    next_cell=rc_to_cell_id(nr, nc),
                    role=role,
                    score=round(tsc, 4),
                    charges_remaining=u.charges,
                    cooldown_steps=u.cooldown_remaining,
                )
            )
        else:
            u.target = None
            u.role = "idle"
            moves.append(
                BlackoutUnitMove(
                    unit_id=name,
                    start_rc=(sr, sc),
                    start_cell=rc_to_cell_id(sr, sc),
                    target_rc=None,
                    target_cell=None,
                    next_rc=(sr, sc),
                    next_cell=rc_to_cell_id(sr, sc),
                    role="idle",
                    score=0.0,
                    charges_remaining=u.charges,
                    cooldown_steps=u.cooldown_remaining,
                )
            )
    return moves


def simulate_containment_policy(
    policy: str,
    landscape: Landscape,
    sim_config: Dict[str, Any],
    resources_df: pd.DataFrame,
    true_wind_series: List[Dict[str, float]],
    forecasts_by_step: Optional[Dict[int, CheckpointForecast]] = None,
    steps: int = 72,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compare containment on a simulated CAL01-matched wildfire under identical RNG & wind.

    Policies:
      - `no_intervention`: units idle
      - `baseline`: existing nearest-burning policy acting on true state
      - `blackout_prob`: probabilistic optimizer acting on estimated probability maps
    """
    rows, cols = landscape.shape
    state = np.full((rows, cols), UNBURNED, dtype=np.int32)
    state[landscape.fuel == 0] = NON_BURNABLE
    burn_timer = np.zeros((rows, cols), dtype=np.int32)
    for r, c in landscape.ignition_cells:
        if state[r, c] != NON_BURNABLE:
            state[r, c] = BURNING
            dur = int(landscape.burn_duration_map[r, c])
            burn_timer[r, c] = dur if dur > 0 else 1

    units, unit_names = create_blackout_units(resources_df)
    rng = np.random.default_rng(int(seed) + 55_001)
    s_cfg = sim_config["spread"]

    sorted_fc_steps = sorted(forecasts_by_step.keys()) if forecasts_by_step else []
    active_fc: Optional[CheckpointForecast] = None

    for s in range(1, steps + 1):
        # Update active forecast only when checkpoint <= s (strictly causal)
        if forecasts_by_step and sorted_fc_steps:
            avail_steps = [k for k in sorted_fc_steps if k <= s]
            if avail_steps:
                active_fc = forecasts_by_step[avail_steps[-1]]

        # Tasking
        if policy == "baseline":
            burning = np.argwhere(state == BURNING)
            for u in units:
                if u.charges <= 0 or len(burning) == 0:
                    u.target = None
                else:
                    d2 = (burning[:, 0] - u.row) ** 2 + (burning[:, 1] - u.col) ** 2
                    bi = int(np.argmin(d2))
                    u.target = (int(burning[bi, 0]), int(burning[bi, 1]))
        elif policy == "blackout_prob":
            if active_fc is not None:
                assign_probabilistic_targets(units, unit_names, active_fc, landscape)
            else:
                # Before first checkpoint (step < 18), pre-position units safely toward ignition
                ig_r, ig_c = landscape.ignition_cells[0]
                for u in units:
                    u.target = (ig_r, ig_c) if u.charges > 0 else None
        else:
            for u in units:
                u.target = None

        # Movement (units strictly obey cannot-enter-BURNING constraint on TRUE state!)
        for u in units:
            evacuate_if_burning(u, state, avoid_non_burnable=True)
            if u.target is not None:
                nr, nc = find_safe_next_position(state, u.pos, u.target, max_steps=u.speed, avoid_non_burnable=True)
                if (nr, nc) != u.pos:
                    u.distance_moved += math.hypot(nr - u.row, nc - u.col)
                    u.row, u.col = nr, nc
            if state[u.row, u.col] == BURNING:
                u.burning_violations += 1

        # Suppression
        if policy != "no_intervention":
            apply_suppression(units, state, burn_timer, suppress_unburned_line=True)

        # Spread step using identical RNG draws & wind series
        ws = float(true_wind_series[s]["wind_speed_mps"]) if s < len(true_wind_series) else float(true_wind_series[-1]["wind_speed_mps"])
        wd = float(true_wind_series[s]["wind_dir_deg"]) if s < len(true_wind_series) else float(true_wind_series[-1]["wind_dir_deg"])
        wdr, wdc = wind_vector(wd)
        draws = rng.random((rows, cols, 8), dtype=np.float64)
        state, burn_timer, _ = _step_ca_kernel(
            state=state,
            burn_timer=burn_timer,
            elevation_m=landscape.elevation_m,
            p_base_map=landscape.p_base_map,
            burn_duration_map=landscape.burn_duration_map,
            moisture=landscape.moisture,
            rand_draws=draws,
            cell_size_m=landscape.cell_size_m,
            wind_speed_mps=ws,
            wind_dr=wdr,
            wind_dc=wdc,
            wind_speed_coeff=float(s_cfg["wind_speed_coeff"]),
            slope_coeff=float(s_cfg["slope_coeff"]),
            moisture_coeff=float(s_cfg["moisture_coeff"]),
            min_prob=float(s_cfg.get("min_prob", 0.0)),
            max_prob=float(s_cfg.get("max_prob", 1.0)),
            neighbor_dr=NEIGHBOR_DR,
            neighbor_dc=NEIGHBOR_DC,
            neighbor_dist=NEIGHBOR_DIST,
        )

    burned_mask = (state == BURNING) | (state == BURNED)
    usum = units_summary(units)
    return {
        "policy": policy,
        "burned_ha": int(np.sum(burned_mask)),
        "burning_end_ha": int(np.sum(state == BURNING)),
        "suppressed_ha": int(np.sum(state == SUPPRESSED)),
        "assets_burned": round(float(np.sum(landscape.asset_value[burned_mask])), 2),
        **usum,
    }

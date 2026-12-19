"""Suppression unit agents, safe pathfinding, and action execution.

Units have:
  - speed (cells / 10-min step)
  - charges (remaining suppression deployments)
  - radius (suppression effect radius in cells)
  - cooldown (steps before unit can suppress again)

Hard invariant:
  Units cannot enter burning cells (state == BURNING).
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .preprocess import BURNING, NON_BURNABLE, SUPPRESSED, UNBURNED, Landscape

_MOVE_OFFSETS: List[Tuple[int, int]] = [
    (-1, 0),
    (1, 0),
    (0, -1),
    (0, 1),
    (-1, -1),
    (-1, 1),
    (1, -1),
    (1, 1),
]


@dataclass
class SuppressionUnit:
    """Single firefighting suppression unit on the grid."""

    unit_id: int
    row: int
    col: int
    speed: int
    max_charges: int
    charges: int
    radius: float
    cooldown: int
    cooldown_remaining: int = 0
    target: Optional[Tuple[int, int]] = None
    role: str = "idle"
    charges_used: int = 0
    cells_extinguished: int = 0
    cells_retarded: int = 0
    distance_moved: float = 0.0
    burning_violations: int = 0

    @property
    def pos(self) -> Tuple[int, int]:
        return (self.row, self.col)

    @property
    def can_suppress(self) -> bool:
        return self.charges > 0 and self.cooldown_remaining == 0


def create_units(
    config: Dict[str, Any],
    landscape: Landscape,
    unit_count: Optional[int] = None,
    speed: Optional[int] = None,
    charges: Optional[int] = None,
    radius: Optional[float] = None,
    cooldown: Optional[int] = None,
) -> List[SuppressionUnit]:
    """Instantiate fleet of suppression units from config.yaml and landscape spawns."""
    u_cfg = config["units"]
    n = len(landscape.unit_spawns) if unit_count is None else min(int(unit_count), len(landscape.unit_spawns))
    u_speed = int(u_cfg["speed"]) if speed is None else int(speed)
    u_charges = int(u_cfg["charges"]) if charges is None else int(charges)
    u_radius = float(u_cfg["radius"]) if radius is None else float(radius)
    u_cooldown = int(u_cfg["cooldown"]) if cooldown is None else int(cooldown)

    units: List[SuppressionUnit] = []
    for idx in range(n):
        r, c = landscape.unit_spawns[idx]
        units.append(
            SuppressionUnit(
                unit_id=idx,
                row=int(r),
                col=int(c),
                speed=max(1, u_speed),
                max_charges=max(0, u_charges),
                charges=max(0, u_charges),
                radius=max(0.5, u_radius),
                cooldown=max(0, u_cooldown),
            )
        )
    return units


def is_passable(
    state: np.ndarray,
    r: int,
    c: int,
    avoid_non_burnable: bool = True,
) -> bool:
    """Return True if a unit is allowed to occupy cell (r, c)."""
    rows, cols = state.shape
    if r < 0 or r >= rows or c < 0 or c >= cols:
        return False
    cell_state = int(state[r, c])
    if cell_state == BURNING:
        return False
    if avoid_non_burnable and cell_state == NON_BURNABLE:
        return False
    return True


def evacuate_if_burning(
    unit: SuppressionUnit,
    state: np.ndarray,
    avoid_non_burnable: bool = True,
) -> bool:
    """Move a unit to the nearest safe cell if fire overtook its current cell."""
    if state[unit.row, unit.col] != BURNING:
        return False

    rows, cols = state.shape
    visited = {(unit.row, unit.col)}
    queue: deque[Tuple[int, int]] = deque([(unit.row, unit.col)])

    while queue:
        cr, cc = queue.popleft()
        for dr, dc in _MOVE_OFFSETS:
            nr, nc = cr + dr, cc + dc
            if 0 <= nr < rows and 0 <= nc < cols and (nr, nc) not in visited:
                visited.add((nr, nc))
                if is_passable(state, nr, nc, avoid_non_burnable=avoid_non_burnable):
                    dist = math.hypot(nr - unit.row, nc - unit.col)
                    unit.row, unit.col = nr, nc
                    unit.distance_moved += dist
                    unit.role = "evacuate"
                    return True
                queue.append((nr, nc))

    # Extreme fallback: try ignoring non-burnable constraint
    if avoid_non_burnable:
        return evacuate_if_burning(unit, state, avoid_non_burnable=False)
    return False


def find_safe_next_position(
    state: np.ndarray,
    start: Tuple[int, int],
    goal: Tuple[int, int],
    max_steps: int,
    avoid_non_burnable: bool = True,
) -> Tuple[int, int]:
    """Compute next safe cell up to max_steps toward goal via BFS avoiding BURNING cells.

    If goal itself is BURNING (or impassable), routes to the closest reachable safe cell
    by Euclidean distance to goal. Never returns a BURNING cell unless completely trapped.
    """
    if start == goal or max_steps <= 0:
        return start

    rows, cols = state.shape
    sr, sc = start
    gr, gc = goal
    goal_passable = is_passable(state, gr, gc, avoid_non_burnable=avoid_non_burnable)

    # Bounded BFS exploring safely around fire fronts
    visited: Dict[Tuple[int, int], Optional[Tuple[int, int]]] = {(sr, sc): None}
    queue: deque[Tuple[int, int]] = deque([(sr, sc)])

    best_node = (sr, sc)
    best_dist2 = (sr - gr) ** 2 + (sc - gc) ** 2
    found_exact = False

    # Cap BFS expansions to keep 30-seed benchmarks snappy on 64x64 (max 4096 cells)
    max_expansions = rows * cols
    expansions = 0

    while queue and expansions < max_expansions:
        cr, cc = queue.popleft()
        expansions += 1

        if cr == gr and cc == gc:
            best_node = (cr, cc)
            found_exact = True
            break

        for dr, dc in _MOVE_OFFSETS:
            nr, nc = cr + dr, cc + dc
            if (nr, nc) in visited:
                continue
            if not is_passable(state, nr, nc, avoid_non_burnable=avoid_non_burnable):
                continue

            visited[(nr, nc)] = (cr, cc)
            d2 = (nr - gr) ** 2 + (nc - gc) ** 2
            if d2 < best_dist2:
                best_dist2 = d2
                best_node = (nr, nc)
                # Stop early once adjacent to an impassable/burning goal
                if not goal_passable and d2 <= 2:
                    found_exact = True
                    break
            queue.append((nr, nc))

        if found_exact and not goal_passable:
            break

    if best_node == (sr, sc):
        return (sr, sc)

    # Reconstruct path from start -> best_node
    path: List[Tuple[int, int]] = []
    cur: Optional[Tuple[int, int]] = best_node
    while cur is not None and cur != (sr, sc):
        path.append(cur)
        cur = visited.get(cur)
    path.reverse()

    if not path:
        return (sr, sc)
    step_idx = min(max_steps, len(path)) - 1
    chosen = path[step_idx]
    if state[chosen[0], chosen[1]] == BURNING:
        return (sr, sc)
    return chosen


def move_units(
    units: List[SuppressionUnit],
    state: np.ndarray,
    avoid_non_burnable: bool = True,
) -> None:
    """Move each unit safely toward its assigned target without entering burning cells."""
    for unit in units:
        evacuate_if_burning(unit, state, avoid_non_burnable=avoid_non_burnable)

        if unit.target is not None:
            nr, nc = find_safe_next_position(
                state=state,
                start=unit.pos,
                goal=unit.target,
                max_steps=unit.speed,
                avoid_non_burnable=avoid_non_burnable,
            )
            if (nr, nc) != unit.pos:
                unit.distance_moved += math.hypot(nr - unit.row, nc - unit.col)
                unit.row, unit.col = nr, nc

        if state[unit.row, unit.col] == BURNING:
            unit.burning_violations += 1


def _has_burning_neighbor(state: np.ndarray, r: int, c: int) -> bool:
    rows, cols = state.shape
    r0, r1 = max(0, r - 1), min(rows, r + 2)
    c0, c1 = max(0, c - 1), min(cols, c + 2)
    return bool(np.any(state[r0:r1, c0:c1] == BURNING))


def apply_suppression(
    units: List[SuppressionUnit],
    state: np.ndarray,
    burn_timer: np.ndarray,
    suppress_unburned_line: bool = True,
) -> Tuple[int, int]:
    """Execute suppression actions for ready units.

    Returns (total_extinguished, total_retarded) for the current step.
    """
    rows, cols = state.shape
    total_ext = 0
    total_ret = 0

    for unit in units:
        if unit.cooldown_remaining > 0:
            unit.cooldown_remaining -= 1
            continue
        if unit.charges <= 0:
            continue

        r_rad = int(math.ceil(unit.radius))
        rad2 = unit.radius * unit.radius
        r0, r1 = max(0, unit.row - r_rad), min(rows, unit.row + r_rad + 1)
        c0, c1 = max(0, unit.col - r_rad), min(cols, unit.col + r_rad + 1)

        burning_targets: List[Tuple[int, int]] = []
        line_targets: List[Tuple[int, int]] = []

        for r in range(r0, r1):
            for c in range(c0, c1):
                if (r - unit.row) ** 2 + (c - unit.col) ** 2 > rad2 + 1e-9:
                    continue
                cell_st = int(state[r, c])
                if cell_st == BURNING:
                    burning_targets.append((r, c))
                elif (
                    suppress_unburned_line
                    and cell_st == UNBURNED
                    and _has_burning_neighbor(state, r, c)
                ):
                    line_targets.append((r, c))

        if not burning_targets and not line_targets:
            continue

        for r, c in burning_targets:
            state[r, c] = SUPPRESSED
            burn_timer[r, c] = 0
            total_ext += 1
            unit.cells_extinguished += 1

        if suppress_unburned_line:
            for r, c in line_targets:
                if state[r, c] == UNBURNED:
                    state[r, c] = SUPPRESSED
                    total_ret += 1
                    unit.cells_retarded += 1

        unit.charges -= 1
        unit.charges_used += 1
        unit.cooldown_remaining = unit.cooldown

    return total_ext, total_ret


def units_summary(units: List[SuppressionUnit]) -> Dict[str, Any]:
    """Aggregate fleet-level operational metrics."""
    return {
        "unit_count": len(units),
        "charges_used": int(sum(u.charges_used for u in units)),
        "cells_extinguished": int(sum(u.cells_extinguished for u in units)),
        "cells_retarded": int(sum(u.cells_retarded for u in units)),
        "total_distance_cells": round(float(sum(u.distance_moved for u in units)), 2),
        "burning_violations": int(sum(u.burning_violations for u in units)),
    }

"""Probabilistic 8-neighbour cellular automaton wildfire simulator (Numba-accelerated).

Core spread equation (SPEC.md):
    p = p_base(fuel) * f_wind * f_slope * f_moisture / distance

Cell distance is 1.0 for cardinal neighbours and sqrt(2) for diagonal neighbours.
All stochastic draws come from an explicit seeded numpy.random.default_rng.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from numba import njit

from .preprocess import (
    BURNED,
    BURNING,
    NON_BURNABLE,
    SUPPRESSED,
    UNBURNED,
    Landscape,
    wind_vector,
)

# 8-neighbour Moore offsets: (dr, dc, distance)
NEIGHBOR_DR = np.array([-1, -1, -1, 0, 0, 1, 1, 1], dtype=np.int32)
NEIGHBOR_DC = np.array([-1, 0, 1, -1, 1, -1, 0, 1], dtype=np.int32)
SQRT2 = math.sqrt(2.0)
NEIGHBOR_DIST = np.array(
    [SQRT2, 1.0, SQRT2, 1.0, 1.0, SQRT2, 1.0, SQRT2], dtype=np.float64
)


def compute_spread_probability(
    p_base: float,
    dr: int,
    dc: int,
    elev_src: float,
    elev_dst: float,
    moisture_dst: float,
    cell_size_m: float,
    wind_speed_mps: float,
    wind_dir_deg: float,
    wind_speed_coeff: float,
    slope_coeff: float,
    moisture_coeff: float,
    min_prob: float = 0.0,
    max_prob: float = 1.0,
) -> float:
    """Compute single-pair CA spread probability matching the Numba kernel."""
    if p_base <= 0.0 or (dr == 0 and dc == 0):
        return 0.0
    distance = math.sqrt(float(dr * dr + dc * dc))
    dir_r = dr / distance
    dir_c = dc / distance

    wdr, wdc = wind_vector(wind_dir_deg)
    cos_align = dir_r * wdr + dir_c * wdc
    f_wind = math.exp(wind_speed_coeff * wind_speed_mps * cos_align)

    rise_over_run = (elev_dst - elev_src) / (distance * cell_size_m)
    if rise_over_run > 1.0:
        rise_over_run = 1.0
    elif rise_over_run < -1.0:
        rise_over_run = -1.0
    f_slope = math.exp(slope_coeff * rise_over_run)

    f_moisture = math.exp(-moisture_coeff * moisture_dst)

    p = (p_base * f_wind * f_slope * f_moisture) / distance
    if p < min_prob:
        return min_prob
    if p > max_prob:
        return max_prob
    return p


@njit(cache=True)
def _step_ca_kernel(
    state: np.ndarray,
    burn_timer: np.ndarray,
    elevation_m: np.ndarray,
    p_base_map: np.ndarray,
    burn_duration_map: np.ndarray,
    moisture: np.ndarray,
    rand_draws: np.ndarray,
    cell_size_m: float,
    wind_speed_mps: float,
    wind_dr: float,
    wind_dc: float,
    wind_speed_coeff: float,
    slope_coeff: float,
    moisture_coeff: float,
    min_prob: float,
    max_prob: float,
    neighbor_dr: np.ndarray,
    neighbor_dc: np.ndarray,
    neighbor_dist: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Advance cellular automaton state by one 10-minute step."""
    rows, cols = state.shape
    next_state = state.copy()
    next_timer = burn_timer.copy()
    newly_ignited = 0

    for r in range(rows):
        for c in range(cols):
            if state[r, c] != BURNING:
                continue

            elev_src = elevation_m[r, c]

            # Try spreading to each of the 8 neighbours
            for k in range(8):
                nr = r + neighbor_dr[k]
                nc = c + neighbor_dc[k]
                if nr < 0 or nr >= rows or nc < 0 or nc >= cols:
                    continue
                if state[nr, nc] != UNBURNED or next_state[nr, nc] != UNBURNED:
                    continue

                p_base = p_base_map[nr, nc]
                if p_base <= 0.0:
                    continue

                distance = neighbor_dist[k]
                dir_r = neighbor_dr[k] / distance
                dir_c = neighbor_dc[k] / distance

                cos_align = dir_r * wind_dr + dir_c * wind_dc
                f_wind = math.exp(wind_speed_coeff * wind_speed_mps * cos_align)

                rise_over_run = (elevation_m[nr, nc] - elev_src) / (distance * cell_size_m)
                if rise_over_run > 1.0:
                    rise_over_run = 1.0
                elif rise_over_run < -1.0:
                    rise_over_run = -1.0
                f_slope = math.exp(slope_coeff * rise_over_run)

                f_moisture = math.exp(-moisture_coeff * moisture[nr, nc])

                p = (p_base * f_wind * f_slope * f_moisture) / distance
                if p < min_prob:
                    p = min_prob
                elif p > max_prob:
                    p = max_prob

                if rand_draws[r, c, k] < p:
                    next_state[nr, nc] = BURNING
                    dur = burn_duration_map[nr, nc]
                    next_timer[nr, nc] = dur if dur > 0 else 1
                    newly_ignited += 1

            # Decrement burn timer on currently burning cell
            remaining = burn_timer[r, c] - 1
            if remaining <= 0:
                next_state[r, c] = BURNED
                next_timer[r, c] = 0
            else:
                next_timer[r, c] = remaining

    return next_state, next_timer, newly_ignited


def generate_wind_series(
    config: Dict[str, Any],
    max_steps: int,
    seed: int,
    base_speed_mps: Optional[float] = None,
    base_dir_deg: Optional[float] = None,
) -> List[Tuple[float, float]]:
    """Generate a deterministic sequence of (wind_speed_mps, wind_dir_deg)."""
    w_cfg = config["weather"]
    speed = float(w_cfg["wind_speed_mps"]) if base_speed_mps is None else float(base_speed_mps)
    direction = float(w_cfg["wind_dir_deg"]) if base_dir_deg is None else float(base_dir_deg)
    dynamic = bool(w_cfg.get("dynamic_wind", False))
    s_jit = float(w_cfg.get("wind_speed_jitter", 0.0))
    d_jit = float(w_cfg.get("wind_dir_jitter_deg", 0.0))
    s_min = float(w_cfg.get("wind_speed_min", 0.0))
    s_max = float(w_cfg.get("wind_speed_max", 20.0))

    # Offset seed stream so weather is independent of terrain/ignition draws
    rng = np.random.default_rng(int(seed) + 10_003)
    series: List[Tuple[float, float]] = []
    cur_s = float(np.clip(speed, s_min, s_max))
    cur_d = direction % 360.0

    for _ in range(max_steps):
        series.append((cur_s, cur_d))
        if dynamic:
            cur_s = float(np.clip(cur_s + rng.normal(0.0, s_jit), s_min, s_max))
            cur_d = float((cur_d + rng.normal(0.0, d_jit)) % 360.0)
    return series


@dataclass
class StepStats:
    """Per-step summary counts (1 cell = 1 ha)."""

    step: int
    time_min: int
    unburned_ha: int
    burning_ha: int
    burned_ha: int
    suppressed_ha: int
    newly_ignited_ha: int
    wind_speed_mps: float
    wind_dir_deg: float
    assets_burned: float


@dataclass
class FireSimulator:
    """Stateful 64x64 cellular automaton wildfire simulator."""

    landscape: Landscape
    config: Dict[str, Any]
    seed: int
    state: np.ndarray = field(init=False)
    burn_timer: np.ndarray = field(init=False)
    step_count: int = field(init=False, default=0)
    wind_speed_mps: float = field(init=False)
    wind_dir_deg: float = field(init=False)
    rng: np.random.Generator = field(init=False)
    history: List[StepStats] = field(init=False, default_factory=list)
    peak_active_ha: int = field(init=False, default=0)
    containment_step: Optional[int] = field(init=False, default=None)

    def __post_init__(self) -> None:
        self.reset()

    def reset(
        self,
        seed: Optional[int] = None,
        wind_speed_mps: Optional[float] = None,
        wind_dir_deg: Optional[float] = None,
    ) -> np.ndarray:
        """Reset grid to initial ignition state."""
        if seed is not None:
            self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed + 20_011)

        rows, cols = self.landscape.shape
        self.state = np.full((rows, cols), UNBURNED, dtype=np.int32)
        self.burn_timer = np.zeros((rows, cols), dtype=np.int32)

        # Mark non-burnable fuel cells explicitly
        self.state[self.landscape.fuel == 0] = NON_BURNABLE

        # Ignite initial cells
        for r, c in self.landscape.ignition_cells:
            if 0 <= r < rows and 0 <= c < cols and self.state[r, c] != NON_BURNABLE:
                self.state[r, c] = BURNING
                dur = int(self.landscape.burn_duration_map[r, c])
                self.burn_timer[r, c] = dur if dur > 0 else 1

        w_cfg = self.config["weather"]
        self.wind_speed_mps = (
            float(w_cfg["wind_speed_mps"]) if wind_speed_mps is None else float(wind_speed_mps)
        )
        self.wind_dir_deg = (
            float(w_cfg["wind_dir_deg"]) if wind_dir_deg is None else float(wind_dir_deg)
        ) % 360.0

        self.step_count = 0
        self.history = []
        self.containment_step = None
        stats = self._record_stats(newly_ignited=int(np.sum(self.state == BURNING)))
        self.peak_active_ha = stats.burning_ha
        return self.state

    def step(
        self,
        wind_speed_mps: Optional[float] = None,
        wind_dir_deg: Optional[float] = None,
        rand_draws: Optional[np.ndarray] = None,
    ) -> StepStats:
        """Advance wildfire state by one 10-minute step."""
        if wind_speed_mps is not None:
            self.wind_speed_mps = float(wind_speed_mps)
        if wind_dir_deg is not None:
            self.wind_dir_deg = float(wind_dir_deg) % 360.0

        rows, cols = self.landscape.shape
        if rand_draws is None:
            draws = self.rng.random((rows, cols, 8), dtype=np.float64)
        else:
            draws = rand_draws

        s_cfg = self.config["spread"]
        wdr, wdc = wind_vector(self.wind_dir_deg)

        next_state, next_timer, newly_ignited = _step_ca_kernel(
            state=self.state,
            burn_timer=self.burn_timer,
            elevation_m=self.landscape.elevation_m,
            p_base_map=self.landscape.p_base_map,
            burn_duration_map=self.landscape.burn_duration_map,
            moisture=self.landscape.moisture,
            rand_draws=draws,
            cell_size_m=self.landscape.cell_size_m,
            wind_speed_mps=self.wind_speed_mps,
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

        self.state = next_state
        self.burn_timer = next_timer
        self.step_count += 1

        stats = self._record_stats(newly_ignited=int(newly_ignited))
        if stats.burning_ha > self.peak_active_ha:
            self.peak_active_ha = stats.burning_ha
        if stats.burning_ha == 0 and self.containment_step is None:
            self.containment_step = self.step_count
        return stats

    def is_extinguished(self) -> bool:
        """Return True when no cells are currently burning."""
        return not bool(np.any(self.state == BURNING))

    def clone(self) -> "FireSimulator":
        """Create a lightweight deep copy of simulator state (useful for rollouts)."""
        copy_sim = FireSimulator.__new__(FireSimulator)
        copy_sim.landscape = self.landscape
        copy_sim.config = self.config
        copy_sim.seed = self.seed
        copy_sim.state = self.state.copy()
        copy_sim.burn_timer = self.burn_timer.copy()
        copy_sim.step_count = self.step_count
        copy_sim.wind_speed_mps = self.wind_speed_mps
        copy_sim.wind_dir_deg = self.wind_dir_deg
        copy_sim.rng = np.random.default_rng()
        copy_sim.rng.bit_generator.state = self.rng.bit_generator.state
        copy_sim.history = list(self.history)
        copy_sim.peak_active_ha = self.peak_active_ha
        copy_sim.containment_step = self.containment_step
        return copy_sim

    def _record_stats(self, newly_ignited: int) -> StepStats:
        step_min = int(self.config["grid"]["step_minutes"])
        unburned = int(np.sum(self.state == UNBURNED))
        burning = int(np.sum(self.state == BURNING))
        burned = int(np.sum(self.state == BURNED))
        suppressed = int(np.sum(self.state == SUPPRESSED))
        burned_mask = (self.state == BURNING) | (self.state == BURNED)
        assets_burned = float(np.sum(self.landscape.asset_value[burned_mask]))

        stats = StepStats(
            step=self.step_count,
            time_min=self.step_count * step_min,
            unburned_ha=unburned,
            burning_ha=burning,
            burned_ha=burning + burned,
            suppressed_ha=suppressed,
            newly_ignited_ha=newly_ignited,
            wind_speed_mps=self.wind_speed_mps,
            wind_dir_deg=self.wind_dir_deg,
            assets_burned=assets_burned,
        )
        self.history.append(stats)
        return stats

    def summary_metrics(self) -> Dict[str, Any]:
        """Return end-of-run scalar metrics."""
        max_steps = int(self.config["grid"]["max_steps"])
        step_min = int(self.config["grid"]["step_minutes"])
        last = self.history[-1]
        burnable = max(1, self.landscape.burnable_count)
        contained = self.containment_step is not None
        c_step = self.containment_step if contained else max_steps
        return {
            "seed": self.seed,
            "burned_ha": last.burned_ha,
            "burned_pct": 100.0 * last.burned_ha / burnable,
            "suppressed_ha": last.suppressed_ha,
            "active_end_ha": last.burning_ha,
            "peak_active_ha": self.peak_active_ha,
            "contained": contained,
            "containment_step": c_step,
            "containment_min": c_step * step_min,
            "assets_burned": round(last.assets_burned, 3),
        }

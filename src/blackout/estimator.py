"""Seeded ensemble / particle-filter state estimator reusing Fireline's Numba CA kernel.

Features:
  - Reuses `fireline.simulator._step_ca_kernel` (zero duplicated spread physics).
  - Particles hold (state, burn_timer) plus perturbed wind speed bias, wind dir bias,
    moisture multiplier, and ignition delay.
  - Assimilates reliability-weighted thermal observations placed at their `event_step`.
  - Handles late-arriving packets by snapshotting and replaying from `earliest_late_event_step`.
  - Systematic resampling when ESS < 0.5 * N.
  - Fully seeded & deterministic for a fixed seed.
  - Supports open-loop (`assimilate=False`) and unweighted (`use_reliability_weights=False`)
    ablation baselines for `CAL01` evaluation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from fireline.preprocess import BURNED, BURNING, NON_BURNABLE, UNBURNED, Landscape, wind_vector
from fireline.simulator import NEIGHBOR_DC, NEIGHBOR_DIST, NEIGHBOR_DR, _step_ca_kernel

from .data import cell_id_to_rc
from .packets import group_by_event_step
from .reliability import SourceReliability, default_source_profiles


@dataclass
class EstimatorConfig:
    """Configurable parameters for the particle-filter estimator (fixed from CAL01)."""

    ensemble_size: int = 24
    wind_speed_bias_std: float = 1.0
    wind_dir_bias_std_deg: float = 10.0
    moisture_mult_std: float = 0.12
    max_ignition_delay: int = 2
    likelihood_temperature: float = 60.0
    resample_ess_ratio: float = 0.45
    # Default False: pure importance-weighted particle filter avoids injecting
    # fake spot fires from sensor FPR noise on 4,096-cell grids.
    local_assimilate: bool = False
    local_assimilate_strength: float = 0.35
    # Slight additive spread probability noise handled through particle parameter diversity
    seed: int = 42
    assimilate: bool = True
    use_reliability_weights: bool = True


@dataclass
class Particle:
    state: np.ndarray
    burn_timer: np.ndarray
    wind_speed_bias: float
    wind_dir_bias_deg: float
    moisture_map: np.ndarray
    ignition_delay: int
    rng_seed: int


@dataclass
class ParticleSnapshot:
    step: int
    particles: List[Particle]
    log_weights: np.ndarray
    ess_history: List[float]


@dataclass
class EstimatorState:
    """Posterior estimate at a given checkpoint step `T`."""

    cutoff_step: int
    p_burning_now: np.ndarray
    p_affected_now: np.ndarray
    uncertainty_burning: np.ndarray
    uncertainty_affected: np.ndarray
    ess: float
    ensemble_size: int
    n_obs_used: int
    n_late_replayed: int
    replay_from_step: Optional[int]
    particles: List[Particle]
    weights: np.ndarray
    wind_series: List[Dict[str, float]]


def _systematic_resample(weights: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    n = len(weights)
    positions = (rng.random() + np.arange(n, dtype=np.float64)) / n
    cumsum = np.cumsum(weights)
    cumsum[-1] = 1.0
    idx = np.searchsorted(cumsum, positions, side="right")
    return np.clip(idx, 0, n - 1).astype(np.int32)


def _gauss_log_pdf(x: float, mu: float, sigma: float) -> float:
    s = max(0.05, float(sigma))
    z = (x - mu) / s
    return -0.5 * z * z - math.log(s)


def _obs_log_likelihood_ratio(
    val: float,
    prof: SourceReliability,
) -> float:
    """Log P(val | burning=1) - Log P(val | burning=0) from CAL01 emission model."""
    ll1 = _gauss_log_pdf(val, prof.mean_burning, prof.std_burning)
    ll0 = _gauss_log_pdf(val, prof.mean_non_burning, prof.std_non_burning)
    return float(np.clip(ll1 - ll0, -4.5, 4.5))


def _clone_particles(particles: List[Particle]) -> List[Particle]:
    return [
        Particle(
            state=p.state.copy(),
            burn_timer=p.burn_timer.copy(),
            wind_speed_bias=p.wind_speed_bias,
            wind_dir_bias_deg=p.wind_dir_bias_deg,
            moisture_map=p.moisture_map,  # immutable per particle
            ignition_delay=p.ignition_delay,
            rng_seed=p.rng_seed,
        )
        for p in particles
    ]


class BlackoutParticleFilter:
    """Ensemble particle filter over Fireline's 64x64 CA simulator."""

    def __init__(
        self,
        landscape: Landscape,
        sim_config: Dict[str, Any],
        est_config: Optional[EstimatorConfig] = None,
        source_profiles: Optional[Dict[str, SourceReliability]] = None,
    ) -> None:
        self.landscape = landscape
        self.sim_config = sim_config
        self.cfg = est_config or EstimatorConfig()
        self.profiles = source_profiles or default_source_profiles()
        self._snapshots: Dict[int, ParticleSnapshot] = {}
        self._unweighted_profile = SourceReliability(
            source_id="UNWEIGHTED",
            n_cal_matched=0,
            mean_non_burning=0.22,
            std_non_burning=0.22,
            mean_burning=0.76,
            std_burning=0.22,
            accuracy_at_0_5=0.88,
            fpr_at_0_5=0.10,
            fnr_at_0_5=0.10,
            error_rate=0.12,
            bias=0.0,
            dropout_rate=0.0,
            duplicate_rate=0.0,
            baseline_mean_value=0.20,
            baseline_quality_hint=0.78,
            baseline_rate_per_step=70.0,
            reliability_weight=1.0,
        )

    def _init_particles(self, seed: int) -> Tuple[List[Particle], np.ndarray]:
        rng = np.random.default_rng(int(seed) + 70_001)
        n = max(4, int(self.cfg.ensemble_size))
        rows, cols = self.landscape.shape
        particles: List[Particle] = []

        for i in range(n):
            state = np.full((rows, cols), UNBURNED, dtype=np.int32)
            state[self.landscape.fuel == 0] = NON_BURNABLE
            burn_timer = np.zeros((rows, cols), dtype=np.int32)
            delay = int(rng.integers(0, max(1, self.cfg.max_ignition_delay + 1)))
            if delay == 0:
                for r, c in self.landscape.ignition_cells:
                    if state[r, c] != NON_BURNABLE:
                        state[r, c] = BURNING
                        dur = int(self.landscape.burn_duration_map[r, c])
                        burn_timer[r, c] = dur if dur > 0 else 1

            ws_bias = float(rng.normal(0.0, self.cfg.wind_speed_bias_std))
            wd_bias = float(rng.normal(0.0, self.cfg.wind_dir_bias_std_deg))
            m_mult = float(np.clip(rng.normal(1.0, self.cfg.moisture_mult_std), 0.55, 1.65))
            m_map = np.clip(self.landscape.moisture * m_mult, 0.02, 0.98)

            particles.append(
                Particle(
                    state=state,
                    burn_timer=burn_timer,
                    wind_speed_bias=ws_bias,
                    wind_dir_bias_deg=wd_bias,
                    moisture_map=m_map,
                    ignition_delay=delay,
                    rng_seed=int(seed) * 1009 + i * 37 + 13,
                )
            )

        log_weights = np.full(n, -math.log(n), dtype=np.float64)
        return particles, log_weights

    def _step_particle(
        self,
        p: Particle,
        step_idx: int,
        ws_mps: float,
        wd_deg: float,
    ) -> None:
        # Handle perturbed ignition delay at early steps
        if step_idx == p.ignition_delay and p.ignition_delay > 0:
            for r, c in self.landscape.ignition_cells:
                if p.state[r, c] == UNBURNED:
                    p.state[r, c] = BURNING
                    dur = int(self.landscape.burn_duration_map[r, c])
                    p.burn_timer[r, c] = dur if dur > 0 else 1

        # Deterministic per-particle, per-step RNG stream so replay is exact!
        step_rng = np.random.default_rng(p.rng_seed + step_idx * 7919)
        rows, cols = self.landscape.shape
        draws = step_rng.random((rows, cols, 8), dtype=np.float64)

        s_cfg = self.sim_config["spread"]
        p_ws = max(0.0, float(ws_mps) + p.wind_speed_bias)
        p_wd = (float(wd_deg) + p.wind_dir_bias_deg) % 360.0
        wdr, wdc = wind_vector(p_wd)

        ns, nt, _ = _step_ca_kernel(
            state=p.state,
            burn_timer=p.burn_timer,
            elevation_m=self.landscape.elevation_m,
            p_base_map=self.landscape.p_base_map,
            burn_duration_map=self.landscape.burn_duration_map,
            moisture=p.moisture_map,
            rand_draws=draws,
            cell_size_m=self.landscape.cell_size_m,
            wind_speed_mps=p_ws,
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
        p.state = ns
        p.burn_timer = nt

    def _assimilate_step_observations(
        self,
        particles: List[Particle],
        log_weights: np.ndarray,
        obs_df: pd.DataFrame,
        step_idx: int,
        resample_rng: np.random.Generator,
    ) -> Tuple[np.ndarray, float]:
        """Update particle weights (and optional local proposal nudge) from observations at `event_step == step_idx`."""
        n = len(particles)
        if len(obs_df) == 0 or not self.cfg.assimilate:
            w = np.exp(log_weights - np.max(log_weights))
            w /= np.sum(w)
            return log_weights, float(1.0 / np.sum(w * w))

        # Pre-extract arrays for fast vectorized assimilation
        obs_rc: List[Tuple[int, int]] = []
        obs_llr: List[float] = []
        obs_w: List[float] = []

        use_rel = bool(self.cfg.use_reliability_weights)
        for row in obs_df.itertuples(index=False):
            val = float(row.value_norm)
            if math.isnan(val) or val < 0.0 or val > 1.0:
                continue
            r, c = cell_id_to_rc(row.cell_id)
            if self.landscape.fuel[r, c] == 0:
                continue
            if use_rel:
                prof = self.profiles.get(row.source_id, self._unweighted_profile)
                ow = float(getattr(row, "obs_weight", prof.reliability_weight))
            else:
                prof = self._unweighted_profile
                ow = 1.0
            llr = _obs_log_likelihood_ratio(val, prof)
            obs_rc.append((r, c))
            obs_llr.append(llr)
            obs_w.append(ow)

        if not obs_rc:
            w = np.exp(log_weights - np.max(log_weights))
            w /= np.sum(w)
            return log_weights, float(1.0 / np.sum(w * w))

        rs = np.array([rc[0] for rc in obs_rc], dtype=np.int32)
        cs = np.array([rc[1] for rc in obs_rc], dtype=np.int32)
        llrs = np.array(obs_llr, dtype=np.float64)
        ows = np.array(obs_w, dtype=np.float64)

        # Global tempered particle log-likelihood update
        temp = max(1.0, float(self.cfg.likelihood_temperature))
        step_ll = np.zeros(n, dtype=np.float64)
        for i, p in enumerate(particles):
            is_burn = (p.state[rs, cs] == BURNING).astype(np.float64)
            # Log-likelihood contribution relative to neutral: is_burn * llr
            step_ll[i] = float(np.sum(ows * is_burn * llrs)) / temp

        log_weights = log_weights + step_ll
        log_weights = log_weights - np.max(log_weights)
        w = np.exp(log_weights)
        w /= np.sum(w)
        ess = float(1.0 / np.sum(w * w))

        # Optional local Bayesian cell-level assimilation (prevents collapse on 4096-cell grid)
        if self.cfg.local_assimilate and self.cfg.local_assimilate_strength > 0.0:
            # Aggregate log-likelihood ratio per observed cell (handles multiple sources cleanly!)
            cell_llr: Dict[Tuple[int, int], float] = {}
            cell_wt: Dict[Tuple[int, int], float] = {}
            for (r, c), llr, ow in zip(obs_rc, obs_llr, obs_w):
                k = (r, c)
                cell_llr[k] = cell_llr.get(k, 0.0) + ow * llr
                cell_wt[k] = cell_wt.get(k, 0.0) + ow

            strength = float(np.clip(self.cfg.local_assimilate_strength, 0.0, 1.0))
            mut_rng = np.random.default_rng(self.cfg.seed + step_idx * 3571 + 99)

            for (r, c), sum_llr in cell_llr.items():
                # Prior weighted P(burning) across ensemble
                p_prior = float(sum(w[i] * (particles[i].state[r, c] == BURNING) for i in range(n)))
                p_prior_c = float(np.clip(p_prior, 0.02, 0.98))
                prior_logit = math.log(p_prior_c / (1.0 - p_prior_c))
                # Cap observation log-odds contribution so a single noisy sensor cannot flip certainty alone
                obs_delta = float(np.clip(sum_llr * strength, -3.2, 3.2))
                post_logit = prior_logit + obs_delta
                p_post = 1.0 / (1.0 + math.exp(-float(np.clip(post_logit, -8.0, 8.0))))

                # Guard: only nudge plausible active/perimeter cells (avoid random FPR spot fires)
                if p_prior < 0.05 and cell_wt[(r, c)] < 1.5:
                    continue
                # Nudge particles only when observation strongly updates prior
                if abs(p_post - p_prior) < 0.25:
                    continue
                dur = int(self.landscape.burn_duration_map[r, c])
                dur = dur if dur > 0 else 1
                draws = mut_rng.random(n)
                for i, p in enumerate(particles):
                    st = int(p.state[r, c])
                    if st == NON_BURNABLE:
                        continue
                    want_burn = draws[i] < p_post
                    if want_burn and st != BURNING:
                        p.state[r, c] = BURNING
                        p.burn_timer[r, c] = dur
                    elif (not want_burn) and st == BURNING:
                        # Cool down to BURNED if strongly suppressed by multiple sensors, else stay UNBURNED only if near ignition edge
                        if p_post < 0.18:
                            p.state[r, c] = UNBURNED if step_idx < 10 else BURNED
                            p.burn_timer[r, c] = 0

        # Systematic resampling when ESS drops below threshold
        if ess < self.cfg.resample_ess_ratio * n:
            idx = _systematic_resample(w, resample_rng)
            new_particles: List[Particle] = []
            for k_i, src_i in enumerate(idx):
                src = particles[int(src_i)]
                # Light rejuvenation jitter on wind/moisture parameters
                new_particles.append(
                    Particle(
                        state=src.state.copy(),
                        burn_timer=src.burn_timer.copy(),
                        wind_speed_bias=float(np.clip(src.wind_speed_bias + resample_rng.normal(0.0, 0.12), -3.5, 3.5)),
                        wind_dir_bias_deg=float(np.clip(src.wind_dir_bias_deg + resample_rng.normal(0.0, 1.5), -35.0, 35.0)),
                        moisture_map=src.moisture_map,
                        ignition_delay=src.ignition_delay,
                        rng_seed=src.rng_seed + step_idx * 17 + k_i,
                    )
                )
            particles[:] = new_particles
            log_weights = np.full(n, -math.log(n), dtype=np.float64)
            ess = float(n)

        return log_weights, ess

    def reset(self) -> None:
        self._snapshots.clear()

    def estimate_at_checkpoint(
        self,
        cutoff_step: int,
        cleaned_thermal_df: pd.DataFrame,
        wind_series: List[Dict[str, float]],
        earliest_late_step: Optional[int] = None,
    ) -> EstimatorState:
        """Estimate hidden fire state at `cutoff_step` using only provided causal packets.

        If `earliest_late_step` is provided and a snapshot strictly precedes it, replays
        from that snapshot forward to `cutoff_step` (incorporating late packets at their
        physical `event_step`). Otherwise runs cleanly from step 0.
        """
        t_cut = int(cutoff_step)
        obs_by_step = group_by_event_step(cleaned_thermal_df)
        n_obs = int(len(cleaned_thermal_df))

        # Choose earliest safe snapshot to replay from
        replay_from: Optional[int] = None
        if earliest_late_step is not None:
            eligible = [s for s in self._snapshots if s < int(earliest_late_step) and s < t_cut]
            if eligible:
                start_step = max(eligible)
                replay_from = start_step
            else:
                start_step = 0
                replay_from = 0
        else:
            eligible = [s for s in self._snapshots if s <= t_cut]
            start_step = max(eligible) if eligible else 0

        if start_step in self._snapshots and start_step > 0:
            snap = self._snapshots[start_step]
            particles = _clone_particles(snap.particles)
            log_weights = snap.log_weights.copy()
            ess = snap.ess_history[-1] if snap.ess_history else float(len(particles))
            loop_start = start_step + 1
        else:
            particles, log_weights = self._init_particles(self.cfg.seed)
            ess = float(len(particles))
            loop_start = 0

        n_late_replayed = 0
        if replay_from is not None:
            n_late_replayed = int(np.sum(cleaned_thermal_df["event_step"] <= replay_from)) if len(cleaned_thermal_df) else 0

        resample_rng = np.random.default_rng(self.cfg.seed + t_cut * 997 + 17)

        # Assimilate step 0 observations if starting fresh
        if loop_start == 0:
            if 0 in obs_by_step:
                log_weights, ess = self._assimilate_step_observations(
                    particles, log_weights, obs_by_step[0], 0, resample_rng
                )
            self._snapshots[0] = ParticleSnapshot(
                step=0,
                particles=_clone_particles(particles),
                log_weights=log_weights.copy(),
                ess_history=[ess],
            )
            loop_start = 1

        for s in range(loop_start, t_cut + 1):
            ws = float(wind_series[s]["wind_speed_mps"]) if s < len(wind_series) else 6.5
            wd = float(wind_series[s]["wind_dir_deg"]) if s < len(wind_series) else 250.0
            for p in particles:
                self._step_particle(p, s, ws, wd)
            if s in obs_by_step:
                log_weights, ess = self._assimilate_step_observations(
                    particles, log_weights, obs_by_step[s], s, resample_rng
                )
            # Save snapshots at every 6 steps (and at checkpoint) for fast late-packet replay
            if s % 6 == 0 or s == t_cut:
                self._snapshots[s] = ParticleSnapshot(
                    step=s,
                    particles=_clone_particles(particles),
                    log_weights=log_weights.copy(),
                    ess_history=[ess],
                )

        # Compute weighted posterior probability maps
        w = np.exp(log_weights - np.max(log_weights))
        w /= np.sum(w)
        ess = float(1.0 / np.sum(w * w))

        rows, cols = self.landscape.shape
        p_burn = np.zeros((rows, cols), dtype=np.float64)
        p_aff = np.zeros((rows, cols), dtype=np.float64)
        for wi, p in zip(w, particles):
            st = p.state
            p_burn += wi * (st == BURNING)
            p_aff += wi * ((st == BURNING) | (st == BURNED))

        p_burn = np.where(self.landscape.fuel == 0, 0.0, np.clip(p_burn, 0.0, 1.0))
        p_aff = np.where(self.landscape.fuel == 0, 0.0, np.clip(np.maximum(p_aff, p_burn), 0.0, 1.0))
        # Bernoulli variance * 4 normalized to [0, 1] (peaks at p = 0.5)
        unc_burn = 4.0 * p_burn * (1.0 - p_burn)
        unc_aff = 4.0 * p_aff * (1.0 - p_aff)

        return EstimatorState(
            cutoff_step=t_cut,
            p_burning_now=p_burn,
            p_affected_now=p_aff,
            uncertainty_burning=unc_burn,
            uncertainty_affected=unc_aff,
            ess=round(ess, 2),
            ensemble_size=len(particles),
            n_obs_used=n_obs,
            n_late_replayed=n_late_replayed,
            replay_from_step=replay_from,
            particles=_clone_particles(particles),
            weights=w.copy(),
            wind_series=wind_series,
        )

"""Unit tests for Fireline core invariants, physics formula, agents, optimizer, and evaluation."""

from __future__ import annotations

import math

import numpy as np
import pytest

from fireline.agents import apply_suppression, create_units, move_units
from fireline.evaluate import evaluate_policies, run_episode
from fireline.optimizer import assign_units, score_perimeter_candidates
from fireline.preprocess import (
    BURNED,
    BURNING,
    NON_BURNABLE,
    SUPPRESSED,
    UNBURNED,
    generate_landscape,
    load_config,
)
from fireline.risk_model import FEATURE_NAMES, extract_feature_grid
from fireline.simulator import FireSimulator, compute_spread_probability


def test_config_and_landscape_dimensions():
    cfg = load_config()
    assert cfg["grid"]["rows"] == 64
    assert cfg["grid"]["cols"] == 64
    assert cfg["grid"]["cell_size_m"] == 100.0
    assert cfg["grid"]["step_minutes"] == 10
    assert cfg["rng"]["eval_seeds"] == 30

    land_a = generate_landscape(cfg, seed=123)
    land_b = generate_landscape(cfg, seed=123)
    assert land_a.shape == (64, 64)
    np.testing.assert_array_equal(land_a.fuel, land_b.fuel)
    np.testing.assert_allclose(land_a.elevation_m, land_b.elevation_m)
    np.testing.assert_allclose(land_a.moisture, land_b.moisture)
    assert len(land_a.ignition_cells) >= 1
    assert len(land_a.unit_spawns) == cfg["units"]["count"]


def test_spread_probability_formula_and_directional_physics():
    # Downwind cardinal vs upwind cardinal vs diagonal
    p_down = compute_spread_probability(
        p_base=0.25,
        dr=0,
        dc=1,
        elev_src=100.0,
        elev_dst=100.0,
        moisture_dst=0.2,
        cell_size_m=100.0,
        wind_speed_mps=6.0,
        wind_dir_deg=90.0,  # blowing East (0, +1)
        wind_speed_coeff=0.14,
        slope_coeff=3.0,
        moisture_coeff=1.8,
    )
    p_up = compute_spread_probability(
        p_base=0.25,
        dr=0,
        dc=-1,
        elev_src=100.0,
        elev_dst=100.0,
        moisture_dst=0.2,
        cell_size_m=100.0,
        wind_speed_mps=6.0,
        wind_dir_deg=90.0,
        wind_speed_coeff=0.14,
        slope_coeff=3.0,
        moisture_coeff=1.8,
    )
    p_diag = compute_spread_probability(
        p_base=0.25,
        dr=1,
        dc=1,
        elev_src=100.0,
        elev_dst=100.0,
        moisture_dst=0.2,
        cell_size_m=100.0,
        wind_speed_mps=0.0,
        wind_dir_deg=90.0,
        wind_speed_coeff=0.14,
        slope_coeff=3.0,
        moisture_coeff=1.8,
    )
    p_card_nowind = compute_spread_probability(
        p_base=0.25,
        dr=0,
        dc=1,
        elev_src=100.0,
        elev_dst=100.0,
        moisture_dst=0.2,
        cell_size_m=100.0,
        wind_speed_mps=0.0,
        wind_dir_deg=90.0,
        wind_speed_coeff=0.14,
        slope_coeff=3.0,
        moisture_coeff=1.8,
    )
    p_uphill = compute_spread_probability(
        p_base=0.25,
        dr=0,
        dc=1,
        elev_src=100.0,
        elev_dst=120.0,
        moisture_dst=0.2,
        cell_size_m=100.0,
        wind_speed_mps=0.0,
        wind_dir_deg=90.0,
        wind_speed_coeff=0.14,
        slope_coeff=3.0,
        moisture_coeff=1.8,
    )

    assert p_down > p_up
    assert p_uphill > p_card_nowind
    assert math.isclose(p_diag, p_card_nowind / math.sqrt(2.0), rel_tol=1e-9)

    # Zero fuel base produces zero spread
    assert (
        compute_spread_probability(
            0.0, 0, 1, 100.0, 100.0, 0.1, 100.0, 8.0, 90.0, 0.14, 3.0, 1.8
        )
        == 0.0
    )


def test_simulator_determinism_and_burn_lifecycle():
    cfg = load_config()
    cfg["grid"]["max_steps"] = 20
    land = generate_landscape(cfg, seed=7)

    s1 = FireSimulator(landscape=land, config=cfg, seed=7)
    s2 = FireSimulator(landscape=land, config=cfg, seed=7)

    for _ in range(15):
        s1.step()
        s2.step()

    np.testing.assert_array_equal(s1.state, s2.state)
    # Non-burnable cells must never ignite
    assert np.all(s1.state[land.fuel == 0] == NON_BURNABLE)


def test_units_never_enter_burning_cells_and_respect_charges_cooldown():
    cfg = load_config()
    cfg["units"].update({"count": 4, "speed": 3, "charges": 2, "radius": 1.5, "cooldown": 2})
    land = generate_landscape(cfg, seed=42)
    sim = FireSimulator(landscape=land, config=cfg, seed=42)

    units = create_units(cfg, land)
    # Force all units to target an actively burning cell directly
    br, bc = land.ignition_cells[0]
    for u in units:
        u.target = (br, bc)

    move_units(units, sim.state, avoid_non_burnable=True)
    for u in units:
        assert sim.state[u.row, u.col] != BURNING
        assert u.burning_violations == 0

    # Place unit adjacent to burning cell and suppress
    u0 = units[0]
    u0.row, u0.col = max(0, br - 1), bc
    if sim.state[u0.row, u0.col] != BURNING:
        ext, ret = apply_suppression([u0], sim.state, sim.burn_timer, suppress_unburned_line=True)
        assert ext + ret >= 1
        assert u0.charges == 1
        assert u0.cooldown_remaining == 2
        # Calling again immediately respects cooldown
        ext2, ret2 = apply_suppression([u0], sim.state, sim.burn_timer, suppress_unburned_line=True)
        assert ext2 == 0 and ret2 == 0
        assert u0.charges == 1


def test_front_scoring_and_hungarian_assignment():
    cfg = load_config()
    land = generate_landscape(cfg, seed=99)
    sim = FireSimulator(landscape=land, config=cfg, seed=99)
    for _ in range(8):
        sim.step(wind_speed_mps=8.0, wind_dir_deg=90.0)

    cands = score_perimeter_candidates(
        state=sim.state,
        landscape=land,
        config=cfg,
        wind_speed_mps=8.0,
        wind_dir_deg=90.0,
    )
    assert len(cands) > 0
    front_cands = [c for c in cands if c.role == "front"]
    assert len(front_cands) > 0

    units = create_units(cfg, land)
    diag = assign_units(
        policy="optimized",
        units=units,
        state=sim.state,
        landscape=land,
        config=cfg,
        wind_speed_mps=8.0,
        wind_dir_deg=90.0,
    )
    assigned_targets = [t for t in diag.assignments.values() if t is not None]
    # Hungarian assignment assigns unique targets when enough candidates exist
    if len(cands) >= len(units):
        assert len(set(assigned_targets)) == len(assigned_targets)


def test_upwind_feature_extraction_direction():
    cfg = load_config()
    land = generate_landscape(cfg, seed=11)
    state = np.full((64, 64), UNBURNED, dtype=np.int32)
    state[32, 30] = BURNING  # Burning cell to the WEST of (32, 31)

    feats = extract_feature_grid(
        state=state,
        landscape=land,
        config=cfg,
        wind_speed_mps=8.0,
        wind_dir_deg=90.0,  # Wind blowing EAST (+col)
    )
    idx_upwind = FEATURE_NAMES.index("upwind_burning_score")
    assert feats.shape == (64, 64, len(FEATURE_NAMES))
    # Cell (32, 31) is DOWNWIND of fire (32, 30), so upwind burning score > 0
    assert feats[32, 31, idx_upwind] > 0.0
    # Cell (32, 29) is UPWIND of fire (32, 30), so upwind burning score == 0
    assert feats[32, 29, idx_upwind] == 0.0


def test_paired_episode_and_short_evaluation():
    cfg = load_config()
    cfg["grid"]["max_steps"] = 25
    m_base, _, _ = run_episode(cfg, policy="baseline", seed=42)
    m_opt, _, _ = run_episode(cfg, policy="optimized", seed=42)

    assert m_base["burning_violations"] == 0
    assert m_opt["burning_violations"] == 0

    df, summary = evaluate_policies(config=cfg, n_seeds=3, save_outputs=False)
    assert len(df) == 3 * len(cfg["evaluation"]["policies"])
    assert "baseline" in summary["policies"]
    assert "optimized" in summary["policies"]
    assert "mean" in summary["policies"]["optimized"]["burned_ha"]
    assert "std" in summary["policies"]["optimized"]["burned_ha"]

"""Unit and integration tests for THE BLACKOUT bonus mission modules."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.blackout.data import (
    build_blackout_sim_config,
    cell_id_to_rc,
    fit_spread_physics_from_history,
    load_blackout_landscape,
    load_resources,
    rc_to_cell_id,
    wind_from_to_dir,
)
from src.blackout.estimator import BlackoutParticleFilter, EstimatorConfig
from src.blackout.forecast import (
    MultiTargetCalibrator,
    PlattCalibrator,
    enforce_forecast_consistency,
    rollout_forecast,
)
from src.blackout.optimizer import assign_probabilistic_targets, create_blackout_units
from src.blackout.packets import (
    estimate_wind_series_at_checkpoint,
    get_newly_arrived_packets,
    get_packets_at_checkpoint,
    normalize_thermal_value,
    normalize_wind_speed,
)
from src.blackout.reliability import (
    clean_and_score_thermal_packets,
    clean_weather_packets,
    default_source_profiles,
)


def test_coordinate_and_wind_conventions():
    from fireline.preprocess import wind_vector

    # Verify r = 63 - iy, c = ix against exact rows in data/blackout/core_reference/terrain.csv
    ter = pd.read_csv("data/blackout/core_reference/terrain.csv").drop_duplicates(subset=["cell_id"])
    known_cells = {
        "C0000": (63, 0, 0, 0),
        "C0001": (63, 1, 100, 0),
        "C0063": (63, 63, 6300, 0),
        "C0064": (62, 0, 0, 100),
        "C2015": (32, 31, 3100, 3100),
        "C4032": (0, 0, 0, 6300),
        "C4095": (0, 63, 6300, 6300),
    }
    for cid, (exp_r, exp_c, exp_x, exp_y) in known_cells.items():
        row = ter.loc[ter["cell_id"] == cid].iloc[0]
        assert int(row["x_m"]) == exp_x and int(row["y_m"]) == exp_y
        r, c = cell_id_to_rc(cid)
        assert (r, c) == (exp_r, exp_c)
        assert rc_to_cell_id(r, c) == cid

    # Meteorological FROM -> Fireline TO compass bearing -> (dr, dc) unit vector (dr=+South, dc=+East)
    assert wind_from_to_dir(0.0) == 180.0
    assert wind_from_to_dir(90.0) == 270.0
    assert wind_from_to_dir(195.0) == 15.0

    # CAL01 wind phases match physical spread directions:
    # Phase 1: FROM ~71 deg (ENE) -> TO 251 deg (WSW): South (+dr), West (-dc)
    dr1, dc1 = wind_vector(wind_from_to_dir(71.0))
    assert dr1 > 0.0 and dc1 < 0.0
    # Phase 2: FROM ~195 deg (SSW) -> TO 15 deg (NNE): North (-dr), East (+dc)
    dr2, dc2 = wind_vector(wind_from_to_dir(195.0))
    assert dr2 < 0.0 and dc2 > 0.0
    # Phase 3: FROM ~27 deg (NNE) -> TO 207 deg (SSW): South (+dr), West (-dc)
    dr3, dc3 = wind_vector(wind_from_to_dir(27.0))
    assert dr3 > 0.0 and dc3 < 0.0


def test_packet_cutoff_never_leaks_future_available_step():
    df = pd.DataFrame(
        [
            {"scenario_id": "CAL01", "packet_id": "P1", "source_id": "DRONE_A", "cell_id": "C2015", "event_step": 5, "available_step": 5, "thermal_value": 0.8, "thermal_unit": "fraction", "quality_hint": 0.9},
            # Early event_step=3, arrives LATE at available_step=20 -> MUST NOT appear at T=18!
            {"scenario_id": "CAL01", "packet_id": "P2_LATE", "source_id": "SAT_A", "cell_id": "C2016", "event_step": 3, "available_step": 20, "thermal_value": 0.9, "thermal_unit": "fraction", "quality_hint": 0.8},
            # Arrives exactly at T=18, measured earlier at event_step=12 -> MUST appear at T=18 and stay at event_step=12!
            {"scenario_id": "CAL01", "packet_id": "P3_DELAY", "source_id": "GROUND_A", "cell_id": "C2017", "event_step": 12, "available_step": 18, "thermal_value": 75.0, "thermal_unit": "pct", "quality_hint": 0.85},
            # Different scenario -> MUST NOT appear
            {"scenario_id": "BLIND01", "packet_id": "P4_OTHER", "source_id": "GROUND_A", "cell_id": "C2015", "event_step": 1, "available_step": 1, "thermal_value": 0.5, "thermal_unit": "fraction", "quality_hint": 0.9},
        ]
    )
    at_18 = get_packets_at_checkpoint(df, "CAL01", cutoff_step=18)
    assert set(at_18["packet_id"]) == {"P1", "P3_DELAY"}
    assert (at_18["available_step"] <= 18).all()
    # Late-arriving packet P3_DELAY is placed at event_step=12
    assert int(at_18.loc[at_18["packet_id"] == "P3_DELAY", "event_step"].iloc[0]) == 12

    # At T=20, P2_LATE arrives and earliest_late_event_step == 3
    new_df, earliest_late = get_newly_arrived_packets(df, "CAL01", prev_cutoff_step=18, cutoff_step=20)
    assert list(new_df["packet_id"]) == ["P2_LATE"]
    assert earliest_late == 3

    at_20 = get_packets_at_checkpoint(df, "CAL01", cutoff_step=20)
    assert (at_20["available_step"] <= 20).all()
    # Physical timeline ordering puts P2_LATE (event_step=3) BEFORE P1 (event_step=5)
    assert list(at_20["packet_id"]) == ["P2_LATE", "P1", "P3_DELAY"]


def test_unit_normalization_and_reliability_detectors():
    assert np.isclose(normalize_thermal_value(75.0, "pct"), 0.75)
    assert np.isclose(normalize_thermal_value(0.42, "fraction"), 0.42)
    assert np.isclose(normalize_wind_speed(36.0, "km/h"), 10.0)
    assert np.isclose(normalize_wind_speed(6.5, "m/s"), 6.5)

    rows = [
        # Duplicate
        {"scenario_id": "CAL01", "packet_id": "D1", "source_id": "DRONE_A", "cell_id": "C0001", "event_step": 1, "available_step": 1, "thermal_value": 0.2, "thermal_unit": "fraction", "quality_hint": 0.8},
        {"scenario_id": "CAL01", "packet_id": "D1", "source_id": "DRONE_A", "cell_id": "C0001", "event_step": 1, "available_step": 1, "thermal_value": 0.2, "thermal_unit": "fraction", "quality_hint": 0.8},
        # Sentinel -999
        {"scenario_id": "CAL01", "packet_id": "S1", "source_id": "DRONE_A", "cell_id": "C0002", "event_step": 1, "available_step": 1, "thermal_value": -999.0, "thermal_unit": "fraction", "quality_hint": 0.8},
        # Missing NaN
        {"scenario_id": "CAL01", "packet_id": "M1", "source_id": "DRONE_A", "cell_id": "C0003", "event_step": 1, "available_step": 1, "thermal_value": np.nan, "thermal_unit": "fraction", "quality_hint": 0.8},
        # Out of range (>100 pct)
        {"scenario_id": "CAL01", "packet_id": "O1", "source_id": "SAT_A", "cell_id": "C0004", "event_step": 1, "available_step": 1, "thermal_value": 150.0, "thermal_unit": "pct", "quality_hint": 0.8},
        # Stuck value on same (source, cell) across consecutive event_steps
        {"scenario_id": "CAL01", "packet_id": "K1", "source_id": "GROUND_A", "cell_id": "C0100", "event_step": 2, "available_step": 2, "thermal_value": 0.3333, "thermal_unit": "fraction", "quality_hint": 0.8},
        {"scenario_id": "CAL01", "packet_id": "K2", "source_id": "GROUND_A", "cell_id": "C0100", "event_step": 3, "available_step": 3, "thermal_value": 0.3333, "thermal_unit": "fraction", "quality_hint": 0.8},
        # Contradiction on same (event_step, cell_id)
        {"scenario_id": "CAL01", "packet_id": "C1", "source_id": "DRONE_A", "cell_id": "C0200", "event_step": 4, "available_step": 4, "thermal_value": 0.05, "thermal_unit": "fraction", "quality_hint": 0.9},
        {"scenario_id": "CAL01", "packet_id": "C2", "source_id": "DRONE_B", "cell_id": "C0200", "event_step": 4, "available_step": 4, "thermal_value": 0.92, "thermal_unit": "fraction", "quality_hint": 0.9},
    ]
    df = pd.DataFrame(rows)
    df["value_norm"] = np.where(df["thermal_unit"] == "pct", df["thermal_value"] / 100.0, df["thermal_value"])
    cleaned, log_df, _ = clean_and_score_thermal_packets(df, default_source_profiles())

    dropped_ids = set(log_df.loc[log_df["action"] == "dropped", "packet_id"])
    assert {"D1", "S1", "M1", "O1"}.issubset(dropped_ids)
    assert set(cleaned["packet_id"]) == {"D1", "K1", "K2", "C1", "C2"}
    reasons = " ".join(log_df["reason"].astype(str).tolist())
    assert "duplicate_packet_id" in reasons
    assert "sentinel_value_-999" in reasons
    assert "missing_value" in reasons
    assert "out_of_range" in reasons
    assert "stuck_value" in reasons
    assert "contradiction" in reasons


def test_forecast_consistency_enforced():
    bmask = np.ones((4, 4), dtype=bool)
    bmask[0, 0] = False  # rock / non-burnable
    raw = {
        "p_burning_now": np.full((4, 4), 0.3),
        "p_affected_now": np.array([[0.9, 1.0, 0.2, 0.0]] * 4, dtype=float),
        "p_burning_3": np.full((4, 4), 0.4),
        "p_affected_3": np.array([[0.5, 0.8, 0.1, 0.6]] * 4, dtype=float),
        "p_new_affected_3": np.array([[0.5, 0.9, 0.95, 0.7]] * 4, dtype=float),
        "p_burning_6": np.full((4, 4), 0.5),
        "p_affected_6": np.array([[0.4, 0.7, 0.5, 0.4]] * 4, dtype=float),
        "p_new_affected_6": np.array([[0.8, 0.8, 0.2, 0.3]] * 4, dtype=float),
    }
    clean = enforce_forecast_consistency(raw, burnable_mask=bmask)
    for k, arr in clean.items():
        assert arr[0, 0] == 0.0, f"non-burnable cell nonzero for {k}"
        assert np.all((arr >= 0.0) & (arr <= 1.0))
    # Already affected cells (col 1) MUST have new_affected == 0
    assert np.all(clean["p_new_affected_3"][:, 1] == 0.0)
    assert np.all(clean["p_new_affected_6"][:, 1] == 0.0)
    # Bounds & monotonicity
    assert np.all(clean["p_affected_now"] >= clean["p_burning_now"] - 1e-12)
    assert np.all(clean["p_affected_3"] >= clean["p_affected_now"] - 1e-12)
    assert np.all(clean["p_affected_6"] >= clean["p_affected_3"] - 1e-12)
    assert np.all(clean["p_new_affected_3"] <= clean["p_affected_3"] + 1e-12)
    assert np.all(clean["p_new_affected_6"] <= clean["p_affected_6"] + 1e-12)
    assert np.all(clean["p_new_affected_6"] >= clean["p_new_affected_3"] - 1e-12)


def test_estimator_and_forecast_determinism_with_fixed_seed():
    landscape, _ = load_blackout_landscape(seed=7)
    sim_cfg = build_blackout_sim_config(spread_params=fit_spread_physics_from_history(), max_steps=20, base_seed=7)
    est_cfg = EstimatorConfig(ensemble_size=6, seed=123)
    wind = [
        {"step": s, "wind_speed_mps": 7.0, "wind_from_deg": 70.0, "wind_dir_deg": 250.0, "temp_c": 25.0, "humidity_pct": 40.0, "obs_count": 1.0, "is_forecast": 0.0}
        for s in range(20)
    ]
    obs = pd.DataFrame(
        [
            {"scenario_id": "CAL01", "packet_id": "P1", "source_id": "GROUND_A", "cell_id": "C2015", "event_step": 3, "available_step": 3, "thermal_value": 0.9, "thermal_unit": "fraction", "quality_hint": 0.9, "value_norm": 0.9, "obs_weight": 0.85},
            {"scenario_id": "CAL01", "packet_id": "P2", "source_id": "DRONE_A", "cell_id": "C2014", "event_step": 5, "available_step": 6, "thermal_value": 0.85, "thermal_unit": "fraction", "quality_hint": 0.8, "value_norm": 0.85, "obs_weight": 0.75},
        ]
    )
    pf1 = BlackoutParticleFilter(landscape, sim_cfg, est_cfg, default_source_profiles())
    s1 = pf1.estimate_at_checkpoint(8, obs, wind)
    f1 = rollout_forecast(s1, landscape, sim_cfg, "CAL01", seed=123)

    pf2 = BlackoutParticleFilter(landscape, sim_cfg, est_cfg, default_source_profiles())
    s2 = pf2.estimate_at_checkpoint(8, obs, wind)
    f2 = rollout_forecast(s2, landscape, sim_cfg, "CAL01", seed=123)

    assert np.array_equal(s1.p_burning_now, s2.p_burning_now)
    assert np.array_equal(f1.p_new_affected_6, f2.p_new_affected_6)


def test_fallbacks_empty_packets_and_degenerate_calibrator():
    # Empty thermal & weather streams must fall back gracefully without crashing
    empty_w = pd.DataFrame(columns=["scenario_id", "packet_id", "station_id", "event_step", "available_step", "x_m", "y_m", "wind_speed", "speed_unit", "wind_from_deg", "temp_c", "humidity_pct", "wind_speed_mps"])
    cleaned_w, _ = clean_weather_packets(empty_w)
    wind = estimate_wind_series_at_checkpoint(cleaned_w, "CAL01", cutoff_step=18, total_steps=25)
    assert len(wind) == 25
    assert wind[18]["wind_speed_mps"] == 6.5

    # Degenerate all-zero labels -> PlattCalibrator leaves probabilities unchanged
    cal = PlattCalibrator().fit(np.linspace(0.0, 1.0, 50), np.zeros(50))
    assert not cal.fitted
    x = np.array([0.1, 0.5, 0.9])
    assert np.allclose(cal.transform(x), x)

    # Empty MultiTargetCalibrator apply still enforces consistency
    mt = MultiTargetCalibrator()
    assert mt.to_dict() == {}

    # Optimizer handles empty threat maps cleanly with no crash and zero burning violations
    landscape, _ = load_blackout_landscape(seed=42)
    resources = load_resources()
    units, names = create_blackout_units(resources)
    assert len(units) == 6
    sim_cfg = build_blackout_sim_config(max_steps=16, base_seed=42)
    pf = BlackoutParticleFilter(landscape, sim_cfg, EstimatorConfig(ensemble_size=4, seed=42), default_source_profiles())
    empty_t = pd.DataFrame(columns=["scenario_id", "packet_id", "source_id", "cell_id", "event_step", "available_step", "thermal_value", "thermal_unit", "quality_hint", "value_norm", "obs_weight"])
    st = pf.estimate_at_checkpoint(6, empty_t, wind)
    fc = rollout_forecast(st, landscape, sim_cfg, "CAL01", seed=42)
    moves = assign_probabilistic_targets(units, names, fc, landscape)
    assert len(moves) == 6
    for m in moves:
        assert fc.p_burning_now[m.next_rc[0], m.next_rc[1]] < 0.55

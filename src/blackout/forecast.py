"""Ensemble forecasting (+30 min / +60 min), consistency enforcement, and calibration.

Outputs per cell and checkpoint:
  - p_burning_now, p_affected_now
  - p_burning_3, p_affected_3, p_new_affected_3
  - p_burning_6, p_affected_6, p_new_affected_6

Strict consistency invariants (enforced before AND after calibration):
  1. All probabilities in [0, 1].
  2. Non-burnable (rock) cells are identically 0.0.
  3. p_affected_now >= p_burning_now.
  4. p_affected_6 >= p_affected_3 >= p_affected_now.
  5. p_new_affected_h == 0.0 wherever cell is already affected (p_affected_now >= 1.0).
  6. p_new_affected_h <= min(p_affected_h, 1.0 - p_affected_now).
  7. p_new_affected_6 >= p_new_affected_3.

Calibration:
  Pure NumPy Platt scaling (logistic regression) and isotonic regression (PAV),
  fitted strictly on CAL01 only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from fireline.preprocess import BURNED, BURNING, Landscape, wind_vector
from fireline.simulator import NEIGHBOR_DC, NEIGHBOR_DIST, NEIGHBOR_DR, _step_ca_kernel

from .data import GRID_SIZE, rc_to_cell_id
from .estimator import EstimatorState

TARGET_NAMES: Tuple[str, ...] = (
    "p_burning_now",
    "p_affected_now",
    "p_burning_3",
    "p_affected_3",
    "p_new_affected_3",
    "p_burning_6",
    "p_affected_6",
    "p_new_affected_6",
)


@dataclass
class CheckpointForecast:
    scenario_id: str
    cutoff_step: int
    p_burning_now: np.ndarray
    p_affected_now: np.ndarray
    p_burning_3: np.ndarray
    p_affected_3: np.ndarray
    p_new_affected_3: np.ndarray
    p_burning_6: np.ndarray
    p_affected_6: np.ndarray
    p_new_affected_6: np.ndarray
    uncertainty_now: np.ndarray
    uncertainty_new_6: np.ndarray

    def to_dict_maps(self) -> Dict[str, np.ndarray]:
        return {
            "p_burning_now": self.p_burning_now,
            "p_affected_now": self.p_affected_now,
            "p_burning_3": self.p_burning_3,
            "p_affected_3": self.p_affected_3,
            "p_new_affected_3": self.p_new_affected_3,
            "p_burning_6": self.p_burning_6,
            "p_affected_6": self.p_affected_6,
            "p_new_affected_6": self.p_new_affected_6,
        }

    def to_dataframe(self) -> pd.DataFrame:
        """Convert 64x64 forecast maps into exact submission CSV row schema."""
        rows, cols = self.p_burning_now.shape
        records = []
        # Output sorted by cell_id (C0000..C4095) matching calibration_truth.csv
        for iy in range(rows):
            r = rows - 1 - iy
            for ix in range(cols):
                c = ix
                cid = rc_to_cell_id(r, c, rows, cols)
                records.append(
                    {
                        "scenario_id": self.scenario_id,
                        "cutoff_step": int(self.cutoff_step),
                        "cell_id": cid,
                        "p_burning_now": round(float(self.p_burning_now[r, c]), 6),
                        "p_affected_now": round(float(self.p_affected_now[r, c]), 6),
                        "p_burning_3": round(float(self.p_burning_3[r, c]), 6),
                        "p_affected_3": round(float(self.p_affected_3[r, c]), 6),
                        "p_new_affected_3": round(float(self.p_new_affected_3[r, c]), 6),
                        "p_burning_6": round(float(self.p_burning_6[r, c]), 6),
                        "p_affected_6": round(float(self.p_affected_6[r, c]), 6),
                        "p_new_affected_6": round(float(self.p_new_affected_6[r, c]), 6),
                    }
                )
        return pd.DataFrame(records)


def enforce_forecast_consistency(
    maps: Dict[str, np.ndarray],
    burnable_mask: np.ndarray,
    eps_affected: float = 1e-6,
) -> Dict[str, np.ndarray]:
    """Enforce physical and probabilistic consistency invariants across all horizons."""
    bmask = np.asarray(burnable_mask, dtype=bool)
    out = {k: np.clip(np.asarray(v, dtype=np.float64), 0.0, 1.0).copy() for k, v in maps.items()}

    # Non-burnable cells are strictly zero
    for k in out:
        out[k] = np.where(bmask, out[k], 0.0)

    # Monotonic cumulative & active burning <= cumulative affected
    out["p_affected_now"] = np.maximum(out["p_affected_now"], out["p_burning_now"])
    out["p_affected_3"] = np.maximum.reduce([out["p_affected_3"], out["p_affected_now"], out["p_burning_3"]])
    out["p_affected_6"] = np.maximum.reduce([out["p_affected_6"], out["p_affected_3"], out["p_burning_6"]])

    # Newly affected bounds:
    #   0 if already affected (p_affected_now >= 1 - eps)
    #   never exceeds p_affected_h
    #   never exceeds 1 - p_affected_now (probability cell was unaffected at T)
    avail_unaffected = np.clip(1.0 - out["p_affected_now"], 0.0, 1.0)
    already_aff = out["p_affected_now"] >= (1.0 - eps_affected)

    n3 = np.minimum(out["p_new_affected_3"], np.minimum(out["p_affected_3"], avail_unaffected))
    n3 = np.where(already_aff, 0.0, n3)

    n6 = np.minimum(out["p_new_affected_6"], np.minimum(out["p_affected_6"], avail_unaffected))
    n6 = np.maximum(n6, n3)
    n6 = np.where(already_aff, 0.0, n6)

    out["p_new_affected_3"] = np.where(bmask, np.clip(n3, 0.0, 1.0), 0.0)
    out["p_new_affected_6"] = np.where(bmask, np.clip(n6, 0.0, 1.0), 0.0)
    return out


def rollout_forecast(
    est_state: EstimatorState,
    landscape: Landscape,
    sim_config: Dict[str, Any],
    scenario_id: str,
    horizon_1: int = 3,
    horizon_2: int = 6,
    seed: int = 42,
) -> CheckpointForecast:
    """Roll every ensemble particle forward to `cutoff + horizon_1` and `cutoff + horizon_2`."""
    rows, cols = landscape.shape
    h1 = int(horizon_1)
    h2 = int(horizon_2)
    t_cut = est_state.cutoff_step
    s_cfg = sim_config["spread"]
    w = est_state.weights

    p_b_now = est_state.p_burning_now.copy()
    p_a_now = est_state.p_affected_now.copy()

    p_b1 = np.zeros((rows, cols), dtype=np.float64)
    p_a1 = np.zeros((rows, cols), dtype=np.float64)
    p_n1 = np.zeros((rows, cols), dtype=np.float64)
    p_b2 = np.zeros((rows, cols), dtype=np.float64)
    p_a2 = np.zeros((rows, cols), dtype=np.float64)
    p_n2 = np.zeros((rows, cols), dtype=np.float64)

    for pi, (wi, p) in enumerate(zip(w, est_state.particles)):
        st = p.state.copy()
        bt = p.burn_timer.copy()
        aff0 = (st == BURNING) | (st == BURNED)

        for dh in range(1, h2 + 1):
            s = t_cut + dh
            ws_base = float(est_state.wind_series[s]["wind_speed_mps"]) if s < len(est_state.wind_series) else float(est_state.wind_series[-1]["wind_speed_mps"])
            wd_base = float(est_state.wind_series[s]["wind_dir_deg"]) if s < len(est_state.wind_series) else float(est_state.wind_series[-1]["wind_dir_deg"])
            p_ws = max(0.0, ws_base + p.wind_speed_bias)
            p_wd = (wd_base + p.wind_dir_bias_deg) % 360.0
            wdr, wdc = wind_vector(p_wd)

            rng = np.random.default_rng(int(seed) * 131 + t_cut * 1999 + pi * 53 + dh * 7919)
            draws = rng.random((rows, cols, 8), dtype=np.float64)
            st, bt, _ = _step_ca_kernel(
                state=st,
                burn_timer=bt,
                elevation_m=landscape.elevation_m,
                p_base_map=landscape.p_base_map,
                burn_duration_map=landscape.burn_duration_map,
                moisture=p.moisture_map,
                rand_draws=draws,
                cell_size_m=landscape.cell_size_m,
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

            aff_h = (st == BURNING) | (st == BURNED)
            new_h = (~aff0) & aff_h
            if dh == h1:
                p_b1 += wi * (st == BURNING)
                p_a1 += wi * aff_h
                p_n1 += wi * new_h
            if dh == h2:
                p_b2 += wi * (st == BURNING)
                p_a2 += wi * aff_h
                p_n2 += wi * new_h

    raw_maps = {
        "p_burning_now": p_b_now,
        "p_affected_now": p_a_now,
        "p_burning_3": p_b1,
        "p_affected_3": p_a1,
        "p_new_affected_3": p_n1,
        "p_burning_6": p_b2,
        "p_affected_6": p_a2,
        "p_new_affected_6": p_n2,
    }
    clean = enforce_forecast_consistency(raw_maps, burnable_mask=(landscape.fuel != 0))
    unc_now = 4.0 * clean["p_burning_now"] * (1.0 - clean["p_burning_now"])
    unc_new6 = 4.0 * clean["p_new_affected_6"] * (1.0 - clean["p_new_affected_6"])

    return CheckpointForecast(
        scenario_id=scenario_id,
        cutoff_step=t_cut,
        p_burning_now=clean["p_burning_now"],
        p_affected_now=clean["p_affected_now"],
        p_burning_3=clean["p_burning_3"],
        p_affected_3=clean["p_affected_3"],
        p_new_affected_3=clean["p_new_affected_3"],
        p_burning_6=clean["p_burning_6"],
        p_affected_6=clean["p_affected_6"],
        p_new_affected_6=clean["p_new_affected_6"],
        uncertainty_now=unc_now,
        uncertainty_new_6=unc_new6,
    )


def _logit(p: np.ndarray, eps: float = 0.02) -> np.ndarray:
    pc = np.clip(p, eps, 1.0 - eps)
    return np.log(pc / (1.0 - pc))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))


class PlattCalibrator:
    """Pure NumPy Platt scaling: sigmoid(a * logit(p) + b) with Brier-improvement guard."""

    def __init__(self, a: float = 1.0, b: float = 0.0, fitted: bool = False) -> None:
        self.a = float(a)
        self.b = float(b)
        self.fitted = bool(fitted)

    def fit(self, probs: np.ndarray, labels: np.ndarray) -> "PlattCalibrator":
        p = np.asarray(probs, dtype=np.float64).ravel()
        y = np.asarray(labels, dtype=np.float64).ravel()
        if len(p) < 20 or len(np.unique(y)) < 2:
            self.a, self.b, self.fitted = 1.0, 0.0, False
            return self
        x = _logit(p)
        # Fit slope/intercept in logit space with ridge toward identity (a=1, b=0)
        # and accept only if it does not degrade training Brier score.
        raw_brier = float(np.mean((np.clip(p, 0.0, 1.0) - y) ** 2))
        X = np.column_stack([x, np.ones_like(x)])
        w = np.array([1.0, 0.0], dtype=np.float64)
        reg = np.diag([5.0, 5.0])
        for _ in range(18):
            z = np.clip(X @ w, -20.0, 20.0)
            pr = _sigmoid(z)
            grad = X.T @ (pr - y) + reg @ (w - np.array([1.0, 0.0]))
            H = (X.T * (pr * (1.0 - pr))) @ X + reg
            step = np.linalg.solve(H, grad)
            # Damped Newton step to avoid overshoot on imbalanced grids
            w -= 0.5 * step
            if float(np.max(np.abs(step))) < 1e-6:
                break
        a_cand = float(np.clip(w[0], 0.4, 2.0))
        b_cand = float(np.clip(w[1], -1.8, 1.8))
        p_cal = np.clip(_sigmoid(a_cand * x + b_cand), 0.0, 1.0)
        cal_brier = float(np.mean((p_cal - y) ** 2))
        if cal_brier <= raw_brier + 1e-6:
            self.a, self.b, self.fitted = a_cand, b_cand, True
        else:
            self.a, self.b, self.fitted = 1.0, 0.0, False
        return self

    def transform(self, probs: np.ndarray) -> np.ndarray:
        if not self.fitted:
            return np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
        return np.clip(_sigmoid(self.a * _logit(np.asarray(probs, dtype=np.float64)) + self.b), 0.0, 1.0)

    def to_dict(self) -> Dict[str, Any]:
        return {"method": "platt", "a": round(self.a, 5), "b": round(self.b, 5), "fitted": self.fitted}


class MultiTargetCalibrator:
    """Per-target Platt calibrators fitted strictly on CAL01 only."""

    def __init__(self) -> None:
        self.calibrators: Dict[str, PlattCalibrator] = {}

    def fit(
        self,
        forecasts: List[CheckpointForecast],
        truth_by_cutoff: Dict[int, Dict[str, np.ndarray]],
        burnable_mask: np.ndarray,
    ) -> "MultiTargetCalibrator":
        bmask = np.asarray(burnable_mask, dtype=bool)
        mapping = [
            ("p_burning_now", "burning_now"),
            ("p_affected_now", "affected_now"),
            ("p_new_affected_3", "new_affected_3"),
            ("p_new_affected_6", "new_affected_6"),
            ("p_affected_3", "affected_3"),
            ("p_affected_6", "affected_6"),
        ]
        for pred_key, truth_key in mapping:
            xs, ys = [], []
            for fc in forecasts:
                if fc.cutoff_step not in truth_by_cutoff:
                    continue
                t_arr = truth_by_cutoff[fc.cutoff_step][truth_key]
                p_arr = fc.to_dict_maps()[pred_key]
                xs.append(p_arr[bmask])
                ys.append(t_arr[bmask])
            if xs:
                cal = PlattCalibrator().fit(np.concatenate(xs), np.concatenate(ys))
            else:
                cal = PlattCalibrator()
            self.calibrators[pred_key] = cal
        # p_burning_3 and p_burning_6 share p_burning_now calibration (no separate truth column in CAL01)
        self.calibrators["p_burning_3"] = self.calibrators.get("p_burning_now", PlattCalibrator())
        self.calibrators["p_burning_6"] = self.calibrators.get("p_burning_now", PlattCalibrator())
        return self

    def apply(self, fc: CheckpointForecast, burnable_mask: np.ndarray) -> CheckpointForecast:
        raw = fc.to_dict_maps()
        cal_maps: Dict[str, np.ndarray] = {}
        for k, v in raw.items():
            cal = self.calibrators.get(k)
            cal_maps[k] = cal.transform(v) if cal is not None else v.copy()
        clean = enforce_forecast_consistency(cal_maps, burnable_mask=burnable_mask)
        return CheckpointForecast(
            scenario_id=fc.scenario_id,
            cutoff_step=fc.cutoff_step,
            p_burning_now=clean["p_burning_now"],
            p_affected_now=clean["p_affected_now"],
            p_burning_3=clean["p_burning_3"],
            p_affected_3=clean["p_affected_3"],
            p_new_affected_3=clean["p_new_affected_3"],
            p_burning_6=clean["p_burning_6"],
            p_affected_6=clean["p_affected_6"],
            p_new_affected_6=clean["p_new_affected_6"],
            uncertainty_now=4.0 * clean["p_burning_now"] * (1.0 - clean["p_burning_now"]),
            uncertainty_new_6=4.0 * clean["p_new_affected_6"] * (1.0 - clean["p_new_affected_6"]),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {k: v.to_dict() for k, v in self.calibrators.items()}

"""Offline LightGBM wildfire ignition/burn risk model.

Predicts probability that an UNBURNED cell will ignite within the next
`risk_model.horizon_steps` (10-min steps) using local fuel, topography,
moisture, wind alignment, and neighbourhood burning state.

All metrics (ROC-AUC, log-loss, Brier score, F1) use pure NumPy/SciPy so
no extra dependencies beyond SPEC.md are required.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
from scipy.ndimage import correlate, distance_transform_edt
from scipy.stats import rankdata

from .preprocess import (
    BURNED,
    BURNING,
    UNBURNED,
    Landscape,
    generate_landscape,
    load_config,
    project_root,
    wind_vector,
)
from .simulator import NEIGHBOR_DC, NEIGHBOR_DIST, NEIGHBOR_DR, FireSimulator, generate_wind_series

FEATURE_NAMES: List[str] = [
    "p_base",
    "moisture",
    "elevation_m",
    "slope_mag",
    "slope_along_wind",
    "fuel",
    "asset_value",
    "dist_to_burning",
    "burning_nbrs_1",
    "burning_nbrs_2",
    "upwind_burning_score",
    "wind_speed_mps",
    "wind_dr",
    "wind_dc",
    "analytic_local_p",
]

_KERNEL_3X3 = np.ones((3, 3), dtype=np.float64)
_KERNEL_3X3[1, 1] = 0.0

_KERNEL_5X5 = np.ones((5, 5), dtype=np.float64)
_KERNEL_5X5[2, 2] = 0.0


def _build_upwind_kernel(wind_dr: float, wind_dc: float) -> np.ndarray:
    """Create 5x5 kernel weighting cells located upwind of the target cell."""
    k = np.zeros((5, 5), dtype=np.float64)
    for dr in range(-2, 3):
        for dc in range(-2, 3):
            if dr == 0 and dc == 0:
                continue
            dist = math.hypot(dr, dc)
            # Vector from neighbour (upwind source) TO center target is (-dr, -dc)
            cos_align = ((-dr) / dist) * wind_dr + ((-dc) / dist) * wind_dc
            if cos_align > 0.0:
                k[dr + 2, dc + 2] = cos_align / dist
    return k


def _compute_max_incoming_prob(
    state: np.ndarray,
    landscape: Landscape,
    config: Dict[str, Any],
    wind_speed_mps: float,
    wind_dr: float,
    wind_dc: float,
) -> np.ndarray:
    """Vectorized max single-step CA spread probability entering each cell."""
    rows, cols = state.shape
    burning = state == BURNING
    max_p = np.zeros((rows, cols), dtype=np.float64)
    if not np.any(burning):
        return max_p

    s_cfg = config["spread"]
    w_coeff = float(s_cfg["wind_speed_coeff"])
    sl_coeff = float(s_cfg["slope_coeff"])
    m_coeff = float(s_cfg["moisture_coeff"])
    p_min = float(s_cfg.get("min_prob", 0.0))
    p_max = float(s_cfg.get("max_prob", 1.0))

    f_moisture = np.exp(-m_coeff * landscape.moisture)
    elev = landscape.elevation_m
    cell_size = landscape.cell_size_m

    for k in range(8):
        dr = int(NEIGHBOR_DR[k])
        dc = int(NEIGHBOR_DC[k])
        dist = float(NEIGHBOR_DIST[k])

        dir_r = dr / dist
        dir_c = dc / dist
        cos_align = dir_r * wind_dr + dir_c * wind_dc
        f_wind = math.exp(w_coeff * wind_speed_mps * cos_align)

        # Source cell is (r - dr, c - dc) spreading TO (r, c)
        src_r0 = max(0, -dr)
        src_r1 = rows - max(0, dr)
        src_c0 = max(0, -dc)
        src_c1 = cols - max(0, dc)

        dst_r0 = max(0, dr)
        dst_r1 = rows - max(0, -dr)
        dst_c0 = max(0, dc)
        dst_c1 = cols - max(0, -dc)

        src_burning = burning[src_r0:src_r1, src_c0:src_c1]
        if not np.any(src_burning):
            continue

        rise = (elev[dst_r0:dst_r1, dst_c0:dst_c1] - elev[src_r0:src_r1, src_c0:src_c1]) / (
            dist * cell_size
        )
        rise = np.clip(rise, -1.0, 1.0)
        f_slope = np.exp(sl_coeff * rise)

        p = (
            landscape.p_base_map[dst_r0:dst_r1, dst_c0:dst_c1]
            * f_wind
            * f_slope
            * f_moisture[dst_r0:dst_r1, dst_c0:dst_c1]
            / dist
        )
        p = np.clip(p, p_min, p_max)
        p = np.where(src_burning, p, 0.0)

        target_slice = max_p[dst_r0:dst_r1, dst_c0:dst_c1]
        np.maximum(target_slice, p, out=target_slice)

    return max_p


def extract_feature_grid(
    state: np.ndarray,
    landscape: Landscape,
    config: Dict[str, Any],
    wind_speed_mps: float,
    wind_dir_deg: float,
) -> np.ndarray:
    """Build (H, W, F) spatial feature tensor aligned with FEATURE_NAMES."""
    rows, cols = state.shape
    wdr, wdc = wind_vector(wind_dir_deg)
    burning_f = (state == BURNING).astype(np.float64)

    if np.any(burning_f > 0):
        dist_burning = distance_transform_edt(burning_f == 0)
        nbrs_1 = correlate(burning_f, _KERNEL_3X3, mode="constant", cval=0.0)
        nbrs_2 = correlate(burning_f, _KERNEL_5X5, mode="constant", cval=0.0)
        upwind_k = _build_upwind_kernel(wdr, wdc)
        upwind_score = correlate(burning_f, upwind_k, mode="constant", cval=0.0)
    else:
        dist_burning = np.full((rows, cols), float(rows + cols), dtype=np.float64)
        nbrs_1 = np.zeros((rows, cols), dtype=np.float64)
        nbrs_2 = np.zeros((rows, cols), dtype=np.float64)
        upwind_score = np.zeros((rows, cols), dtype=np.float64)

    slope_along_wind = landscape.slope_r * wdr + landscape.slope_c * wdc
    analytic_p = _compute_max_incoming_prob(
        state=state,
        landscape=landscape,
        config=config,
        wind_speed_mps=wind_speed_mps,
        wind_dr=wdr,
        wind_dc=wdc,
    )

    feats = np.stack(
        [
            landscape.p_base_map,
            landscape.moisture,
            landscape.elevation_m,
            landscape.slope_mag,
            slope_along_wind,
            landscape.fuel.astype(np.float64),
            landscape.asset_value,
            np.minimum(dist_burning, 40.0),
            nbrs_1,
            nbrs_2,
            upwind_score,
            np.full((rows, cols), float(wind_speed_mps), dtype=np.float64),
            np.full((rows, cols), float(wdr), dtype=np.float64),
            np.full((rows, cols), float(wdc), dtype=np.float64),
            analytic_p,
        ],
        axis=-1,
    )
    return feats.astype(np.float32)


def _binary_logloss(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    eps = 1e-12
    p = np.clip(y_prob, eps, 1.0 - eps)
    return float(-np.mean(y_true * np.log(p) + (1.0 - y_true) * np.log(1.0 - p)))


def _brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    return float(np.mean((y_true - y_prob) ** 2))


def _roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    pos = y_true == 1
    n_pos = int(np.sum(pos))
    n_neg = int(len(y_true) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = rankdata(y_score)
    auc = (float(np.sum(ranks[pos])) - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def _f1_score(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> float:
    pred = (y_prob >= threshold).astype(np.int32)
    tp = int(np.sum((pred == 1) & (y_true == 1)))
    fp = int(np.sum((pred == 1) & (y_true == 0)))
    fn = int(np.sum((pred == 0) & (y_true == 1)))
    denom = 2 * tp + fp + fn
    return float(2 * tp / denom) if denom > 0 else 0.0


def build_training_dataset(
    config: Dict[str, Any],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate offline (X, y, run_ids) training data from simulator rollouts."""
    rm_cfg = config["risk_model"]
    n_runs = int(rm_cfg["n_training_runs"])
    horizon = int(rm_cfg["horizon_steps"])
    sample_steps = sorted(int(s) for s in rm_cfg["sample_steps"])
    max_per_snap = int(rm_cfg["max_samples_per_snapshot"])
    base_seed = int(config["rng"]["base_seed"]) + 5000

    max_needed = max(sample_steps) + horizon
    X_chunks: List[np.ndarray] = []
    y_chunks: List[np.ndarray] = []
    g_chunks: List[np.ndarray] = []

    for run_idx in range(n_runs):
        seed = base_seed + run_idx * 17
        rng = np.random.default_rng(seed + 77)
        # Vary wind slightly across training runs for generalization
        wind_speed = float(np.clip(rng.normal(config["weather"]["wind_speed_mps"], 2.5), 1.0, 14.0))
        wind_dir = float(rng.uniform(0.0, 360.0))
        moisture_off = float(rng.uniform(-0.08, 0.10))

        landscape = generate_landscape(
            config, seed=seed, moisture_offset=moisture_off, wind_dir_deg=wind_dir
        )
        sim = FireSimulator(landscape=landscape, config=config, seed=seed)
        sim.reset(seed=seed, wind_speed_mps=wind_speed, wind_dir_deg=wind_dir)
        wind_series = generate_wind_series(
            config, max_needed, seed=seed, base_speed_mps=wind_speed, base_dir_deg=wind_dir
        )

        # Record snapshots at sample_steps and horizon outcomes
        snapshots: Dict[int, Tuple[np.ndarray, np.ndarray, float, float]] = {}
        states_by_step: Dict[int, np.ndarray] = {0: sim.state.copy()}

        for step in range(1, max_needed + 1):
            ws, wd = wind_series[step - 1]
            sim.step(wind_speed_mps=ws, wind_dir_deg=wd)
            states_by_step[step] = sim.state.copy()
            if step in sample_steps and np.any(sim.state == BURNING):
                feats = extract_feature_grid(sim.state, landscape, config, ws, wd)
                snapshots[step] = (sim.state.copy(), feats, ws, wd)
            if sim.is_extinguished():
                break

        for step, (st, feats, _, _) in snapshots.items():
            target_step = step + horizon
            if target_step not in states_by_step:
                last_step = max(states_by_step.keys())
                future_st = states_by_step[last_step]
            else:
                future_st = states_by_step[target_step]

            eligible = (st == UNBURNED) & (landscape.fuel != 0)
            coords = np.argwhere(eligible)
            if len(coords) == 0:
                continue

            labels = ((future_st[eligible] == BURNING) | (future_st[eligible] == BURNED)).astype(np.int32)
            pos_idx = np.where(labels == 1)[0]
            neg_idx = np.where(labels == 0)[0]

            # Keep all positives (up to half cap or all if modest) plus sampled negatives
            if len(coords) > max_per_snap:
                keep_pos = pos_idx if len(pos_idx) <= max_per_snap // 2 else rng.choice(
                    pos_idx, size=max_per_snap // 2, replace=False
                )
                n_neg_keep = min(len(neg_idx), max_per_snap - len(keep_pos))
                # Bias negative sampling partially toward cells near the fire so classifier learns sharp fronts
                dist_col = feats[eligible, FEATURE_NAMES.index("dist_to_burning")]
                neg_weights = 1.0 / (1.0 + dist_col[neg_idx] * 0.35)
                neg_weights /= np.sum(neg_weights)
                keep_neg = rng.choice(neg_idx, size=n_neg_keep, replace=False, p=neg_weights)
                sel = np.concatenate([keep_pos, keep_neg])
            else:
                sel = np.arange(len(coords))

            X_chunks.append(feats[eligible][sel])
            y_chunks.append(labels[sel])
            g_chunks.append(np.full(len(sel), run_idx, dtype=np.int32))

    if not X_chunks:
        raise RuntimeError("No training samples collected from simulator rollouts.")

    return np.vstack(X_chunks), np.concatenate(y_chunks), np.concatenate(g_chunks)


def resolve_model_paths(config: Dict[str, Any]) -> Tuple[Path, Path]:
    """Resolve model and metadata file paths relative to repository root."""
    root = project_root()
    rm_cfg = config["risk_model"]
    m_path = Path(rm_cfg["model_path"])
    meta_path = Path(rm_cfg["meta_path"])
    if not m_path.is_absolute():
        m_path = root / m_path
    if not meta_path.is_absolute():
        meta_path = root / meta_path
    return m_path, meta_path


def train_risk_model(
    config: Optional[Dict[str, Any]] = None,
    save: bool = True,
) -> Tuple[lgb.Booster, Dict[str, Any]]:
    """Train offline LightGBM burn-risk classifier and optionally persist to disk."""
    cfg = load_config() if config is None else config
    rm_cfg = cfg["risk_model"]
    X, y, groups = build_training_dataset(cfg)

    unique_runs = np.unique(groups)
    split_idx = max(1, int(round(len(unique_runs) * float(rm_cfg.get("train_fraction", 0.8)))))
    if split_idx >= len(unique_runs):
        split_idx = max(1, len(unique_runs) - 1)
    train_runs = set(unique_runs[:split_idx].tolist())
    train_mask = np.isin(groups, list(train_runs))
    val_mask = ~train_mask

    X_train, y_train = X[train_mask], y[train_mask]
    X_val, y_val = X[val_mask], y[val_mask]

    params = dict(rm_cfg["lgbm_params"])
    num_boost_round = int(params.pop("n_estimators", 220))
    params["seed"] = int(cfg["rng"]["base_seed"])
    params["bagging_freq"] = 1 if float(params.get("subsample", 1.0)) < 1.0 else 0
    # Rename sklearn-style key if present
    if "random_state" in params:
        params["seed"] = int(params.pop("random_state"))

    train_set = lgb.Dataset(X_train, label=y_train, feature_name=FEATURE_NAMES)
    valid_sets = [train_set]
    callbacks = []
    if len(X_val) > 0:
        val_set = lgb.Dataset(X_val, label=y_val, reference=train_set, feature_name=FEATURE_NAMES)
        valid_sets = [val_set]
        callbacks.append(lgb.early_stopping(25, verbose=False))

    booster = lgb.train(
        params=params,
        train_set=train_set,
        num_boost_round=num_boost_round,
        valid_sets=valid_sets,
        callbacks=callbacks if callbacks else None,
    )
    if len(X_val) > 0:
        val_prob = booster.predict(X_val)
        metrics = {
            "val_roc_auc": round(_roc_auc(y_val, val_prob), 4),
            "val_logloss": round(_binary_logloss(y_val, val_prob), 4),
            "val_brier": round(_brier_score(y_val, val_prob), 4),
            "val_f1_at_0.5": round(_f1_score(y_val, val_prob, 0.5), 4),
            "val_positive_rate": round(float(np.mean(y_val)), 4),
        }
    else:
        metrics = {}

    importances = booster.feature_importance(importance_type="gain")
    total_imp = float(np.sum(importances)) + 1e-12
    feat_imp = {
        name: round(float(val / total_imp), 4)
        for name, val in sorted(zip(FEATURE_NAMES, importances), key=lambda kv: kv[1], reverse=True)
    }

    metadata: Dict[str, Any] = {
        "feature_names": FEATURE_NAMES,
        "horizon_steps": int(rm_cfg["horizon_steps"]),
        "n_train_samples": int(len(X_train)),
        "n_val_samples": int(len(X_val)),
        "train_positive_rate": round(float(np.mean(y_train)), 4),
        "metrics": metrics,
        "feature_importance_gain": feat_imp,
    }

    if save:
        model_path, meta_path = resolve_model_paths(cfg)
        model_path.parent.mkdir(parents=True, exist_ok=True)
        booster.save_model(str(model_path))
        meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return booster, metadata


def load_risk_model(
    config: Optional[Dict[str, Any]] = None,
) -> Tuple[Optional[lgb.Booster], Optional[Dict[str, Any]]]:
    """Load persisted LightGBM booster and metadata if available on disk."""
    cfg = load_config() if config is None else config
    model_path, meta_path = resolve_model_paths(cfg)
    if not model_path.exists():
        return None, None
    booster = lgb.Booster(model_file=str(model_path))
    metadata: Optional[Dict[str, Any]] = None
    if meta_path.exists():
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    return booster, metadata


def predict_risk_map(
    booster: Optional[lgb.Booster],
    state: np.ndarray,
    landscape: Landscape,
    config: Dict[str, Any],
    wind_speed_mps: float,
    wind_dir_deg: float,
) -> Optional[np.ndarray]:
    """Predict (H, W) probability map that UNBURNED cells burn within horizon_steps."""
    if booster is None:
        return None
    rows, cols = state.shape
    risk_map = np.zeros((rows, cols), dtype=np.float64)
    eligible = (state == UNBURNED) & (landscape.fuel != 0)
    if not np.any(eligible) or not np.any(state == BURNING):
        return risk_map

    feats = extract_feature_grid(state, landscape, config, wind_speed_mps, wind_dir_deg)
    probs = booster.predict(feats[eligible])
    risk_map[eligible] = np.clip(probs, 0.0, 1.0)
    return risk_map


if __name__ == "__main__":
    cfg = load_config()
    _, meta = train_risk_model(cfg, save=True)
    print(json.dumps(meta, indent=2))

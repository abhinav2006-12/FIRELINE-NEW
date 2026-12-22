"""CAL01-only evaluation harness, baselines, stress test, and containment comparison.

Pure NumPy/SciPy metrics (no scikit-learn required):
  - Brier score
  - Binary log-loss
  - ROC-AUC (tie-aware Mann-Whitney U)
  - PR-AUC (average precision)
  - 10-bin reliability curve + Expected Calibration Error (ECE)
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from fireline.preprocess import Landscape

from .data import cell_id_to_rc
from .estimator import BlackoutParticleFilter, EstimatorConfig
from .forecast import CheckpointForecast, MultiTargetCalibrator, enforce_forecast_consistency, rollout_forecast
from .optimizer import simulate_containment_policy
from .packets import estimate_wind_series_at_checkpoint, get_newly_arrived_packets, get_packets_at_checkpoint
from .reliability import SourceReliability, clean_and_score_thermal_packets, clean_weather_packets


def brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.float64).ravel()
    p = np.clip(np.asarray(y_prob, dtype=np.float64).ravel(), 0.0, 1.0)
    return float(np.mean((p - y) ** 2))


def log_loss(y_true: np.ndarray, y_prob: np.ndarray, eps: float = 1e-6) -> float:
    y = np.asarray(y_true, dtype=np.float64).ravel()
    p = np.clip(np.asarray(y_prob, dtype=np.float64).ravel(), eps, 1.0 - eps)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def roc_auc_score_np(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Tie-aware exact ROC-AUC via average ranks (Mann-Whitney U)."""
    y = np.asarray(y_true, dtype=np.int32).ravel()
    p = np.asarray(y_prob, dtype=np.float64).ravel()
    n_pos = int(np.sum(y == 1))
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(p, kind="mergesort")
    sorted_p = p[order]
    ranks = np.empty(len(p), dtype=np.float64)
    i = 0
    while i < len(p):
        j = i + 1
        while j < len(p) and sorted_p[j] == sorted_p[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    sum_pos_ranks = float(np.sum(ranks[y == 1]))
    u = sum_pos_ranks - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def pr_auc_score_np(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Average precision (step-wise PR-AUC)."""
    y = np.asarray(y_true, dtype=np.int32).ravel()
    p = np.asarray(y_prob, dtype=np.float64).ravel()
    n_pos = int(np.sum(y == 1))
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-p, kind="mergesort")
    ys = y[order]
    tp = np.cumsum(ys)
    prec = tp / np.arange(1, len(ys) + 1, dtype=np.float64)
    return float(np.sum(prec[ys == 1]) / n_pos)


def reliability_curve_np(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> Dict[str, Any]:
    """Compute equal-width reliability bins and ECE."""
    y = np.asarray(y_true, dtype=np.float64).ravel()
    p = np.clip(np.asarray(y_prob, dtype=np.float64).ravel(), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = []
    ece = 0.0
    n = max(1, len(y))
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            mp = float(np.mean(p[mask]))
            mf = float(np.mean(y[mask]))
            ece += (cnt / n) * abs(mp - mf)
            bins.append({"bin_lo": round(float(lo), 2), "bin_hi": round(float(hi), 2), "count": cnt, "mean_pred": round(mp, 4), "obs_freq": round(mf, 4)})
    return {"ece": round(float(ece), 5), "bins": bins}


def evaluate_forecasts(
    forecasts: List[CheckpointForecast],
    truth_by_cutoff: Dict[int, Dict[str, np.ndarray]],
    burnable_mask: np.ndarray,
    include_reliability_curves: bool = False,
) -> Dict[str, Any]:
    """Score a list of CAL01 CheckpointForecasts against calibration_truth."""
    bmask = np.asarray(burnable_mask, dtype=bool)
    target_pairs = [
        ("p_burning_now", "burning_now"),
        ("p_affected_now", "affected_now"),
        ("p_new_affected_3", "new_affected_3"),
        ("p_new_affected_6", "new_affected_6"),
        ("p_affected_3", "affected_3"),
        ("p_affected_6", "affected_6"),
    ]
    results: Dict[str, Any] = {}
    for pred_key, truth_key in target_pairs:
        ys, ps = [], []
        for fc in forecasts:
            if fc.cutoff_step not in truth_by_cutoff:
                continue
            ys.append(truth_by_cutoff[fc.cutoff_step][truth_key][bmask])
            ps.append(fc.to_dict_maps()[pred_key][bmask])
        if not ys:
            continue
        y_all = np.concatenate(ys)
        p_all = np.concatenate(ps)
        rel = reliability_curve_np(y_all, p_all, n_bins=10)
        entry: Dict[str, Any] = {
            "n_samples": int(len(y_all)),
            "pos_rate": round(float(np.mean(y_all)), 5),
            "brier": round(brier_score(y_all, p_all), 5),
            "logloss": round(log_loss(y_all, p_all), 5),
            "roc_auc": round(roc_auc_score_np(y_all, p_all), 5),
            "pr_auc": round(pr_auc_score_np(y_all, p_all), 5),
            "ece": rel["ece"],
        }
        if include_reliability_curves:
            entry["reliability_bins"] = rel["bins"]
        results[pred_key] = entry
    return results


def build_persistence_forecasts(
    raw_thermal_df: pd.DataFrame,
    scenario_id: str,
    cutoffs: Sequence[int],
    landscape: Landscape,
    source_profiles: Dict[str, SourceReliability],
) -> List[CheckpointForecast]:
    """Simple causal persistence baseline from latest cleaned thermal packet per cell."""
    rows, cols = landscape.shape
    bmask = landscape.fuel != 0
    out: List[CheckpointForecast] = []
    for t in cutoffs:
        avail = get_packets_at_checkpoint(raw_thermal_df, scenario_id, t)
        cleaned, _, _ = clean_and_score_thermal_packets(avail, source_profiles)
        p_burn = np.zeros((rows, cols), dtype=np.float64)
        p_aff = np.zeros((rows, cols), dtype=np.float64)
        # Ensure ignition cell stays marked affected
        for ir, ic in landscape.ignition_cells:
            p_aff[ir, ic] = 1.0
        if len(cleaned):
            cleaned = cleaned.sort_values(["event_step", "available_step"], kind="mergesort")
            for row in cleaned.itertuples(index=False):
                r, c = cell_id_to_rc(row.cell_id)
                if not bmask[r, c]:
                    continue
                val = float(row.value_norm)
                age = max(0, int(t) - int(row.event_step))
                decay = float(np.exp(-0.18 * age))
                p_burn[r, c] = max(p_burn[r, c] * 0.5, val * decay)
                p_aff[r, c] = max(p_aff[r, c], val)
        raw_maps = {
            "p_burning_now": p_burn,
            "p_affected_now": p_aff,
            "p_burning_3": p_burn * 0.85,
            "p_affected_3": p_aff,
            "p_new_affected_3": np.zeros((rows, cols), dtype=np.float64),
            "p_burning_6": p_burn * 0.70,
            "p_affected_6": p_aff,
            "p_new_affected_6": np.zeros((rows, cols), dtype=np.float64),
        }
        clean = enforce_forecast_consistency(raw_maps, bmask)
        out.append(
            CheckpointForecast(
                scenario_id=scenario_id,
                cutoff_step=int(t),
                p_burning_now=clean["p_burning_now"],
                p_affected_now=clean["p_affected_now"],
                p_burning_3=clean["p_burning_3"],
                p_affected_3=clean["p_affected_3"],
                p_new_affected_3=clean["p_new_affected_3"],
                p_burning_6=clean["p_burning_6"],
                p_affected_6=clean["p_affected_6"],
                p_new_affected_6=clean["p_new_affected_6"],
                uncertainty_now=4.0 * clean["p_burning_now"] * (1.0 - clean["p_burning_now"]),
                uncertainty_new_6=np.zeros((rows, cols), dtype=np.float64),
            )
        )
    return out


def run_scenario_causal(
    scenario_id: str,
    cutoffs: Sequence[int],
    raw_thermal_df: pd.DataFrame,
    raw_weather_df: pd.DataFrame,
    landscape: Landscape,
    sim_config: Dict[str, Any],
    est_config: EstimatorConfig,
    source_profiles: Optional[Dict[str, SourceReliability]],
    allowed_sources: Optional[Sequence[str]] = None,
    use_reliability_cleaning: bool = True,
) -> Tuple[List[CheckpointForecast], List[Dict[str, Any]], List[pd.DataFrame], List[pd.DataFrame]]:
    """Run estimator + forecast sequentially & strictly causally across supplied cutoffs."""
    pf = BlackoutParticleFilter(
        landscape=landscape,
        sim_config=sim_config,
        est_config=est_config,
        source_profiles=source_profiles,
    )
    forecasts: List[CheckpointForecast] = []
    meta_rows: List[Dict[str, Any]] = []
    anomaly_logs: List[pd.DataFrame] = []
    coverage_logs: List[pd.DataFrame] = []

    prev_t = -1
    sorted_cutoffs = sorted(int(c) for c in cutoffs)
    max_step_needed = max(sorted_cutoffs) + 7

    for t in sorted_cutoffs:
        # Strict available_step <= t cutoff!
        _, earliest_late = get_newly_arrived_packets(
            raw_thermal_df, scenario_id, prev_t, t, allowed_sources=allowed_sources
        )
        avail_t = get_packets_at_checkpoint(raw_thermal_df, scenario_id, t, allowed_sources=allowed_sources)
        avail_w = get_packets_at_checkpoint(raw_weather_df, scenario_id, t)

        if use_reliability_cleaning:
            cleaned_t, anom_t, cov_t = clean_and_score_thermal_packets(avail_t, source_profiles)
            cleaned_w, _ = clean_weather_packets(avail_w)
            if len(anom_t):
                anom_t = anom_t.copy()
                anom_t["cutoff_step"] = t
                anomaly_logs.append(anom_t)
            if len(cov_t):
                cov_t = cov_t.copy()
                cov_t["cutoff_step"] = t
                coverage_logs.append(cov_t)
        else:
            # Unweighted baseline: only drop NaN/-999/OOR so values are usable, no reliability weights/bias penalty
            cleaned_t = avail_t.dropna(subset=["value_norm"]).copy()
            cleaned_t = cleaned_t[(cleaned_t["thermal_value"] != -999.0) & (cleaned_t["value_norm"] >= 0.0) & (cleaned_t["value_norm"] <= 1.0)].copy()
            cleaned_t["obs_weight"] = 1.0
            cleaned_t["anomaly_flags"] = ""
            cleaned_w, _ = clean_weather_packets(avail_w)

        wind_series = estimate_wind_series_at_checkpoint(
            cleaned_w, scenario_id=scenario_id, cutoff_step=t, total_steps=max_step_needed
        )
        est_state = pf.estimate_at_checkpoint(
            cutoff_step=t,
            cleaned_thermal_df=cleaned_t,
            wind_series=wind_series,
            earliest_late_step=earliest_late if prev_t >= 0 else None,
        )
        fc = rollout_forecast(
            est_state=est_state,
            landscape=landscape,
            sim_config=sim_config,
            scenario_id=scenario_id,
            horizon_1=3,
            horizon_2=6,
            seed=est_config.seed,
        )
        forecasts.append(fc)
        meta_rows.append(
            {
                "scenario_id": scenario_id,
                "cutoff_step": t,
                "raw_thermal_avail": int(len(avail_t)),
                "clean_thermal_used": int(len(cleaned_t)),
                "raw_weather_avail": int(len(avail_w)),
                "ess": est_state.ess,
                "ensemble_size": est_state.ensemble_size,
                "replay_from_step": est_state.replay_from_step,
                "wind_speed_mps_at_cutoff": wind_series[t]["wind_speed_mps"],
                "wind_dir_deg_at_cutoff": wind_series[t]["wind_dir_deg"],
                "expected_burning_ha": round(float(np.sum(fc.p_burning_now)), 1),
                "expected_affected_ha": round(float(np.sum(fc.p_affected_now)), 1),
                "expected_new_3_ha": round(float(np.sum(fc.p_new_affected_3)), 1),
                "expected_new_6_ha": round(float(np.sum(fc.p_new_affected_6)), 1),
            }
        )
        prev_t = t

    return forecasts, meta_rows, anomaly_logs, coverage_logs


def leave_one_checkpoint_out_calibration(
    raw_forecasts: List[CheckpointForecast],
    truth_by_cutoff: Dict[int, Dict[str, np.ndarray]],
    burnable_mask: np.ndarray,
) -> List[CheckpointForecast]:
    """Honest out-of-fold calibration evaluation on CAL01 checkpoints."""
    oof: List[CheckpointForecast] = []
    for fc in raw_forecasts:
        train_fcs = [f for f in raw_forecasts if f.cutoff_step != fc.cutoff_step]
        cal = MultiTargetCalibrator().fit(train_fcs, truth_by_cutoff, burnable_mask)
        oof.append(cal.apply(fc, burnable_mask))
    return oof


def run_blackout_stress_test(
    cutoffs: Sequence[int],
    raw_thermal_df: pd.DataFrame,
    raw_weather_df: pd.DataFrame,
    truth_by_cutoff: Dict[int, Dict[str, np.ndarray]],
    landscape: Landscape,
    sim_config: Dict[str, Any],
    base_est_config: EstimatorConfig,
    source_profiles: Dict[str, SourceReliability],
) -> List[Dict[str, Any]]:
    """Progressively remove sensors on CAL01 and measure metric degradation."""
    all_sources = ["DRONE_A", "DRONE_B", "SAT_A", "GROUND_A"]
    configs = [
        ("full_network", all_sources),
        ("drop_SAT_A", ["DRONE_A", "DRONE_B", "GROUND_A"]),
        ("drop_DRONE_B", ["DRONE_A", "SAT_A", "GROUND_A"]),
        ("drop_DRONE_A_SAT_A", ["DRONE_B", "GROUND_A"]),
        ("GROUND_A_only", ["GROUND_A"]),
    ]
    rows: List[Dict[str, Any]] = []
    bmask = landscape.fuel != 0
    for label, srcs in configs:
        fcs, _, _, _ = run_scenario_causal(
            scenario_id="CAL01",
            cutoffs=cutoffs,
            raw_thermal_df=raw_thermal_df,
            raw_weather_df=raw_weather_df,
            landscape=landscape,
            sim_config=sim_config,
            est_config=base_est_config,
            source_profiles=source_profiles,
            allowed_sources=srcs,
            use_reliability_cleaning=True,
        )
        m = evaluate_forecasts(fcs, truth_by_cutoff, bmask, include_reliability_curves=False)
        rows.append(
            {
                "condition": label,
                "active_sources": srcs,
                "burning_now_brier": m["p_burning_now"]["brier"],
                "burning_now_auc": m["p_burning_now"]["roc_auc"],
                "affected_now_brier": m["p_affected_now"]["brier"],
                "affected_now_auc": m["p_affected_now"]["roc_auc"],
                "new_3_brier": m["p_new_affected_3"]["brier"],
                "new_3_auc": m["p_new_affected_3"]["roc_auc"],
                "new_6_brier": m["p_new_affected_6"]["brier"],
                "new_6_auc": m["p_new_affected_6"]["roc_auc"],
            }
        )
    return rows


def run_wind_misspecification_test(
    cutoffs: Sequence[int],
    raw_thermal_df: pd.DataFrame,
    raw_weather_df: pd.DataFrame,
    truth_by_cutoff: Dict[int, Dict[str, np.ndarray]],
    landscape: Landscape,
    sim_config: Dict[str, Any],
    base_est_config: EstimatorConfig,
    source_profiles: Dict[str, SourceReliability],
    dir_bias_deg: float = 60.0,
    speed_bias_mps: float = -2.5,
    wind_delay_steps: int = 12,
) -> Dict[str, Any]:
    """Compare no_assimilation vs reliability-weighted PF under identical wrong/delayed wind."""
    bmask = landscape.fuel != 0
    perturbed_weather = raw_weather_df.copy()
    # Apply deterministic wrong/delayed wind strictly to test robustness of assimilation
    perturbed_weather["wind_from_deg"] = np.where(
        perturbed_weather["wind_from_deg"].notna() & (perturbed_weather["wind_from_deg"] != -999.0),
        (perturbed_weather["wind_from_deg"].astype(float) + dir_bias_deg) % 360.0,
        perturbed_weather["wind_from_deg"],
    )
    perturbed_weather["wind_speed_mps"] = np.where(
        perturbed_weather["wind_speed_mps"].notna(),
        np.clip(perturbed_weather["wind_speed_mps"].astype(float) + speed_bias_mps, 0.5, 40.0),
        perturbed_weather["wind_speed_mps"],
    )
    # Delay arrival of weather packets by `wind_delay_steps` (simulates stale wind telemetry)
    perturbed_weather["available_step"] = perturbed_weather["available_step"].astype(int) + int(wind_delay_steps)

    cfg_noa = EstimatorConfig(
        ensemble_size=base_est_config.ensemble_size,
        wind_speed_bias_std=base_est_config.wind_speed_bias_std,
        wind_dir_bias_std_deg=base_est_config.wind_dir_bias_std_deg,
        moisture_mult_std=base_est_config.moisture_mult_std,
        max_ignition_delay=base_est_config.max_ignition_delay,
        likelihood_temperature=base_est_config.likelihood_temperature,
        resample_ess_ratio=base_est_config.resample_ess_ratio,
        local_assimilate=False,
        seed=base_est_config.seed,
        assimilate=False,
        use_reliability_weights=False,
    )
    noa_fcs, _, _, _ = run_scenario_causal(
        "CAL01", cutoffs, raw_thermal_df, perturbed_weather, landscape, sim_config, cfg_noa, source_profiles, use_reliability_cleaning=True
    )
    pf_fcs, _, _, _ = run_scenario_causal(
        "CAL01", cutoffs, raw_thermal_df, perturbed_weather, landscape, sim_config, base_est_config, source_profiles, use_reliability_cleaning=True
    )
    return {
        "perturbation": {
            "wind_from_deg_bias": dir_bias_deg,
            "wind_speed_mps_bias": speed_bias_mps,
            "weather_available_delay_steps": int(wind_delay_steps),
        },
        "no_assimilation_wrong_wind": evaluate_forecasts(noa_fcs, truth_by_cutoff, bmask),
        "blackout_pf_raw_wrong_wind": evaluate_forecasts(pf_fcs, truth_by_cutoff, bmask),
    }


def _blend_two_forecasts(
    fc_pf: CheckpointForecast,
    fc_noa: CheckpointForecast,
    alpha_pf: float,
    burnable_mask: np.ndarray,
) -> CheckpointForecast:
    a = float(np.clip(alpha_pf, 0.0, 1.0))
    m_pf = fc_pf.to_dict_maps()
    m_noa = fc_noa.to_dict_maps()
    blended = {k: a * m_pf[k] + (1.0 - a) * m_noa[k] for k in m_pf}
    clean = enforce_forecast_consistency(blended, burnable_mask)
    return CheckpointForecast(
        scenario_id=fc_pf.scenario_id,
        cutoff_step=fc_pf.cutoff_step,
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


def evaluate_loco_blend(
    pf_forecasts: List[CheckpointForecast],
    noa_forecasts: List[CheckpointForecast],
    truth_by_cutoff: Dict[int, Dict[str, np.ndarray]],
    burnable_mask: np.ndarray,
) -> Tuple[List[CheckpointForecast], float, List[Dict[str, Any]]]:
    """Leave-one-checkpoint-out linear blend: alpha * PF + (1 - alpha) * no_assimilation."""
    grid = [round(i * 0.1, 1) for i in range(11)]
    oof_fcs: List[CheckpointForecast] = []
    fold_info: List[Dict[str, Any]] = []
    bmask = np.asarray(burnable_mask, dtype=bool)
    pairs = [
        ("p_burning_now", "burning_now"),
        ("p_affected_now", "affected_now"),
        ("p_new_affected_3", "new_affected_3"),
        ("p_new_affected_6", "new_affected_6"),
    ]

    def _mean_brier(fcs_pf: List[CheckpointForecast], fcs_noa: List[CheckpointForecast], alpha: float) -> float:
        vals = []
        for fp, fn in zip(fcs_pf, fcs_noa):
            bf = _blend_two_forecasts(fp, fn, alpha, bmask)
            bm = bf.to_dict_maps()
            tdict = truth_by_cutoff[fp.cutoff_step]
            for pk, tk in pairs:
                vals.append(brier_score(tdict[tk][bmask], bm[pk][bmask]))
        return float(np.mean(vals))

    for idx in range(len(pf_forecasts)):
        train_pf = [pf_forecasts[j] for j in range(len(pf_forecasts)) if j != idx]
        train_noa = [noa_forecasts[j] for j in range(len(noa_forecasts)) if j != idx]
        best_a = 0.0
        best_b = float("inf")
        for a in grid:
            b = _mean_brier(train_pf, train_noa, a)
            if b < best_b - 1e-12:
                best_b = b
                best_a = a
        oof_fcs.append(_blend_two_forecasts(pf_forecasts[idx], noa_forecasts[idx], best_a, bmask))
        fold_info.append({"held_out_cutoff": int(pf_forecasts[idx].cutoff_step), "chosen_alpha_pf": best_a, "train_mean_brier": round(best_b, 5)})

    # Final alpha fitted across all CAL01 checkpoints
    full_alpha = 0.0
    full_best = float("inf")
    for a in grid:
        b = _mean_brier(pf_forecasts, noa_forecasts, a)
        if b < full_best - 1e-12:
            full_best = b
            full_alpha = a
    return oof_fcs, full_alpha, fold_info


def mean_primary_brier(metrics_dict: Dict[str, Any]) -> float:
    """Average Brier score over the 4 primary CAL01 truth targets."""
    keys = ("p_burning_now", "p_affected_now", "p_new_affected_3", "p_new_affected_6")
    vals = [float(metrics_dict[k]["brier"]) for k in keys if k in metrics_dict]
    return float(np.mean(vals)) if vals else float("inf")


def run_containment_benchmark(
    landscape: Landscape,
    sim_config: Dict[str, Any],
    resources_df: pd.DataFrame,
    raw_weather_df: pd.DataFrame,
    cal_forecasts: List[CheckpointForecast],
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Compare burned area on CAL01-matched simulation: no_intervention vs baseline vs blackout_prob."""
    # Use full-scenario cleaned weather to represent the true evolving wind field during containment evaluation
    cleaned_w, _ = clean_weather_packets(raw_weather_df[raw_weather_df["scenario_id"] == "CAL01"])
    true_wind = estimate_wind_series_at_checkpoint(cleaned_w, "CAL01", cutoff_step=72, total_steps=75)
    fc_map = {fc.cutoff_step: fc for fc in cal_forecasts}

    out = []
    for pol in ("no_intervention", "baseline", "blackout_prob"):
        res = simulate_containment_policy(
            policy=pol,
            landscape=landscape,
            sim_config=sim_config,
            resources_df=resources_df,
            true_wind_series=true_wind,
            forecasts_by_step=fc_map if pol == "blackout_prob" else None,
            steps=72,
            seed=seed,
        )
        out.append(res)
    return out

"""Source reliability estimation (CAL01 only) and anomaly detection.

Detects and logs:
  - duplicate_packet_id (dropped)
  - missing_value / NaN (dropped)
  - sentinel_value (-999, dropped)
  - out_of_range (dropped)
  - stuck_value (consecutive identical non-clipped value, down-weighted)
  - sudden_bias_window (rolling source mean shift or quality_hint drop, down-weighted)
  - lost_coverage (packet rate drops below fraction of baseline, flagged)
  - contradiction (multi-source cell-step spread > 0.5, lower-reliability reading down-weighted)
  - low_quality_hint (smoothly down-weighted)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


@dataclass
class SourceReliability:
    """Empirical reliability parameters for one thermal source fitted on CAL01 only."""

    source_id: str
    n_cal_matched: int
    mean_non_burning: float
    std_non_burning: float
    mean_burning: float
    std_burning: float
    accuracy_at_0_5: float
    fpr_at_0_5: float
    fnr_at_0_5: float
    error_rate: float
    bias: float
    dropout_rate: float
    duplicate_rate: float
    baseline_mean_value: float
    baseline_quality_hint: float
    baseline_rate_per_step: float
    reliability_weight: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def default_source_profiles() -> Dict[str, SourceReliability]:
    """Conservative neutral fallback profiles when CAL01 fit is unavailable."""
    defaults = {}
    for src in ("DRONE_A", "DRONE_B", "SAT_A", "GROUND_A"):
        defaults[src] = SourceReliability(
            source_id=src,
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
            dropout_rate=0.05,
            duplicate_rate=0.02,
            baseline_mean_value=0.20,
            baseline_quality_hint=0.78,
            baseline_rate_per_step=70.0,
            reliability_weight=0.75,
        )
    return defaults


def _raw_valid_thermal_mask(df: pd.DataFrame) -> pd.Series:
    return (
        df["value_norm"].notna()
        & (df["thermal_value"] != -999.0)
        & (df["value_norm"] >= 0.0)
        & (df["value_norm"] <= 1.0)
    )


def fit_source_reliability(
    thermal_df: pd.DataFrame,
    cal_truth_df: pd.DataFrame,
    scenario_id: str = "CAL01",
    baseline_steps_max: int = 18,
) -> Dict[str, SourceReliability]:
    """Estimate per-source reliability statistics strictly from CAL01."""
    cal_raw = thermal_df[thermal_df["scenario_id"] == scenario_id].copy()
    if len(cal_raw) == 0:
        return default_source_profiles()

    cal_dedup = cal_raw.drop_duplicates(subset=["packet_id"], keep="first").copy()
    cal_valid = cal_dedup[_raw_valid_thermal_mask(cal_dedup)].copy()

    # Exact matches against CAL01 truth at checkpoint event_steps
    truth = cal_truth_df[cal_truth_df["scenario_id"] == scenario_id]
    merged = cal_valid.merge(
        truth[["scenario_id", "cutoff_step", "cell_id", "burning_now", "affected_now"]],
        left_on=["scenario_id", "event_step", "cell_id"],
        right_on=["scenario_id", "cutoff_step", "cell_id"],
        how="inner",
    )

    profiles: Dict[str, SourceReliability] = {}
    for src in sorted(cal_raw["source_id"].unique().tolist()):
        sr = cal_raw[cal_raw["source_id"] == src]
        sd = cal_dedup[cal_dedup["source_id"] == src]
        sv = cal_valid[cal_valid["source_id"] == src]
        sm = merged[merged["source_id"] == src]

        dup_rate = float((len(sr) - len(sd)) / max(1, len(sr)))
        dropout_rate = float((len(sd) - len(sv)) / max(1, len(sd)))

        # Early baseline (before major anomaly windows) for sudden-bias & lost-coverage detection
        sv_early = sv[sv["event_step"] <= baseline_steps_max]
        if len(sv_early) < 30:
            sv_early = sv
        base_mean = float(sv_early["value_norm"].mean()) if len(sv_early) else 0.20
        base_q = float(sv_early["quality_hint"].mean()) if len(sv_early) else 0.78
        sd_early = sd[sd["event_step"] < baseline_steps_max]
        base_rate = float(len(sd_early) / max(1, baseline_steps_max))

        if len(sm) >= 10 and (sm["burning_now"] == 1).any() and (sm["burning_now"] == 0).any():
            v0 = sm.loc[sm["burning_now"] == 0, "value_norm"].to_numpy(dtype=np.float64)
            v1 = sm.loc[sm["burning_now"] == 1, "value_norm"].to_numpy(dtype=np.float64)
            yb = sm["burning_now"].to_numpy(dtype=np.int32)
            sv_arr = sm["value_norm"].to_numpy(dtype=np.float64)

            mu0 = float(np.mean(v0))
            std0 = float(max(0.08, np.std(v0)))
            mu1 = float(np.mean(v1))
            std1 = float(max(0.08, np.std(v1)))

            acc = float(np.mean((sv_arr >= 0.5) == yb))
            fpr = float(np.mean(v0 >= 0.5))
            fnr = float(np.mean(v1 < 0.5))
            err = 1.0 - acc
            # Mean residual relative to clean binary target (positive = hot bias)
            bias = float(np.mean(sv_arr - yb))
        else:
            mu0, std0, mu1, std1 = 0.22, 0.22, 0.76, 0.22
            acc, fpr, fnr, err, bias = 0.88, 0.10, 0.10, 0.12, 0.0

        # Smooth reliability weight: higher accuracy & lower dropout/bias -> higher weight
        raw_w = max(0.20, min(1.0, (acc - 0.50) / 0.45 * (1.0 - 0.35 * dropout_rate)))
        profiles[src] = SourceReliability(
            source_id=src,
            n_cal_matched=int(len(sm)),
            mean_non_burning=round(mu0, 4),
            std_non_burning=round(std0, 4),
            mean_burning=round(mu1, 4),
            std_burning=round(std1, 4),
            accuracy_at_0_5=round(acc, 4),
            fpr_at_0_5=round(fpr, 4),
            fnr_at_0_5=round(fnr, 4),
            error_rate=round(err, 4),
            bias=round(bias, 4),
            dropout_rate=round(dropout_rate, 4),
            duplicate_rate=round(dup_rate, 4),
            baseline_mean_value=round(base_mean, 4),
            baseline_quality_hint=round(base_q, 4),
            baseline_rate_per_step=round(base_rate, 3),
            reliability_weight=round(float(raw_w), 4),
        )
    return profiles


def clean_and_score_thermal_packets(
    df: pd.DataFrame,
    source_profiles: Optional[Dict[str, SourceReliability]] = None,
    coverage_drop_ratio: float = 0.72,
    bias_shift_thresh: float = 0.10,
    quality_drop_thresh: float = 0.055,
    contradiction_spread: float = 0.50,
    window_steps: int = 6,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Filter bad thermal packets, detect anomalies, and compute reliability weights.

    Returns:
      - `cleaned`: valid packets with columns `obs_weight`, `anomaly_flags`, `value_norm`
      - `anomaly_log`: rows describing every dropped or down-weighted packet and why
      - `coverage_flags`: per `(source_id, ev_bin)` lost-coverage / sudden-bias summary
    """
    profiles = source_profiles or default_source_profiles()
    if len(df) == 0:
        empty = df.copy()
        empty["obs_weight"] = pd.Series(dtype=float)
        empty["anomaly_flags"] = pd.Series(dtype=str)
        log_cols = ["packet_id", "scenario_id", "source_id", "cell_id", "event_step", "available_step", "action", "reason", "weight_after"]
        cov_cols = ["scenario_id", "source_id", "ev_bin", "packet_count", "expected_count", "mean_value", "mean_quality", "lost_coverage", "sudden_bias"]
        return empty, pd.DataFrame(columns=log_cols), pd.DataFrame(columns=cov_cols)

    work = df.copy().reset_index(drop=True)
    log_records: List[Dict[str, Any]] = []

    def _log_rows(sub: pd.DataFrame, action: str, reason: str, weight_after: float) -> None:
        if len(sub) == 0:
            return
        for row in sub.itertuples(index=False):
            log_records.append(
                {
                    "packet_id": row.packet_id,
                    "scenario_id": row.scenario_id,
                    "source_id": row.source_id,
                    "cell_id": row.cell_id,
                    "event_step": int(row.event_step),
                    "available_step": int(row.available_step),
                    "action": action,
                    "reason": reason,
                    "weight_after": round(float(weight_after), 4),
                }
            )

    # 1. Duplicate packet_id
    dup_mask = work.duplicated(subset=["packet_id"], keep="first")
    _log_rows(work[dup_mask], "dropped", "duplicate_packet_id", 0.0)
    work = work[~dup_mask].copy()

    # 2. Sentinel (-999)
    sent_mask = work["thermal_value"] == -999.0
    _log_rows(work[sent_mask], "dropped", "sentinel_value_-999", 0.0)
    work = work[~sent_mask].copy()

    # 3. Missing value (NaN)
    miss_mask = work["value_norm"].isna()
    _log_rows(work[miss_mask], "dropped", "missing_value", 0.0)
    work = work[~miss_mask].copy()

    # 4. Out-of-range (<0 or >1 after unit normalization)
    oor_mask = (work["value_norm"] < 0.0) | (work["value_norm"] > 1.0)
    _log_rows(work[oor_mask], "dropped", "out_of_range", 0.0)
    work = work[~oor_mask].copy()

    if len(work) == 0:
        empty = work.copy()
        empty["obs_weight"] = pd.Series(dtype=float)
        empty["anomaly_flags"] = pd.Series(dtype=str)
        return empty, pd.DataFrame(log_records), pd.DataFrame()

    # Sort physically by (scenario, source, cell, event_step)
    work = work.sort_values(["scenario_id", "source_id", "cell_id", "event_step", "available_step"], kind="mergesort").reset_index(drop=True)

    # Initialize base weight from CAL01 source reliability * quality_hint factor
    base_w = work["source_id"].map(lambda s: profiles.get(s, default_source_profiles()["DRONE_A"]).reliability_weight).to_numpy(dtype=np.float64)
    q_hint = np.clip(work["quality_hint"].fillna(0.5).to_numpy(dtype=np.float64), 0.05, 1.0)
    q_factor = 0.35 + 0.65 * q_hint
    weights = base_w * q_factor
    flags: List[List[str]] = [[] for _ in range(len(work))]

    low_q_mask = q_hint < 0.45
    for i in np.where(low_q_mask)[0]:
        flags[i].append("low_quality_hint")

    # 5. Stuck value detector: consecutive identical non-clipped value on same (scenario, source, cell)
    prev_val = work.groupby(["scenario_id", "source_id", "cell_id"])["value_norm"].shift(1)
    stuck_mask = (
        (work["value_norm"] == prev_val)
        & (work["value_norm"] > 0.0)
        & (work["value_norm"] < 1.0)
    ).to_numpy()
    for i in np.where(stuck_mask)[0]:
        weights[i] *= 0.25
        flags[i].append("stuck_value")

    # 6. Rolling window lost-coverage & sudden-bias detector (causal wrt packets passed in!)
    work["ev_bin"] = (work["event_step"] // window_steps) * window_steps
    cov_rows: List[Dict[str, Any]] = []
    bad_bias_bins: Dict[Tuple[str, str, int], float] = {}
    max_ev = int(work["event_step"].max())

    for (sid, src, ev_bin), grp in work.groupby(["scenario_id", "source_id", "ev_bin"], sort=True):
        prof = profiles.get(src, default_source_profiles()["DRONE_A"])
        # Actual span of steps in this bin (last bin may be partial)
        span = min(window_steps, max(1, max_ev - int(ev_bin) + 1))
        expected = prof.baseline_rate_per_step * span * (1.0 - prof.dropout_rate)
        cnt = int(len(grp))
        mean_v = float(grp["value_norm"].mean())
        mean_q = float(grp["quality_hint"].mean())
        lost_cov = bool(expected >= 20.0 and cnt < coverage_drop_ratio * expected)

        # Sudden bias: quality_hint drops sharply vs baseline AND/OR mean shifts sharply
        q_drop = prof.baseline_quality_hint - mean_q
        v_shift = mean_v - prof.baseline_mean_value
        # Note: fire grows over time so positive shift alone can be physical; pair with q_drop or very large jump
        sudden_bias = bool(
            (q_drop >= quality_drop_thresh and abs(v_shift) >= 0.03)
            or (abs(v_shift) >= bias_shift_thresh * 2.0 and q_drop >= 0.03)
            or (q_drop >= quality_drop_thresh * 1.6)
        )
        if sudden_bias:
            # Stronger down-weight when quality_hint drops more steeply
            penalty = float(np.clip(1.0 - 4.5 * max(0.0, q_drop), 0.20, 0.65))
            bad_bias_bins[(sid, src, int(ev_bin))] = penalty

        cov_rows.append(
            {
                "scenario_id": sid,
                "source_id": src,
                "ev_bin": int(ev_bin),
                "packet_count": cnt,
                "expected_count": round(float(expected), 1),
                "mean_value": round(mean_v, 4),
                "mean_quality": round(mean_q, 4),
                "lost_coverage": lost_cov,
                "sudden_bias": sudden_bias,
            }
        )

    if bad_bias_bins:
        bin_keys = list(zip(work["scenario_id"].tolist(), work["source_id"].tolist(), work["ev_bin"].tolist()))
        for i, k in enumerate(bin_keys):
            if k in bad_bias_bins:
                weights[i] *= bad_bias_bins[k]
                flags[i].append("sudden_bias_window")

    # 7. Contradiction detector: same (scenario_id, event_step, cell_id) spread > contradiction_spread
    grp_spread = work.groupby(["scenario_id", "event_step", "cell_id"])["value_norm"].transform(lambda s: s.max() - s.min())
    grp_cnt = work.groupby(["scenario_id", "event_step", "cell_id"])["value_norm"].transform("size")
    contra_mask = ((grp_cnt >= 2) & (grp_spread > contradiction_spread)).to_numpy()
    if contra_mask.any():
        grp_med = work.groupby(["scenario_id", "event_step", "cell_id"])["value_norm"].transform("median").to_numpy()
        vals = work["value_norm"].to_numpy()
        for i in np.where(contra_mask)[0]:
            dist_med = abs(vals[i] - grp_med[i])
            # Down-weight conflicting observations, harder on outlier away from median / lower reliability
            weights[i] *= 0.30 if dist_med > 0.25 else 0.55
            flags[i].append("contradiction")

    work["obs_weight"] = np.clip(weights, 0.05, 1.0)
    work["anomaly_flags"] = [";".join(f) for f in flags]

    # Log down-weighted packets (limit logging to genuinely flagged rows so log stays compact & actionable)
    flagged_idx = [i for i, f in enumerate(flags) if f]
    if flagged_idx:
        f_df = work.iloc[flagged_idx]
        for row in f_df.itertuples(index=False):
            log_records.append(
                {
                    "packet_id": row.packet_id,
                    "scenario_id": row.scenario_id,
                    "source_id": row.source_id,
                    "cell_id": row.cell_id,
                    "event_step": int(row.event_step),
                    "available_step": int(row.available_step),
                    "action": "down_weighted",
                    "reason": row.anomaly_flags,
                    "weight_after": round(float(row.obs_weight), 4),
                }
            )

    cleaned = work.drop(columns=["ev_bin"]).sort_values(
        ["scenario_id", "event_step", "available_step", "packet_id"], kind="mergesort"
    ).reset_index(drop=True)
    return cleaned, pd.DataFrame(log_records), pd.DataFrame(cov_rows)


def clean_weather_packets(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Deduplicate weather packets and null out sentinel/out-of-range fields with anomaly log."""
    log_records: List[Dict[str, Any]] = []
    if len(df) == 0:
        return df.copy(), pd.DataFrame(columns=["packet_id", "scenario_id", "station_id", "event_step", "action", "reason"])

    work = df.copy().reset_index(drop=True)
    dup_mask = work.duplicated(subset=["packet_id"], keep="first")
    for row in work[dup_mask].itertuples(index=False):
        log_records.append(
            {
                "packet_id": row.packet_id,
                "scenario_id": row.scenario_id,
                "station_id": row.station_id,
                "event_step": int(row.event_step),
                "action": "dropped",
                "reason": "duplicate_packet_id",
            }
        )
    work = work[~dup_mask].copy()

    # Check bounds for each weather field
    ws_raw = work["wind_speed"].astype(float)
    ws_mps = work["wind_speed_mps"].astype(float)
    bad_ws = ws_mps.isna() | (ws_raw == -999.0) | (ws_mps < 0.0) | (ws_mps > 40.0)
    work.loc[bad_ws, "wind_speed_mps"] = np.nan

    wd = work["wind_from_deg"].astype(float)
    bad_wd = wd.isna() | (wd == -999.0) | (wd < 0.0) | (wd > 360.0)
    work["wind_from_deg_clean"] = wd.mask(bad_wd, np.nan)

    tc = work["temp_c"].astype(float)
    bad_tc = tc.isna() | (tc == -999.0) | (tc < -10.0) | (tc > 60.0)
    work["temp_c_clean"] = tc.mask(bad_tc, np.nan)

    rh = work["humidity_pct"].astype(float)
    bad_rh = rh.isna() | (rh == -999.0) | (rh < 0.0) | (rh > 100.0)
    work["humidity_pct_clean"] = rh.mask(bad_rh, np.nan)

    for col_name, mask in [
        ("wind_speed", bad_ws),
        ("wind_from_deg", bad_wd),
        ("temp_c", bad_tc),
        ("humidity_pct", bad_rh),
    ]:
        if mask.any():
            for row in work[mask].itertuples(index=False):
                log_records.append(
                    {
                        "packet_id": row.packet_id,
                        "scenario_id": row.scenario_id,
                        "station_id": row.station_id,
                        "event_step": int(row.event_step),
                        "action": "field_nulled",
                        "reason": f"invalid_{col_name}",
                    }
                )

    # Collapse distinct packet_ids reporting identical (scenario, station, event_step) by taking median per field
    agg_cols = {
        "packet_id": "first",
        "available_step": "min",
        "x_m": "first",
        "y_m": "first",
        "wind_speed_mps": "median",
        "wind_from_deg_clean": "median",
        "temp_c_clean": "median",
        "humidity_pct_clean": "median",
    }
    collapsed = (
        work.groupby(["scenario_id", "station_id", "event_step"], as_index=False)
        .agg(agg_cols)
        .sort_values(["scenario_id", "event_step", "available_step", "packet_id"], kind="mergesort")
        .reset_index(drop=True)
    )
    collapsed["wind_from_deg"] = collapsed["wind_from_deg_clean"]
    collapsed["temp_c"] = collapsed["temp_c_clean"]
    collapsed["humidity_pct"] = collapsed["humidity_pct_clean"]
    return collapsed, pd.DataFrame(log_records)

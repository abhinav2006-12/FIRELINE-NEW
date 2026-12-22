"""Causal packet loader for the Blackout mission.

CRITICAL INVARIANT:
  At checkpoint step `T`, ONLY packets with `available_step <= T` may be returned.
  `event_step` is the physical measurement time and is NEVER used for the cutoff.
  Late-arriving packets (`event_step < available_step <= T`) are returned at step `T`
  and placed at their `event_step` on the simulation timeline.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .data import DEFAULT_DATA_DIR, wind_from_to_dir


def normalize_thermal_value(value: float, unit: str) -> float:
    """Normalize thermal reading from 'fraction' [0,1] or 'pct' [0,100] to fraction."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return float("nan")
    u = str(unit).strip().lower()
    if u == "pct":
        return float(value) / 100.0
    if u == "fraction":
        return float(value)
    return float("nan")


def normalize_wind_speed(value: float, unit: str) -> float:
    """Normalize wind speed from 'm/s' or 'km/h' to m/s."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return float("nan")
    u = str(unit).strip().lower()
    if u == "km/h":
        return float(value) / 3.6
    if u == "m/s":
        return float(value)
    return float("nan")


def load_thermal_packets(path: Optional[str | Path] = None) -> pd.DataFrame:
    """Load raw thermal packets and add normalized value column (no filtering/dropping)."""
    p = Path(path) if path is not None else DEFAULT_DATA_DIR / "thermal_packets.csv"
    df = pd.read_csv(p)
    unit_lower = df["thermal_unit"].astype(str).str.strip().str.lower()
    val = df["thermal_value"].astype(float)
    df["value_norm"] = np.where(
        val == -999.0,
        np.nan,
        np.where(unit_lower == "pct", val / 100.0, np.where(unit_lower == "fraction", val, np.nan)),
    )
    df["is_late"] = df["available_step"] > df["event_step"]
    df["delay_steps"] = df["available_step"] - df["event_step"]
    return df


def load_weather_packets(path: Optional[str | Path] = None) -> pd.DataFrame:
    """Load raw weather packets and add normalized wind_speed_mps (no filtering/dropping)."""
    p = Path(path) if path is not None else DEFAULT_DATA_DIR / "weather_packets.csv"
    df = pd.read_csv(p)
    unit_lower = df["speed_unit"].astype(str).str.strip().str.lower()
    ws = df["wind_speed"].astype(float)
    df["wind_speed_mps"] = np.where(
        ws == -999.0,
        np.nan,
        np.where(unit_lower == "km/h", ws / 3.6, np.where(unit_lower == "m/s", ws, np.nan)),
    )
    df["is_late"] = df["available_step"] > df["event_step"]
    df["delay_steps"] = df["available_step"] - df["event_step"]
    return df


def get_packets_at_checkpoint(
    df: pd.DataFrame,
    scenario_id: str,
    cutoff_step: int,
    allowed_sources: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Return ONLY packets for `scenario_id` with `available_step <= cutoff_step`.

    Never filters on `event_step`. Late-arriving packets remain indexed by `event_step`.
    """
    t = int(cutoff_step)
    mask = (df["scenario_id"] == scenario_id) & (df["available_step"] <= t)
    if allowed_sources is not None and "source_id" in df.columns:
        mask &= df["source_id"].isin(list(allowed_sources))
    out = df.loc[mask].copy()
    if len(out):
        # Place packets in physical timeline order (event_step), deterministic tie-break
        sort_cols = [c for c in ("event_step", "available_step", "packet_id") if c in out.columns]
        out = out.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)
    return out


def get_newly_arrived_packets(
    df: pd.DataFrame,
    scenario_id: str,
    prev_cutoff_step: int,
    cutoff_step: int,
    allowed_sources: Optional[Sequence[str]] = None,
) -> Tuple[pd.DataFrame, Optional[int]]:
    """Return packets arriving in `(prev_cutoff_step, cutoff_step]` and earliest late `event_step`.

    Returns `(new_packets_df, earliest_late_event_step)` where `earliest_late_event_step`
    is the minimum `event_step` among packets with `event_step <= prev_cutoff_step` (or None).
    """
    t0 = int(prev_cutoff_step)
    t1 = int(cutoff_step)
    mask = (
        (df["scenario_id"] == scenario_id)
        & (df["available_step"] > t0)
        & (df["available_step"] <= t1)
    )
    if allowed_sources is not None and "source_id" in df.columns:
        mask &= df["source_id"].isin(list(allowed_sources))
    out = df.loc[mask].copy()
    if len(out) == 0:
        return out, None
    late_mask = out["event_step"] <= t0
    earliest_late = int(out.loc[late_mask, "event_step"].min()) if bool(late_mask.any()) else None
    out = out.sort_values(["event_step", "available_step", "packet_id"], kind="mergesort").reset_index(drop=True)
    return out, earliest_late


def group_by_event_step(df: pd.DataFrame) -> Dict[int, pd.DataFrame]:
    """Group packets by physical `event_step` so late arrivals land at their measurement time."""
    if len(df) == 0:
        return {}
    return {int(step): grp.reset_index(drop=True) for step, grp in df.groupby("event_step", sort=True)}


def _circular_mean_deg(angles_deg: np.ndarray, weights: Optional[np.ndarray] = None) -> float:
    rad = np.deg2rad(angles_deg)
    if weights is None:
        s = float(np.mean(np.sin(rad)))
        c = float(np.mean(np.cos(rad)))
    else:
        w = np.asarray(weights, dtype=np.float64)
        ws = max(1e-12, float(np.sum(w)))
        s = float(np.sum(w * np.sin(rad)) / ws)
        c = float(np.sum(w * np.cos(rad)) / ws)
    if abs(s) < 1e-12 and abs(c) < 1e-12:
        return float(angles_deg[-1] % 360.0)
    return float((math.degrees(math.atan2(s, c)) + 360.0) % 360.0)


def estimate_wind_series_at_checkpoint(
    cleaned_weather_df: pd.DataFrame,
    scenario_id: str,
    cutoff_step: int,
    total_steps: int = 73,
    fallback_speed_mps: float = 6.5,
    fallback_from_deg: float = 70.0,
    fallback_temp_c: float = 24.0,
    fallback_humidity_pct: float = 45.0,
    smooth_window: int = 3,
) -> List[Dict[str, float]]:
    """Build causal per-step weather series strictly from packets with `available_step <= cutoff_step`.

    Returns list of length `total_steps`, each dict containing:
      - `wind_speed_mps`
      - `wind_from_deg`
      - `wind_dir_deg` (direction wind blows TO, Fireline convention)
      - `temp_c`
      - `humidity_pct`
      - `obs_count`
      - `is_forecast` (True when step > last observed event_step)
    """
    avail = get_packets_at_checkpoint(cleaned_weather_df, scenario_id, cutoff_step)

    speed_obs: Dict[int, float] = {}
    dir_obs: Dict[int, float] = {}
    temp_obs: Dict[int, float] = {}
    rh_obs: Dict[int, float] = {}
    counts: Dict[int, int] = {}

    if len(avail):
        for ev, grp in avail.groupby("event_step", sort=True):
            s = int(ev)
            counts[s] = int(len(grp))
            ws = grp["wind_speed_mps"].dropna().to_numpy(dtype=np.float64)
            if len(ws):
                speed_obs[s] = float(np.median(ws))
            wd = grp["wind_from_deg_clean"].dropna().to_numpy(dtype=np.float64) if "wind_from_deg_clean" in grp.columns else grp["wind_from_deg"].dropna().to_numpy(dtype=np.float64)
            if len(wd):
                dir_obs[s] = _circular_mean_deg(wd)
            tc = grp["temp_c_clean"].dropna().to_numpy(dtype=np.float64) if "temp_c_clean" in grp.columns else grp["temp_c"].dropna().to_numpy(dtype=np.float64)
            if len(tc):
                temp_obs[s] = float(np.median(tc))
            rh = grp["humidity_pct_clean"].dropna().to_numpy(dtype=np.float64) if "humidity_pct_clean" in grp.columns else grp["humidity_pct"].dropna().to_numpy(dtype=np.float64)
            if len(rh):
                rh_obs[s] = float(np.median(rh))

    last_obs_step = max(counts.keys()) if counts else -1

    # Step-wise fill using nearest past/available observation (causal linear interpolation inside [0..last_obs])
    ws_arr = np.full(total_steps, np.nan, dtype=np.float64)
    wd_arr = np.full(total_steps, np.nan, dtype=np.float64)
    tc_arr = np.full(total_steps, np.nan, dtype=np.float64)
    rh_arr = np.full(total_steps, np.nan, dtype=np.float64)

    for s in range(total_steps):
        if s in speed_obs:
            ws_arr[s] = speed_obs[s]
        if s in dir_obs:
            wd_arr[s] = dir_obs[s]
        if s in temp_obs:
            tc_arr[s] = temp_obs[s]
        if s in rh_obs:
            rh_arr[s] = rh_obs[s]

    def _interp_fill(arr: np.ndarray, fallback: float, circular: bool = False) -> np.ndarray:
        valid = np.where(~np.isnan(arr))[0]
        if len(valid) == 0:
            return np.full(len(arr), fallback, dtype=np.float64)
        idx = np.arange(len(arr), dtype=np.float64)
        if not circular:
            return np.interp(idx, valid.astype(np.float64), arr[valid])
        rad = np.deg2rad(arr[valid])
        s_i = np.interp(idx, valid.astype(np.float64), np.sin(rad))
        c_i = np.interp(idx, valid.astype(np.float64), np.cos(rad))
        return (np.rad2deg(np.arctan2(s_i, c_i)) + 360.0) % 360.0

    ws_f = _interp_fill(ws_arr, fallback_speed_mps, circular=False)
    wd_f = _interp_fill(wd_arr, fallback_from_deg, circular=True)
    tc_f = _interp_fill(tc_arr, fallback_temp_c, circular=False)
    rh_f = _interp_fill(rh_arr, fallback_humidity_pct, circular=False)

    # Light causal smoothing (backward window of `smooth_window` steps)
    out: List[Dict[str, float]] = []
    half = max(1, int(smooth_window))
    for s in range(total_steps):
        lo = max(0, s - half + 1)
        ws_s = float(np.mean(ws_f[lo : s + 1]))
        wd_s = _circular_mean_deg(wd_f[lo : s + 1])
        tc_s = float(np.mean(tc_f[lo : s + 1]))
        rh_s = float(np.mean(rh_f[lo : s + 1]))
        out.append(
            {
                "step": s,
                "wind_speed_mps": round(ws_s, 4),
                "wind_from_deg": round(wd_s, 3),
                "wind_dir_deg": round(wind_from_to_dir(wd_s), 3),
                "temp_c": round(tc_s, 3),
                "humidity_pct": round(rh_s, 3),
                "obs_count": float(counts.get(s, 0)),
                "is_forecast": float(s > last_obs_step or s > cutoff_step),
            }
        )
    return out

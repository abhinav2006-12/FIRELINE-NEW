"""Data loading, coordinate mapping, and Blackout landscape builder (offline).

All paths default to repository-relative paths under `data/blackout/`.
Coordinate convention reconciliation:
  - Blackout CSVs store cell_id = C{iy*64 + ix:04d} where x_m = ix*100 (East)
    and y_m = iy*100 (North).
  - Existing Fireline Landscape stores row r increasing South, col c increasing East.
  - Therefore: r = 63 - iy, c = ix (and iy = 63 - r, ix = c).
  - Wind direction in Blackout CSVs is `wind_from_deg` (direction FROM).
    Converting to Fireline's `wind_dir_deg` (direction TO): (wind_from_deg + 180) % 360.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from fireline.preprocess import Landscape, load_config

GRID_SIZE: int = 64
CELL_SIZE_M: float = 100.0
DEFAULT_DATA_DIR: Path = Path("data/blackout")

LAND_COVER_TO_FUEL: Dict[str, int] = {
    "rock": 0,
    "grass": 1,
    "shrub": 2,
    "forest": 3,
}

# Burn duration (10-min steps) per fuel class calibrated on CAL01
DEFAULT_BURN_DURATION: Dict[int, int] = {
    0: 0,
    1: 3,
    2: 5,
    3: 6,
}

# Spread coefficients calibrated on CAL01 (fixed before touching BLIND01/BLIND02)
DEFAULT_CAL01_SPREAD_PARAMS: Dict[str, float] = {
    "p_base_scale": 0.58,
    "wind_speed_coeff": 0.10,
    "slope_coeff": 1.80,
    "moisture_coeff": 2.80,
}


def cell_id_to_rc(cell_id: str, rows: int = GRID_SIZE, cols: int = GRID_SIZE) -> Tuple[int, int]:
    """Convert Blackout cell_id ('C0000'..'C4095') to Fireline (row, col)."""
    idx = int(str(cell_id).strip()[1:])
    iy, ix = divmod(idx, cols)
    return (rows - 1 - iy, ix)


def rc_to_cell_id(row: int, col: int, rows: int = GRID_SIZE, cols: int = GRID_SIZE) -> str:
    """Convert Fireline (row, col) to Blackout cell_id ('C0000'..'C4095')."""
    iy = rows - 1 - int(row)
    return f"C{iy * cols + int(col):04d}"


def wind_from_to_dir(wind_from_deg: float) -> float:
    """Convert meteorological wind_from_deg (FROM) to compass wind_dir_deg (TO)."""
    return float((float(wind_from_deg) + 180.0) % 360.0)


def load_checkpoints(data_dir: str | Path = DEFAULT_DATA_DIR) -> pd.DataFrame:
    return pd.read_csv(Path(data_dir) / "checkpoints.csv")


def load_scenario_catalog(data_dir: str | Path = DEFAULT_DATA_DIR) -> pd.DataFrame:
    return pd.read_csv(Path(data_dir) / "scenario_catalog.csv")


def load_sensor_sources(data_dir: str | Path = DEFAULT_DATA_DIR) -> pd.DataFrame:
    return pd.read_csv(Path(data_dir) / "sensor_sources.csv")


def load_calibration_truth(data_dir: str | Path = DEFAULT_DATA_DIR) -> pd.DataFrame:
    return pd.read_csv(Path(data_dir) / "calibration_truth.csv")


def load_resources(data_dir: str | Path = DEFAULT_DATA_DIR) -> pd.DataFrame:
    return pd.read_csv(Path(data_dir) / "core_reference" / "resources.csv")


def load_historical_transitions(data_dir: str | Path = DEFAULT_DATA_DIR) -> pd.DataFrame:
    df = pd.read_csv(Path(data_dir) / "core_reference" / "historical_transitions.csv")
    return df.drop_duplicates().reset_index(drop=True)


def fit_spread_physics_from_history(
    hist_df: Optional[pd.DataFrame] = None,
    data_dir: str | Path = DEFAULT_DATA_DIR,
) -> Dict[str, float]:
    """Fit spread coefficients from core_reference/historical_transitions.csv (offline).

    Uses pure NumPy Newton-Raphson logistic regression to estimate physical sensitivities
    for fuel_density, moisture, slope (rise/run), and wind alignment.
    """
    if hist_df is None:
        hist_df = load_historical_transitions(data_dir)
    df = hist_df.dropna(subset=["fuel_density", "moisture", "slope_deg", "wind_toward_target_ms", "distance_m", "ignited_next_step"])
    slope_ror = np.clip(np.tan(np.deg2rad(df["slope_deg"].to_numpy(dtype=np.float64))), -1.0, 1.0)
    dist_cells = df["distance_m"].to_numpy(dtype=np.float64) / CELL_SIZE_M
    X = np.column_stack([
        np.ones(len(df)),
        df["fuel_density"].to_numpy(dtype=np.float64),
        df["moisture"].to_numpy(dtype=np.float64),
        slope_ror,
        df["wind_toward_target_ms"].to_numpy(dtype=np.float64),
        dist_cells,
    ])
    y = df["ignited_next_step"].to_numpy(dtype=np.float64)
    w = np.zeros(X.shape[1], dtype=np.float64)
    for _ in range(14):
        z = np.clip(X @ w, -20.0, 20.0)
        p = 1.0 / (1.0 + np.exp(-z))
        grad = X.T @ (p - y)
        H = (X.T * (p * (1.0 - p))) @ X + 1e-6 * np.eye(X.shape[1])
        step = np.linalg.solve(H, grad)
        w -= step
        if float(np.max(np.abs(step))) < 1e-7:
            break

    # Map logistic slopes into positive Fireline CA multiplicative coefficients
    return {
        "intercept": round(float(w[0]), 5),
        "fuel_logit_coef": round(float(w[1]), 5),
        "moisture_coeff": round(float(max(0.5, -w[2])), 5),
        "slope_coeff": round(float(np.clip(w[3], 0.5, 4.5)), 5),
        "wind_speed_coeff": round(float(np.clip(w[4], 0.04, 0.30)), 5),
        "dist_logit_coef": round(float(w[5]), 5),
        "n_samples": int(len(df)),
    }


@dataclass
class TerrainQualitySummary:
    raw_rows: int
    unique_cells: int
    duplicates_removed: int
    elevation_ft_converted: int
    fuel_density_sentinel_imputed: int
    fuel_moisture_null_imputed: int


def load_blackout_landscape(
    data_dir: str | Path = DEFAULT_DATA_DIR,
    ignition_cell: str = "C2015",
    seed: int = 42,
    burn_duration_override: Optional[Dict[int, int]] = None,
    p_base_scale: float = 0.58,
    fuel_density_floor: float = 0.05,
) -> Tuple[Landscape, TerrainQualitySummary]:
    """Load and clean `core_reference/terrain.csv` into a Fireline `Landscape`."""
    dpath = Path(data_dir)
    raw = pd.read_csv(dpath / "core_reference" / "terrain.csv")
    raw_rows = len(raw)
    df = raw.drop_duplicates(subset=["cell_id"]).copy()
    dups_removed = raw_rows - len(df)

    # Normalize elevation unit (ft -> m)
    is_ft = df["elevation_unit"].astype(str).str.lower() == "ft"
    ft_count = int(is_ft.sum())
    df["elev_m"] = np.where(is_ft, df["elevation"] * 0.3048, df["elevation"])

    # Clean sentinel fuel_density (-999) and missing fuel_moisture (NaN)
    bad_fd = (df["fuel_density"] == -999) | (df["fuel_density"] < 0.0) | (df["fuel_density"] > 1.0) | df["fuel_density"].isna()
    fd_imputed = int(bad_fd.sum())
    df.loc[bad_fd, "fuel_density"] = np.nan

    bad_fm = df["fuel_moisture"].isna() | (df["fuel_moisture"] < 0.0) | (df["fuel_moisture"] > 1.0)
    fm_imputed = int(bad_fm.sum())
    df.loc[bad_fm, "fuel_moisture"] = np.nan

    # Impute by land_cover median, then global median
    for col in ("fuel_density", "fuel_moisture"):
        lc_med = df.groupby("land_cover")[col].transform("median")
        df[col] = df[col].fillna(lc_med).fillna(float(df[col].median()))

    elevation_m = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float64)
    fuel = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.int32)
    fuel_density = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float64)
    moisture = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float64)

    for row in df.itertuples(index=False):
        r, c = cell_id_to_rc(row.cell_id)
        elevation_m[r, c] = float(row.elev_m)
        fcode = LAND_COVER_TO_FUEL.get(str(row.land_cover).strip().lower(), 0)
        fuel[r, c] = fcode
        fuel_density[r, c] = float(np.clip(row.fuel_density, 0.0, 1.0))
        moisture[r, c] = float(np.clip(row.fuel_moisture, 0.02, 0.98))

    # Gradient (rise/run along +row = South and +col = East) matching fireline.preprocess
    slope_r, slope_c = np.gradient(elevation_m, CELL_SIZE_M, CELL_SIZE_M)
    slope_mag = np.hypot(slope_r, slope_c)

    # Map fuel_density -> p_base_map (0 on rock/non-burnable)
    p_base_map = np.where(
        fuel == 0,
        0.0,
        np.clip(p_base_scale * np.maximum(fuel_density, fuel_density_floor), 0.01, 0.95),
    ).astype(np.float64)

    dur_map_cfg = burn_duration_override or DEFAULT_BURN_DURATION
    burn_duration_map = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.int32)
    for k, v in dur_map_cfg.items():
        burn_duration_map[fuel == int(k)] = int(v)

    # No separate asset-value file is provided in the Blackout zip:
    # use normalized fuel_density (burnable cells) as proxy risk/value weight, documented in README.
    asset_value = np.where(fuel == 0, 0.0, np.clip(fuel_density, 0.0, 1.0)).astype(np.float64)

    # Unit spawns from resources.csv
    res_df = load_resources(data_dir)
    unit_spawns: List[Tuple[int, int]] = [cell_id_to_rc(cid) for cid in res_df["start_cell"].tolist()]
    ig_rc = cell_id_to_rc(ignition_cell)

    landscape = Landscape(
        elevation_m=elevation_m,
        slope_r=slope_r,
        slope_c=slope_c,
        slope_mag=slope_mag,
        fuel=fuel,
        p_base_map=p_base_map,
        burn_duration_map=burn_duration_map,
        moisture=moisture,
        asset_value=asset_value,
        ignition_cells=[ig_rc],
        unit_spawns=unit_spawns,
        cell_size_m=CELL_SIZE_M,
        seed=int(seed),
    )

    summary = TerrainQualitySummary(
        raw_rows=raw_rows,
        unique_cells=int(len(df)),
        duplicates_removed=dups_removed,
        elevation_ft_converted=ft_count,
        fuel_density_sentinel_imputed=fd_imputed,
        fuel_moisture_null_imputed=fm_imputed,
    )
    return landscape, summary


def truth_grid_at_cutoff(
    cal_truth_df: pd.DataFrame,
    cutoff_step: int,
    scenario_id: str = "CAL01",
) -> Dict[str, np.ndarray]:
    """Convert calibration_truth.csv rows for a single cutoff into 64x64 arrays."""
    sub = cal_truth_df[
        (cal_truth_df["scenario_id"] == scenario_id) & (cal_truth_df["cutoff_step"] == int(cutoff_step))
    ]
    out: Dict[str, np.ndarray] = {}
    cols = ["burning_now", "affected_now", "new_affected_3", "new_affected_6", "burnable"]
    for col in cols:
        arr = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.int32)
        for cid, val in zip(sub["cell_id"].tolist(), sub[col].to_numpy(dtype=np.int32)):
            r, c = cell_id_to_rc(cid)
            arr[r, c] = int(val)
        out[col] = arr
    # Derived cumulative affected targets at +3 and +6 steps
    out["affected_3"] = np.clip(out["affected_now"] + out["new_affected_3"], 0, 1).astype(np.int32)
    out["affected_6"] = np.clip(out["affected_now"] + out["new_affected_6"], 0, 1).astype(np.int32)
    return out


def build_blackout_sim_config(
    spread_params: Optional[Dict[str, float]] = None,
    max_steps: int = 73,
    base_seed: int = 42,
) -> Dict[str, Any]:
    """Build an isolated config dict compatible with fireline.simulator.FireSimulator."""
    cfg = load_config()
    cfg["grid"]["max_steps"] = int(max_steps)
    cfg["rng"]["base_seed"] = int(base_seed)
    if spread_params:
        for k in ("wind_speed_coeff", "slope_coeff", "moisture_coeff"):
            if k in spread_params:
                cfg["spread"][k] = float(spread_params[k])
    cfg["spread"]["min_prob"] = 0.0
    cfg["spread"]["max_prob"] = 1.0
    return cfg

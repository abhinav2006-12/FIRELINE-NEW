"""Offline configuration loading and landscape preprocessing for Fireline.

Generates reproducible 64x64 (100 m cell, 1 ha/cell) terrain, fuel, moisture,
asset-value, ignition, and unit-spawn layers purely offline from config.yaml.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml
from scipy.ndimage import distance_transform_edt, gaussian_filter

# Cell states (integer codes shared across simulator, agents, risk_model, optimizer, app)
UNBURNED: int = 0
BURNING: int = 1
BURNED: int = 2
SUPPRESSED: int = 3
NON_BURNABLE: int = 4

STATE_NAMES: Dict[int, str] = {
    UNBURNED: "Unburned",
    BURNING: "Burning",
    BURNED: "Burned",
    SUPPRESSED: "Suppressed",
    NON_BURNABLE: "Non-burnable",
}

DEFAULT_CONFIG_PATH: Path = Path(__file__).resolve().parent.parent / "config.yaml"


def load_config(config_path: Optional[str | Path] = None) -> Dict[str, Any]:
    """Load the single YAML configuration file."""
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"Invalid configuration format in {path}")
    required_sections = [
        "grid",
        "rng",
        "fuel",
        "spread",
        "landscape",
        "weather",
        "ignition",
        "units",
        "optimizer",
        "risk_model",
        "evaluation",
    ]
    missing = [s for s in required_sections if s not in cfg]
    if missing:
        raise ValueError(f"Missing required config sections: {missing}")
    return cfg


def clone_config(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Return a deep copy of config dict for safe runtime overrides."""
    return copy.deepcopy(cfg)


def project_root() -> Path:
    """Return the repository root directory containing config.yaml."""
    return DEFAULT_CONFIG_PATH.parent


def wind_vector(wind_dir_deg: float) -> Tuple[float, float]:
    """Convert compass bearing wind blows TO (deg) into unit (dr, dc) vector.

    Grid convention: row increases South (+dr), col increases East (+dc).
      0 deg -> North (-1, 0)
     90 deg -> East  (0, +1)
    180 deg -> South (+1, 0)
    270 deg -> West  (0, -1)
    """
    rad = math.radians(wind_dir_deg)
    return (-math.cos(rad), math.sin(rad))


def _fuel_lookup_array(mapping: Dict[Any, float | int], max_code: int, dtype: Any) -> np.ndarray:
    arr = np.zeros(max_code + 1, dtype=dtype)
    for k, v in mapping.items():
        idx = int(k)
        if 0 <= idx <= max_code:
            arr[idx] = v
    return arr


@dataclass
class Landscape:
    """Preprocessed static spatial inputs for a Fireline scenario."""

    elevation_m: np.ndarray        # (H, W) float64, meters
    slope_r: np.ndarray            # (H, W) float64, rise/run along row (+South)
    slope_c: np.ndarray            # (H, W) float64, rise/run along col (+East)
    slope_mag: np.ndarray          # (H, W) float64, magnitude of gradient
    fuel: np.ndarray               # (H, W) int32, fuel class code
    p_base_map: np.ndarray         # (H, W) float64, p_base(fuel) per cell
    burn_duration_map: np.ndarray  # (H, W) int32, burn duration (steps) per cell
    moisture: np.ndarray           # (H, W) float64, fuel moisture in [0, 1]
    asset_value: np.ndarray        # (H, W) float64, high-value asset score in [0, 1]
    ignition_cells: List[Tuple[int, int]]
    unit_spawns: List[Tuple[int, int]]
    cell_size_m: float
    seed: int

    @property
    def shape(self) -> Tuple[int, int]:
        return int(self.fuel.shape[0]), int(self.fuel.shape[1])

    @property
    def burnable_count(self) -> int:
        return int(np.sum(self.fuel != 0))


def _generate_elevation(
    rows: int, cols: int, cfg_land: Dict[str, Any], rng: np.random.Generator
) -> np.ndarray:
    sigma = float(cfg_land["elevation_sigma"])
    e_min = float(cfg_land["elevation_min_m"])
    e_max = float(cfg_land["elevation_max_m"])

    coarse = gaussian_filter(rng.standard_normal((rows, cols)), sigma=sigma, mode="reflect")
    medium = gaussian_filter(rng.standard_normal((rows, cols)), sigma=max(1.5, sigma * 0.45), mode="reflect")
    combined = 0.72 * _normalize01(coarse) + 0.28 * _normalize01(medium)

    # Add a gentle directional ridge for realistic slope effects
    yy, xx = np.mgrid[0:rows, 0:cols]
    angle = rng.uniform(0.0, math.pi)
    ridge_coord = (yy - rows / 2.0) * math.cos(angle) + (xx - cols / 2.0) * math.sin(angle)
    ridge = np.exp(-0.5 * (ridge_coord / (rows * 0.24)) ** 2)
    raw = 0.70 * combined + 0.30 * ridge
    return e_min + (e_max - e_min) * _normalize01(raw)


def _normalize01(arr: np.ndarray) -> np.ndarray:
    lo = float(np.min(arr))
    hi = float(np.max(arr))
    if hi - lo < 1e-12:
        return np.zeros_like(arr, dtype=np.float64)
    return (arr - lo) / (hi - lo)


def _generate_fuel(
    rows: int,
    cols: int,
    cfg_land: Dict[str, Any],
    elevation_m: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    sigma = float(cfg_land["fuel_sigma"])
    non_burn_frac = float(cfg_land["non_burnable_fraction"])

    field = _normalize01(gaussian_filter(rng.standard_normal((rows, cols)), sigma=sigma, mode="reflect"))
    elev_norm = _normalize01(elevation_m)

    # Mix elevation and random field so timber clusters higher and grass/shrub lower
    bio_field = 0.65 * field + 0.35 * elev_norm

    fuel = np.zeros((rows, cols), dtype=np.int32)
    # Assign burnable fuel types 1..4 via quantiles
    q1, q2, q3 = np.quantile(bio_field, [0.28, 0.58, 0.84])
    fuel[bio_field < q1] = 1         # grass
    fuel[(bio_field >= q1) & (bio_field < q2)] = 2  # shrub
    fuel[(bio_field >= q2) & (bio_field < q3)] = 3  # timber
    fuel[bio_field >= q3] = 4        # dense_brush

    # Carve spatially coherent non-burnable barriers (water/rock)
    if non_burn_frac > 0.0:
        nb_field = gaussian_filter(rng.standard_normal((rows, cols)), sigma=max(2.0, sigma * 0.9), mode="reflect")
        threshold = float(np.quantile(nb_field, non_burn_frac))
        fuel[nb_field <= threshold] = 0

    return fuel


def _generate_moisture(
    rows: int,
    cols: int,
    cfg_land: Dict[str, Any],
    elevation_m: np.ndarray,
    fuel: np.ndarray,
    rng: np.random.Generator,
    moisture_offset: float = 0.0,
) -> np.ndarray:
    base = float(cfg_land["moisture_base"]) + float(moisture_offset)
    elev_eff = float(cfg_land["moisture_elevation_effect"])
    noise_std = float(cfg_land["moisture_noise_std"])
    m_min = float(cfg_land["moisture_min"])
    m_max = float(cfg_land["moisture_max"])

    elev_norm = _normalize01(elevation_m)
    noise = gaussian_filter(rng.standard_normal((rows, cols)), sigma=2.8, mode="reflect")
    noise = noise / (float(np.std(noise)) + 1e-8) * noise_std

    # Higher moisture near non-burnable water/rock features
    if np.any(fuel == 0):
        dist_nb = distance_transform_edt(fuel != 0)
        wet_bonus = 0.14 * np.exp(-dist_nb / 3.0)
    else:
        wet_bonus = np.zeros((rows, cols), dtype=np.float64)

    moisture = base + elev_eff * elev_norm + noise + wet_bonus
    return np.clip(moisture, m_min, m_max).astype(np.float64)


def _generate_assets(
    rows: int,
    cols: int,
    cfg_land: Dict[str, Any],
    fuel: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    n_clusters = int(cfg_land.get("asset_clusters", 0))
    radius = float(cfg_land.get("asset_radius", 4.0))
    assets = np.zeros((rows, cols), dtype=np.float64)
    if n_clusters <= 0:
        return assets

    yy, xx = np.mgrid[0:rows, 0:cols]
    margin = max(6, int(round(radius)) + 2)
    burnable = np.argwhere(fuel != 0)
    candidates = burnable[
        (burnable[:, 0] >= margin)
        & (burnable[:, 0] < rows - margin)
        & (burnable[:, 1] >= margin)
        & (burnable[:, 1] < cols - margin)
    ]
    if len(candidates) == 0:
        return assets

    chosen = rng.choice(len(candidates), size=min(n_clusters, len(candidates)), replace=False)
    for idx in chosen:
        cr, cc = int(candidates[idx, 0]), int(candidates[idx, 1])
        dist2 = (yy - cr) ** 2 + (xx - cc) ** 2
        assets += np.exp(-0.5 * dist2 / (max(1.0, radius) ** 2))

    assets = np.clip(assets, 0.0, 1.0)
    assets[fuel == 0] = 0.0
    return assets.astype(np.float64)


def _select_ignition_cells(
    rows: int,
    cols: int,
    fuel: np.ndarray,
    cfg_ign: Dict[str, Any],
    wind_dir_deg: float,
    rng: np.random.Generator,
) -> List[Tuple[int, int]]:
    mode = str(cfg_ign.get("mode", "seeded")).lower()
    if mode == "fixed":
        cells: List[Tuple[int, int]] = []
        for rc in cfg_ign.get("fixed_cells", [[rows // 2, cols // 2]]):
            r = int(np.clip(rc[0], 0, rows - 1))
            c = int(np.clip(rc[1], 0, cols - 1))
            if fuel[r, c] != 0:
                cells.append((r, c))
        if cells:
            return cells

    count = max(1, int(cfg_ign.get("count", 3)))
    margin = int(cfg_ign.get("margin_cells", 12))
    margin = min(margin, min(rows, cols) // 3)

    if bool(cfg_ign.get("downwind_bias", True)):
        wdr, wdc = wind_vector(wind_dir_deg)
        target_r = int(np.clip(round(rows * 0.5 - wdr * rows * 0.16), margin, rows - margin - 1))
        target_c = int(np.clip(round(cols * 0.5 - wdc * cols * 0.16), margin, cols - margin - 1))
        center_r = int(np.clip(target_r + rng.integers(-4, 5), margin, rows - margin - 1))
        center_c = int(np.clip(target_c + rng.integers(-4, 5), margin, cols - margin - 1))
    else:
        center_r = int(rng.integers(margin, max(margin + 1, rows - margin)))
        center_c = int(rng.integers(margin, max(margin + 1, cols - margin)))

    # Ensure ignition center lands on a burnable cell
    if fuel[center_r, center_c] == 0:
        burnable = np.argwhere(fuel != 0)
        dists = (burnable[:, 0] - center_r) ** 2 + (burnable[:, 1] - center_c) ** 2
        best = burnable[int(np.argmin(dists))]
        center_r, center_c = int(best[0]), int(best[1])

    selected: List[Tuple[int, int]] = [(center_r, center_c)]
    frontier: List[Tuple[int, int]] = [(center_r, center_c)]
    visited = {(center_r, center_c)}
    offsets = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]

    while len(selected) < count and frontier:
        cr, cc = frontier.pop(0)
        perm = rng.permutation(len(offsets))
        for idx in perm:
            dr, dc = offsets[int(idx)]
            nr, nc = cr + dr, cc + dc
            if 0 <= nr < rows and 0 <= nc < cols and (nr, nc) not in visited:
                visited.add((nr, nc))
                if fuel[nr, nc] != 0:
                    selected.append((nr, nc))
                    frontier.append((nr, nc))
                    if len(selected) >= count:
                        break
    return selected


def _select_unit_spawns(
    rows: int,
    cols: int,
    fuel: np.ndarray,
    ignition_cells: List[Tuple[int, int]],
    cfg_units: Dict[str, Any],
    rng: np.random.Generator,
) -> List[Tuple[int, int]]:
    n_units = max(0, int(cfg_units.get("count", 6)))
    if n_units == 0:
        return []

    avoid_nb = bool(cfg_units.get("avoid_non_burnable", True))
    d_min = float(cfg_units.get("spawn_distance_min", 8))
    d_max = float(cfg_units.get("spawn_distance_max", 16))
    spawn_mode = str(cfg_units.get("spawn_mode", "perimeter")).lower()

    ign_set = set(ignition_cells)
    center_r = float(np.mean([r for r, _ in ignition_cells]))
    center_c = float(np.mean([c for _, c in ignition_cells]))

    yy, xx = np.mgrid[0:rows, 0:cols]
    dist = np.sqrt((yy - center_r) ** 2 + (xx - center_c) ** 2)

    valid_mask = (dist >= d_min) & (dist <= d_max)
    if avoid_nb:
        valid_mask &= fuel != 0
    for ir, ic in ign_set:
        valid_mask[ir, ic] = False

    valid_coords = np.argwhere(valid_mask)
    if len(valid_coords) < n_units:
        fallback_mask = np.ones((rows, cols), dtype=bool)
        if avoid_nb:
            fallback_mask &= fuel != 0
        for ir, ic in ign_set:
            fallback_mask[ir, ic] = False
        valid_coords = np.argwhere(fallback_mask)

    spawns: List[Tuple[int, int]] = []
    if spawn_mode == "base":
        # Pick one staging cell on the ring and spread units tightly around it
        anchor_idx = int(rng.integers(0, len(valid_coords)))
        ar, ac = int(valid_coords[anchor_idx, 0]), int(valid_coords[anchor_idx, 1])
        dists = (valid_coords[:, 0] - ar) ** 2 + (valid_coords[:, 1] - ac) ** 2
        order = np.argsort(dists)
        for idx in order[:n_units]:
            spawns.append((int(valid_coords[idx, 0]), int(valid_coords[idx, 1])))
        return spawns

    # Perimeter mode: evenly distribute angularly around ignition centroid
    angles = np.arctan2(valid_coords[:, 0] - center_r, valid_coords[:, 1] - center_c)
    phase = float(rng.uniform(0.0, 2.0 * math.pi))
    used = set()
    for i in range(n_units):
        target_angle = phase + 2.0 * math.pi * i / n_units
        ang_diff = np.abs(np.arctan2(np.sin(angles - target_angle), np.cos(angles - target_angle)))
        order = np.argsort(ang_diff)
        chosen: Optional[Tuple[int, int]] = None
        for idx in order:
            cand = (int(valid_coords[idx, 0]), int(valid_coords[idx, 1]))
            if cand not in used:
                chosen = cand
                break
        if chosen is not None:
            used.add(chosen)
            spawns.append(chosen)
    return spawns


def generate_landscape(
    config: Dict[str, Any],
    seed: Optional[int] = None,
    moisture_offset: float = 0.0,
    wind_dir_deg: Optional[float] = None,
    unit_count: Optional[int] = None,
) -> Landscape:
    """Generate a complete deterministic offline landscape from config.yaml."""
    if seed is None:
        seed = int(config["rng"]["base_seed"])
    rng = np.random.default_rng(int(seed))

    rows = int(config["grid"]["rows"])
    cols = int(config["grid"]["cols"])
    cell_size_m = float(config["grid"]["cell_size_m"])

    cfg_land = config["landscape"]
    cfg_fuel = config["fuel"]
    cfg_weather = config["weather"]
    cfg_ign = config["ignition"]
    cfg_units = dict(config["units"])
    if unit_count is not None:
        cfg_units["count"] = int(unit_count)

    w_dir = float(cfg_weather["wind_dir_deg"]) if wind_dir_deg is None else float(wind_dir_deg)

    elevation_m = _generate_elevation(rows, cols, cfg_land, rng)
    slope_r, slope_c = np.gradient(elevation_m, cell_size_m)
    slope_mag = np.sqrt(slope_r ** 2 + slope_c ** 2)

    fuel = _generate_fuel(rows, cols, cfg_land, elevation_m, rng)
    max_fuel_code = max(int(k) for k in cfg_fuel["p_base"].keys())
    p_base_lut = _fuel_lookup_array(cfg_fuel["p_base"], max_fuel_code, np.float64)
    burn_dur_lut = _fuel_lookup_array(cfg_fuel["burn_duration_steps"], max_fuel_code, np.int32)

    clipped_fuel = np.clip(fuel, 0, max_fuel_code)
    p_base_map = p_base_lut[clipped_fuel]
    burn_duration_map = burn_dur_lut[clipped_fuel]

    moisture = _generate_moisture(
        rows, cols, cfg_land, elevation_m, fuel, rng, moisture_offset=moisture_offset
    )
    asset_value = _generate_assets(rows, cols, cfg_land, fuel, rng)
    ignition_cells = _select_ignition_cells(rows, cols, fuel, cfg_ign, w_dir, rng)
    unit_spawns = _select_unit_spawns(rows, cols, fuel, ignition_cells, cfg_units, rng)

    return Landscape(
        elevation_m=elevation_m,
        slope_r=slope_r,
        slope_c=slope_c,
        slope_mag=slope_mag,
        fuel=fuel,
        p_base_map=p_base_map,
        burn_duration_map=burn_duration_map,
        moisture=moisture,
        asset_value=asset_value,
        ignition_cells=ignition_cells,
        unit_spawns=unit_spawns,
        cell_size_m=cell_size_m,
        seed=int(seed),
    )


def save_landscape(landscape: Landscape, path: str | Path) -> Path:
    """Save a Landscape bundle locally as a compressed .npz file."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        elevation_m=landscape.elevation_m,
        slope_r=landscape.slope_r,
        slope_c=landscape.slope_c,
        slope_mag=landscape.slope_mag,
        fuel=landscape.fuel,
        p_base_map=landscape.p_base_map,
        burn_duration_map=landscape.burn_duration_map,
        moisture=landscape.moisture,
        asset_value=landscape.asset_value,
        ignition_cells=np.asarray(landscape.ignition_cells, dtype=np.int32),
        unit_spawns=np.asarray(landscape.unit_spawns, dtype=np.int32),
        cell_size_m=np.asarray([landscape.cell_size_m], dtype=np.float64),
        seed=np.asarray([landscape.seed], dtype=np.int64),
    )
    return out


def load_landscape(path: str | Path) -> Landscape:
    """Load a Landscape bundle saved with save_landscape."""
    data = np.load(Path(path))
    ign = [(int(r), int(c)) for r, c in data["ignition_cells"]]
    spawns = [(int(r), int(c)) for r, c in data["unit_spawns"]]
    return Landscape(
        elevation_m=data["elevation_m"],
        slope_r=data["slope_r"],
        slope_c=data["slope_c"],
        slope_mag=data["slope_mag"],
        fuel=data["fuel"],
        p_base_map=data["p_base_map"],
        burn_duration_map=data["burn_duration_map"],
        moisture=data["moisture"],
        asset_value=data["asset_value"],
        ignition_cells=ign,
        unit_spawns=spawns,
        cell_size_m=float(data["cell_size_m"][0]),
        seed=int(data["seed"][0]),
    )

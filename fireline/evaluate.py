"""Multi-seed paired evaluation harness for Fireline policies.

Evaluates policies (no_intervention, baseline, optimized) over N paired seeds
(default 30 from config.yaml) using common random numbers and reports mean ± std,
plus paired statistical comparisons via scipy.stats.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import stats

from .agents import apply_suppression, create_units, move_units, units_summary
from .optimizer import PolicyDiagnostics, assign_units
from .preprocess import (
    Landscape,
    clone_config,
    generate_landscape,
    load_config,
    project_root,
)
from .risk_model import load_risk_model, predict_risk_map, train_risk_model
from .simulator import FireSimulator, generate_wind_series


@dataclass
class FrameSnapshot:
    """Per-step state snapshot used by the interactive Streamlit/Plotly app."""

    step: int
    time_min: int
    state: np.ndarray
    wind_speed_mps: float
    wind_dir_deg: float
    unit_rows: List[int]
    unit_cols: List[int]
    unit_ids: List[int]
    unit_charges: List[int]
    unit_roles: List[str]
    unit_targets: List[Optional[Tuple[int, int]]]
    unit_cooldowns: List[int]
    burning_ha: int
    burned_ha: int
    suppressed_ha: int
    assets_burned: float
    risk_map: Optional[np.ndarray] = None
    n_candidates: int = 0


def run_episode(
    config: Dict[str, Any],
    policy: str,
    seed: int,
    landscape: Optional[Landscape] = None,
    wind_series: Optional[List[Tuple[float, float]]] = None,
    risk_booster: Optional[lgb.Booster] = None,
    record_frames: bool = False,
    record_risk_maps: bool = False,
    overrides: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], pd.DataFrame, List[FrameSnapshot]]:
    """Run one complete seeded wildfire episode under the specified policy."""
    cfg = clone_config(config)
    if overrides:
        for section, vals in overrides.items():
            if section in cfg and isinstance(cfg[section], dict) and isinstance(vals, dict):
                cfg[section].update(vals)
            else:
                cfg[section] = vals

    max_steps = int(cfg["grid"]["max_steps"])
    if landscape is None:
        landscape = generate_landscape(cfg, seed=seed)
    if wind_series is None:
        wind_series = generate_wind_series(cfg, max_steps=max_steps, seed=seed)

    # Common random numbers stream for CA stochastic spread — identical across policies for same seed
    crn_rng = np.random.default_rng(int(seed) + 90_007)
    rows, cols = landscape.shape

    sim = FireSimulator(landscape=landscape, config=cfg, seed=seed)
    ws0, wd0 = wind_series[0]
    sim.reset(seed=seed, wind_speed_mps=ws0, wind_dir_deg=wd0)

    units = create_units(cfg, landscape)
    avoid_nb = bool(cfg["units"].get("avoid_non_burnable", True))
    suppress_line = bool(cfg["units"].get("suppress_unburned_line", True))
    use_risk = bool(cfg["optimizer"].get("use_risk_model", True)) and risk_booster is not None

    frames: List[FrameSnapshot] = []
    if record_frames:
        last = sim.history[-1]
        init_risk = (
            predict_risk_map(risk_booster, sim.state, landscape, cfg, ws0, wd0)
            if (record_risk_maps and risk_booster is not None)
            else None
        )
        frames.append(
            FrameSnapshot(
                step=0,
                time_min=0,
                state=sim.state.copy(),
                wind_speed_mps=ws0,
                wind_dir_deg=wd0,
                unit_rows=[u.row for u in units],
                unit_cols=[u.col for u in units],
                unit_ids=[u.unit_id for u in units],
                unit_charges=[u.charges for u in units],
                unit_roles=[u.role for u in units],
                unit_targets=[u.target for u in units],
                unit_cooldowns=[u.cooldown_remaining for u in units],
                burning_ha=last.burning_ha,
                burned_ha=last.burned_ha,
                suppressed_ha=last.suppressed_ha,
                assets_burned=last.assets_burned,
                risk_map=init_risk,
                n_candidates=0,
            )
        )

    t0 = time.perf_counter()
    for step_idx in range(1, max_steps + 1):
        ws, wd = wind_series[step_idx - 1]
        draws = crn_rng.random((rows, cols, 8), dtype=np.float64)

        step_risk: Optional[np.ndarray] = None
        if not sim.is_extinguished() and policy.lower().strip() != "no_intervention":
            need_risk = (
                (policy.lower().strip() in ("optimized", "optimised") and use_risk)
                or (record_frames and record_risk_maps and risk_booster is not None)
            )
            if need_risk:
                step_risk = predict_risk_map(risk_booster, sim.state, landscape, cfg, ws, wd)

            diag: PolicyDiagnostics = assign_units(
                policy=policy,
                units=units,
                state=sim.state,
                landscape=landscape,
                config=cfg,
                wind_speed_mps=ws,
                wind_dir_deg=wd,
                risk_map=step_risk if policy.lower().strip() in ("optimized", "optimised") else None,
            )
            move_units(units, sim.state, avoid_non_burnable=avoid_nb)
            apply_suppression(
                units,
                sim.state,
                sim.burn_timer,
                suppress_unburned_line=suppress_line,
            )
            n_cand = len(diag.candidates)
        else:
            n_cand = 0
            if record_frames and record_risk_maps and risk_booster is not None and not sim.is_extinguished():
                step_risk = predict_risk_map(risk_booster, sim.state, landscape, cfg, ws, wd)

        stats_obj = sim.step(wind_speed_mps=ws, wind_dir_deg=wd, rand_draws=draws)

        if record_frames:
            frames.append(
                FrameSnapshot(
                    step=step_idx,
                    time_min=stats_obj.time_min,
                    state=sim.state.copy(),
                    wind_speed_mps=ws,
                    wind_dir_deg=wd,
                    unit_rows=[u.row for u in units],
                    unit_cols=[u.col for u in units],
                    unit_ids=[u.unit_id for u in units],
                    unit_charges=[u.charges for u in units],
                    unit_roles=[u.role for u in units],
                    unit_targets=[u.target for u in units],
                    unit_cooldowns=[u.cooldown_remaining for u in units],
                    burning_ha=stats_obj.burning_ha,
                    burned_ha=stats_obj.burned_ha,
                    suppressed_ha=stats_obj.suppressed_ha,
                    assets_burned=stats_obj.assets_burned,
                    risk_map=step_risk if record_risk_maps else None,
                    n_candidates=n_cand,
                )
            )

        if sim.is_extinguished():
            break

    elapsed_s = time.perf_counter() - t0
    metrics = sim.summary_metrics()
    metrics.update(units_summary(units))
    metrics["policy"] = "optimized" if policy.lower().strip() == "optimised" else policy.lower().strip()
    metrics["steps_run"] = sim.step_count
    metrics["runtime_s"] = round(elapsed_s, 4)

    hist_df = pd.DataFrame([s.__dict__ for s in sim.history])
    hist_df["policy"] = metrics["policy"]
    hist_df["seed"] = int(seed)
    return metrics, hist_df, frames


def _mean_std_entry(values: np.ndarray) -> Dict[str, float]:
    if len(values) == 0:
        return {"mean": 0.0, "std": 0.0, "median": 0.0, "min": 0.0, "max": 0.0}
    ddof = 1 if len(values) > 1 else 0
    return {
        "mean": round(float(np.mean(values)), 3),
        "std": round(float(np.std(values, ddof=ddof)), 3),
        "median": round(float(np.median(values)), 3),
        "min": round(float(np.min(values)), 3),
        "max": round(float(np.max(values)), 3),
    }


def _paired_comparison(df: pd.DataFrame, policy_a: str, policy_b: str, metric: str) -> Dict[str, Any]:
    sub_a = df[df["policy"] == policy_a].sort_values("seed")
    sub_b = df[df["policy"] == policy_b].sort_values("seed")
    if len(sub_a) == 0 or len(sub_b) == 0 or len(sub_a) != len(sub_b):
        return {}
    a = sub_a[metric].to_numpy(dtype=np.float64)
    b = sub_b[metric].to_numpy(dtype=np.float64)
    diff = b - a  # negative means policy_b < policy_a (good for burned_ha, containment_min)
    mean_a = float(np.mean(a))
    pct_change = (100.0 * float(np.mean(diff)) / mean_a) if abs(mean_a) > 1e-9 else 0.0

    t_p = float("nan")
    w_p = float("nan")
    if len(a) >= 2 and np.any(np.abs(diff) > 1e-12):
        _, t_p = stats.ttest_rel(b, a)
        try:
            _, w_p = stats.wilcoxon(diff)
        except ValueError:
            w_p = float("nan")

    ddof = 1 if len(diff) > 1 else 0
    return {
        "metric": metric,
        "reference": policy_a,
        "challenger": policy_b,
        "mean_diff": round(float(np.mean(diff)), 3),
        "std_diff": round(float(np.std(diff, ddof=ddof)), 3),
        "pct_change": round(pct_change, 2),
        "paired_ttest_p": round(float(t_p), 6) if not math.isnan(t_p) else None,
        "wilcoxon_p": round(float(w_p), 6) if not math.isnan(w_p) else None,
    }


def evaluate_policies(
    config: Optional[Dict[str, Any]] = None,
    n_seeds: Optional[int] = None,
    policies: Optional[List[str]] = None,
    use_risk_model: Optional[bool] = None,
    save_outputs: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Run paired multi-seed evaluation (default 30 seeds) and summarize mean ± std."""
    cfg = load_config() if config is None else clone_config(config)
    eval_cfg = cfg["evaluation"]

    total_seeds = int(cfg["rng"]["eval_seeds"]) if n_seeds is None else int(n_seeds)
    base_seed = int(cfg["rng"]["base_seed"])
    policy_list = list(eval_cfg["policies"]) if policies is None else list(policies)
    max_steps = int(cfg["grid"]["max_steps"])

    if use_risk_model is not None:
        cfg["optimizer"]["use_risk_model"] = bool(use_risk_model)

    risk_booster: Optional[lgb.Booster] = None
    if bool(cfg["optimizer"].get("use_risk_model", True)):
        risk_booster, _ = load_risk_model(cfg)

    rows: List[Dict[str, Any]] = []
    for i in range(total_seeds):
        seed = base_seed + i
        landscape = generate_landscape(cfg, seed=seed)
        wind_series = generate_wind_series(cfg, max_steps=max_steps, seed=seed)

        for pol in policy_list:
            metrics, _, _ = run_episode(
                config=cfg,
                policy=pol,
                seed=seed,
                landscape=landscape,
                wind_series=wind_series,
                risk_booster=risk_booster,
                record_frames=False,
            )
            rows.append(metrics)

    df = pd.DataFrame(rows)

    # Compute saved_ha relative to no_intervention when present
    if "no_intervention" in set(df["policy"].unique()):
        ref_burned = (
            df[df["policy"] == "no_intervention"]
            .set_index("seed")["burned_ha"]
            .to_dict()
        )
        df["saved_ha"] = df.apply(lambda r: ref_burned.get(r["seed"], r["burned_ha"]) - r["burned_ha"], axis=1)
    else:
        df["saved_ha"] = 0.0

    summary_metrics = [
        "burned_ha",
        "burned_pct",
        "saved_ha",
        "suppressed_ha",
        "peak_active_ha",
        "containment_step",
        "containment_min",
        "assets_burned",
        "charges_used",
        "cells_extinguished",
        "cells_retarded",
        "burning_violations",
        "runtime_s",
    ]

    policy_summary: Dict[str, Any] = {}
    for pol in policy_list:
        key = "optimized" if pol.lower().strip() == "optimised" else pol.lower().strip()
        sub = df[df["policy"] == key]
        stats_block: Dict[str, Any] = {
            "n_seeds": int(len(sub)),
            "containment_rate_pct": round(100.0 * float(np.mean(sub["contained"])), 2) if len(sub) > 0 else 0.0,
        }
        for m in summary_metrics:
            if m in sub.columns:
                stats_block[m] = _mean_std_entry(sub[m].to_numpy(dtype=np.float64))
        policy_summary[key] = stats_block

    comparisons: List[Dict[str, Any]] = []
    if "baseline" in policy_summary and "optimized" in policy_summary:
        for m in ["burned_ha", "containment_min", "peak_active_ha", "assets_burned"]:
            comp = _paired_comparison(df, "baseline", "optimized", m)
            if comp:
                comparisons.append(comp)

    summary: Dict[str, Any] = {
        "n_seeds": total_seeds,
        "base_seed": base_seed,
        "grid_shape": [int(cfg["grid"]["rows"]), int(cfg["grid"]["cols"])],
        "cell_size_m": float(cfg["grid"]["cell_size_m"]),
        "step_minutes": int(cfg["grid"]["step_minutes"]),
        "max_steps": max_steps,
        "risk_model_used": risk_booster is not None,
        "policies": policy_summary,
        "comparisons_optimized_vs_baseline": comparisons,
    }

    if save_outputs:
        root = project_root()
        csv_path = Path(eval_cfg["runs_csv"])
        json_path = Path(eval_cfg["summary_json"])
        if not csv_path.is_absolute():
            csv_path = root / csv_path
        if not json_path.is_absolute():
            json_path = root / json_path
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(csv_path, index=False)
        json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return df, summary


def format_summary_table(summary: Dict[str, Any]) -> str:
    """Format evaluation summary dictionary as a readable mean ± std table."""
    lines: List[str] = []
    lines.append(
        f"Fireline Evaluation ({summary['n_seeds']} paired seeds, "
        f"risk_model_used={summary['risk_model_used']})"
    )
    lines.append("-" * 92)
    header = (
        f"{'Policy':<17} {'Burned (ha)':<18} {'Saved (ha)':<18} "
        f"{'Contain (min)':<18} {'Contain %':<10} {'Violations':<10}"
    )
    lines.append(header)
    lines.append("-" * 92)
    for pol, s in summary["policies"].items():
        b = s["burned_ha"]
        sv = s["saved_ha"]
        cm = s["containment_min"]
        v = s["burning_violations"]
        lines.append(
            f"{pol:<17} "
            f"{b['mean']:>6.1f} ± {b['std']:<6.1f}   "
            f"{sv['mean']:>6.1f} ± {sv['std']:<6.1f}   "
            f"{cm['mean']:>6.1f} ± {cm['std']:<6.1f}   "
            f"{s['containment_rate_pct']:>6.1f}%    "
            f"{v['mean']:>4.2f}"
        )
    lines.append("-" * 92)
    for comp in summary.get("comparisons_optimized_vs_baseline", []):
        lines.append(
            f"Optimised vs Baseline ({comp['metric']}): "
            f"{comp['mean_diff']:+.2f} ± {comp['std_diff']:.2f} "
            f"({comp['pct_change']:+.1f}%), "
            f"t-test p={comp['paired_ttest_p']}, wilcoxon p={comp['wilcoxon_p']}"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Fireline multi-seed policy evaluation.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    parser.add_argument("--seeds", type=int, default=None, help="Number of paired seeds (default from config.yaml)")
    parser.add_argument("--train-model", action="store_true", help="Train LightGBM risk model before evaluating")
    parser.add_argument("--no-risk-model", action="store_true", help="Disable LightGBM risk model during evaluation")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.train_model:
        print("Training offline LightGBM risk model...")
        _, meta = train_risk_model(cfg, save=True)
        print("Risk model metrics:", json.dumps(meta.get("metrics", {})))

    _, summary = evaluate_policies(
        config=cfg,
        n_seeds=args.seeds,
        use_risk_model=False if args.no_risk_model else None,
        save_outputs=True,
    )
    print(format_summary_table(summary))


if __name__ == "__main__":
    main()

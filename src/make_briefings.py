"""Generate 300-1,000 unique Fireline briefing rows by running real simulations.

Runs both `baseline` and `optimized` policies over seeds 0-49 with varied
wind speed, wind direction, and unit counts. At every 3rd step, logs the real
simulation state and the policy's actual unit assignments (plus the optimiser's
front/flank Hungarian assignments), then writes `prompt,completion` rows to
`data/briefings.csv` from templates populated with those values.

The original 12 starter rows are kept separately in `data/briefings_smoke.csv`.

Usage:
    python src/make_briefings.py
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Ensure repository root is importable when executed as `python src/make_briefings.py`
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from fireline.agents import apply_suppression, create_units, move_units
from fireline.optimizer import PolicyDiagnostics, assign_units
from fireline.preprocess import clone_config, generate_landscape, load_config
from fireline.risk_model import load_risk_model, predict_risk_map
from fireline.simulator import FireSimulator, generate_wind_series
from src.briefing import _classify_severity, _classify_wind, _deg_to_compass

DEFAULT_OUTPUT_CSV = _ROOT / "data" / "briefings.csv"
DEFAULT_SEED_START = 0
DEFAULT_SEED_END = 49
DEFAULT_SAMPLE_EVERY = 3
DEFAULT_MIN_ROWS = 300
DEFAULT_MAX_ROWS = 1000


def _format_assignment_summary(
    units: List[Any],
    diag: PolicyDiagnostics,
    max_items: int = 4,
) -> Tuple[str, Dict[str, int]]:
    """Summarize real unit-to-target assignments and role counts."""
    role_counts: Counter[str] = Counter()
    pairs: List[str] = []

    for u in units:
        role = diag.roles.get(u.unit_id, u.role)
        role_counts[role] += 1
        tgt = diag.assignments.get(u.unit_id)
        if tgt is not None:
            pairs.append(f"U{u.unit_id}({role})->({tgt[0]},{tgt[1]})")

    if not pairs:
        return "all units idle (no active targets or charges depleted)", dict(role_counts)

    shown = ", ".join(pairs[:max_items])
    extra = len(pairs) - max_items
    if extra > 0:
        shown += f", +{extra} more"
    return shown, dict(role_counts)


def _format_role_breakdown(role_counts: Dict[str, int]) -> str:
    order = ["front", "flank", "rear", "nearest", "evacuate", "idle"]
    parts = [f"{r}={role_counts[r]}" for r in order if role_counts.get(r, 0) > 0]
    return ", ".join(parts) if parts else "none"


def _build_prompt_completion(
    seed: int,
    policy: str,
    step: int,
    time_min: int,
    burning_ha: int,
    burned_ha: int,
    suppressed_ha: int,
    newly_ignited_ha: int,
    assets_burned: float,
    wind_speed_mps: float,
    wind_dir_deg: float,
    unit_count: int,
    charges_remaining: int,
    units_ready: int,
    diag: PolicyDiagnostics,
    units: List[Any],
    opt_ref_diag: Optional[PolicyDiagnostics],
    risk_model_used: bool,
) -> Tuple[str, str]:
    """Fill factual prompt/completion templates using real simulator & optimiser outputs."""
    compass = _deg_to_compass(wind_dir_deg)
    wind_label = _classify_wind(wind_speed_mps)
    contained = burning_ha == 0 and burned_ha > 0
    severity = _classify_severity(burning_ha, burned_ha, contained)

    assign_text, role_counts = _format_assignment_summary(units, diag)
    role_summary = _format_role_breakdown(role_counts)

    # Top scored perimeter candidate from optimizer (when available)
    ref = diag if policy == "optimized" else opt_ref_diag
    top_cand_text = "no perimeter candidates available"
    opt_role_text = ""
    if ref is not None and ref.candidates:
        top = ref.candidates[0]
        top_cand_text = (
            f"top candidate ({top.row},{top.col}) role={top.role} "
            f"score={top.score:.2f} risk={top.risk_prob:.2f} "
            f"burning_nbrs={top.burning_neighbors}"
        )
        opt_counts = Counter(ref.roles.values())
        opt_role_text = _format_role_breakdown(dict(opt_counts))

    prompt = (
        f"Fireline briefing | seed={seed} policy={policy} step={step} T+{time_min}m | "
        f"severity={severity} | wind={wind_label} {compass} {wind_speed_mps:.1f}m/s ({wind_dir_deg:.0f}deg) | "
        f"burning={burning_ha}ha burned={burned_ha}ha suppressed={suppressed_ha}ha "
        f"new={newly_ignited_ha}ha assets={assets_burned:.2f} | "
        f"units={unit_count} ready={units_ready} charges_left={charges_remaining}"
    )

    if contained:
        action = (
            "Fire is contained (0 ha active). Maintain mop-up patrols along the suppressed "
            f"perimeter, watch the downwind {compass} edge for reignition, and hold {charges_remaining} reserve charge(s)."
        )
    elif policy == "optimized":
        method = "front/flank + LightGBM risk + Hungarian" if risk_model_used else "front/flank + Hungarian"
        action = (
            f"Optimiser ({method}) split {unit_count} unit(s) as [{role_summary}]; "
            f"real assignments: {assign_text}. "
            f"Highest priority: {top_cand_text}. "
            f"Keep all units outside BURNING cells and hold downwind {compass} head before flank blowout."
        )
    else:
        opt_note = ""
        if opt_ref_diag is not None and opt_ref_diag.candidates:
            opt_note = (
                f" Optimiser reference on this exact state would assign [{opt_role_text}] "
                f"({top_cand_text}) instead of greedy nearest-burning clustering."
            )
        action = (
            f"Baseline nearest-burning policy tasked {unit_count} unit(s) as [{role_summary}]; "
            f"real assignments: {assign_text}.{opt_note} "
            f"Watch for unguarded downwind {compass} head fire and avoid entering BURNING cells."
        )

    growth_str = (
        f"+{newly_ignited_ha} ha ignited last step"
        if newly_ignited_ha > 0
        else "no new ignitions last step"
    )
    asset_str = (
        f"Assets impacted: {assets_burned:.2f}."
        if assets_burned > 0
        else "Assets impacted: none so far."
    )

    completion = (
        f"[T+{time_min} min | {severity.upper()} | {policy.upper()} | Seed {seed}] "
        f"Active: {burning_ha} ha ({growth_str}), cumulative burned: {burned_ha} ha, "
        f"suppressed: {suppressed_ha} ha. {asset_str} "
        f"Wind: {wind_label} {wind_speed_mps:.1f} m/s toward {compass} ({wind_dir_deg:.0f} deg). "
        f"Fleet: {units_ready}/{unit_count} ready, {charges_remaining} total charges remaining. "
        f"{action}"
    )
    return prompt, completion


def generate_briefing_rows(
    seed_start: int = DEFAULT_SEED_START,
    seed_end: int = DEFAULT_SEED_END,
    sample_every: int = DEFAULT_SAMPLE_EVERY,
    max_rows: int = DEFAULT_MAX_ROWS,
) -> Tuple[List[Tuple[str, str]], Dict[str, Any]]:
    """Run paired baseline & optimized simulations across seeds and collect briefing rows."""
    cfg = load_config()
    risk_booster, _ = load_risk_model(cfg)
    risk_model_used = risk_booster is not None
    max_steps = int(cfg["grid"]["max_steps"])
    avoid_nb = bool(cfg["units"].get("avoid_non_burnable", True))
    suppress_line = bool(cfg["units"].get("suppress_unburned_line", True))

    raw_rows: List[Tuple[str, str]] = []
    seen: set[Tuple[str, str]] = set()
    policy_counts: Counter[str] = Counter()
    severity_counts: Counter[str] = Counter()
    role_totals: Counter[str] = Counter()
    seeds_run = 0

    for seed in range(seed_start, seed_end + 1):
        seeds_run += 1
        param_rng = np.random.default_rng(seed + 3007)

        wind_speed = float(np.round(param_rng.uniform(1.5, 13.0), 1))
        wind_dir = float(np.round(param_rng.uniform(0.0, 360.0), 0) % 360.0)
        unit_count = int(param_rng.integers(3, 10))
        moisture_off = float(np.round(param_rng.uniform(-0.08, 0.12), 2))

        run_cfg = clone_config(cfg)
        run_cfg["weather"]["wind_speed_mps"] = wind_speed
        run_cfg["weather"]["wind_dir_deg"] = wind_dir
        run_cfg["units"]["count"] = unit_count

        landscape = generate_landscape(
            run_cfg,
            seed=seed,
            moisture_offset=moisture_off,
            wind_dir_deg=wind_dir,
            unit_count=unit_count,
        )
        wind_series = generate_wind_series(
            run_cfg,
            max_steps=max_steps,
            seed=seed,
            base_speed_mps=wind_speed,
            base_dir_deg=wind_dir,
        )

        for policy in ("baseline", "optimized"):
            crn_rng = np.random.default_rng(seed + 90_007)
            sim = FireSimulator(landscape=landscape, config=run_cfg, seed=seed)
            ws0, wd0 = wind_series[0]
            sim.reset(seed=seed, wind_speed_mps=ws0, wind_dir_deg=wd0)
            units = create_units(run_cfg, landscape, unit_count=unit_count)
            rows_g, cols_g = landscape.shape

            for step_idx in range(1, max_steps + 1):
                ws, wd = wind_series[step_idx - 1]
                draws = crn_rng.random((rows_g, cols_g, 8), dtype=np.float64)

                # Compute risk map when optimizer needs it or when logging every 3rd step
                is_sample_step = step_idx % sample_every == 0
                step_risk: Optional[np.ndarray] = None
                if (
                    risk_booster is not None
                    and not sim.is_extinguished()
                    and (policy == "optimized" or is_sample_step)
                ):
                    step_risk = predict_risk_map(risk_booster, sim.state, landscape, run_cfg, ws, wd)

                diag = assign_units(
                    policy=policy,
                    units=units,
                    state=sim.state,
                    landscape=landscape,
                    config=run_cfg,
                    wind_speed_mps=ws,
                    wind_dir_deg=wd,
                    risk_map=step_risk if policy == "optimized" else None,
                )

                # Also snapshot what the optimiser would assign on baseline's exact state (no mutation)
                opt_ref_diag: Optional[PolicyDiagnostics] = None
                if is_sample_step and policy == "baseline" and not sim.is_extinguished():
                    shadow_units = create_units(run_cfg, landscape, unit_count=unit_count)
                    for su, u in zip(shadow_units, units):
                        su.row, su.col = u.row, u.col
                        su.charges = u.charges
                        su.cooldown_remaining = u.cooldown_remaining
                    opt_ref_diag = assign_units(
                        policy="optimized",
                        units=shadow_units,
                        state=sim.state,
                        landscape=landscape,
                        config=run_cfg,
                        wind_speed_mps=ws,
                        wind_dir_deg=wd,
                        risk_map=step_risk,
                    )

                move_units(units, sim.state, avoid_non_burnable=avoid_nb)
                apply_suppression(
                    units,
                    sim.state,
                    sim.burn_timer,
                    suppress_unburned_line=suppress_line,
                )
                stats = sim.step(wind_speed_mps=ws, wind_dir_deg=wd, rand_draws=draws)

                if is_sample_step or sim.is_extinguished():
                    charges_rem = int(sum(u.charges for u in units))
                    units_ready = int(sum(1 for u in units if u.can_suppress))
                    prompt, completion = _build_prompt_completion(
                        seed=seed,
                        policy=policy,
                        step=step_idx,
                        time_min=stats.time_min,
                        burning_ha=stats.burning_ha,
                        burned_ha=stats.burned_ha,
                        suppressed_ha=stats.suppressed_ha,
                        newly_ignited_ha=stats.newly_ignited_ha,
                        assets_burned=stats.assets_burned,
                        wind_speed_mps=ws,
                        wind_dir_deg=wd,
                        unit_count=len(units),
                        charges_remaining=charges_rem,
                        units_ready=units_ready,
                        diag=diag,
                        units=units,
                        opt_ref_diag=opt_ref_diag,
                        risk_model_used=risk_model_used,
                    )
                    key = (prompt, completion)
                    if key not in seen:
                        seen.add(key)
                        raw_rows.append(key)
                        policy_counts[policy] += 1
                        sev = _classify_severity(
                            stats.burning_ha, stats.burned_ha, stats.burning_ha == 0
                        )
                        severity_counts[sev] += 1
                        for r in diag.roles.values():
                            role_totals[r] += 1

                if sim.is_extinguished():
                    break

    # Evenly thin if we exceeded max_rows so all seeds & severities stay represented
    if len(raw_rows) > max_rows:
        idx = np.linspace(0, len(raw_rows) - 1, num=max_rows, dtype=int)
        selected = [raw_rows[int(i)] for i in idx]
    else:
        selected = raw_rows

    summary = {
        "seeds_run": seeds_run,
        "seed_range": f"{seed_start}-{seed_end}",
        "sample_every": sample_every,
        "risk_model_used": risk_model_used,
        "total_unique_collected": len(raw_rows),
        "rows_written": len(selected),
        "policy_counts": dict(policy_counts),
        "severity_counts": dict(severity_counts),
        "role_totals": dict(role_totals),
    }
    return selected, summary


def write_briefings_csv(rows: List[Tuple[str, str]], output_csv: Path) -> Path:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["prompt", "completion"])
        writer.writerows(rows)
    return output_csv


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate 300-1,000 unique Fireline briefings from seeds 0-49 into data/briefings.csv."
    )
    parser.add_argument("--seed-start", type=int, default=DEFAULT_SEED_START)
    parser.add_argument("--seed-end", type=int, default=DEFAULT_SEED_END)
    parser.add_argument("--sample-every", type=int, default=DEFAULT_SAMPLE_EVERY)
    parser.add_argument("--min-rows", type=int, default=DEFAULT_MIN_ROWS)
    parser.add_argument("--max-rows", type=int, default=DEFAULT_MAX_ROWS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_CSV)
    args = parser.parse_args()

    rows, summary = generate_briefing_rows(
        seed_start=args.seed_start,
        seed_end=args.seed_end,
        sample_every=args.sample_every,
        max_rows=args.max_rows,
    )
    out = write_briefings_csv(rows, args.output)

    print(f"Wrote {summary['rows_written']} unique briefing rows to {out}")
    print(f"Seeds: {summary['seed_range']} ({summary['seeds_run']} seeds), sample_every={summary['sample_every']}")
    print(f"Total unique collected before cap: {summary['total_unique_collected']}")
    print(f"Risk model used: {summary['risk_model_used']}")
    print(f"By policy: {summary['policy_counts']}")
    print(f"By severity: {summary['severity_counts']}")
    print(f"Role totals: {summary['role_totals']}")

    if summary["rows_written"] < args.min_rows:
        print(
            f"WARNING: generated {summary['rows_written']} rows, below target min {args.min_rows}.",
            file=sys.stderr,
        )
        return 1

    print("\n--- Sample Row 1 ---")
    print("PROMPT    :", rows[0][0])
    print("COMPLETION:", rows[0][1])
    if len(rows) > 1:
        print("\n--- Sample Row (mid) ---")
        mid = len(rows) // 2
        print("PROMPT    :", rows[mid][0])
        print("COMPLETION:", rows[mid][1])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

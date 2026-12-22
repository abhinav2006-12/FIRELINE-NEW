"""One-command offline runner for THE BLACKOUT bonus mission.

Usage:
  python run_blackout.py           # Full run (ensemble_size=24)
  python run_blackout.py --quick   # Fast run (ensemble_size=12, skips stress test)

Workflow:
  1. Fit spread physics from core_reference/historical_transitions.csv (offline).
  2. Fit per-source reliability strictly from CAL01.
  3. Run CAL01 causal state estimation, leave-one-checkpoint-out calibration,
     baselines (persistence, no_assimilation, unweighted_assimilation),
     blackout stress test (full mode), and containment comparison.
  4. Fit final Platt calibrator on CAL01 ONLY.
  5. Process BLIND01 and BLIND02 EXACTLY ONCE at checkpoints.csv cutoffs
     with parameters fixed from CAL01.
  6. Write submission CSVs, outputs/blackout_results.json,
     outputs/blackout_reliability_report.json, outputs/blackout_reliability_log.csv,
     and compact visualization cache for the Streamlit Blackout tab.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from src.blackout.data import (
    DEFAULT_CAL01_SPREAD_PARAMS,
    DEFAULT_DATA_DIR,
    build_blackout_sim_config,
    fit_spread_physics_from_history,
    load_blackout_landscape,
    load_calibration_truth,
    load_checkpoints,
    load_resources,
    load_scenario_catalog,
    truth_grid_at_cutoff,
)
from src.blackout.estimator import EstimatorConfig
from src.blackout.evaluate import (
    _blend_two_forecasts,
    build_persistence_forecasts,
    evaluate_forecasts,
    evaluate_loco_blend,
    leave_one_checkpoint_out_calibration,
    mean_primary_brier,
    run_blackout_stress_test,
    run_containment_benchmark,
    run_scenario_causal,
    run_wind_misspecification_test,
)
from src.blackout.forecast import MultiTargetCalibrator
from src.blackout.optimizer import assign_probabilistic_targets, create_blackout_units
from src.blackout.packets import load_thermal_packets, load_weather_packets
from src.blackout.reliability import clean_weather_packets, fit_source_reliability


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return None if np.isnan(obj) or np.isinf(obj) else float(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def _verify_submission_df(
    df: pd.DataFrame,
    scenario_id: str,
    cutoffs: List[int],
    burnable_mask: np.ndarray,
) -> Dict[str, Any]:
    from src.blackout.data import rc_to_cell_id

    prob_cols = [
        "p_burning_now",
        "p_affected_now",
        "p_burning_3",
        "p_affected_3",
        "p_new_affected_3",
        "p_burning_6",
        "p_affected_6",
        "p_new_affected_6",
    ]
    n_expected = len(cutoffs) * 4096
    nan_count = int(df[prob_cols].isna().sum().sum())
    oob_count = int(((df[prob_cols] < 0.0) | (df[prob_cols] > 1.0)).sum().sum())
    dup_pairs = int(df.duplicated(subset=["scenario_id", "cutoff_step", "cell_id"]).sum())
    unique_cutoffs = sorted(df["cutoff_step"].astype(int).unique().tolist())
    unique_cells = int(df["cell_id"].nunique())
    unique_scenarios = sorted(df["scenario_id"].astype(str).unique().tolist())

    # Check non-burnable cells are strictly 0
    rows, cols = burnable_mask.shape
    non_burn_cells = {rc_to_cell_id(r, c, rows, cols) for r, c in np.argwhere(~burnable_mask)}
    nb_df = df[df["cell_id"].isin(non_burn_cells)]
    nb_nonzero = int((nb_df[prob_cols] > 1e-6).sum().sum())

    v_new3_aff = int(((df["p_affected_now"] >= 1.0 - 1e-6) & (df["p_new_affected_3"] > 1e-6)).sum())
    v_new6_aff = int(((df["p_affected_now"] >= 1.0 - 1e-6) & (df["p_new_affected_6"] > 1e-6)).sum())
    v_new3_gt_a3 = int((df["p_new_affected_3"] > df["p_affected_3"] + 1e-6).sum())
    v_new6_gt_a6 = int((df["p_new_affected_6"] > df["p_affected_6"] + 1e-6).sum())
    v_new6_lt_new3 = int((df["p_new_affected_6"] + 1e-6 < df["p_new_affected_3"]).sum())
    v_mono_a = int(
        ((df["p_affected_now"] + 1e-6 < df["p_burning_now"])
         | (df["p_affected_3"] + 1e-6 < df["p_affected_now"])
         | (df["p_affected_6"] + 1e-6 < df["p_affected_3"])).sum()
    )
    return {
        "scenario_id": scenario_id,
        "rows": int(len(df)),
        "expected_rows": int(n_expected),
        "unique_scenarios": unique_scenarios,
        "unique_cutoffs": unique_cutoffs,
        "unique_cells": unique_cells,
        "duplicate_key_pairs": dup_pairs,
        "non_burnable_nonzero": nb_nonzero,
        "nan_count": nan_count,
        "out_of_bounds_count": oob_count,
        "consistency_violations": v_new3_aff + v_new6_aff + v_new3_gt_a3 + v_new6_gt_a6 + v_new6_lt_new3 + v_mono_a,
        "passed_all_checks": bool(
            len(df) == n_expected
            and unique_scenarios == [scenario_id]
            and unique_cutoffs == sorted(cutoffs)
            and unique_cells == 4096
            and dup_pairs == 0
            and nb_nonzero == 0
            and nan_count == 0
            and oob_count == 0
            and (v_new3_aff + v_new6_aff + v_new3_gt_a3 + v_new6_gt_a6 + v_new6_lt_new3 + v_mono_a) == 0
        ),
    }


def _compute_unit_moves_snapshot(forecasts, landscape, resources_df) -> Dict[str, List[Dict[str, Any]]]:
    moves_by_cutoff: Dict[str, List[Dict[str, Any]]] = {}
    for fc in forecasts:
        units, names = create_blackout_units(resources_df)
        moves = assign_probabilistic_targets(units, names, fc, landscape)
        moves_by_cutoff[str(fc.cutoff_step)] = [
            {
                "unit_id": m.unit_id,
                "start_row": m.start_rc[0],
                "start_col": m.start_rc[1],
                "start_cell": m.start_cell,
                "target_row": m.target_rc[0] if m.target_rc else None,
                "target_col": m.target_rc[1] if m.target_rc else None,
                "target_cell": m.target_cell,
                "next_row": m.next_rc[0],
                "next_col": m.next_rc[1],
                "next_cell": m.next_cell,
                "role": m.role,
                "score": m.score,
                "charges_remaining": m.charges_remaining,
                "cooldown_steps": m.cooldown_steps,
            }
            for m in moves
        ]
    return moves_by_cutoff


def main() -> None:
    parser = argparse.ArgumentParser(description="Run THE BLACKOUT offline pipeline.")
    parser.add_argument("--data-dir", type=str, default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--output-dir", type=str, default="outputs")
    parser.add_argument("--ensemble-size", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quick", action="store_true", help="Fast mode (ensemble_size=12, skips stress & wind-misspec tests).")
    args = parser.parse_args()

    t0 = time.perf_counter()
    data_dir = Path(args.data_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ens_size = 12 if args.quick else max(4, int(args.ensemble_size))
    print(f"[Blackout] Mode={'QUICK' if args.quick else 'FULL'} | ensemble_size={ens_size} | seed={args.seed}")

    # 1. Load datasets (relative paths, fully offline)
    catalog_df = load_scenario_catalog(data_dir)
    checkpoints_df = load_checkpoints(data_dir)
    cal_truth_df = load_calibration_truth(data_dir)
    resources_df = load_resources(data_dir)
    thermal_df = load_thermal_packets(data_dir / "thermal_packets.csv")
    weather_df = load_weather_packets(data_dir / "weather_packets.csv")

    hist_spread_params = fit_spread_physics_from_history(data_dir=data_dir)
    # CA spread coefficients calibrated on CAL01 only (fixed before touching BLIND01/BLIND02)
    cal_spread_params = dict(DEFAULT_CAL01_SPREAD_PARAMS)
    sim_config = build_blackout_sim_config(spread_params=cal_spread_params, max_steps=73, base_seed=args.seed)
    landscape, terrain_summary = load_blackout_landscape(
        data_dir=data_dir,
        ignition_cell="C2015",
        seed=args.seed,
        p_base_scale=cal_spread_params["p_base_scale"],
    )
    bmask = landscape.fuel != 0

    print(
        f"[Blackout] Terrain loaded: {terrain_summary.unique_cells} cells "
        f"(dups removed={terrain_summary.duplicates_removed}, ft->m={terrain_summary.elevation_ft_converted}, "
        f"fd imputed={terrain_summary.fuel_density_sentinel_imputed}, fm imputed={terrain_summary.fuel_moisture_null_imputed})"
    )

    # 2. Fit source reliability STRICTLY on CAL01
    source_profiles = fit_source_reliability(thermal_df, cal_truth_df, scenario_id="CAL01")
    cal_cutoffs = sorted(checkpoints_df[checkpoints_df["scenario_id"] == "CAL01"]["cutoff_step"].astype(int).tolist())
    truth_by_cutoff = {t: truth_grid_at_cutoff(cal_truth_df, t, "CAL01") for t in cal_cutoffs}

    print("[Blackout] Source reliability (fitted on CAL01 only):")
    for sid, prof in source_profiles.items():
        print(
            f"  {sid:8s}: acc={prof.accuracy_at_0_5:.3f} fpr={prof.fpr_at_0_5:.3f} "
            f"fnr={prof.fnr_at_0_5:.3f} dropout={prof.dropout_rate:.3f} weight={prof.reliability_weight:.3f}"
        )

    # 3. CAL01 evaluations & baselines
    est_cfg = EstimatorConfig(ensemble_size=ens_size, seed=args.seed, assimilate=True, use_reliability_weights=True)
    est_cfg_no_assim = EstimatorConfig(ensemble_size=ens_size, seed=args.seed, assimilate=False, use_reliability_weights=False)
    est_cfg_unweighted = EstimatorConfig(ensemble_size=ens_size, seed=args.seed, assimilate=True, use_reliability_weights=False)

    print("[Blackout] Running CAL01 persistence baseline...")
    pers_fcs = build_persistence_forecasts(thermal_df, "CAL01", cal_cutoffs, landscape, source_profiles)
    m_pers = evaluate_forecasts(pers_fcs, truth_by_cutoff, bmask)

    print("[Blackout] Running CAL01 no-assimilation baseline...")
    noa_fcs, _, _, _ = run_scenario_causal(
        "CAL01", cal_cutoffs, thermal_df, weather_df, landscape, sim_config, est_cfg_no_assim, source_profiles, use_reliability_cleaning=True
    )
    m_noa = evaluate_forecasts(noa_fcs, truth_by_cutoff, bmask)

    print("[Blackout] Running CAL01 unweighted-assimilation baseline...")
    unw_fcs, _, _, _ = run_scenario_causal(
        "CAL01", cal_cutoffs, thermal_df, weather_df, landscape, sim_config, est_cfg_unweighted, source_profiles, use_reliability_cleaning=False
    )
    m_unw = evaluate_forecasts(unw_fcs, truth_by_cutoff, bmask)

    print("[Blackout] Running CAL01 full reliability-weighted particle filter...")
    cal_raw_fcs, cal_meta, cal_anom_logs, cal_cov_logs = run_scenario_causal(
        "CAL01", cal_cutoffs, thermal_df, weather_df, landscape, sim_config, est_cfg, source_profiles, use_reliability_cleaning=True
    )
    m_raw = evaluate_forecasts(cal_raw_fcs, truth_by_cutoff, bmask, include_reliability_curves=True)

    # Honest leave-one-checkpoint-out calibration evaluation on CAL01
    cal_oof_fcs = leave_one_checkpoint_out_calibration(cal_raw_fcs, truth_by_cutoff, bmask)
    m_oof_cal = evaluate_forecasts(cal_oof_fcs, truth_by_cutoff, bmask, include_reliability_curves=True)

    # Fit final calibrator strictly on CAL01 (fixed before touching BLIND01/BLIND02!)
    final_calibrator = MultiTargetCalibrator().fit(cal_raw_fcs, truth_by_cutoff, bmask)
    cal_final_fcs = [final_calibrator.apply(fc, bmask) for fc in cal_raw_fcs]

    # LOCO blend between PF_raw and no_assimilation (blend weight chosen on CAL01 only)
    blend_oof_fcs, blend_alpha_pf, blend_folds = evaluate_loco_blend(cal_raw_fcs, noa_fcs, truth_by_cutoff, bmask)
    m_blend = evaluate_forecasts(blend_oof_fcs, truth_by_cutoff, bmask, include_reliability_curves=False)

    # Select winning variant STRICTLY on CAL01 by mean Brier across the 4 primary truth targets
    variant_scores = {
        "persistence": mean_primary_brier(m_pers),
        "no_assimilation": mean_primary_brier(m_noa),
        "unweighted_assimilation": mean_primary_brier(m_unw),
        "blackout_pf_raw": mean_primary_brier(m_raw),
        "blackout_pf_calibrated_loco_cv": mean_primary_brier(m_oof_cal),
        "blend_pf_no_assim_loco_cv": mean_primary_brier(m_blend),
    }
    selected_variant = min(variant_scores, key=variant_scores.get)
    print(f"[Blackout] CAL01 mean primary Brier scores: { {k: round(v, 5) for k, v in variant_scores.items()} }")
    print(f"[Blackout] Selected variant for BLIND submission (CAL01 only): {selected_variant} (alpha_pf={blend_alpha_pf})")

    # Stress test & wind-misspecification test (full mode only so --quick stays snappy)
    stress_results: List[Dict[str, Any]] = []
    wind_misspec_results: Dict[str, Any] = {}
    if not args.quick:
        print("[Blackout] Running CAL01 blackout stress test...")
        stress_results = run_blackout_stress_test(
            cal_cutoffs, thermal_df, weather_df, truth_by_cutoff, landscape, sim_config, est_cfg, source_profiles
        )
        print("[Blackout] Running CAL01 wind-misspecification test...")
        wind_misspec_results = run_wind_misspecification_test(
            cal_cutoffs, thermal_df, weather_df, truth_by_cutoff, landscape, sim_config, est_cfg, source_profiles
        )

    # Containment comparison on CAL01-matched simulation (uses selected CAL01 variant maps)
    print("[Blackout] Running CAL01 containment comparison...")
    if selected_variant == "no_assimilation":
        containment_fcs = noa_fcs
    elif selected_variant == "blackout_pf_raw":
        containment_fcs = cal_raw_fcs
    elif selected_variant == "blend_pf_no_assim_loco_cv":
        containment_fcs = [_blend_two_forecasts(fp, fn, blend_alpha_pf, bmask) for fp, fn in zip(cal_raw_fcs, noa_fcs)]
    else:
        containment_fcs = cal_final_fcs
    containment_results = run_containment_benchmark(
        landscape, sim_config, resources_df, weather_df, containment_fcs, seed=args.seed
    )

    # 4. Process BLIND01 and BLIND02 EXACTLY ONCE with parameters fixed from CAL01
    viz_arrays: Dict[str, np.ndarray] = {"terrain_fuel": landscape.fuel, "terrain_asset": landscape.asset_value}
    viz_meta: Dict[str, Any] = {
        "mode": "quick" if args.quick else "full",
        "ensemble_size": ens_size,
        "seed": int(args.seed),
        "scenarios": {},
    }
    submission_checks: Dict[str, Any] = {}
    all_anom_logs: List[pd.DataFrame] = list(cal_anom_logs)
    all_cov_logs: List[pd.DataFrame] = list(cal_cov_logs)
    blind_meta: Dict[str, List[Dict[str, Any]]] = {}

    # Cache CAL01 viz using selected variant
    for fc in containment_fcs:
        pfx = f"CAL01_T{fc.cutoff_step}"
        for k, arr in fc.to_dict_maps().items():
            viz_arrays[f"{pfx}_{k}"] = arr.astype(np.float32)
        viz_arrays[f"{pfx}_uncertainty_now"] = fc.uncertainty_now.astype(np.float32)
        viz_arrays[f"{pfx}_uncertainty_new_6"] = fc.uncertainty_new_6.astype(np.float32)
    viz_meta["scenarios"]["CAL01"] = {
        "cutoffs": cal_cutoffs,
        "meta": cal_meta,
        "unit_moves": _compute_unit_moves_snapshot(containment_fcs, landscape, resources_df),
    }

    for blind_sid in ("BLIND01", "BLIND02"):
        b_cutoffs = sorted(checkpoints_df[checkpoints_df["scenario_id"] == blind_sid]["cutoff_step"].astype(int).tolist())
        print(f"[Blackout] Processing {blind_sid} ONCE at checkpoints {b_cutoffs} using {selected_variant} (params fixed from CAL01)...")
        b_pf_fcs, b_meta, b_anom, b_cov = run_scenario_causal(
            blind_sid, b_cutoffs, thermal_df, weather_df, landscape, sim_config, est_cfg, source_profiles, use_reliability_cleaning=True
        )
        if selected_variant == "no_assimilation":
            b_final_fcs, _, _, _ = run_scenario_causal(
                blind_sid, b_cutoffs, thermal_df, weather_df, landscape, sim_config, est_cfg_no_assim, source_profiles, use_reliability_cleaning=True
            )
        elif selected_variant == "blackout_pf_raw":
            b_final_fcs = b_pf_fcs
        elif selected_variant == "unweighted_assimilation":
            b_final_fcs, _, _, _ = run_scenario_causal(
                blind_sid, b_cutoffs, thermal_df, weather_df, landscape, sim_config, est_cfg_unweighted, source_profiles, use_reliability_cleaning=False
            )
        elif selected_variant == "blend_pf_no_assim_loco_cv":
            b_noa_fcs, _, _, _ = run_scenario_causal(
                blind_sid, b_cutoffs, thermal_df, weather_df, landscape, sim_config, est_cfg_no_assim, source_profiles, use_reliability_cleaning=True
            )
            b_final_fcs = [_blend_two_forecasts(fp, fn, blend_alpha_pf, bmask) for fp, fn in zip(b_pf_fcs, b_noa_fcs)]
        else:
            b_final_fcs = [final_calibrator.apply(fc, bmask) for fc in b_pf_fcs]
        sub_df = pd.concat([fc.to_dataframe() for fc in b_final_fcs], ignore_index=True)
        sub_path = out_dir / f"blackout_{blind_sid}_submission.csv"
        sub_df.to_csv(sub_path, index=False)
        chk = _verify_submission_df(sub_df, blind_sid, b_cutoffs, bmask)
        submission_checks[blind_sid] = {"path": str(sub_path).replace("\\", "/"), "submitted_variant": selected_variant, **chk}
        print(f"  -> Wrote {sub_path} ({chk['rows']} rows, passed={chk['passed_all_checks']}, violations={chk['consistency_violations']}, nan={chk['nan_count']})")

        blind_meta[blind_sid] = b_meta
        all_anom_logs.extend(b_anom)
        all_cov_logs.extend(b_cov)

        for fc in b_final_fcs:
            pfx = f"{blind_sid}_T{fc.cutoff_step}"
            for k, arr in fc.to_dict_maps().items():
                viz_arrays[f"{pfx}_{k}"] = arr.astype(np.float32)
            viz_arrays[f"{pfx}_uncertainty_now"] = fc.uncertainty_now.astype(np.float32)
            viz_arrays[f"{pfx}_uncertainty_new_6"] = fc.uncertainty_new_6.astype(np.float32)
        viz_meta["scenarios"][blind_sid] = {
            "cutoffs": b_cutoffs,
            "meta": b_meta,
            "unit_moves": _compute_unit_moves_snapshot(b_final_fcs, landscape, resources_df),
        }

    # 5. Save reliability report & anomaly log (from final checkpoint view per scenario to avoid duplicate logging)
    if all_anom_logs:
        full_anom = pd.concat(all_anom_logs, ignore_index=True)
        # Deduplicate to latest cutoff view per (scenario_id, packet_id, reason) for compact actionable report
        last_anom = full_anom.sort_values("cutoff_step").drop_duplicates(subset=["scenario_id", "packet_id", "action", "reason"], keep="last")
        anom_csv_path = out_dir / "blackout_reliability_log.csv"
        last_anom.to_csv(anom_csv_path, index=False)
        reason_counts = last_anom.groupby(["scenario_id", "action", "reason"]).size().reset_index(name="count").to_dict("records")
    else:
        last_anom = pd.DataFrame()
        reason_counts = []

    if all_cov_logs:
        full_cov = pd.concat(all_cov_logs, ignore_index=True)
        last_cov = full_cov.sort_values("cutoff_step").drop_duplicates(subset=["scenario_id", "source_id", "ev_bin"], keep="last")
        flagged_cov = last_cov[last_cov["lost_coverage"] | last_cov["sudden_bias"]].to_dict("records")
    else:
        flagged_cov = []

    _, w_anom = clean_weather_packets(weather_df)
    w_reason_counts = w_anom.groupby(["scenario_id", "action", "reason"]).size().reset_index(name="count").to_dict("records") if len(w_anom) else []

    reliability_report = {
        "fitted_on": "CAL01",
        "terrain_quality": {
            "raw_rows": terrain_summary.raw_rows,
            "unique_cells": terrain_summary.unique_cells,
            "duplicates_removed": terrain_summary.duplicates_removed,
            "elevation_ft_converted": terrain_summary.elevation_ft_converted,
            "fuel_density_sentinel_imputed": terrain_summary.fuel_density_sentinel_imputed,
            "fuel_moisture_null_imputed": terrain_summary.fuel_moisture_null_imputed,
        },
        "source_profiles_cal01": {k: v.to_dict() for k, v in source_profiles.items()},
        "thermal_anomaly_summary": reason_counts,
        "thermal_flagged_windows": flagged_cov,
        "weather_anomaly_summary": w_reason_counts,
        "total_logged_thermal_events": int(len(last_anom)),
    }
    rel_path = out_dir / "blackout_reliability_report.json"
    rel_path.write_text(json.dumps(_json_safe(reliability_report), indent=2), encoding="utf-8")

    # 6. Save compact viz cache for Streamlit Blackout tab
    np.savez_compressed(out_dir / "blackout_viz_cache.npz", **viz_arrays)
    (out_dir / "blackout_viz_meta.json").write_text(json.dumps(_json_safe(viz_meta), indent=2), encoding="utf-8")

    # 7. Save main results JSON
    elapsed_s = round(time.perf_counter() - t0, 2)
    results = {
        "mission": "THE BLACKOUT",
        "mode": "quick" if args.quick else "full",
        "elapsed_seconds": elapsed_s,
        "seed": int(args.seed),
        "ensemble_size": ens_size,
        "spread_params_from_history": hist_spread_params,
        "spread_params_cal01": cal_spread_params,
        "calibrator_cal01": final_calibrator.to_dict(),
        "cal01_metrics": {
            "persistence": m_pers,
            "no_assimilation": m_noa,
            "unweighted_assimilation": m_unw,
            "blackout_pf_raw": m_raw,
            "blackout_pf_calibrated_loco_cv": m_oof_cal,
            "blend_pf_no_assim_loco_cv": m_blend,
        },
        "cal01_variant_selection": {
            "criterion": "mean_brier_across_4_primary_targets_CAL01_only",
            "scores": {k: round(v, 5) for k, v in variant_scores.items()},
            "selected_variant": selected_variant,
            "blend_final_alpha_pf": blend_alpha_pf,
            "blend_loco_folds": blend_folds,
        },
        "cal01_checkpoint_meta": cal_meta,
        "cal01_stress_test": stress_results,
        "cal01_wind_misspecification_test": wind_misspec_results,
        "cal01_containment_comparison": containment_results,
        "blind_runs": {
            "policy": "processed_once_fixed_from_CAL01",
            "submitted_variant": selected_variant,
            "meta": blind_meta,
            "submission_checks": submission_checks,
        },
        "artifacts": {
            "blind01_submission": str(out_dir / "blackout_BLIND01_submission.csv").replace("\\", "/"),
            "blind02_submission": str(out_dir / "blackout_BLIND02_submission.csv").replace("\\", "/"),
            "reliability_report": str(rel_path).replace("\\", "/"),
            "reliability_log_csv": str(out_dir / "blackout_reliability_log.csv").replace("\\", "/"),
            "viz_cache": str(out_dir / "blackout_viz_cache.npz").replace("\\", "/"),
            "viz_meta": str(out_dir / "blackout_viz_meta.json").replace("\\", "/"),
        },
    }
    res_path = out_dir / "blackout_results.json"
    res_path.write_text(json.dumps(_json_safe(results), indent=2), encoding="utf-8")

    print(f"\n[Blackout] Done in {elapsed_s:.2f}s. Saved {res_path}")
    print("[Blackout] CAL01 summary (LOCO-calibrated PF vs raw PF vs baselines):")
    for tgt in ("p_burning_now", "p_affected_now", "p_new_affected_3", "p_new_affected_6"):
        print(
            f"  {tgt:17s} | "
            f"pers_B={m_pers[tgt]['brier']:.4f} | "
            f"noA_B={m_noa[tgt]['brier']:.4f} AUC={m_noa[tgt]['roc_auc']:.3f} | "
            f"unw_B={m_unw[tgt]['brier']:.4f} AUC={m_unw[tgt]['roc_auc']:.3f} | "
            f"pfRaw_B={m_raw[tgt]['brier']:.4f} AUC={m_raw[tgt]['roc_auc']:.3f} | "
            f"pfCal_B={m_oof_cal[tgt]['brier']:.4f} AUC={m_oof_cal[tgt]['roc_auc']:.3f} PR={m_oof_cal[tgt]['pr_auc']:.3f}"
        )
    print("[Blackout] CAL01 containment comparison:")
    for row in containment_results:
        print(
            f"  {row['policy']:16s}: burned={row['burned_ha']:4d} ha, "
            f"assets={row['assets_burned']:6.2f}, chg={row['charges_used']:2d}, "
            f"violations={row['burning_violations']}"
        )


if __name__ == "__main__":
    main()

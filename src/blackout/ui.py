"""Streamlit UI component for the 'Blackout' mission tab (reads cached offline outputs)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st


def _load_blackout_artifacts(outputs_dir: Path) -> Optional[Dict[str, Any]]:
    res_path = outputs_dir / "blackout_results.json"
    rel_path = outputs_dir / "blackout_reliability_report.json"
    meta_path = outputs_dir / "blackout_viz_meta.json"
    cache_path = outputs_dir / "blackout_viz_cache.npz"
    if not (res_path.exists() and meta_path.exists() and cache_path.exists()):
        return None
    results = json.loads(res_path.read_text(encoding="utf-8"))
    viz_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    rel_report = json.loads(rel_path.read_text(encoding="utf-8")) if rel_path.exists() else {}
    with np.load(cache_path) as data:
        arrays = {k: data[k] for k in data.files}
    return {
        "results": results,
        "viz_meta": viz_meta,
        "rel_report": rel_report,
        "arrays": arrays,
    }


def _heatmap_fig(
    arr: np.ndarray,
    title: str,
    colorscale: str = "YlOrRd",
    zmin: float = 0.0,
    zmax: float = 1.0,
    unit_moves: Optional[list] = None,
) -> go.Figure:
    fig = go.Figure(
        data=go.Heatmap(
            z=arr,
            colorscale=colorscale,
            zmin=zmin,
            zmax=zmax,
            colorbar=dict(title="P", len=0.82),
            hovertemplate="row=%{y}, col=%{x}<br>val=%{z:.3f}<extra></extra>",
        )
    )
    if unit_moves:
        for m in unit_moves:
            if m.get("target_row") is not None and m.get("target_col") is not None:
                fig.add_trace(
                    go.Scatter(
                        x=[m["start_col"], m["target_col"]],
                        y=[m["start_row"], m["target_row"]],
                        mode="lines",
                        line=dict(color="#06b6d4" if m.get("role") == "scout" else "#22d3ee", width=1.6, dash="dot"),
                        showlegend=False,
                        hoverinfo="skip",
                    )
                )
        sx = [m["start_col"] for m in unit_moves]
        sy = [m["start_row"] for m in unit_moves]
        labels = [f"{m['unit_id']} ({m['role']})" for m in unit_moves]
        fig.add_trace(
            go.Scatter(
                x=sx,
                y=sy,
                mode="markers+text",
                text=[m["unit_id"] for m in unit_moves],
                textposition="top center",
                textfont=dict(size=9, color="#ffffff"),
                marker=dict(size=9, color="#38bdf8", symbol="triangle-up", line=dict(color="#0f172a", width=1)),
                name="Units (U1–U6)",
                hovertext=labels,
                hoverinfo="text",
            )
        )
    fig.update_layout(
        title=title,
        height=340,
        margin=dict(l=18, r=18, t=38, b=18),
        yaxis=dict(autorange="reversed", scaleanchor="x", title="row (+S)"),
        xaxis=dict(title="col (+E)"),
    )
    return fig


def render_blackout_tab(project_root: Path) -> None:
    """Render the Blackout mission tab inside the Streamlit app."""
    st.subheader("THE BLACKOUT — Resilient Wildfire Intelligence")
    st.caption(
        "Causal packet assimilation (`available_step <= T`), source reliability weighting (CAL01-only), "
        "particle-filter reconstruction, calibrated +30/+60 min forecasts, and uncertainty-aware unit tasking."
    )

    bundle = _load_blackout_artifacts(project_root / "outputs")
    if bundle is None:
        st.warning(
            "No Blackout outputs found yet. Run `python run_blackout.py --quick` (or `python run_blackout.py`) "
            "offline to generate the cached scenario forecasts and CAL01 metrics."
        )
        return

    results = bundle["results"]
    viz_meta = bundle["viz_meta"]
    rel_report = bundle["rel_report"]
    arrays = bundle["arrays"]

    scenarios = list(viz_meta.get("scenarios", {}).keys())
    if not scenarios:
        st.info("No scenarios cached in outputs/blackout_viz_meta.json.")
        return

    c_sel1, c_sel2, c_sel3 = st.columns([1.2, 1.2, 2.0])
    with c_sel1:
        sid = st.selectbox("Scenario", options=scenarios, index=0, key="bo_scenario")
    cutoffs = viz_meta["scenarios"][sid]["cutoffs"]
    with c_sel2:
        t_cut = st.selectbox(
            "Checkpoint Step (10 min/step)",
            options=cutoffs,
            index=min(2, len(cutoffs) - 1),
            format_func=lambda x: f"T={x} ({x*10} min)",
            key="bo_cutoff",
        )

    meta_list = viz_meta["scenarios"][sid]["meta"]
    meta = next((m for m in meta_list if int(m["cutoff_step"]) == int(t_cut)), {})
    unit_moves = viz_meta["scenarios"][sid].get("unit_moves", {}).get(str(t_cut), [])

    with c_sel3:
        st.caption(
            f"Mode: `{viz_meta.get('mode')}` · Ensemble: `{viz_meta.get('ensemble_size')}` · "
            f"Seed: `{viz_meta.get('seed')}` · ESS: `{meta.get('ess', 'n/a')}` · "
            f"Wind @ T: `{meta.get('wind_speed_mps_at_cutoff', 'n/a')} m/s` → `{meta.get('wind_dir_deg_at_cutoff', 'n/a')}°`"
        )

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Packets Avail", f"{meta.get('raw_thermal_avail', 0):,}")
    k2.metric("Packets Used", f"{meta.get('clean_thermal_used', 0):,}")
    k3.metric("Exp. Burning (ha)", f"{meta.get('expected_burning_ha', 0):.1f}")
    k4.metric("Exp. New +30m (ha)", f"{meta.get('expected_new_3_ha', 0):.1f}")
    k5.metric("Exp. New +60m (ha)", f"{meta.get('expected_new_6_ha', 0):.1f}")

    pfx = f"{sid}_T{t_cut}"
    # Row 1: Reconstructed state & uncertainty
    r1c1, r1c2, r1c3 = st.columns(3)
    with r1c1:
        st.plotly_chart(
            _heatmap_fig(arrays[f"{pfx}_p_burning_now"], f"P(Active Burning) @ T={t_cut}", "Inferno", unit_moves=unit_moves),
            width="stretch",
        )
    with r1c2:
        st.plotly_chart(
            _heatmap_fig(arrays[f"{pfx}_p_affected_now"], f"P(Cumulative Affected) @ T={t_cut}", "YlOrRd"),
            width="stretch",
        )
    with r1c3:
        st.plotly_chart(
            _heatmap_fig(arrays[f"{pfx}_uncertainty_now"], f"Low-Confidence / Uncertainty (4p(1-p)) @ T={t_cut}", "Magma"),
            width="stretch",
        )

    # Row 2: +30 min & +60 min forecasts
    r2c1, r2c2, r2c3 = st.columns(3)
    with r2c1:
        st.plotly_chart(
            _heatmap_fig(arrays[f"{pfx}_p_new_affected_3"], f"Forecast P(Newly Affected) +30 min", "Oranges"),
            width="stretch",
        )
    with r2c2:
        st.plotly_chart(
            _heatmap_fig(arrays[f"{pfx}_p_new_affected_6"], f"Forecast P(Newly Affected) +60 min", "Reds"),
            width="stretch",
        )
    with r2c3:
        st.plotly_chart(
            _heatmap_fig(arrays[f"{pfx}_uncertainty_new_6"], "Forecast Uncertainty (+60 min)", "Viridis"),
            width="stretch",
        )

    # Unit moves table
    st.markdown("**Probabilistic Unit Tasking (`core_reference/resources.csv`: U1–U6)**")
    if unit_moves:
        df_m = pd.DataFrame(
            [
                {
                    "Unit": m["unit_id"],
                    "Role": m["role"],
                    "Start": m["start_cell"],
                    "Target": m["target_cell"] or "—",
                    "Next Safe Cell": m["next_cell"],
                    "Score": m["score"],
                    "Charges": m["charges_remaining"],
                    "Cooldown (steps)": m["cooldown_steps"],
                }
                for m in unit_moves
            ]
        )
        st.dataframe(df_m, width="stretch", hide_index=True)

    # Sensor coverage & reliability flags
    st.markdown("**Sensor Reliability & Blackout / Sudden-Bias Flags**")
    prof_dict = rel_report.get("source_profiles_cal01", {})
    if prof_dict:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Source": s,
                        "CAL01 Acc@0.5": v["accuracy_at_0_5"],
                        "FPR": v["fpr_at_0_5"],
                        "FNR": v["fnr_at_0_5"],
                        "Bias": v["bias"],
                        "Dropout": v["dropout_rate"],
                        "Reliability Weight": v["reliability_weight"],
                    }
                    for s, v in prof_dict.items()
                ]
            ),
            width="stretch",
            hide_index=True,
        )

    flagged = [w for w in rel_report.get("thermal_flagged_windows", []) if w.get("scenario_id") == sid]
    if flagged:
        with st.expander(f"Flagged Lost-Coverage / Sudden-Bias Windows ({sid}: {len(flagged)})", expanded=False):
            st.dataframe(pd.DataFrame(flagged), width="stretch", hide_index=True)

    # CAL01 benchmark metrics summary
    with st.expander("CAL01 Benchmark Metrics & Containment Comparison", expanded=False):
        m_all = results.get("cal01_metrics", {})
        rows = []
        for method_name, m_dict in m_all.items():
            for tgt in ("p_burning_now", "p_affected_now", "p_new_affected_3", "p_new_affected_6"):
                t = m_dict.get(tgt)
                if t:
                    rows.append(
                        {
                            "Method": method_name,
                            "Target": tgt,
                            "Brier": t["brier"],
                            "Log-loss": t["logloss"],
                            "ROC-AUC": t["roc_auc"],
                            "PR-AUC": t["pr_auc"],
                            "ECE": t["ece"],
                        }
                    )
        if rows:
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

        cont = results.get("cal01_containment_comparison", [])
        if cont:
            st.markdown("**Containment Comparison (CAL01-matched simulation)**")
            st.dataframe(pd.DataFrame(cont), width="stretch", hide_index=True)

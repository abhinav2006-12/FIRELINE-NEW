"""Offline Streamlit + Plotly dashboard for Fireline.

Run from repository root:
    streamlit run fireline/app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# Ensure repo root is importable when launched via `streamlit run fireline/app.py`
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from fireline.evaluate import FrameSnapshot, evaluate_policies, run_episode
from fireline.preprocess import (
    BURNED,
    BURNING,
    NON_BURNABLE,
    SUPPRESSED,
    UNBURNED,
    Landscape,
    clone_config,
    generate_landscape,
    load_config,
    project_root,
    wind_vector,
)
from fireline.risk_model import load_risk_model, train_risk_model
from fireline.simulator import generate_wind_series
from src.blackout.ui import render_blackout_tab
from src.briefing import get_briefing
from src.chat import SUGGESTED_QUESTIONS, answer as commander_answer, build_context as build_chat_context


def _hex_to_rgb(hex_color: str) -> Tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def _render_grid_figure(
    frame: FrameSnapshot,
    landscape: Landscape,
    config: Dict[str, Any],
    title: str,
    show_targets: bool = True,
    show_contours: bool = True,
) -> go.Figure:
    """Build interactive Plotly map for a single simulation step."""
    rows, cols = frame.state.shape
    rgb = np.zeros((rows, cols, 3), dtype=np.uint8)

    # Color unburned cells by fuel type
    fuel_colors = config["fuel"]["colors"]
    for code, hex_c in fuel_colors.items():
        mask = (frame.state == UNBURNED) & (landscape.fuel == int(code))
        rgb[mask] = _hex_to_rgb(hex_c)

    rgb[frame.state == NON_BURNABLE] = (100, 116, 139)   # slate
    rgb[frame.state == BURNING] = (239, 68, 68)          # vivid fire red
    rgb[frame.state == BURNED] = (31, 41, 55)            # dark charcoal
    rgb[frame.state == SUPPRESSED] = (14, 165, 233)      # cyan retardant line

    fig = go.Figure()
    fig.add_trace(
        go.Image(
            z=rgb,
            hovertemplate="row=%{y}, col=%{x}<extra></extra>",
        )
    )

    if show_contours:
        fig.add_trace(
            go.Contour(
                z=landscape.elevation_m,
                showscale=False,
                contours=dict(coloring="none", size=60),
                line=dict(color="rgba(255,255,255,0.22)", width=0.8),
                hoverinfo="skip",
            )
        )

    # Unit target assignment vectors
    role_colors = {
        "front": "#fb7185",
        "flank": "#fbbf24",
        "rear": "#cbd5e1",
        "nearest": "#c084fc",
        "evacuate": "#f97316",
        "idle": "#94a3b8",
    }

    if show_targets:
        for uid, ur, uc, tgt, role in zip(
            frame.unit_ids,
            frame.unit_rows,
            frame.unit_cols,
            frame.unit_targets,
            frame.unit_roles,
        ):
            if tgt is None:
                continue
            tr, tc = tgt
            fig.add_trace(
                go.Scatter(
                    x=[uc, tc],
                    y=[ur, tr],
                    mode="lines",
                    line=dict(color=role_colors.get(role, "#e2e8f0"), width=1.5, dash="dot"),
                    hoverinfo="skip",
                    showlegend=False,
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=[tc],
                    y=[tr],
                    mode="markers",
                    marker=dict(
                        symbol="x",
                        size=7,
                        color=role_colors.get(role, "#ffffff"),
                    ),
                    hovertemplate=f"Target U{uid} ({role})<br>row=%{{y}}, col=%{{x}}<extra></extra>",
                    showlegend=False,
                )
            )

    # Unit markers
    if frame.unit_ids:
        marker_colors = [role_colors.get(r, "#38bdf8") for r in frame.unit_roles]
        hover_txt = [
            f"Unit {uid}<br>Role: {role}<br>Charges: {chg}<br>Cooldown: {cd}<br>(row={ur}, col={uc})"
            for uid, role, chg, cd, ur, uc in zip(
                frame.unit_ids,
                frame.unit_roles,
                frame.unit_charges,
                frame.unit_cooldowns,
                frame.unit_rows,
                frame.unit_cols,
            )
        ]
        fig.add_trace(
            go.Scatter(
                x=frame.unit_cols,
                y=frame.unit_rows,
                mode="markers+text",
                text=[str(i) for i in frame.unit_ids],
                textposition="top center",
                textfont=dict(size=9, color="white"),
                marker=dict(
                    symbol="diamond",
                    size=11,
                    color=marker_colors,
                    line=dict(color="white", width=1.4),
                ),
                hovertext=hover_txt,
                hoverinfo="text",
                name="Units",
                showlegend=False,
            )
        )

    # Wind arrow indicator in top-left corner
    wdr, wdc = wind_vector(frame.wind_dir_deg)
    ax0, ay0 = 6.0, 6.0
    arrow_len = 4.5 + min(4.0, frame.wind_speed_mps * 0.25)
    fig.add_annotation(
        x=ax0 + wdc * arrow_len,
        y=ay0 + wdr * arrow_len,
        ax=ax0,
        ay=ay0,
        xref="x",
        yref="y",
        axref="x",
        ayref="y",
        showarrow=True,
        arrowhead=3,
        arrowsize=1.4,
        arrowwidth=2.5,
        arrowcolor="#ffffff",
    )
    fig.add_annotation(
        x=ax0,
        y=ay0 + 7.0,
        text=f"Wind {frame.wind_speed_mps:.1f} m/s @ {frame.wind_dir_deg:.0f}°",
        showarrow=False,
        font=dict(color="white", size=10),
        bgcolor="rgba(15,23,42,0.7)",
    )

    fig.update_layout(
        title=dict(text=title, font=dict(size=14)),
        xaxis=dict(title="Col (100 m / cell)", range=[-0.5, cols - 0.5], constrain="domain"),
        yaxis=dict(
            title="Row (100 m / cell)",
            range=[rows - 0.5, -0.5],
            scaleanchor="x",
            scaleratio=1,
        ),
        margin=dict(l=40, r=15, t=42, b=35),
        height=490,
    )
    return fig


def _render_risk_figure(risk_map: np.ndarray, step: int) -> go.Figure:
    fig = go.Figure(
        data=go.Heatmap(
            z=risk_map,
            colorscale="YlOrRd",
            zmin=0.0,
            zmax=1.0,
            colorbar=dict(title="P(burn)"),
            hovertemplate="row=%{y}, col=%{x}<br>Risk=%{z:.3f}<extra></extra>",
        )
    )
    fig.update_layout(
        title=f"LightGBM Burn Risk Forecast (Step {step})",
        xaxis_title="Col",
        yaxis=dict(title="Row", autorange="reversed", scaleanchor="x", scaleratio=1),
        margin=dict(l=40, r=15, t=40, b=35),
        height=390,
    )
    return fig


def _render_timeseries(histories: Dict[str, pd.DataFrame]) -> go.Figure:
    palette = {
        "no_intervention": "#94a3b8",
        "baseline": "#a855f7",
        "optimized": "#0ea5e9",
    }
    fig = go.Figure()
    for pol, df in histories.items():
        color = palette.get(pol, "#22c55e")
        fig.add_trace(
            go.Scatter(
                x=df["time_min"],
                y=df["burned_ha"],
                mode="lines",
                name=f"{pol} — burned (ha)",
                line=dict(color=color, width=2.4),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=df["time_min"],
                y=df["burning_ha"],
                mode="lines",
                name=f"{pol} — active (ha)",
                line=dict(color=color, width=1.6, dash="dash"),
            )
        )
    fig.update_layout(
        title="Wildfire Progression Over Time (1 cell = 1 ha)",
        xaxis_title="Elapsed Time (minutes)",
        yaxis_title="Area (hectares)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0),
        margin=dict(l=45, r=15, t=55, b=40),
        height=340,
    )
    return fig


@st.cache_resource(show_spinner=False)
def _cached_risk_model(model_mtime: float) -> Tuple[Any, Optional[Dict[str, Any]]]:
    del model_mtime  # cache key invalidates automatically when model file updates
    return load_risk_model(load_config())


@st.cache_data(show_spinner="Running wildfire simulation...")
def _cached_scenario(
    seed: int,
    policies: Tuple[str, ...],
    wind_speed: float,
    wind_dir: float,
    moisture_off: float,
    max_steps: int,
    u_count: int,
    u_speed: int,
    u_charges: int,
    u_radius: float,
    u_cooldown: int,
    show_risk: bool,
    model_mtime: float,
) -> Tuple[Landscape, Dict[str, Tuple[Dict[str, Any], pd.DataFrame, List[FrameSnapshot]]]]:
    cfg = load_config()
    run_cfg = clone_config(cfg)
    run_cfg["grid"]["max_steps"] = int(max_steps)
    run_cfg["weather"]["wind_speed_mps"] = float(wind_speed)
    run_cfg["weather"]["wind_dir_deg"] = float(wind_dir)
    run_cfg["units"].update(
        {
            "count": int(u_count),
            "speed": int(u_speed),
            "charges": int(u_charges),
            "radius": float(u_radius),
            "cooldown": int(u_cooldown),
        }
    )
    risk_booster, _ = _cached_risk_model(model_mtime)
    landscape = generate_landscape(
        run_cfg,
        seed=seed,
        moisture_offset=moisture_off,
        wind_dir_deg=wind_dir,
        unit_count=u_count,
    )
    wind_series = generate_wind_series(
        run_cfg, max_steps=max_steps, seed=seed, base_speed_mps=wind_speed, base_dir_deg=wind_dir
    )
    results: Dict[str, Tuple[Dict[str, Any], pd.DataFrame, List[FrameSnapshot]]] = {}
    for pol in policies:
        results[pol] = run_episode(
            config=run_cfg,
            policy=pol,
            seed=seed,
            landscape=landscape,
            wind_series=wind_series,
            risk_booster=risk_booster,
            record_frames=True,
            record_risk_maps=show_risk and (pol == policies[-1]),
        )
    return landscape, results


def _model_mtime(config: Dict[str, Any]) -> float:
    m_path = project_root() / config["risk_model"]["model_path"]
    return m_path.stat().st_mtime if m_path.exists() else 0.0


def _load_saved_eval(config: Dict[str, Any]) -> Tuple[Optional[pd.DataFrame], Optional[Dict[str, Any]]]:
    root = project_root()
    csv_p = root / config["evaluation"]["runs_csv"]
    json_p = root / config["evaluation"]["summary_json"]
    df = pd.read_csv(csv_p) if csv_p.exists() else None
    summary = json.loads(json_p.read_text(encoding="utf-8")) if json_p.exists() else None
    return df, summary


def _inject_fab_css() -> None:
    """Style the AI Commander launcher button as a fixed bottom-right floating button."""
    st.markdown(
        """
        <style>
        div.st-key-commander_fab {
            position: fixed;
            bottom: 24px;
            right: 24px;
            z-index: 9999;
            width: auto !important;
        }
        div.st-key-commander_fab button {
            border-radius: 999px !important;
            padding: 0.65rem 1.25rem !important;
            font-weight: 600 !important;
            background: linear-gradient(135deg, #0ea5e9 0%, #0284c7 100%) !important;
            color: #ffffff !important;
            border: 1px solid rgba(255, 255, 255, 0.28) !important;
            box-shadow: 0 8px 24px rgba(2, 132, 199, 0.42) !important;
            transition: transform 0.15s ease, box-shadow 0.15s ease !important;
        }
        div.st-key-commander_fab button:hover {
            transform: translateY(-2px);
            box-shadow: 0 12px 28px rgba(2, 132, 199, 0.55) !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.dialog("Ask the Commander", width="large")
def _render_commander_dialog(chat_context: str) -> None:
    """Floating modal dialog for the optional Gemini / built-in fallback chat."""
    st.caption(
        "Simulation Q&A only — uses Gemini when `GEMINI_API_KEY` is configured and "
        "`google-genai` is installed; otherwise uses the offline **built-in answer** fallback. "
        "Separate from the Adaption integration."
    )

    if "commander_chat_history" not in st.session_state:
        st.session_state["commander_chat_history"] = []

    st.markdown("**Suggested questions**")
    s_cols = st.columns(3)
    queued_q: Optional[str] = None
    for idx, (scol, sq) in enumerate(zip(s_cols, SUGGESTED_QUESTIONS)):
        with scol:
            if st.button(sq, key=f"commander_sugg_{idx}", width="stretch"):
                queued_q = sq

    with st.form("commander_chat_form", clear_on_submit=True):
        user_q = st.text_input(
            "Ask about the current simulation step:",
            placeholder="e.g., What is the wind doing and where are the units?",
        )
        c_send, c_clear = st.columns([4, 1])
        submitted = c_send.form_submit_button("Ask", width="stretch")
        cleared = c_clear.form_submit_button("Clear", width="stretch")

    if cleared:
        st.session_state["commander_chat_history"] = []
    elif queued_q or (submitted and user_q.strip()):
        q_text = queued_q if queued_q else user_q.strip()
        resp = commander_answer(q_text, chat_context)
        st.session_state["commander_chat_history"].append(
            {
                "question": q_text,
                "answer": resp.text,
                "source": resp.source,
                "model": resp.model,
                "note": resp.note,
            }
        )

    history_box = st.container(height=300)
    with history_box:
        if not st.session_state["commander_chat_history"]:
            st.info(
                "Click a suggested question or ask about burned area, wind, units, risk cells, or benchmark results."
            )
        else:
            for item in reversed(st.session_state["commander_chat_history"]):
                st.markdown(f"**You:** {item['question']}")
                src_label = (
                    f"Gemini (`{item['model']}`)"
                    if item["source"] == "Gemini" and item.get("model")
                    else item["source"]
                )
                note_txt = f" · _{item['note']}_" if item.get("note") else ""
                st.caption(f"Source: **{src_label}**{note_txt}")
                st.markdown(item["answer"])
                st.divider()

    with st.expander("Context provided to Commander", expanded=False):
        st.text(chat_context)


def main() -> None:
    cfg = load_config()
    st.set_page_config(page_title=cfg["app"]["title"], layout="wide")
    st.title(cfg["app"]["title"])
    st.caption("64×64 grid · 100 m cells (1 ha/cell) · 10-min steps · 8-neighbour CA · Fully offline")

    # Sidebar controls
    with st.sidebar:
        st.header("Scenario Controls")
        seed = int(st.number_input("Seed", value=int(cfg["app"]["default_seed"]), min_value=0, step=1))
        mode = st.selectbox(
            "Policy Mode",
            options=["Side-by-Side (Baseline vs Optimised)", "Optimised", "Baseline", "No Intervention"],
            index=0,
        )
        wind_speed = st.slider("Base Wind Speed (m/s)", 0.0, 16.0, float(cfg["weather"]["wind_speed_mps"]), 0.5)
        wind_dir = st.slider("Wind Direction (blowing TO deg)", 0, 355, int(cfg["weather"]["wind_dir_deg"]), 5)
        moisture_off = st.slider("Moisture Offset", -0.20, 0.30, 0.0, 0.02)
        max_steps = st.slider("Max Steps (10-min each)", 20, 160, int(cfg["grid"]["max_steps"]), 5)

        st.header("Suppression Units")
        u_count = st.slider("Unit Count", 1, 12, int(cfg["units"]["count"]), 1)
        u_speed = st.slider("Speed (cells/step)", 1, 5, int(cfg["units"]["speed"]), 1)
        u_charges = st.slider("Charges / Unit", 2, 30, int(cfg["units"]["charges"]), 1)
        u_radius = st.slider("Radius (cells)", 1.0, 3.0, float(cfg["units"]["radius"]), 0.5)
        u_cooldown = st.slider("Cooldown (steps)", 0, 5, int(cfg["units"]["cooldown"]), 1)

        st.header("Display Options")
        show_targets = st.checkbox("Show Unit Target Lines", value=True)
        show_contours = st.checkbox("Show Elevation Contours", value=True)
        show_risk = st.checkbox("Show LightGBM Risk Map", value=True)

        st.header("Risk Model")
        if st.button("Train / Refresh LightGBM Risk Model"):
            with st.spinner("Training offline LightGBM risk model on simulator rollouts..."):
                _, meta = train_risk_model(cfg, save=True)
            _cached_risk_model.clear()
            _cached_scenario.clear()
            st.success(f"Model saved! Val AUC={meta.get('metrics', {}).get('val_roc_auc', 'n/a')}")

    mtime = _model_mtime(cfg)
    risk_booster, risk_meta = _cached_risk_model(mtime)

    run_cfg = clone_config(cfg)
    run_cfg["grid"]["max_steps"] = int(max_steps)
    run_cfg["weather"]["wind_speed_mps"] = float(wind_speed)
    run_cfg["weather"]["wind_dir_deg"] = float(wind_dir)
    run_cfg["units"].update(
        {
            "count": int(u_count),
            "speed": int(u_speed),
            "charges": int(u_charges),
            "radius": float(u_radius),
            "cooldown": int(u_cooldown),
        }
    )

    _inject_fab_css()
    tab_sim, tab_eval, tab_model, tab_blackout = st.tabs(
        ["Live Simulation", "30-Seed Benchmark", "Risk Model & Config", "Blackout"]
    )

    with tab_sim:
        if mode.startswith("Side-by-Side"):
            policies_to_run = ("baseline", "optimized")
        elif mode == "Optimised":
            policies_to_run = ("optimized",)
        elif mode == "Baseline":
            policies_to_run = ("baseline",)
        else:
            policies_to_run = ("no_intervention",)

        landscape, results = _cached_scenario(
            seed=seed,
            policies=policies_to_run,
            wind_speed=float(wind_speed),
            wind_dir=float(wind_dir),
            moisture_off=float(moisture_off),
            max_steps=int(max_steps),
            u_count=int(u_count),
            u_speed=int(u_speed),
            u_charges=int(u_charges),
            u_radius=float(u_radius),
            u_cooldown=int(u_cooldown),
            show_risk=bool(show_risk),
            model_mtime=mtime,
        )

        max_frame_idx = max(len(v[2]) - 1 for v in results.values())
        step_idx = st.slider("Inspect Time Step (10 min / step)", 0, max(1, max_frame_idx), min(25, max_frame_idx))

        # KPI metrics
        cols_kpi = st.columns(len(policies_to_run))
        for col, pol in zip(cols_kpi, policies_to_run):
            metrics, _, frames = results[pol]
            fr = frames[min(step_idx, len(frames) - 1)]
            with col:
                st.subheader(pol.replace("_", " ").title())
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Final Burned (ha)", f"{metrics['burned_ha']}")
                m2.metric("Active Now (ha)", f"{fr.burning_ha}")
                m3.metric("Contain (min)", f"{metrics['containment_min']}")
                m4.metric("Violations", f"{metrics['burning_violations']}")

        # Maps
        map_cols = st.columns(len(policies_to_run))
        for col, pol in zip(map_cols, policies_to_run):
            _, _, frames = results[pol]
            fr = frames[min(step_idx, len(frames) - 1)]
            with col:
                fig = _render_grid_figure(
                    frame=fr,
                    landscape=landscape,
                    config=run_cfg,
                    title=f"{pol.replace('_', ' ').title()} — Step {fr.step} ({fr.time_min} min)",
                    show_targets=show_targets,
                    show_contours=show_contours,
                )
                st.plotly_chart(fig, width="stretch")

        # Time series & risk overlay
        ts_col, risk_col = st.columns([3, 2]) if (show_risk and risk_booster is not None) else (st.container(), None)
        with ts_col:
            histories = {pol: results[pol][1] for pol in policies_to_run}
            st.plotly_chart(_render_timeseries(histories), width="stretch")

        if risk_col is not None:
            with risk_col:
                last_pol = policies_to_run[-1]
                fr = results[last_pol][2][min(step_idx, len(results[last_pol][2]) - 1)]
                if fr.risk_map is not None:
                    st.plotly_chart(_render_risk_figure(fr.risk_map, fr.step), width="stretch")
                else:
                    st.info("No active burning cells at this step for risk forecast.")
        elif show_risk and risk_booster is None:
            st.info("LightGBM risk model is not yet trained. Click 'Train / Refresh LightGBM Risk Model' in the sidebar.")

        # Live operational briefing (uses data/adapted/ when present, else template fallback)
        brief_pol = policies_to_run[-1]
        _, _, brief_frames = results[brief_pol]
        brief_fr = brief_frames[min(step_idx, len(brief_frames) - 1)]
        brief_state = {
            "time_min": brief_fr.time_min,
            "burning_ha": brief_fr.burning_ha,
            "burned_ha": brief_fr.burned_ha,
            "suppressed_ha": brief_fr.suppressed_ha,
            "wind_speed_mps": brief_fr.wind_speed_mps,
            "wind_dir_deg": brief_fr.wind_dir_deg,
            "assets_burned": brief_fr.assets_burned,
            "contained": brief_fr.burning_ha == 0 and brief_fr.burned_ha > 0,
            "policy": brief_pol,
        }
        brief_match = get_briefing(brief_state, adapted_dir=project_root() / "data" / "adapted")
        st.subheader("Operational Briefing")
        st.caption(
            f"Policy: `{brief_pol}` · Source: `{brief_match.source}` · "
            f"Match score: `{brief_match.score:.3f}`"
        )
        st.info(brief_match.briefing)

    with tab_eval:
        st.subheader("30-Seed Paired Evaluation (Mean ± Std)")
        eval_n = st.number_input("Evaluation Seeds", min_value=5, max_value=100, value=int(cfg["rng"]["eval_seeds"]), step=5)
        if st.button("Run Paired Evaluation Now"):
            with st.spinner(f"Running {eval_n} paired seeds across policies..."):
                eval_df, eval_summary = evaluate_policies(config=cfg, n_seeds=int(eval_n), save_outputs=True)
            st.success("Evaluation complete and saved to outputs/.")
        else:
            eval_df, eval_summary = _load_saved_eval(cfg)

        if eval_df is None or eval_summary is None:
            st.info("No saved evaluation results yet. Click 'Run Paired Evaluation Now' or run `python -m fireline.evaluate`.")
        else:
            table_rows = []
            for pol, s in eval_summary["policies"].items():
                table_rows.append(
                    {
                        "Policy": pol,
                        "Seeds": s["n_seeds"],
                        "Burned (ha)": f"{s['burned_ha']['mean']:.1f} ± {s['burned_ha']['std']:.1f}",
                        "Saved (ha)": f"{s['saved_ha']['mean']:.1f} ± {s['saved_ha']['std']:.1f}",
                        "Suppressed (ha)": f"{s['suppressed_ha']['mean']:.1f} ± {s['suppressed_ha']['std']:.1f}",
                        "Peak Active (ha)": f"{s['peak_active_ha']['mean']:.1f} ± {s['peak_active_ha']['std']:.1f}",
                        "Contain (min)": f"{s['containment_min']['mean']:.1f} ± {s['containment_min']['std']:.1f}",
                        "Contain Rate": f"{s['containment_rate_pct']:.1f}%",
                        "Violations": f"{s['burning_violations']['mean']:.2f}",
                    }
                )
            st.dataframe(pd.DataFrame(table_rows), width="stretch", hide_index=True)

            comps = eval_summary.get("comparisons_optimized_vs_baseline", [])
            if comps:
                st.markdown("**Optimised vs Baseline (Paired Statistical Tests)**")
                st.dataframe(pd.DataFrame(comps), width="stretch", hide_index=True)

            c1, c2 = st.columns(2)
            with c1:
                fig_b = go.Figure()
                for pol in eval_df["policy"].unique():
                    sub = eval_df[eval_df["policy"] == pol]
                    fig_b.add_trace(go.Box(y=sub["burned_ha"], name=pol, boxmean="sd"))
                fig_b.update_layout(title="Final Burned Area (ha)", yaxis_title="ha", height=360)
                st.plotly_chart(fig_b, width="stretch")
            with c2:
                fig_c = go.Figure()
                for pol in eval_df["policy"].unique():
                    sub = eval_df[eval_df["policy"] == pol]
                    fig_c.add_trace(go.Box(y=sub["containment_min"], name=pol, boxmean="sd"))
                fig_c.update_layout(title="Containment Time (min)", yaxis_title="minutes", height=360)
                st.plotly_chart(fig_c, width="stretch")

    with tab_model:
        st.subheader("LightGBM Risk Model")
        if risk_meta is not None:
            m = risk_meta.get("metrics", {})
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Val ROC-AUC", f"{m.get('val_roc_auc', 'n/a')}")
            k2.metric("Val Log-Loss", f"{m.get('val_logloss', 'n/a')}")
            k3.metric("Val Brier", f"{m.get('val_brier', 'n/a')}")
            k4.metric("Val F1 @ 0.5", f"{m.get('val_f1_at_0.5', 'n/a')}")

            imp = risk_meta.get("feature_importance_gain", {})
            if imp:
                names = list(imp.keys())[::-1]
                vals = [imp[n] for n in names]
                fig_imp = go.Figure(go.Bar(x=vals, y=names, orientation="h", marker_color="#0ea5e9"))
                fig_imp.update_layout(
                    title="Normalized Gain Feature Importance",
                    xaxis_title="Relative Gain",
                    height=420,
                    margin=dict(l=160, r=20, t=40, b=35),
                )
                st.plotly_chart(fig_imp, width="stretch")
        else:
            st.info("No trained LightGBM model found yet. Train from the sidebar or run `python -m fireline.risk_model`.")

        st.subheader("Active Configuration (config.yaml)")
        st.json(cfg, expanded=False)

    with tab_blackout:
        render_blackout_tab(project_root())

    # Floating bottom-right AI Commander button (visible across all tabs)
    chat_context = build_chat_context(
        frame=brief_fr,
        policy=brief_pol,
        briefing_text=brief_match.briefing,
        briefing_source=brief_match.source,
        repo_root=project_root(),
    )
    if st.button("💬 AI Commander", key="commander_fab", help="Open Ask the Commander chat"):
        _render_commander_dialog(chat_context)


if __name__ == "__main__":
    main()

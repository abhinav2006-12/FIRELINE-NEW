"""Optional "Ask the Commander" chat helper using the Google Gemini API.

Uses the official `google-genai` Python SDK (`from google import genai`) when
`GEMINI_API_KEY` is set in the environment or Streamlit secrets and the call
succeeds within a short timeout. Otherwise returns a deterministic offline
fallback labeled "built-in answer". Never raises an exception to the UI.

This module is completely separate from the core simulation pipeline and from
the Adaption Labs integration.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

# Fast, low-latency Flash-Lite model from https://ai.google.dev/gemini-api/docs/models
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_TIMEOUT_MS = 10_000  # 10 seconds

SYSTEM_PROMPT = (
    "You are the Fireline Commander assistant for an offline wildfire simulation dashboard. "
    "Answer ONLY using the provided simulation context. "
    "Be concise (2-4 sentences or short bullet points). "
    "If the context does not cover the question, say \"I don't have that information\". "
    "Never invent numbers or facts. "
    "Do not give real-world emergency, evacuation, or firefighting instructions; "
    "refer strictly to what is shown in the simulation."
)

SUGGESTED_QUESTIONS: Tuple[str, ...] = (
    "Summarize the current fire state and risk.",
    "Where are the units positioned and what are they targeting?",
    "How did the optimised policy compare to baseline?",
)

_ENV_KEY_NAME = "GEMINI_API_KEY"
_ENV_MODEL_NAME = "GEMINI_MODEL"
_DIRS_8 = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")


@dataclass
class ChatAnswer:
    """Structured response returned to the Streamlit UI."""

    text: str
    source: str                 # "Gemini" or "built-in answer"
    note: Optional[str] = None
    model: Optional[str] = None


def _deg_to_compass(deg: float) -> str:
    idx = int(((deg % 360.0) + 22.5) // 45.0) % 8
    return _DIRS_8[idx]


def _top_risk_cells(risk_map: Optional[np.ndarray], k: int = 5) -> List[Tuple[int, int, float]]:
    if risk_map is None or risk_map.size == 0:
        return []
    flat = np.asarray(risk_map, dtype=np.float64).ravel()
    nonzero = np.where(flat > 0.0)[0]
    if len(nonzero) == 0:
        return []
    take = min(k, len(nonzero))
    top_rel = np.argpartition(flat[nonzero], -take)[-take:]
    top_idx = nonzero[top_rel]
    top_idx = top_idx[np.argsort(flat[top_idx])[::-1]]
    cols = risk_map.shape[1]
    return [(int(i // cols), int(i % cols), round(float(flat[i]), 3)) for i in top_idx]


def _load_results_summary(root: Path) -> Optional[Dict[str, Any]]:
    """Read outputs/results_summary.json if present, else outputs/evaluation_summary.json."""
    for rel in ("outputs/results_summary.json", "outputs/evaluation_summary.json"):
        p = root / rel
        if p.exists() and p.is_file():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    data = dict(data)
                    data["_source_file"] = rel
                    return data
            except (OSError, json.JSONDecodeError):
                continue
    return None


def build_context(
    frame: Any,
    policy: str,
    briefing_text: str,
    briefing_source: str = "template_fallback",
    repo_root: Optional[Path] = None,
) -> str:
    """Build a compact factual context string for the selected simulation time step."""
    root = repo_root if repo_root is not None else Path(__file__).resolve().parent.parent

    compass = _deg_to_compass(float(frame.wind_dir_deg))
    lines: List[str] = [
        f"Policy shown: {policy}",
        f"Step: {frame.step} (T+{frame.time_min} min)",
        f"Burned area (cumulative): {frame.burned_ha} ha",
        f"Burning cells (active): {frame.burning_ha} ha",
        f"Suppressed area: {frame.suppressed_ha} ha",
        f"Assets burned: {frame.assets_burned:.2f}",
        f"Wind: {frame.wind_speed_mps:.1f} m/s blowing toward {compass} ({frame.wind_dir_deg:.0f} deg)",
    ]

    # Units (positions, charges, cooldown, role, targets)
    if getattr(frame, "unit_ids", None):
        unit_parts: List[str] = []
        for uid, ur, uc, chg, cd, role, tgt in zip(
            frame.unit_ids,
            frame.unit_rows,
            frame.unit_cols,
            frame.unit_charges,
            frame.unit_cooldowns,
            frame.unit_roles,
            frame.unit_targets,
        ):
            tgt_str = f"({tgt[0]},{tgt[1]})" if tgt is not None else "none"
            unit_parts.append(
                f"U{uid} pos=({ur},{uc}) chg={chg} cd={cd} role={role} target={tgt_str}"
            )
        lines.append("Units: " + "; ".join(unit_parts))
    else:
        lines.append("Units: none active")

    # Top 5 risk cells
    top_risk = _top_risk_cells(getattr(frame, "risk_map", None), k=5)
    if top_risk:
        risk_str = ", ".join(f"({r},{c})={p:.3f}" for r, c, p in top_risk)
        lines.append(f"Top 5 risk cells (row,col=prob): {risk_str}")
    else:
        lines.append("Top 5 risk cells: unavailable at this step")

    # Operational Briefing
    clean_brief = " ".join(str(briefing_text).split())
    lines.append(f"Operational Briefing (source={briefing_source}): {clean_brief}")

    # Baseline vs optimised summary from outputs/results_summary.json (or evaluation_summary.json)
    summary = _load_results_summary(root)
    if summary and isinstance(summary.get("policies"), dict):
        pols = summary["policies"]
        n_seeds = summary.get("n_seeds", "?")
        src_file = summary.get("_source_file", "outputs/evaluation_summary.json")
        sum_parts: List[str] = [f"Benchmark ({src_file}, {n_seeds} seeds):"]
        for name in ("baseline", "optimized"):
            block = pols.get(name)
            if not isinstance(block, dict):
                continue
            b = block.get("burned_ha", {})
            c = block.get("containment_min", {})
            chg = block.get("charges_used", {})
            rate = block.get("containment_rate_pct", "n/a")
            sum_parts.append(
                f"{name} burned={b.get('mean', 'n/a')}±{b.get('std', 'n/a')} ha, "
                f"contain={c.get('mean', 'n/a')}±{c.get('std', 'n/a')} min, "
                f"charges={chg.get('mean', 'n/a')}±{chg.get('std', 'n/a')}, "
                f"contained={rate}%"
            )
        lines.append(" ".join(sum_parts))
    else:
        lines.append("Benchmark summary: unavailable (no summary JSON found).")

    return "\n".join(lines)


def _get_api_key() -> Optional[str]:
    env_key = os.environ.get(_ENV_KEY_NAME, "").strip()
    if env_key:
        return env_key
    try:
        import streamlit as st

        secret_val = st.secrets.get(_ENV_KEY_NAME, "")
        if isinstance(secret_val, str) and secret_val.strip():
            return secret_val.strip()
    except Exception:
        # Running outside Streamlit or secrets.toml does not exist
        pass
    return None


def _parse_context_lines(context: Any) -> Dict[str, str]:
    """Parse either a dict context or compact text lines built by build_context()."""
    if isinstance(context, Mapping):
        return {str(k).lower(): str(v) for k, v in context.items()}
    parsed: Dict[str, str] = {}
    for raw in str(context or "").splitlines():
        if ":" not in raw:
            continue
        k, v = raw.split(":", 1)
        parsed[k.strip().lower()] = v.strip()
    return parsed


def _offline_fallback(question: str, context: Any, note: Optional[str] = None) -> ChatAnswer:
    """Build a concise, factual rule-based answer strictly from the provided context."""
    q = str(question or "").strip().lower()
    ctx = _parse_context_lines(context)

    if not ctx:
        return ChatAnswer(
            text="I don't have that information.",
            source="built-in answer",
            note=note,
        )

    def _get(*keys: str) -> Optional[str]:
        for k in keys:
            for ck, cv in ctx.items():
                if k in ck and cv:
                    return cv
        return None

    burned = _get("burned area", "burned_ha", "burned")
    burning = _get("burning cells", "burning_ha", "burning")
    suppressed = _get("suppressed")
    wind = _get("wind")
    units = _get("units")
    risk = _get("top 5 risk", "risk cells", "risk")
    briefing = _get("operational briefing", "briefing")
    bench = _get("benchmark", "results_summary")
    step_info = _get("step")

    q_tokens = set(re.findall(r"[a-z0-9]+", q))

    def _has_any(*terms: str) -> bool:
        for term in terms:
            if " " in term:
                if re.search(rf"\b{re.escape(term)}\b", q):
                    return True
            elif any(tok.startswith(term) if len(term) >= 5 else tok == term for tok in q_tokens):
                return True
        return False

    want_units = _has_any("unit", "units", "target", "crew", "charge", "position", "assign", "where")
    want_risk = _has_any("risk", "top 5", "hotspot", "danger", "spread next", "highest")
    want_bench = _has_any("baseline", "optimis", "optimiz", "benchmark", "compar", "seed", "better", "saved")
    want_brief = _has_any("briefing", "recommend", "action", "plan")
    want_fire = _has_any("status", "state", "summar", "burn", "burned", "burning", "wind", "fire", "how big", "ha", "area", "step")

    # Out-of-scope check: if query doesn't match any simulation topic
    if not any((want_units, want_risk, want_bench, want_brief, want_fire)):
        # Allow broad greetings / short words if context exists? Keep strict per system prompt.
        return ChatAnswer(
            text="I don't have that information. Ask about the current burned area, burning cells, wind, units/targets, top risk cells, briefing, or baseline vs optimised summary.",
            source="built-in answer",
            note=note,
        )

    parts: List[str] = []
    if want_fire or (want_brief and not (want_units or want_risk or want_bench)):
        fire_bits = []
        if step_info:
            fire_bits.append(f"Step {step_info}")
        if burned:
            fire_bits.append(f"burned={burned}")
        if burning:
            fire_bits.append(f"burning={burning}")
        if suppressed:
            fire_bits.append(f"suppressed={suppressed}")
        if wind:
            fire_bits.append(f"wind={wind}")
        if fire_bits:
            parts.append("Simulation state: " + ", ".join(fire_bits) + ".")

    if want_units:
        parts.append(f"Units: {units}." if units else "I don't have unit information in the context.")

    if want_risk or ("summar" in q and risk):
        if risk and "unavailable" not in risk.lower():
            parts.append(f"Top risk cells: {risk}.")
        elif want_risk:
            parts.append("Top risk cells are unavailable at this step.")

    if want_bench:
        if bench and "unavailable" not in bench.lower():
            parts.append(bench)
        else:
            parts.append("I don't have benchmark summary information in the context.")

    if want_brief and briefing:
        parts.append(f"Briefing: {briefing}")

    if not parts:
        text = "I don't have that information."
    else:
        text = "\n".join(parts)

    return ChatAnswer(text=text, source="built-in answer", note=note)


def answer(
    question: str,
    context: Any,
    timeout_ms: int = DEFAULT_TIMEOUT_MS,
    model: Optional[str] = None,
) -> ChatAnswer:
    """Answer a question about the simulation state via Gemini or built-in offline fallback.

    Never raises an exception to the UI.
    """
    try:
        clean_q = str(question or "").strip()
        if not clean_q:
            return ChatAnswer(
                text="Please enter a question about the current simulation.",
                source="built-in answer",
                note="Empty question.",
            )

        ctx_text = context if isinstance(context, str) else json.dumps(context, default=str)
        api_key = _get_api_key()
        if not api_key:
            return _offline_fallback(clean_q, context, note="GEMINI_API_KEY is not set.")

        try:
            from google import genai  # type: ignore[import-not-found]
            from google.genai import types  # type: ignore[import-not-found]
        except ImportError:
            return _offline_fallback(
                clean_q,
                context,
                note="Optional package 'google-genai' is not installed.",
            )

        chosen_model = model or os.environ.get(_ENV_MODEL_NAME, "").strip() or DEFAULT_GEMINI_MODEL
        client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=int(timeout_ms)),
        )
        prompt = f"Simulation context:\n{ctx_text}\n\nQuestion: {clean_q}"
        response = client.models.generate_content(
            model=chosen_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=0.2,
                max_output_tokens=300,
            ),
        )
        reply = (getattr(response, "text", None) or "").strip()
        if not reply:
            return _offline_fallback(clean_q, context, note="Gemini returned an empty response.")

        return ChatAnswer(
            text=reply,
            source="Gemini",
            model=chosen_model,
        )
    except Exception as exc:
        short_err = re.sub(r"\s+", " ", str(exc)).strip()[:140]
        note = f"Gemini unavailable ({type(exc).__name__}: {short_err})" if short_err else f"Gemini unavailable ({type(exc).__name__})"
        return _offline_fallback(str(question or ""), context, note=note)

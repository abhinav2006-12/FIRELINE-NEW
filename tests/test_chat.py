"""Unit tests for src/chat.py (offline fallback + mocked google-genai client)."""

from __future__ import annotations

import sys
import types as py_types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np

from src.chat import SYSTEM_PROMPT, answer, build_context


def _sample_frame():
    risk = np.zeros((8, 8), dtype=np.float64)
    risk[2, 3] = 0.91
    risk[2, 4] = 0.87
    risk[1, 3] = 0.76
    risk[3, 4] = 0.65
    risk[4, 5] = 0.54
    risk[0, 0] = 0.12
    return SimpleNamespace(
        step=12,
        time_min=120,
        burned_ha=45,
        burning_ha=14,
        suppressed_ha=19,
        assets_burned=1.25,
        wind_speed_mps=7.2,
        wind_dir_deg=65.0,
        unit_ids=[0, 1],
        unit_rows=[10, 12],
        unit_cols=[14, 16],
        unit_charges=[11, 9],
        unit_cooldowns=[0, 1],
        unit_roles=["front", "flank"],
        unit_targets=[(11, 15), (13, 17)],
        risk_map=risk,
    )


def test_build_context_includes_required_sections():
    frame = _sample_frame()
    ctx = build_context(
        frame=frame,
        policy="optimized",
        briefing_text="Hold the NE front and reinforce flanks.",
        briefing_source="template_fallback",
        repo_root=Path(__file__).resolve().parent.parent,
    )
    assert "45 ha" in ctx
    assert "14 ha" in ctx
    assert "7.2 m/s" in ctx
    assert "NE" in ctx
    assert "U0 pos=(10,14) chg=11" in ctx
    assert "target=(11,15)" in ctx
    assert "(2,3)=0.910" in ctx
    assert "(0,0)=0.120" not in ctx  # only top 5
    assert "Hold the NE front" in ctx
    assert "baseline" in ctx and "optimized" in ctx


def test_answer_offline_fallback_no_key_no_network(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    frame = _sample_frame()
    ctx = build_context(
        frame=frame,
        policy="optimized",
        briefing_text="Focus NE head fire.",
        repo_root=Path(__file__).resolve().parent.parent,
    )

    r_fire = answer("Summarize the current fire state and risk.", ctx)
    assert r_fire.source == "built-in answer"
    assert "45 ha" in r_fire.text
    assert "14 ha" in r_fire.text
    assert "7.2 m/s" in r_fire.text
    assert "(2,3)=0.910" in r_fire.text

    r_units = answer("Where are the units and their targets?", ctx)
    assert r_units.source == "built-in answer"
    assert "U0 pos=(10,14)" in r_units.text
    assert "(11,15)" in r_units.text

    r_bench = answer("How did optimised compare to baseline?", ctx)
    assert r_bench.source == "built-in answer"
    assert "baseline" in r_bench.text and "optimized" in r_bench.text

    r_ood = answer("What is the capital of Mars?", ctx)
    assert r_ood.source == "built-in answer"
    assert "I don't have that information" in r_ood.text


def _install_fake_genai(monkeypatch, generate_side_effect=None, return_text="Mocked Gemini reply."):
    fake_client_inst = MagicMock()
    if generate_side_effect is not None:
        fake_client_inst.models.generate_content.side_effect = generate_side_effect
    else:
        fake_client_inst.models.generate_content.return_value = SimpleNamespace(text=return_text)

    fake_client_cls = MagicMock(return_value=fake_client_inst)
    fake_types = py_types.ModuleType("google.genai.types")
    fake_types.HttpOptions = lambda **kw: ("HttpOptions", kw)
    fake_types.GenerateContentConfig = lambda **kw: ("GenerateContentConfig", kw)

    fake_genai = py_types.ModuleType("google.genai")
    fake_genai.Client = fake_client_cls
    fake_genai.types = fake_types

    fake_google = py_types.ModuleType("google")
    fake_google.genai = fake_genai

    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.genai", fake_genai)
    monkeypatch.setitem(sys.modules, "google.genai.types", fake_types)
    return fake_client_cls, fake_client_inst


def test_answer_uses_mocked_gemini(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "fake-test-key")
    client_cls, client_inst = _install_fake_genai(
        monkeypatch, return_text="Burned area is 45 ha with 14 ha active."
    )

    resp = answer("How big is the fire?", "Burned area (cumulative): 45 ha\nBurning cells (active): 14 ha")
    assert resp.source == "Gemini"
    assert "45 ha" in resp.text
    assert client_cls.called
    init_kwargs = client_cls.call_args.kwargs
    assert init_kwargs["api_key"] == "fake-test-key"
    assert init_kwargs["http_options"] == ("HttpOptions", {"timeout": 10_000})

    gen_kwargs = client_inst.models.generate_content.call_args.kwargs
    cfg_name, cfg_dict = gen_kwargs["config"]
    assert cfg_name == "GenerateContentConfig"
    assert cfg_dict["system_instruction"] == SYSTEM_PROMPT


def test_answer_falls_back_on_gemini_error(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "fake-test-key")
    _install_fake_genai(monkeypatch, generate_side_effect=TimeoutError("request timed out"))

    resp = answer("Summarize the fire state", "Burned area (cumulative): 45 ha\nBurning cells (active): 14 ha")
    assert resp.source == "built-in answer"
    assert "45 ha" in resp.text
    assert resp.note is not None and "TimeoutError" in resp.note

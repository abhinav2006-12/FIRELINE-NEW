"""Tests for src/adaption_step.py and src/briefing.py (fully offline, mocked HTTP)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.adaption_step import AdaptionStepError, run_adaption_step
from src.briefing import get_briefing, load_adapted_briefings


def _write_csv(path: Path, fieldnames, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def test_adaption_step_missing_api_key(tmp_path, monkeypatch):
    monkeypatch.delenv("ADAPTION_API_KEY", raising=False)
    csv_p = tmp_path / "briefings.csv"
    _write_csv(csv_p, ["prompt", "completion"], [{"prompt": "p", "completion": "c"}])
    with pytest.raises(AdaptionStepError, match="ADAPTION_API_KEY"):
        run_adaption_step(input_csv=csv_p, output_dir=tmp_path / "out", transport="rest")


def test_adaption_step_missing_file_and_bad_columns(tmp_path, monkeypatch):
    monkeypatch.setenv("ADAPTION_API_KEY", "pt_test_123")
    with pytest.raises(AdaptionStepError, match="not found"):
        run_adaption_step(
            input_csv=tmp_path / "nope.csv",
            output_dir=tmp_path / "out",
            transport="rest",
        )

    bad_csv = tmp_path / "bad.csv"
    _write_csv(bad_csv, ["prompt", "wrong_col"], [{"prompt": "p", "wrong_col": "x"}])
    with pytest.raises(AdaptionStepError, match="completion"):
        run_adaption_step(input_csv=bad_csv, output_dir=tmp_path / "out", transport="rest")


def test_adaption_step_rest_flow_mocked(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("ADAPTION_API_KEY", "pt_test_123")
    csv_p = tmp_path / "briefings.csv"
    out_dir = tmp_path / "adapted"
    _write_csv(
        csv_p,
        ["prompt", "completion"],
        [{"prompt": "strong wind NE", "completion": "Anchor NE front"}],
    )

    def _resp(status_code=200, json_data=None, content=b"prompt,completion\nstrong wind NE,Anchor NE front\n"):
        m = MagicMock()
        m.status_code = status_code
        m.ok = 200 <= status_code < 300
        m.reason = "OK" if m.ok else "ERR"
        m.json.return_value = json_data if json_data is not None else {}
        m.text = ""
        m.iter_content.return_value = [content]
        return m

    session = MagicMock()
    session.headers = {}
    session.post.side_effect = [
        # upload/initiate
        _resp(200, {"upload_url": "https://s3.example/put", "dataset_id": "ds-1", "s3_key": "k/1.csv"}),
        # upload/complete
        _resp(200, {"dataset_id": "ds-1", "status": "processing"}),
        # adapt
        _resp(200, {"run_id": "run-1", "dataset_id": "ds-1"}),
    ]
    session.get.side_effect = [
        # ingest status
        _resp(200, {"dataset_id": "ds-1", "status": "awaiting_input", "row_count": 1}),
        # adapt status
        _resp(200, {"dataset_id": "ds-1", "status": "succeeded", "progress": {"percent": 100}}),
        # evaluation
        _resp(
            200,
            {
                "status": "succeeded",
                "quality": {
                    "grade_before": "C",
                    "score_before": 5.5,
                    "grade_after": "A",
                    "score_after": 8.8,
                    "improvement_percent": 60.0,
                    "percentile_after": 92.0,
                },
            },
        ),
        # download
        _resp(200, content=b"prompt,completion\nstrong wind NE,Anchor NE front\n"),
    ]

    with patch("src.adaption_step.requests.Session", return_value=session), patch(
        "src.adaption_step.requests.put", return_value=_resp(200)
    ) as mock_put:
        out_path, eval_dict = run_adaption_step(
            input_csv=csv_p,
            output_dir=out_dir,
            poll_interval_s=0.0,
            timeout_s=5.0,
            transport="rest",
        )

    assert mock_put.called
    assert out_path.exists()
    assert (out_dir / "evaluation.json").exists()
    assert eval_dict["quality"]["grade_after"] == "A"

    # Verify adapt payload sent deduplication=True and prompt/completion mapping
    adapt_call = session.post.call_args_list[2]
    assert adapt_call.kwargs["json"]["column_mapping"] == {"prompt": "prompt", "completion": "completion"}
    assert adapt_call.kwargs["json"]["recipe_specification"]["recipes"]["deduplication"] is True

    # Verify download requested fileFormat=csv
    dl_call = session.get.call_args_list[3]
    assert dl_call.kwargs["params"] == {"fileFormat": "csv"}

    stdout = capsys.readouterr().out
    assert "C -> A" in stdout
    assert "5.5 -> 8.8" in stdout


def test_briefing_template_fallback_when_missing(tmp_path):
    state = {
        "time_min": 50,
        "burning_ha": 22,
        "burned_ha": 48,
        "suppressed_ha": 10,
        "wind_speed_mps": 8.5,
        "wind_dir_deg": 90.0,
        "assets_burned": 1.5,
        "contained": False,
        "policy": "optimized",
    }
    match = get_briefing(state, adapted_dir=tmp_path / "missing")
    assert match.source == "template_fallback"
    assert "TEMPLATE BRIEFING" in match.briefing
    assert "22 ha" in match.briefing
    assert "E (90 deg)" in match.briefing


def test_briefing_matches_best_adapted_csv_record(tmp_path):
    adapted_dir = tmp_path / "adapted"
    _write_csv(
        adapted_dir / "briefings_adapted.csv",
        ["prompt", "completion"],
        [
            {
                "prompt": "contained fire extinguished mop up calm wind",
                "completion": "Fire contained. Begin mop-up patrols.",
            },
            {
                "prompt": "critical strong wind NE rapid spread assets threatened head front",
                "completion": "Critical NE wind-driven head fire. Protect assets and anchor front.",
            },
        ],
    )
    # Also drop evaluation.json to confirm loader ignores it
    (adapted_dir / "evaluation.json").write_text(json.dumps({"status": "succeeded"}), encoding="utf-8")

    records = load_adapted_briefings(adapted_dir)
    assert len(records) == 2

    critical_state = {
        "burning_ha": 45,
        "burned_ha": 120,
        "wind_speed_mps": 9.0,
        "wind_dir_deg": 45.0,  # NE
        "assets_burned": 2.0,
        "contained": False,
    }
    m1 = get_briefing(critical_state, adapted_dir=adapted_dir)
    assert m1.source == "adapted"
    assert "NE wind-driven" in m1.briefing

    contained_state = {
        "burning_ha": 0,
        "burned_ha": 15,
        "wind_speed_mps": 1.0,
        "wind_dir_deg": 0.0,
        "contained": True,
    }
    m2 = get_briefing(contained_state, adapted_dir=adapted_dir)
    assert m2.source == "adapted"
    assert "mop-up" in m2.briefing

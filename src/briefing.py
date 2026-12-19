"""Load adapted briefings from data/adapted/ and return the best match for a simulation state.

Falls back cleanly to a deterministic operational briefing template if the
adapted dataset directory or file is missing, empty, or unreadable.
"""

from __future__ import annotations

import csv
import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

DEFAULT_ADAPTED_DIR = Path("data/adapted")
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    {
        "a", "an", "the", "is", "are", "was", "were", "be", "to", "of", "in",
        "on", "at", "for", "with", "and", "or", "by", "as", "it", "this", "that",
        "from", "into", "up", "down", "no", "not", "be", "has", "have",
    }
)


@dataclass
class BriefingRecord:
    """Single prompt/completion briefing entry loaded from data/adapted/."""

    prompt: str
    completion: str
    source_file: str


@dataclass
class BriefingMatch:
    """Returned briefing along with provenance and similarity score."""

    briefing: str
    source: str                 # "adapted" or "template_fallback"
    score: float
    matched_prompt: Optional[str] = None
    source_file: Optional[str] = None


def _state_to_dict(sim_state: Any) -> Dict[str, Any]:
    """Normalize dict, dataclass, or object state snapshots into a plain dict."""
    if isinstance(sim_state, Mapping):
        return dict(sim_state)
    if hasattr(sim_state, "__dict__"):
        return dict(vars(sim_state))
    raise TypeError(f"Unsupported simulation state type: {type(sim_state).__name__}")


def _deg_to_compass(deg: float) -> str:
    dirs = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
    idx = int(((deg % 360.0) + 22.5) // 45.0) % 8
    return dirs[idx]


def _classify_wind(speed_mps: float) -> str:
    if speed_mps < 2.0:
        return "calm"
    if speed_mps < 6.0:
        return "moderate"
    if speed_mps < 10.0:
        return "strong"
    return "extreme"


def _classify_severity(burning_ha: float, burned_ha: float, contained: bool) -> str:
    if contained or burning_ha <= 0:
        return "contained"
    if burning_ha >= 40 or burned_ha >= 250:
        return "critical"
    if burning_ha >= 15 or burned_ha >= 80:
        return "high"
    if burning_ha >= 5 or burned_ha >= 20:
        return "moderate"
    return "initial"


def state_to_query_text(sim_state: Any) -> str:
    """Convert numeric simulation state into searchable text for briefing matching."""
    st = _state_to_dict(sim_state)
    burning = float(st.get("burning_ha", 0.0))
    burned = float(st.get("burned_ha", 0.0))
    suppressed = float(st.get("suppressed_ha", 0.0))
    wind_speed = float(st.get("wind_speed_mps", 0.0))
    wind_dir = float(st.get("wind_dir_deg", 0.0))
    assets = float(st.get("assets_burned", 0.0))
    time_min = float(st.get("time_min", st.get("step", 0.0) * 10.0))
    contained = bool(st.get("contained", burning <= 0 and burned > 0))
    policy = str(st.get("policy", "")).strip().lower()

    wind_label = _classify_wind(wind_speed)
    compass = _deg_to_compass(wind_dir)
    severity = _classify_severity(burning, burned, contained)

    parts = [
        f"severity {severity}",
        f"wind {wind_label} {compass} {wind_speed:.1f} m/s",
        f"active burning {burning:.0f} ha",
        f"cumulative burned {burned:.0f} ha",
        f"suppressed {suppressed:.0f} ha",
        f"elapsed {time_min:.0f} min",
    ]
    if assets > 0:
        parts.append(f"assets burned threatened {assets:.1f}")
    if contained:
        parts.append("fire contained extinguished mop up")
    elif burning >= 15:
        parts.append("rapid spread flank head front containment needed")
    else:
        parts.append("direct attack perimeter control")
    if policy:
        parts.append(f"policy {policy}")

    # Include any caller-supplied free-text descriptors (e.g., fuel, terrain, notes)
    for key in ("fuel", "terrain", "phase", "notes", "prompt"):
        val = st.get(key)
        if val:
            parts.append(str(val))
    return " ".join(parts)


def build_template_briefing(sim_state: Any) -> str:
    """Generate a concise operational briefing template directly from simulation state."""
    st = _state_to_dict(sim_state)
    burning = float(st.get("burning_ha", 0.0))
    burned = float(st.get("burned_ha", 0.0))
    suppressed = float(st.get("suppressed_ha", 0.0))
    wind_speed = float(st.get("wind_speed_mps", 0.0))
    wind_dir = float(st.get("wind_dir_deg", 0.0))
    assets = float(st.get("assets_burned", 0.0))
    time_min = float(st.get("time_min", st.get("step", 0.0) * 10.0))
    contained = bool(st.get("contained", burning <= 0 and burned > 0))
    policy = str(st.get("policy", "unspecified"))

    compass = _deg_to_compass(wind_dir)
    wind_label = _classify_wind(wind_speed)
    severity = _classify_severity(burning, burned, contained)

    if contained:
        posture = "Maintain mop-up patrols, monitor suppressed perimeter for reignition, and demobilize excess crews."
    elif severity == "critical":
        posture = (
            f"Prioritize structure/asset defense and anchor downwind ({compass}) head-fire containment lines; "
            "assign flank crews to prevent lateral blowout."
        )
    elif severity == "high":
        posture = (
            f"Focus suppression resources on the downwind ({compass}) front and high-fuel flanks "
            "using coordinated perimeter assignment."
        )
    else:
        posture = (
            f"Establish direct perimeter control along the leading edge toward {compass} "
            "and tie into non-burnable barriers where available."
        )

    return (
        f"[TEMPLATE BRIEFING | T+{time_min:.0f} min | Severity: {severity.upper()}]\n"
        f"Status: {burning:.0f} ha actively burning, {burned:.0f} ha cumulative burned, "
        f"{suppressed:.0f} ha suppressed. Assets impacted: {assets:.2f}.\n"
        f"Weather: {wind_label.title()} wind {wind_speed:.1f} m/s blowing toward {compass} ({wind_dir:.0f} deg).\n"
        f"Policy: {policy}. Recommended action: {posture}"
    )


def _find_adapted_files(adapted_dir: Path) -> List[Path]:
    if not adapted_dir.exists() or not adapted_dir.is_dir():
        return []
    preferred = [
        adapted_dir / "briefings_adapted.csv",
        adapted_dir / "briefings_adapted.jsonl",
        adapted_dir / "briefings_adapted.json",
    ]
    found = [p for p in preferred if p.is_file()]
    if found:
        return found
    for ext in ("*.csv", "*.jsonl", "*.json"):
        matches = sorted(
            p for p in adapted_dir.glob(ext)
            if p.is_file() and p.name.lower() != "evaluation.json"
        )
        if matches:
            return matches
    return []


def _row_to_record(row: Mapping[str, Any], source_file: str) -> Optional[BriefingRecord]:
    # Support common column aliases in adapted output
    prompt = str(
        row.get("prompt")
        or row.get("instruction")
        or row.get("input")
        or row.get("adapted_prompt")
        or ""
    ).strip()
    completion = str(
        row.get("completion")
        or row.get("response")
        or row.get("output")
        or row.get("adapted_completion")
        or ""
    ).strip()
    if not completion:
        return None
    return BriefingRecord(prompt=prompt, completion=completion, source_file=source_file)


def load_adapted_briefings(adapted_dir: Path = DEFAULT_ADAPTED_DIR) -> List[BriefingRecord]:
    """Load prompt/completion briefing records from CSV, JSONL, or JSON under data/adapted/."""
    files = _find_adapted_files(Path(adapted_dir))
    records: List[BriefingRecord] = []

    for path in files:
        suffix = path.suffix.lower()
        try:
            if suffix == ".csv":
                with path.open("r", encoding="utf-8-sig", newline="") as f:
                    for row in csv.DictReader(f):
                        rec = _row_to_record(row, str(path))
                        if rec is not None:
                            records.append(rec)
            elif suffix == ".jsonl":
                with path.open("r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        obj = json.loads(line)
                        if isinstance(obj, Mapping):
                            rec = _row_to_record(obj, str(path))
                            if rec is not None:
                                records.append(rec)
            elif suffix == ".json":
                payload = json.loads(path.read_text(encoding="utf-8"))
                items = payload if isinstance(payload, list) else payload.get("data", [])
                if isinstance(items, list):
                    for obj in items:
                        if isinstance(obj, Mapping):
                            rec = _row_to_record(obj, str(path))
                            if rec is not None:
                                records.append(rec)
        except (OSError, ValueError, json.JSONDecodeError):
            # Skip malformed file and keep trying any remaining candidates
            continue

    return records


def _tokenize(text: str) -> List[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS and len(t) > 1]


def _tfidf_cosine_scores(query_tokens: Sequence[str], docs: Sequence[Sequence[str]]) -> List[float]:
    if not query_tokens or not docs:
        return [0.0] * len(docs)

    n_docs = len(docs)
    df: Counter[str] = Counter()
    for tokens in docs:
        for tok in set(tokens):
            df[tok] += 1

    def _idf(tok: str) -> float:
        return math.log((1.0 + n_docs) / (1.0 + df.get(tok, 0))) + 1.0

    q_tf = Counter(query_tokens)
    q_vec = {tok: cnt * _idf(tok) for tok, cnt in q_tf.items()}
    q_norm = math.sqrt(sum(v * v for v in q_vec.values()))
    if q_norm <= 1e-12:
        return [0.0] * n_docs

    scores: List[float] = []
    for tokens in docs:
        if not tokens:
            scores.append(0.0)
            continue
        d_tf = Counter(tokens)
        dot = 0.0
        d_norm2 = 0.0
        for tok, cnt in d_tf.items():
            w = cnt * _idf(tok)
            d_norm2 += w * w
            if tok in q_vec:
                dot += w * q_vec[tok]
        d_norm = math.sqrt(d_norm2)
        scores.append(dot / (q_norm * d_norm) if d_norm > 1e-12 else 0.0)
    return scores


def get_briefing(
    sim_state: Any,
    adapted_dir: Path = DEFAULT_ADAPTED_DIR,
    records: Optional[Sequence[BriefingRecord]] = None,
    min_score: float = 0.05,
) -> BriefingMatch:
    """Return the best-matching adapted briefing for sim_state, or template fallback."""
    loaded = list(records) if records is not None else load_adapted_briefings(adapted_dir)
    if not loaded:
        return BriefingMatch(
            briefing=build_template_briefing(sim_state),
            source="template_fallback",
            score=0.0,
        )

    query_text = state_to_query_text(sim_state)
    query_tokens = _tokenize(query_text)
    doc_tokens = [_tokenize(f"{r.prompt} {r.completion}") for r in loaded]
    scores = _tfidf_cosine_scores(query_tokens, doc_tokens)

    best_idx = max(range(len(scores)), key=lambda i: scores[i])
    best_score = float(scores[best_idx])
    if best_score < min_score:
        return BriefingMatch(
            briefing=build_template_briefing(sim_state),
            source="template_fallback",
            score=best_score,
        )

    best = loaded[best_idx]
    return BriefingMatch(
        briefing=best.completion,
        source="adapted",
        score=round(best_score, 4),
        matched_prompt=best.prompt,
        source_file=best.source_file,
    )


if __name__ == "__main__":
    sample_state = {
        "time_min": 40,
        "burning_ha": 18,
        "burned_ha": 35,
        "suppressed_ha": 12,
        "wind_speed_mps": 7.5,
        "wind_dir_deg": 65.0,
        "assets_burned": 1.2,
        "contained": False,
        "policy": "optimized",
    }
    match = get_briefing(sample_state)
    print(f"Source: {match.source} (score={match.score})")
    print(match.briefing)

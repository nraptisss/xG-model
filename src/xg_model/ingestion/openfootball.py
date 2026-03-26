"""Load locally cloned Open Football / football.json result data."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


def load_openfootball_results(root_dir: str | Path, leagues: list[str] | None = None) -> pd.DataFrame:
    """Parse match results from a local clone of the Open Football JSON repo."""
    root = Path(root_dir)
    if not root.exists():
        raise FileNotFoundError(f"Open Football directory not found: {root}")

    league_filter = {league.lower() for league in leagues} if leagues else None
    rows: list[dict[str, Any]] = []

    for path in sorted(root.rglob("*.json")):
        if league_filter and not any(fragment in path.as_posix().lower() for fragment in league_filter):
            continue

        payload = json.loads(path.read_text(encoding="utf-8"))
        for match in _extract_matches(payload):
            rows.append(_normalise_match_record(match, source_file=path))

    return pd.DataFrame.from_records(rows)


def _extract_matches(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]

    if not isinstance(payload, dict):
        return []

    if isinstance(payload.get("matches"), list):
        return [item for item in payload["matches"] if isinstance(item, dict)]

    rows: list[dict[str, Any]] = []
    for round_data in payload.get("rounds", []):
        matches = round_data.get("matches", []) if isinstance(round_data, dict) else []
        rows.extend(item for item in matches if isinstance(item, dict))
    return rows


def _normalise_match_record(match: dict[str, Any], source_file: Path) -> dict[str, Any]:
    score = match.get("score") or match.get("ft") or match.get("result")
    home_goals, away_goals = _parse_score(score)
    return {
        "match_id": match.get("id") or match.get("num") or source_file.stem,
        "date": match.get("date"),
        "competition": match.get("competition") or source_file.parent.name,
        "season": match.get("season") or source_file.parent.parent.name if len(source_file.parents) > 1 else None,
        "home_team": match.get("team1") or match.get("home") or match.get("home_team"),
        "away_team": match.get("team2") or match.get("away") or match.get("away_team"),
        "home_goals": home_goals,
        "away_goals": away_goals,
        "source_file": str(source_file),
    }


def _parse_score(score: Any) -> tuple[int | None, int | None]:
    if isinstance(score, str) and "-" in score:
        left, right = score.split("-", 1)
        try:
            return int(left.strip()), int(right.strip())
        except ValueError:
            return None, None
    if isinstance(score, dict):
        return score.get("home"), score.get("away")
    return None, None

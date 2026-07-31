"""FastAPI backend for the browser UI. Reuses the same data-prep functions
as the CLI (mlb_stats.api, mlb_stats.stats, mlb_stats.plots) — this module
only adds JSON serialization and HTTP routing on top of them.

Run with: uvicorn mlb_stats.web:app --reload
"""

import datetime
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles

from mlb_stats.api import (
    find_division,
    get_division_standings,
    search_players,
)
from mlb_stats.plots import (
    DEFAULT_PITCH_TYPE,
    build_standings_dataframe,
    pitch_velocity_by_game,
)
from mlb_stats.loaders import load_pitch_dataframe, load_stat_dataframe
from mlb_stats.stats import STAT_CONFIGS, get_stat_config

app = FastAPI(title="MLB Stats")

STATIC_DIR = Path(__file__).parent / "static"


def _current_season() -> int:
    """Resolved per request rather than at import, since a long-running
    server process would otherwise keep serving last year's default after
    New Year (unlike the CLI, where a module-level constant is fine)."""
    return datetime.date.today().year


def _serialize(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Convert a stat DataFrame into JSON-friendly records (ISO date
    strings, NaN -> null), keeping only the columns the frontend needs."""
    out = df[["date", "opponent", "game", "cumulative", "rolling"]].copy()
    out["date"] = out["date"].dt.strftime("%Y-%m-%d")
    return out.where(pd.notna(out), None).to_dict(orient="records")


@app.get("/api/search-players")
def search_players_endpoint(q: str) -> list[dict[str, Any]]:
    """Player-name suggestions for autocomplete. Short queries are
    rejected server-side too (not just by the frontend's debounce/min-
    length guard) since they'd otherwise return dozens of barely-relevant
    matches for no benefit."""
    if len(q.strip()) < 2:
        return []
    return search_players(q.strip())


@app.get("/api/stats")
def list_stats() -> dict[str, dict[str, str]]:
    """Available stats for populating the frontend's dropdown."""
    return {key: {"label": config["label"], "group": config["group"]} for key, config in STAT_CONFIGS.items()}


@app.get("/api/player")
def player_stat(
    name: str, stat: str = "era", season: int | None = None, window: int = 5,
    start: str | None = None, end: str | None = None,
) -> dict[str, Any]:
    try:
        df, full_name = load_stat_dataframe(
            name, season or _current_season(), stat, window, start, end)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))

    return {
        "name": full_name,
        "stat": stat,
        "label": get_stat_config(stat)["label"],
        "data": _serialize(df),
    }


@app.get("/api/compare")
def compare_stat(
    player1: str, player2: str, stat: str = "era", season: int | None = None, window: int = 5,
    start: str | None = None, end: str | None = None,
) -> dict[str, Any]:
    try:
        season = season or _current_season()
        df1, name1 = load_stat_dataframe(player1, season, stat, window, start, end)
        df2, name2 = load_stat_dataframe(player2, season, stat, window, start, end)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))

    return {
        "stat": stat,
        "label": get_stat_config(stat)["label"],
        "player1": {"name": name1, "data": _serialize(df1)},
        "player2": {"name": name2, "data": _serialize(df2)},
    }


@app.get("/api/pitch-velocities")
def pitch_velocities(
    name: str, season: int | None = None, start: str | None = None, end: str | None = None,
) -> dict[str, Any]:
    """Every pitch a pitcher threw in the date range, one record per
    pitch (date, opponent, pitch_type, velo). The frontend does its own
    per-game grouping, so no rolling/serialization machinery applies --
    dates are already plain ISO strings in the pitch DataFrame."""
    try:
        df, full_name = load_pitch_dataframe(name, season or _current_season(), start, end)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))

    return {"name": full_name, "pitches": df.to_dict(orient="records")}


@app.get("/api/pitch-velocities-compare")
def pitch_velocities_compare(
    player1: str, player2: str, season: int | None = None,
    start: str | None = None, end: str | None = None, pitch_type: str | None = None,
) -> dict[str, Any]:
    """Two pitchers' per-game velocity for one pitch type, each as a list
    of {date, opponent, count, mean, min, max} records -- the same
    per-game aggregation the CLI comparison plots, so the frontend just
    draws the mean line over the min/max band."""
    resolved_type = pitch_type or DEFAULT_PITCH_TYPE
    try:
        df1, name1 = load_pitch_dataframe(player1, season or _current_season(), start, end)
        df2, name2 = load_pitch_dataframe(player2, season or _current_season(), start, end)
        by_game1 = pitch_velocity_by_game(df1, resolved_type, name1)
        by_game2 = pitch_velocity_by_game(df2, resolved_type, name2)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))

    return {
        "pitch_type": resolved_type,
        "player1": {"name": name1, "games": by_game1.to_dict(orient="records")},
        "player2": {"name": name2, "games": by_game2.to_dict(orient="records")},
    }


@app.get("/api/standings")
def standings(division: str, season: int | None = None) -> dict[str, Any]:
    try:
        division_id, division_name = find_division(division)
        team_records = get_division_standings(division_id, season or _current_season())
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))

    df = build_standings_dataframe(team_records)
    return {"division": division_name, "teams": df.to_dict(orient="records")}


app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")

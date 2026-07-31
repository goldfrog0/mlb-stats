"""Fetching the per-game rows a stat needs.

Sits between api.py (which talks to the network) and plots.py (which
shapes and draws, and is deliberately network-free). The CLI and the web
app both call load_stat_dataframe, so the two surfaces cannot drift
apart on what a stat means -- they previously held a copy each of this
dispatch, and had already begun to diverge.

Which loader a stat uses is declared by its "source" in STAT_CONFIGS,
so adding a stat that reuses an existing source needs no change to this
module. Every loader returns rows in the same shape (date, opponent,
cumulative, plus whatever raw fields the stat's config sums), which is
what lets the rolling/table/plot machinery downstream stay unaware of
where the numbers came from.
"""

from typing import Any, Callable

import pandas as pd

from mlb_stats.api import (
    find_player,
    find_team,
    get_game_log,
    get_game_pitches,
    get_league_team_stats,
    get_primary_position,
    get_team_schedule,
)
from mlb_stats.plots import (
    add_rolling_stat,
    build_pitch_dataframe,
    build_pitch_metric_dataframe,
    build_stat_dataframe,
    build_team_win_dataframe,
    compute_game_value,
    filter_games_by_date,
    filter_splits_by_date,
)
from mlb_stats.stats import StatConfig, get_stat_config
from mlb_stats.war import build_war_approx_dataframe, league_fip, league_woba, position_adjustment

# (name, season, stat_key, config, start, end) -> (frame, resolved name)
Loader = Callable[[str, int, str, StatConfig, str | None, str | None], tuple[pd.DataFrame, str]]


def _player_game_log(
    name: str, season: int, config: StatConfig, start: str | None, end: str | None,
) -> tuple[list[dict[str, Any]], int, str]:
    """Resolve a player and pull the date-filtered game log for their
    stat's group. Shared by every player-based source below; filtering
    here rather than after any per-game fetch keeps those loops from
    downloading games that would be thrown away."""
    player_id, full_name = find_player(name)
    splits = filter_splits_by_date(get_game_log(player_id, season, config["group"]), start, end)
    return splits, player_id, full_name


def _from_game_log(
    name: str, season: int, stat_key: str, config: StatConfig,
    start: str | None, end: str | None,
) -> tuple[pd.DataFrame, str]:
    """The ordinary case: one row per game straight from the box score."""
    splits, _, full_name = _player_game_log(name, season, config, start, end)
    return build_stat_dataframe(splits, stat_key), full_name


def _from_team_schedule(
    name: str, season: int, stat_key: str, config: StatConfig,
    start: str | None, end: str | None,
) -> tuple[pd.DataFrame, str]:
    """Team stats key on a team name and a schedule, not a player and a
    game log -- so this is the one source that resolves a team."""
    team_id, full_name = find_team(name)
    games = filter_games_by_date(get_team_schedule(team_id, season), start, end)
    return build_team_win_dataframe(games, team_id), full_name


def _from_pitch_events(
    name: str, season: int, stat_key: str, config: StatConfig,
    start: str | None, end: str | None,
) -> tuple[pd.DataFrame, str]:
    """Plate-discipline and contact-quality rates, counted from each
    game's play-by-play feed rather than its box score. One extra
    request per game, cached for a day."""
    splits, player_id, full_name = _player_game_log(name, season, config, start, end)
    games = [(s, get_game_pitches(s["game"]["gamePk"])) for s in splits]
    return build_pitch_metric_dataframe(games, player_id, stat_key), full_name


def _from_war_approx(
    name: str, season: int, stat_key: str, config: StatConfig,
    start: str | None, end: str | None,
) -> tuple[pd.DataFrame, str]:
    """Approximate WAR, which needs league-wide context the other
    sources don't. The baselines stay full-season even when the games
    are narrowed: they are the league's context for the year, not for
    the chosen window."""
    splits, player_id, full_name = _player_game_log(name, season, config, start, end)
    team_totals = get_league_team_stats(season, config["group"])
    if config["group"] == "batting":
        baseline = league_woba(team_totals)
        pos_adj = position_adjustment(get_primary_position(player_id))
    else:
        baseline = league_fip(team_totals)
        pos_adj = 0.0
    return build_war_approx_dataframe(splits, config["group"], baseline, pos_adj), full_name


SOURCE_LOADERS: dict[str, Loader] = {
    "game_log": _from_game_log,
    "team_schedule": _from_team_schedule,
    "pitch_events": _from_pitch_events,
    "war_approx": _from_war_approx,
}
DEFAULT_SOURCE = "game_log"


def load_stat_dataframe(
    name: str, season: int, stat_key: str, window: int,
    start: str | None = None, end: str | None = None,
) -> tuple[pd.DataFrame, str]:
    """Look up a player or team and return a plot-ready DataFrame for
    stat_key alongside their resolved full name.

    The frame always carries `cumulative` (season to date), `rolling`
    (over `window` games) and `game` (that game's own value), whichever
    source it came from.

    start/end narrow the games considered (inclusive). The rolling
    window then runs over what is left, so a narrowed range starts its
    rolling line afresh rather than carrying values in from before it.
    """
    config = get_stat_config(stat_key)
    loader = SOURCE_LOADERS[config.get("source", DEFAULT_SOURCE)]
    df, full_name = loader(name, season, stat_key, config, start, end)
    df = add_rolling_stat(df, stat_key, window)
    df["game"] = compute_game_value(df, stat_key)
    return df, full_name


def load_pitch_dataframe(
    name: str, season: int, start: str | None = None, end: str | None = None,
) -> tuple[pd.DataFrame, str]:
    """One row per individual pitch a pitcher threw, for the velocity
    views. Separate from load_stat_dataframe because these plot raw
    pitches rather than a per-game series."""
    player_id, full_name = find_player(name)
    splits = filter_splits_by_date(get_game_log(player_id, season, "pitching"), start, end)
    games = [(s, get_game_pitches(s["game"]["gamePk"])) for s in splits]
    return build_pitch_dataframe(games, player_id), full_name

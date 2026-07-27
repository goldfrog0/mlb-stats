"""Shared test fixtures.

The whole suite runs offline: these fixtures produce synthetic game-log
"splits" in exactly the shape the MLB Stats API returns them (see
mlb_stats/api.py), with small hand-checkable numbers so tests can assert
against values computed by hand rather than re-derived by the same code
under test.
"""

# Force a non-interactive matplotlib backend before mlb_stats.plots ever
# imports pyplot, so CLI tests can render without a display.
import matplotlib

matplotlib.use("Agg")

from typing import Any  # noqa: E402

import pytest  # noqa: E402


def _split(date: str, opponent: str, stat: dict[str, Any]) -> dict[str, Any]:
    return {"date": date, "opponent": {"name": opponent}, "stat": stat}


@pytest.fixture
def pitching_splits() -> list[dict[str, Any]]:
    """Six starts. Innings are all 6.0 except the last, which uses the
    box-score notation "6.2" = 6 and 2/3 innings (the parsing bug this
    project once had). Cumulative "era" strings are what the API would
    report for these totals.
    """
    earned_runs = [0, 1, 2, 3, 4, 5]
    innings = ["6.0", "6.0", "6.0", "6.0", "6.0", "6.2"]
    walks = [1, 2, 1, 2, 1, 2]
    hits = [4, 5, 6, 4, 5, 6]
    strikeouts = [7, 6, 5, 8, 7, 6]
    home_runs = [0, 1, 0, 1, 0, 1]
    hit_batsmen = [0, 0, 1, 0, 0, 1]
    cumulative_era = ["0.00", "0.75", "1.50", "2.25", "3.00", "3.67"]

    return [
        _split(
            f"2026-04-0{i + 1}",
            f"Opponent {i + 1}",
            {
                "era": cumulative_era[i],
                "earnedRuns": earned_runs[i],
                "inningsPitched": innings[i],
                "baseOnBalls": walks[i],
                "hits": hits[i],
                "strikeOuts": strikeouts[i],
                "homeRuns": home_runs[i],
                "hitBatsmen": hit_batsmen[i],
            },
        )
        for i in range(6)
    ]


TEAM_ID, TEAM_NAME = 119, "Los Angeles Dodgers"
OPPONENT_ID, OPPONENT_NAME = 137, "San Francisco Giants"


def _team_game(date: str, home_win: bool, team_is_home: bool, final: bool = True) -> dict[str, Any]:
    home_id, home_name = (TEAM_ID, TEAM_NAME) if team_is_home else (OPPONENT_ID, OPPONENT_NAME)
    away_id, away_name = (OPPONENT_ID, OPPONENT_NAME) if team_is_home else (TEAM_ID, TEAM_NAME)

    teams: dict[str, Any] = {
        "home": {"team": {"id": home_id, "name": home_name}},
        "away": {"team": {"id": away_id, "name": away_name}},
    }
    if final:
        teams["home"]["isWinner"] = home_win
        teams["away"]["isWinner"] = not home_win

    return {
        "officialDate": date,
        "status": {"abstractGameState": "Final" if final else "Preview"},
        "teams": teams,
    }


@pytest.fixture
def team_schedule_games() -> list[dict[str, Any]]:
    """Six completed games for TEAM_ID (mixed home/away), producing the
    sequence W L W W L L (3-3), plus one future/scheduled game that
    build_team_win_dataframe should filter out."""
    return [
        _team_game("2026-04-01", home_win=True, team_is_home=True),    # W (home team won, we're home)
        _team_game("2026-04-02", home_win=True, team_is_home=False),   # L (home team won, we're away)
        _team_game("2026-04-03", home_win=False, team_is_home=False),  # W (home team lost, we're away)
        _team_game("2026-04-04", home_win=True, team_is_home=True),    # W (home team won, we're home)
        _team_game("2026-04-05", home_win=False, team_is_home=True),   # L (home team lost, we're home)
        _team_game("2026-04-06", home_win=False, team_is_home=True),   # L (home team lost, we're home)
        _team_game("2026-04-07", home_win=True, team_is_home=True, final=False),  # future, excluded
    ]


@pytest.fixture
def batting_splits() -> list[dict[str, Any]]:
    """Six games with per-game counting stats plus the cumulative rate
    strings the API would report for these totals. The hit-type
    breakdown (doubles/triples/homeRuns, for wOBA in approximate WAR)
    is consistent with total_bases: e.g. game 4's 3 hits = single +
    double + homer = 1 + 2 + 4 = 7 total bases."""
    at_bats = [4, 4, 3, 5, 4, 4]
    hits = [1, 2, 0, 3, 1, 2]
    doubles = [0, 1, 0, 1, 1, 1]
    triples = [0, 0, 0, 0, 0, 0]
    home_runs = [0, 0, 0, 1, 0, 0]
    walks = [1, 0, 1, 0, 1, 0]
    intentional_walks = [0, 0, 0, 0, 0, 0]
    hit_by_pitch = [0, 0, 0, 1, 0, 0]
    sac_flies = [0, 1, 0, 0, 0, 0]
    total_bases = [1, 3, 0, 7, 2, 3]
    plate_appearances = [5, 5, 4, 6, 5, 4]  # AB + BB + HBP + SF
    cumulative_avg = [".250", ".375", ".273", ".375", ".350", ".375"]
    cumulative_obp = [".400", ".400", ".357", ".450", ".440", ".448"]
    cumulative_slg = [".250", ".500", ".364", ".688", ".650", ".667"]
    cumulative_ops = [".650", ".900", ".721", "1.138", "1.090", "1.115"]

    return [
        _split(
            f"2026-04-0{i + 1}",
            f"Opponent {i + 1}",
            {
                "avg": cumulative_avg[i],
                "obp": cumulative_obp[i],
                "slg": cumulative_slg[i],
                "ops": cumulative_ops[i],
                "atBats": at_bats[i],
                "hits": hits[i],
                "doubles": doubles[i],
                "triples": triples[i],
                "homeRuns": home_runs[i],
                "baseOnBalls": walks[i],
                "intentionalWalks": intentional_walks[i],
                "hitByPitch": hit_by_pitch[i],
                "sacFlies": sac_flies[i],
                "totalBases": total_bases[i],
                "plateAppearances": plate_appearances[i],
            },
        )
        for i in range(6)
    ]


PITCHER_ID = 694973


@pytest.fixture
def velo_game_splits() -> list[dict[str, Any]]:
    """Two pitching game-log splits carrying just the fields the
    velocity feature reads (date, opponent, and the gamePk used to fetch
    each game's pitches)."""
    return [
        {"date": "2026-06-01", "opponent": {"name": "Opponent A"}, "game": {"gamePk": 111}},
        {"date": "2026-06-06", "opponent": {"name": "Opponent B"}, "game": {"gamePk": 222}},
    ]


def _pitch(
    pitch_type: str, velo: float | None, result: str, zone: int | None,
    spin: float | None, break_h: float | None, break_v_ind: float | None,
    extension: float | None, pitcher_id: int = PITCHER_ID,
    hit_speed: float | None = None, hit_angle: float | None = None,
) -> dict[str, Any]:
    """One pitch in the shape get_game_pitches returns it. break_v (which
    includes gravity) is derived from the induced value so the two stay
    self-consistent without another hand-maintained column. hit_speed/
    hit_angle are None unless the ball was put in play."""
    return {
        "pitcher_id": pitcher_id, "pitch_type": pitch_type, "velo": velo,
        "spin_rate": spin, "break_h": break_h,
        "break_v": None if break_v_ind is None else break_v_ind - 28.0,
        "break_v_ind": break_v_ind, "extension": extension,
        "zone": zone, "result": result,
        "hit_speed": hit_speed, "hit_angle": hit_angle,
    }


@pytest.fixture
def game_pitches_by_pk() -> dict[int, list[dict[str, Any]]]:
    """Pitches in the shape get_game_pitches returns them, keyed by
    gamePk. Game 111 includes another pitcher's pitch and one the tracking
    system missed entirely (no velo/zone/movement) -- build_pitch_dataframe
    drops both, leaving hand-checkable velocities: game 111 -> 3 pitches
    (97/95/85), game 222 -> 2 pitches (98.5/84).

    Outcome/zone tallies for this pitcher, hand-counted for the pitch-metric
    tests (zone 1-9 = in the strike zone, 11-14 = outside):

        game 111: 4 pitches | swings 2 | whiffs 1 | called strikes 0
                  out-of-zone 1 | chases 0
                  -> whiff 50%   CSW 25%   chase 0%
        game 222: 2 pitches | swings 1 | whiffs 0 | called strikes 1
                  out-of-zone 1 | chases 1
                  -> whiff 0%    CSW 50%   chase 100%
        combined: 6 pitches | swings 3 | whiffs 1 | called strikes 1
                  out-of-zone 2 | chases 1
                  -> whiff 33.3% CSW 33.3% chase 50%

    (swing = swinging_strike + foul + in_play; whiff = swinging_strike;
    CSW = called_strike + swinging_strike over all pitches; chase = a swing
    at zone >= 11. The untracked pitch has zone None, so it is excluded from
    the chase denominator but still counts as a pitch.)

    Mean spin is a round number per game -- 2300 rpm (111), 2500 rpm (222) --
    so the "stuff stays flat" control channel is easy to assert.

    Contact quality: game 111 has NO balls in play (so exit velo and
    hard-hit% are undefined there), game 222 has one at 96.0 mph, which
    is above the 95 mph hard-hit threshold.
    """
    return {
        111: [
            _pitch("Four-Seam Fastball", 97.0, "swinging_strike", 5, 2400.0, 8.0, 17.0, 6.9),
            _pitch("Four-Seam Fastball", 95.0, "foul", 3, 2300.0, 7.5, 16.0, 7.0),
            _pitch("Slider", 85.0, "ball", 13, 2200.0, -4.0, 1.0, 6.8),
            # Untracked: no velocity, no zone, no movement, unclassifiable.
            _pitch("Slider", None, "other", None, None, None, None, None),
            _pitch("Sinker", 92.0, "called_strike", 5, 2000.0, 14.0, 8.0, 6.7, pitcher_id=999),
        ],
        222: [
            _pitch("Four-Seam Fastball", 98.5, "called_strike", 4, 2450.0, 8.2, 17.5, 7.1),
            _pitch("Curveball", 84.0, "in_play", 12, 2550.0, -6.0, -8.0, 6.9,
                   hit_speed=96.0, hit_angle=12.0),
        ],
    }


@pytest.fixture
def batted_ball_pitches() -> list[dict[str, Any]]:
    """Five pitches by PITCHER_ID, four of them batted balls chosen to sit
    either side of the 95.0 mph hard-hit line -- 100.0 and 95.0 are hard
    hit (the threshold is inclusive), 94.9 and 80.0 are not:

        balls in play 4 | exit velo sum 369.9 | mean 92.475
        hard hits 2 -> hard-hit 50.0%

    The fifth is a ball in play the tracking system missed (no
    hit_speed), which must be excluded from both count and sum rather
    than counted as zero.
    """
    return [
        _pitch("Four-Seam Fastball", 97.0, "in_play", 5, 2400.0, 8.0, 17.0, 6.9,
               hit_speed=100.0, hit_angle=15.0),
        _pitch("Four-Seam Fastball", 96.0, "in_play", 4, 2380.0, 8.0, 17.0, 6.9,
               hit_speed=95.0, hit_angle=10.0),
        _pitch("Slider", 86.0, "in_play", 6, 2200.0, -4.0, 1.0, 6.8,
               hit_speed=94.9, hit_angle=20.0),
        _pitch("Slider", 85.0, "in_play", 13, 2200.0, -4.0, 1.0, 6.8,
               hit_speed=80.0, hit_angle=-5.0),
        # In play, but the exit velocity went untracked.
        _pitch("Splitter", 88.0, "in_play", 8, 900.0, 2.0, 2.0, 6.9),
    ]


@pytest.fixture
def division_team_records() -> list[dict[str, Any]]:
    """Four teams' standings records, in the shape /standings returns
    them (already ranked best-to-worst, matching real AL East data used
    to verify this feature against the live API)."""
    teams = [
        ("Rays", 1, 56, 38, ".596", "-", "L1"),
        ("Yankees", 2, 54, 42, ".563", "3.0", "W4"),
        ("Red Sox", 3, 46, 48, ".489", "10.0", "W9"),
        ("Blue Jays", 4, 45, 51, ".469", "12.0", "L2"),
    ]
    return [
        {
            "team": {"id": 100 + rank, "name": name},
            "divisionRank": str(rank),
            "divisionGamesBack": gb,
            "gamesBack": gb,
            "leagueRecord": {"wins": wins, "losses": losses, "ties": 0, "pct": pct},
            "streak": {"streakCode": streak},
        }
        for name, rank, wins, losses, pct, gb, streak in teams
    ]

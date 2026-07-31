"""Tests for the plate-discipline rate stats (whiff / csw / chase),
whose per-game counts come from the play-by-play feed rather than the
box score.

Expected values are hand-counted from the game_pitches_by_pk fixture
(see its docstring in conftest.py):

    game 111: 4 pitches | 2 swings | 1 whiff | 0 called | 1 out-of-zone
              | 0 chases   ->  whiff 50%   csw 25%   chase 0%
    game 222: 2 pitches | 1 swing  | 0 whiff | 1 called | 1 out-of-zone
              | 1 chase    ->  whiff 0%    csw 50%   chase 100%
    combined: 6 pitches | 3 swings | 1 whiff | 1 called | 2 out-of-zone
              | 1 chase    ->  whiff 33.3% csw 33.3% chase 50%
"""

import pandas as pd
import pytest

import mlb_stats.cli as cli
import mlb_stats.loaders as loaders
import mlb_stats.web as web
from mlb_stats.plots import add_rolling_stat, build_pitch_metric_dataframe, compute_game_value

# Must match conftest.py's PITCHER_ID (the game_pitches_by_pk fixture
# attributes its pitches to this id). Duplicated rather than imported:
# `from tests.conftest import ...` only resolves when the repo root is on
# sys.path, which `python -m pytest` guarantees but the bare pytest binary
# (used in CI) does not.
PITCHER_ID = 694973


@pytest.fixture
def games(velo_game_splits, game_pitches_by_pk):
    return [(s, game_pitches_by_pk[s["game"]["gamePk"]]) for s in velo_game_splits]


class TestBuildPitchMetricDataframe:
    def test_one_row_per_game_with_hand_counted_columns(self, games) -> None:
        df = build_pitch_metric_dataframe(games, PITCHER_ID, "whiff")
        assert len(df) == 2
        first, second = df.iloc[0], df.iloc[1]
        # Game 111: the other pitcher's pitch is excluded; the untracked
        # one still counts as a pitch but has no zone.
        assert (first["pitches"], first["swings"], first["whiffs"]) == (4, 2, 1)
        assert (first["called_strikes"], first["out_zone_pitches"], first["chases"]) == (0, 1, 0)
        assert (second["pitches"], second["swings"], second["whiffs"]) == (2, 1, 0)
        assert (second["called_strikes"], second["out_zone_pitches"], second["chases"]) == (1, 1, 1)

    def test_carries_the_standard_columns(self, games) -> None:
        df = build_pitch_metric_dataframe(games, PITCHER_ID, "whiff")
        assert list(df["opponent"]) == ["Opponent A", "Opponent B"]
        # date is datetime here (unlike the velo frame's plain strings)
        # because these plot on a real time axis.
        assert pd.api.types.is_datetime64_any_dtype(df["date"])

    def test_unknown_zone_excluded_from_chase_denominator(self, games) -> None:
        # Game 111 has 4 pitches but only 1 with a zone >= 11; the
        # untracked pitch (zone None) must not be counted as in-zone.
        df = build_pitch_metric_dataframe(games, PITCHER_ID, "chase")
        assert df.iloc[0]["out_zone_pitches"] == 1

    def test_other_pitchers_excluded(self, games) -> None:
        df = build_pitch_metric_dataframe(games, PITCHER_ID, "whiff")
        # The fixture's pitcher 999 threw a called strike in game 111; if
        # it leaked in, pitches would be 5 and called_strikes 1.
        assert df.iloc[0]["pitches"] == 4
        assert df.iloc[0]["called_strikes"] == 0

    def test_no_pitches_by_this_pitcher_raises(self, games) -> None:
        with pytest.raises(ValueError, match="No pitch data found for player ID 12345"):
            build_pitch_metric_dataframe(games, 12345, "whiff")

    @pytest.mark.parametrize("stat_key, expected", [
        ("whiff", [50.0, 100 / 3]),   # 1/2 then (1+0)/(2+1)
        ("csw", [25.0, 100 / 3]),     # (0+1)/4 then (1+1)/6
        ("chase", [0.0, 50.0]),       # 0/1 then 1/2
    ])
    def test_cumulative_is_season_to_date_not_a_per_game_average(
        self, games, stat_key, expected,
    ) -> None:
        df = build_pitch_metric_dataframe(games, PITCHER_ID, stat_key)
        assert list(df["cumulative"]) == pytest.approx(expected)


class TestPerGameAndRollingValues:
    @pytest.mark.parametrize("stat_key, expected", [
        ("whiff", [50.0, 0.0]),
        ("csw", [25.0, 50.0]),
        ("chase", [0.0, 100.0]),
    ])
    def test_per_game_values(self, games, stat_key, expected) -> None:
        df = build_pitch_metric_dataframe(games, PITCHER_ID, stat_key)
        assert list(compute_game_value(df, stat_key)) == pytest.approx(expected)

    def test_rolling_sums_counts_rather_than_averaging_rates(self, games) -> None:
        df = add_rolling_stat(build_pitch_metric_dataframe(games, PITCHER_ID, "whiff"),
                              "whiff", window=2)
        # Summing counts: (1 whiff) / (2+1 swings) = 33.3%.
        # Averaging the two games' rates would give (50 + 0) / 2 = 25% --
        # the classic wrong way to roll up a rate.
        assert df["rolling"].iloc[1] == pytest.approx(100 / 3)
        assert df["rolling"].iloc[1] != pytest.approx(25.0)
        assert pd.isna(df["rolling"].iloc[0])  # window not yet filled

    def test_zero_denominator_is_nan_not_a_crash(self, velo_game_splits) -> None:
        # A game where the batter never swung: whiff% is undefined, and
        # must plot as a gap rather than raising or reading as infinity.
        no_swings = [{"pitcher_id": PITCHER_ID, "pitch_type": "Slider", "velo": 85.0,
                      "spin_rate": 2100.0, "break_h": -4.0, "break_v": -27.0,
                      "break_v_ind": 1.0, "extension": 6.8, "zone": 13, "result": "ball"}]
        df = build_pitch_metric_dataframe([(velo_game_splits[0], no_swings)], PITCHER_ID, "whiff")
        assert df.iloc[0]["swings"] == 0
        assert pd.isna(compute_game_value(df, "whiff").iloc[0])
        assert pd.isna(df["cumulative"].iloc[0])


class TestContactQuality:
    """exit_velo (a mean, expressed as a rate) and hard_hit% (a rate),
    both from the batted balls the tracking system measured."""

    @pytest.fixture
    def batted_games(self, velo_game_splits, batted_ball_pitches):
        return [(velo_game_splits[0], batted_ball_pitches)]

    def test_counts_only_tracked_batted_balls(self, batted_games) -> None:
        df = build_pitch_metric_dataframe(batted_games, PITCHER_ID, "exit_velo")
        # 5 balls in play, but one has no tracked exit velocity: it must
        # be excluded rather than counted as a zero (which would drag the
        # mean down hard).
        assert df.iloc[0]["balls_in_play"] == 4
        assert df.iloc[0]["exit_velo_sum"] == pytest.approx(369.9)

    def test_mean_exit_velo(self, batted_games) -> None:
        df = build_pitch_metric_dataframe(batted_games, PITCHER_ID, "exit_velo")
        # 369.9 / 4 = 92.475
        assert compute_game_value(df, "exit_velo").iloc[0] == pytest.approx(92.475)

    def test_hard_hit_threshold_is_inclusive(self, batted_games) -> None:
        df = build_pitch_metric_dataframe(batted_games, PITCHER_ID, "hard_hit")
        # 100.0 and exactly 95.0 count; 94.9 and 80.0 don't.
        assert df.iloc[0]["hard_hits"] == 2
        assert compute_game_value(df, "hard_hit").iloc[0] == pytest.approx(50.0)

    def test_no_balls_in_play_is_nan_not_a_crash(self, games) -> None:
        # The standard fixture's game 111 has no balls in play at all.
        df = build_pitch_metric_dataframe(games, PITCHER_ID, "exit_velo")
        assert df.iloc[0]["balls_in_play"] == 0
        assert pd.isna(compute_game_value(df, "exit_velo").iloc[0])
        assert pd.isna(compute_game_value(df, "hard_hit").iloc[0])

    def test_second_game_has_the_one_batted_ball(self, games) -> None:
        df = build_pitch_metric_dataframe(games, PITCHER_ID, "exit_velo")
        assert df.iloc[1]["balls_in_play"] == 1
        assert compute_game_value(df, "exit_velo").iloc[1] == pytest.approx(96.0)
        # 96.0 clears the 95 mph line.
        assert build_pitch_metric_dataframe(games, PITCHER_ID, "hard_hit").iloc[1]["hard_hits"] == 1

    def test_rolling_sums_before_dividing(self, velo_game_splits, batted_ball_pitches,
                                          game_pitches_by_pk) -> None:
        # Game A: 4 tracked balls summing 369.9. Game B: one at 96.0.
        # Correct rolling mean = (369.9 + 96.0) / 5 = 93.18, NOT the mean
        # of the two games' means ((92.475 + 96.0) / 2 = 94.2375).
        pair = [(velo_game_splits[0], batted_ball_pitches),
                (velo_game_splits[1], game_pitches_by_pk[222])]
        df = add_rolling_stat(
            build_pitch_metric_dataframe(pair, PITCHER_ID, "exit_velo"), "exit_velo", window=2)
        assert df["rolling"].iloc[1] == pytest.approx(93.18)
        assert df["rolling"].iloc[1] != pytest.approx(94.2375)


class TestEndToEnd:
    @pytest.fixture
    def fake_api(self, monkeypatch, velo_game_splits, game_pitches_by_pk):
        # One patch point now serves both surfaces: they share the loader.
        monkeypatch.setattr(loaders, "find_player", lambda name: (PITCHER_ID, "Test Pitcher"))
        monkeypatch.setattr(loaders, "get_game_log", lambda pid, season, group: velo_game_splits)
        monkeypatch.setattr(loaders, "get_game_pitches", lambda pk: game_pitches_by_pk[pk])

    @pytest.mark.parametrize("stat_key", ["whiff", "csw", "chase", "exit_velo", "hard_hit"])
    def test_cli_saves_chart_and_prints_table(
        self, fake_api, monkeypatch, tmp_path, capsys, stat_key,
    ) -> None:
        out = tmp_path / f"{stat_key}.png"
        monkeypatch.setattr("sys.argv",
                            ["mlb-stats", "Test Pitcher", "--stat", stat_key, "--table", "--save", str(out)])
        cli.main()
        assert out.exists() and out.stat().st_size > 0
        assert f"game_{stat_key}" in capsys.readouterr().out

    def test_web_endpoint_serves_the_stat(self, fake_api) -> None:
        from fastapi.testclient import TestClient
        resp = TestClient(web.app).get("/api/player", params={"name": "X", "stat": "whiff"})
        assert resp.status_code == 200
        payload = resp.json()
        assert payload["label"] == "Whiff%"
        assert [r["game"] for r in payload["data"]] == pytest.approx([50.0, 0.0])

    def test_listed_in_the_stats_endpoint_under_pitching(self) -> None:
        from fastapi.testclient import TestClient
        stats = TestClient(web.app).get("/api/stats").json()
        # Grouped with the other pitching stats so the frontend dropdown
        # files them correctly with no frontend change.
        assert stats["whiff"] == {"label": "Whiff%", "group": "pitching"}
        assert stats["csw"] == {"label": "CSW%", "group": "pitching"}
        assert stats["chase"] == {"label": "Chase%", "group": "pitching"}
        assert stats["exit_velo"] == {"label": "Opp Exit Velo (mph)", "group": "pitching"}
        assert stats["hard_hit"] == {"label": "Hard-Hit%", "group": "pitching"}

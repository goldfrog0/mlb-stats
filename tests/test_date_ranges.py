"""Date-range narrowing (--start-date / --end-date) across every stat
view, not just the velocity ones.

The player fixtures run 2026-04-01..04-06 (six games); the team schedule
fixture runs the same dates with one extra unplayed game.
"""

import pytest
from fastapi.testclient import TestClient

import mlb_stats.cli as cli
import mlb_stats.loaders as loaders
import mlb_stats.web as web
from mlb_stats.plots import filter_games_by_date, filter_splits_by_date

client = TestClient(web.app)


class TestFilterGamesByDate:
    """Sibling of filter_splits_by_date for team schedules, which date
    themselves with officialDate rather than date."""

    def test_inclusive_bounds(self, team_schedule_games) -> None:
        kept = filter_games_by_date(team_schedule_games, "2026-04-02", "2026-04-05")
        assert [g["officialDate"] for g in kept] == [
            "2026-04-02", "2026-04-03", "2026-04-04", "2026-04-05"]

    def test_open_ended_sides(self, team_schedule_games) -> None:
        assert len(filter_games_by_date(team_schedule_games, start_date="2026-04-05")) == 3
        assert len(filter_games_by_date(team_schedule_games, end_date="2026-04-02")) == 2

    def test_no_bounds_keeps_everything(self, team_schedule_games) -> None:
        assert filter_games_by_date(team_schedule_games) == team_schedule_games

    def test_empty_window_raises_like_its_sibling(self, team_schedule_games) -> None:
        # Same message shape as filter_splits_by_date, so the CLI/web
        # error paths read identically whichever one fired.
        with pytest.raises(ValueError, match="No games found between 2027-01-01 and season end"):
            filter_games_by_date(team_schedule_games, start_date="2027-01-01")

    def test_matches_split_filter_semantics(self, team_schedule_games, pitching_splits) -> None:
        by_game = filter_games_by_date(team_schedule_games, "2026-04-02", "2026-04-04")
        by_split = filter_splits_by_date(pitching_splits, "2026-04-02", "2026-04-04")
        assert len(by_game) == len(by_split) == 3


class TestCliDateRanges:
    @pytest.fixture
    def fake_player_api(self, monkeypatch, pitching_splits):
        monkeypatch.setattr(loaders, "find_player", lambda name: (660271, "Test Pitcher"))
        monkeypatch.setattr(loaders, "get_game_log", lambda pid, season, group: pitching_splits)

    @pytest.fixture
    def fake_team_api(self, monkeypatch, team_schedule_games):
        monkeypatch.setattr(loaders, "find_team", lambda name: (119, "Test Team"))
        monkeypatch.setattr(loaders, "get_team_schedule", lambda tid, season: team_schedule_games)

    def test_narrows_a_player_stat(self, fake_player_api, monkeypatch, tmp_path, capsys) -> None:
        monkeypatch.setattr("sys.argv", [
            "mlb-stats", "Test Pitcher", "--stat", "era", "--start-date", "2026-04-04",
            "--table", "--save", str(tmp_path / "a.png"),
        ])
        cli.main()
        printed = capsys.readouterr().out
        assert "2026-04-04" in printed
        assert "2026-04-01" not in printed

    def test_narrows_a_team_stat(self, fake_team_api, monkeypatch, tmp_path, capsys) -> None:
        # win_pct reads a schedule (officialDate), not a game log.
        monkeypatch.setattr("sys.argv", [
            "mlb-stats", "Test Team", "--stat", "win_pct", "--end-date", "2026-04-03",
            "--table", "--save", str(tmp_path / "t.png"),
        ])
        cli.main()
        printed = capsys.readouterr().out
        assert "2026-04-03" in printed
        assert "2026-04-05" not in printed

    def test_narrows_a_pitch_event_stat(
        self, monkeypatch, tmp_path, capsys, velo_game_splits, game_pitches_by_pk,
    ) -> None:
        monkeypatch.setattr(loaders, "find_player", lambda name: (694973, "Test Pitcher"))
        monkeypatch.setattr(loaders, "get_game_log", lambda pid, season, group: velo_game_splits)
        monkeypatch.setattr(loaders, "get_game_pitches", lambda pk: game_pitches_by_pk[pk])
        monkeypatch.setattr("sys.argv", [
            "mlb-stats", "Test Pitcher", "--stat", "whiff", "--start-date", "2026-06-06",
            "--table", "--save", str(tmp_path / "w.png"),
        ])
        cli.main()
        printed = capsys.readouterr().out
        assert "Opponent B" in printed
        assert "Opponent A" not in printed

    def test_empty_range_exits_1_with_message(self, fake_player_api, monkeypatch, capsys) -> None:
        monkeypatch.setattr("sys.argv",
                            ["mlb-stats", "Test Pitcher", "--stat", "era", "--start-date", "2027-01-01"])
        with pytest.raises(SystemExit) as excinfo:
            cli.main()
        assert excinfo.value.code == 1
        assert "No games found between" in capsys.readouterr().out

    def test_date_range_with_standings_is_a_usage_error(self, monkeypatch) -> None:
        # Standings are a current snapshot, so a window is meaningless.
        monkeypatch.setattr("sys.argv",
                            ["mlb-stats", "--standings", "AL East", "--start-date", "2026-04-01"])
        with pytest.raises(SystemExit) as excinfo:
            cli.main()
        assert excinfo.value.code == 2

    def test_date_range_no_longer_requires_velo(self, fake_player_api, monkeypatch, tmp_path) -> None:
        # Regression: this combination used to be rejected outright.
        monkeypatch.setattr("sys.argv", [
            "mlb-stats", "Test Pitcher", "--stat", "era",
            "--start-date", "2026-04-02", "--save", str(tmp_path / "ok.png"),
        ])
        cli.main()  # must not raise SystemExit


class TestAutoFilenameDateSuffixes:
    @pytest.fixture(autouse=True)
    def frozen_today(self, monkeypatch) -> None:
        monkeypatch.setattr(cli, "_today_str", lambda: "2026-07-14")

    def test_single_gains_both_bounds(self) -> None:
        assert cli._auto_filename_single(
            "Test Pitcher", "era", 2026, cli.DEFAULT_WINDOW, "2026-04-01", "2026-04-30"
        ) == "test-pitcher_era_2026_from2026-04-01_to2026-04-30_2026-07-14.png"

    def test_single_gains_one_bound(self) -> None:
        assert cli._auto_filename_single(
            "Test Pitcher", "era", 2026, cli.DEFAULT_WINDOW, "2026-04-01", None
        ) == "test-pitcher_era_2026_from2026-04-01_2026-07-14.png"

    def test_omitted_when_no_range(self) -> None:
        assert cli._auto_filename_single("Test Pitcher", "era", 2026, cli.DEFAULT_WINDOW) \
            == "test-pitcher_era_2026_2026-07-14.png"

    def test_compare_gains_the_suffix_after_its_other_flags(self) -> None:
        name = cli._auto_filename_compare(
            "A", "B", "era", 2026, cli.DEFAULT_WINDOW,
            layout="stacked", show_cumulative=False, show_diff=True,
            start_date="2026-05-01", end_date=None,
        )
        assert name == "a_vs_b_era_2026_stacked_diff_from2026-05-01_2026-07-14.png"


class TestWebDateRanges:
    @pytest.fixture
    def fake_api(self, monkeypatch, pitching_splits):
        monkeypatch.setattr(loaders, "find_player", lambda name: (660271, f"Resolved {name}"))
        monkeypatch.setattr(loaders, "get_game_log", lambda pid, season, group: pitching_splits)

    def test_player_endpoint_narrows(self, fake_api) -> None:
        resp = client.get("/api/player", params={"name": "X", "start": "2026-04-04"})
        assert resp.status_code == 200
        assert [r["date"] for r in resp.json()["data"]] == [
            "2026-04-04", "2026-04-05", "2026-04-06"]

    def test_player_endpoint_inclusive_both_bounds(self, fake_api) -> None:
        resp = client.get("/api/player",
                          params={"name": "X", "start": "2026-04-02", "end": "2026-04-04"})
        assert [r["date"] for r in resp.json()["data"]] == [
            "2026-04-02", "2026-04-03", "2026-04-04"]

    def test_compare_endpoint_narrows_both_players(self, fake_api) -> None:
        resp = client.get("/api/compare",
                          params={"player1": "A", "player2": "B", "end": "2026-04-02"})
        assert resp.status_code == 200
        payload = resp.json()
        assert len(payload["player1"]["data"]) == 2
        assert len(payload["player2"]["data"]) == 2

    def test_range_is_optional(self, fake_api) -> None:
        assert len(client.get("/api/player", params={"name": "X"}).json()["data"]) == 6

    def test_empty_range_is_404(self, fake_api) -> None:
        resp = client.get("/api/player", params={"name": "X", "start": "2027-01-01"})
        assert resp.status_code == 404
        assert "No games found between" in resp.json()["detail"]

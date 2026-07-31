"""--mark-date: a vertical marker at a date of interest, plus the paired
before/after summary of per-game values.

The pitching_splits fixture runs 2026-04-01..04-06 with per-game ERA
values 0, 1.5, 3, 4.5, 6, 6.75 (earned runs 0..5 over 6-ish innings).
"""

import pytest

import mlb_stats.cli as cli
import mlb_stats.loaders as loaders
from mlb_stats.plots import (
    _mark_position_on_index_axis,
    add_rolling_stat,
    build_stat_dataframe,
    format_before_after_table,
    mark_date_warning,
    plot_stat,
)


@pytest.fixture
def df(pitching_splits):
    # plot_stat draws the rolling line, so the frame needs that column.
    return add_rolling_stat(build_stat_dataframe(pitching_splits, "era"), "era", window=3)


class TestFormatBeforeAfterTable:
    def test_boundary_date_counts_as_after(self, df) -> None:
        # A game played ON the marked date is the first game WITH the
        # change, not the last one without it.
        table = format_before_after_table(df, "2026-04-04", "era")
        lines = table.splitlines()
        # 3 games before (04-01..04-03), 3 after (04-04..04-06).
        assert " 3" in lines[1] and " 3" in lines[2]

    def test_split_counts_and_means(self, df) -> None:
        table = format_before_after_table(df, "2026-04-05", "era")
        # before = 4 games (ER 0,1,2,3 over 6 IP each) -> game ERAs
        # 0, 1.5, 3, 4.5 -> mean 2.25
        assert "2.25" in table
        assert "before" in table and "after" in table

    def test_change_is_after_minus_before_and_signed(self, df) -> None:
        table = format_before_after_table(df, "2026-04-05", "era")
        # after = ER 4 over 6 IP (6.0) and ER 5 over 6.2 IP (6.75) -> 6.375
        # change = 6.375 - 2.25 = +4.125
        assert "+4.125" in table

    def test_all_games_after_when_marked_before_the_start(self, df) -> None:
        table = format_before_after_table(df, "2020-01-01", "era")
        lines = table.splitlines()
        assert lines[1].split()[1] == "0"   # before: 0 games
        assert lines[2].split()[1] == "6"   # after: all 6

    def test_all_games_before_when_marked_after_the_end(self, df) -> None:
        table = format_before_after_table(df, "2030-01-01", "era")
        lines = table.splitlines()
        assert lines[1].split()[1] == "6"
        assert lines[2].split()[1] == "0"

    def test_undefined_games_excluded_from_count_and_mean(
        self, velo_game_splits, game_pitches_by_pk,
    ) -> None:
        # whiff% is undefined in a game with no swings: that game must not
        # be counted, and must not drag the mean.
        from mlb_stats.plots import build_pitch_metric_dataframe
        no_swings = [{"pitcher_id": 694973, "pitch_type": "Slider", "velo": 85.0,
                      "spin_rate": 2100.0, "break_h": -4.0, "break_v": -27.0,
                      "break_v_ind": 1.0, "extension": 6.8, "zone": 13, "result": "ball"}]
        games = [(velo_game_splits[0], no_swings),
                 (velo_game_splits[1], game_pitches_by_pk[222])]
        metrics = build_pitch_metric_dataframe(games, 694973, "whiff")
        table = format_before_after_table(metrics, "2026-06-06", "whiff")
        lines = table.splitlines()
        assert lines[1].split()[1] == "0"   # the no-swing game doesn't count


class TestMarkDateWarning:
    def test_none_when_inside_the_range(self, df) -> None:
        assert mark_date_warning(df, "2026-04-03") is None

    def test_warns_when_before_the_first_game(self, df) -> None:
        warning = mark_date_warning(df, "2026-01-01")
        assert warning is not None
        assert "before the first game" in warning
        assert "every game counts as 'after'" in warning

    def test_warns_when_after_the_last_game(self, df) -> None:
        warning = mark_date_warning(df, "2027-01-01")
        assert warning is not None
        assert "after the last game" in warning


class TestMarkPositionOnIndexAxis:
    """The velo chart plots games as categorical columns 0..n-1, so a
    marker goes in the gap before the first game on or after the date."""

    DATES = ["2026-06-01", "2026-06-06", "2026-06-11"]

    def test_lands_in_the_gap_before_the_matching_game(self) -> None:
        assert _mark_position_on_index_axis(self.DATES, "2026-06-06") == 0.5

    def test_a_date_between_games_uses_the_next_game(self) -> None:
        assert _mark_position_on_index_axis(self.DATES, "2026-06-03") == 0.5

    def test_before_everything_sits_left_of_the_first_column(self) -> None:
        assert _mark_position_on_index_axis(self.DATES, "2020-01-01") == -0.5

    def test_after_everything_sits_right_of_the_last_column(self) -> None:
        assert _mark_position_on_index_axis(self.DATES, "2030-01-01") == 2.5


class TestPlotRenders:
    def test_single_stat_renders_with_a_marker(self, df, tmp_path) -> None:
        out = tmp_path / "marked.png"
        plot_stat(df, "Test", 2026, 5, "era", save_path=str(out), mark_date="2026-04-04")
        assert out.exists() and out.stat().st_size > 0

    def test_out_of_range_marker_still_renders(self, df, tmp_path) -> None:
        out = tmp_path / "oor.png"
        plot_stat(df, "Test", 2026, 5, "era", save_path=str(out), mark_date="2030-01-01")
        assert out.exists() and out.stat().st_size > 0


class TestCli:
    @pytest.fixture
    def fake_api(self, monkeypatch, pitching_splits):
        monkeypatch.setattr(loaders, "find_player", lambda name: (660271, "Test Pitcher"))
        monkeypatch.setattr(loaders, "get_game_log", lambda pid, season, group: pitching_splits)

    def test_prints_before_after_block_with_table(
        self, fake_api, monkeypatch, tmp_path, capsys,
    ) -> None:
        monkeypatch.setattr("sys.argv", [
            "mlb-stats", "Test Pitcher", "--stat", "era", "--mark-date", "2026-04-04",
            "--table", "--save", str(tmp_path / "m.png"),
        ])
        cli.main()
        printed = capsys.readouterr().out
        assert "Before/after 2026-04-04:" in printed
        assert "before" in printed and "after" in printed

    def test_no_before_after_block_without_table(
        self, fake_api, monkeypatch, tmp_path, capsys,
    ) -> None:
        monkeypatch.setattr("sys.argv", [
            "mlb-stats", "Test Pitcher", "--stat", "era", "--mark-date", "2026-04-04",
            "--save", str(tmp_path / "m.png"),
        ])
        cli.main()
        assert "Before/after" not in capsys.readouterr().out

    def test_out_of_range_warns_but_still_saves(
        self, fake_api, monkeypatch, tmp_path, capsys,
    ) -> None:
        out = tmp_path / "oor.png"
        monkeypatch.setattr("sys.argv", [
            "mlb-stats", "Test Pitcher", "--stat", "era", "--mark-date", "2030-01-01",
            "--save", str(out),
        ])
        cli.main()  # a bad date is a note, not a failure
        assert "after the last game plotted" in capsys.readouterr().out
        assert out.exists() and out.stat().st_size > 0

    def test_comparison_marks_and_summarises_both(
        self, fake_api, monkeypatch, tmp_path, capsys,
    ) -> None:
        monkeypatch.setattr("sys.argv", [
            "mlb-stats", "A", "B", "--stat", "era", "--mark-date", "2026-04-04",
            "--table", "--save", str(tmp_path / "c.png"),
        ])
        cli.main()
        assert capsys.readouterr().out.count("Before/after 2026-04-04:") == 2

    def test_mark_date_with_standings_is_a_usage_error(self, monkeypatch) -> None:
        monkeypatch.setattr("sys.argv",
                            ["mlb-stats", "--standings", "AL East", "--mark-date", "2026-04-04"])
        with pytest.raises(SystemExit) as excinfo:
            cli.main()
        assert excinfo.value.code == 2

    def test_velo_accepts_a_marker(
        self, monkeypatch, tmp_path, velo_game_splits, game_pitches_by_pk,
    ) -> None:
        monkeypatch.setattr(loaders, "find_player", lambda name: (694973, "Test Pitcher"))
        monkeypatch.setattr(loaders, "get_game_log", lambda pid, season, group: velo_game_splits)
        monkeypatch.setattr(loaders, "get_game_pitches", lambda pk: game_pitches_by_pk[pk])
        out = tmp_path / "v.png"
        monkeypatch.setattr("sys.argv", [
            "mlb-stats", "Test Pitcher", "--velo", "--mark-date", "2026-06-06", "--save", str(out),
        ])
        cli.main()
        assert out.exists() and out.stat().st_size > 0

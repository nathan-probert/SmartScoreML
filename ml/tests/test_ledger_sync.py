"""ledger_sync: SmartScore's Lineups-Actual rows -> the ledger's skater rows
(raw block + lineups; created when missing), goalie_starts, team rows and
markers."""

import importlib.util
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml"))

patch("supabase.create_client", return_value=MagicMock()).start()


def _load(name):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / "ml" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


mls = _load("ml_history_store")
sync_mod = _load("ledger_sync")

DAY = "2026-12-14"
EMPTY = {"skaters": 0, "goalies": 0, "teams": 0, "opp_goalies": 0, "starter_lines": 0, "snapshots": 0, "dates": 0}


def _source():
    base = {
        "date": DAY,
        "game_id": 2026020500,
        "team_abbrev": "TOR",
        "opponent_abbrev": "MTL",
        "toi_min": 20.0,
        "goals": 0,
        "shots": 2,
        "points": 0,
    }
    return [
        {
            **base,
            "player_id": 1,
            "name": "A",
            "position": "C",
            "goals": 1,
            "points": 2,
            "shots": 5,
            "lineup_unit": "F1",
            "lineup_position_group": "F",
            "pp_unit": "PP1",
            "lineup_status": "ACTUAL",
            "started": None,
        },
        {
            **base,
            "player_id": 2,
            "name": "B",
            "position": "D",
            "lineup_unit": "D2",
            "lineup_position_group": "D",
            "pp_unit": None,
            "lineup_status": "ACTUAL",
            "started": None,
        },
        # not on the ledger: created with its identity columns
        {
            **base,
            "player_id": 3,
            "name": "C",
            "position": "L",
            "lineup_unit": "F4",
            "lineup_position_group": "F",
            "pp_unit": None,
            "lineup_status": "ACTUAL",
            "started": None,
        },
        # shift chart not in yet: stats only
        {
            **base,
            "player_id": 4,
            "name": "D",
            "position": "R",
            "lineup_unit": None,
            "lineup_position_group": None,
            "pp_unit": None,
            "lineup_status": None,
            "started": None,
        },
        {
            **base,
            "player_id": 30,
            "name": "G1",
            "position": "G",
            "team_abbrev": "MTL",
            "opponent_abbrev": "TOR",
            "lineup_unit": None,
            "lineup_position_group": "G",
            "pp_unit": None,
            "lineup_status": "ACTUAL",
            "started": True,
        },
        {
            **base,
            "player_id": 31,
            "name": "G2",
            "position": "G",
            "team_abbrev": "MTL",
            "opponent_abbrev": "TOR",
            "lineup_unit": None,
            "lineup_position_group": "G",
            "pp_unit": None,
            "lineup_status": "ACTUAL",
            "started": False,
        },
    ]


@pytest.fixture
def ledger(tmp_path, monkeypatch):
    monkeypatch.setenv("ML_HISTORY_BACKEND", "sqlite")
    monkeypatch.setenv("ML_HISTORY_DB", str(tmp_path / "ledger.sqlite"))
    monkeypatch.delenv("ML_HISTORY_DUAL_WRITE", raising=False)
    mls.upsert_rows(
        sync_mod.PLAYER_TABLE,
        [{"date": DAY, "player_id": pid, "name": f"p{pid}", "r10_shots_pg": 9.9} for pid in (1, 2, 4)],
    )


@pytest.mark.usefixtures("ledger")
def test_sync_copies_skaters_goalies_teams_and_markers(monkeypatch):
    monkeypatch.setattr(sync_mod, "fetch_source", lambda lo, hi: _source())
    summary = sync_mod.sync(DAY)
    # the starter (30) gets his line: a club debut in this log, so NULLs like the history
    assert summary == {
        "skaters": 4,
        "goalies": 2,
        "teams": 2,
        "opp_goalies": 0,
        "starter_lines": 1,
        "snapshots": 0,
        "dates": 1,
    }
    with mls.connect() as con:
        players = {
            r["player_id"]: dict(r)
            for r in con.execute(
                "SELECT player_id, name, team_abbrev, scored, lineup_unit, pp_unit, r10_shots_pg, "
                "game_goals, game_shots, game_points, game_toi_min FROM player_snapshots_backtrack"
            )
        }
        goalies = {r["player_id"]: r["started"] for r in con.execute("SELECT * FROM goalie_starts")}
        teams = {r["team_abbrev"]: dict(r) for r in con.execute("SELECT * FROM team_stats_backtrack")}
        markers = [dict(r) for r in con.execute("SELECT * FROM player_game_raw_markers")]
    assert set(players) == {1, 2, 3, 4}
    # existing row: raw block + lineup, published columns and identity untouched
    assert players[1]["game_goals"] == 1 and players[1]["game_shots"] == 5 and players[1]["game_points"] == 2
    assert players[1]["game_toi_min"] == 20.0 and players[1]["pp_unit"] == "PP1"
    assert players[1]["r10_shots_pg"] == 9.9 and players[1]["name"] == "p1"
    assert players[2]["lineup_unit"] == "D2"
    # created row carries its identity
    assert (players[3]["name"], players[3]["team_abbrev"], players[3]["scored"]) == ("C", "TOR", 0)
    assert players[3]["lineup_unit"] == "F4"
    # no shift chart: stats land, lineup stays empty
    assert players[4]["lineup_unit"] is None and players[4]["game_shots"] == 2
    assert goalies == {30: 1, 31: 0}
    assert set(teams) == {"TOR", "MTL"} and teams["TOR"]["team_name"] == "Toronto"
    assert teams["TOR"]["game_id"] == 2026020500 and teams["TOR"]["tgpg"] is None
    assert [(m["date"], m["games"], m["player_games"]) for m in markers] == [(DAY, 1, 4)]
    # idempotent: same counts, nothing duplicated (team rows already past the latest date)
    assert sync_mod.sync(DAY) == {
        "skaters": 4,
        "goalies": 2,
        "teams": 0,
        "opp_goalies": 0,
        "starter_lines": 0,
        "snapshots": 0,
        "dates": 1,
    }


@pytest.mark.usefixtures("ledger")
def test_rows_without_a_stat_line_only_top_up_lineups(monkeypatch):
    source = [{**row, "goals": None, "shots": None, "points": None} for row in _source()]
    monkeypatch.setattr(sync_mod, "fetch_source", lambda lo, hi: source)
    summary = sync_mod.sync(DAY)
    # players 1 and 2 get their lineup; 3 is not created, 4 has nothing to give
    assert summary["skaters"] == 2 and summary["dates"] == 0
    with mls.connect() as con:
        ids = {r["player_id"] for r in con.execute("SELECT player_id FROM player_snapshots_backtrack")}
        raw = con.execute("SELECT game_goals FROM player_snapshots_backtrack WHERE player_id = 1").fetchone()[0]
    assert ids == {1, 2, 4} and raw is None


@pytest.mark.usefixtures("ledger")
def test_sync_read_failure_is_a_warning(monkeypatch, capsys):
    def _boom(lo, hi):
        raise RuntimeError("PGRST205")

    monkeypatch.setattr(sync_mod, "fetch_source", _boom)
    assert sync_mod.sync(DAY) == EMPTY
    assert "could not read" in capsys.readouterr().out


def test_sync_skips_off_the_sqlite_backend(monkeypatch):
    monkeypatch.setenv("ML_HISTORY_BACKEND", "supabase")
    monkeypatch.setattr(sync_mod, "fetch_source", lambda lo, hi: pytest.fail("must not read"))
    assert sync_mod.sync(DAY) == EMPTY


def test_sync_window(monkeypatch, ledger):
    seen = {}
    monkeypatch.setattr(sync_mod, "fetch_source", lambda lo, hi: seen.update(lo=lo, hi=hi) or [])
    sync_mod.sync(DAY, lookback_days=7)
    assert seen == {"lo": "2026-12-08", "hi": DAY}


def _snapshots():
    """Morning Player-Snapshots-prod rows for players 1-4 (TOR vs MTL)."""
    snap = {
        "tgpg": 3.1,
        "otga": 2.9,
        "otshga": 0.1,
        "opp_goalie_name": "G2",  # projected the backup; G1 started
        "opp_goalie_gaa": 2.5,
        "opp_goalie_save_pct": 0.91,
        "opp_goalie_record": "4-3-1",
        "opp_goalie_shutouts": 1,
        "opp_goalie_games_played": 8,
        "tims": 2,
        "home": True,
        "injury_status": None,
        "lineup_unit": "F2",
        "pp_unit": "PP2",
        "lineup_status": "PROJECTED",
    }
    return {
        (DAY, pid): {
            **snap,
            "date": DAY,
            "player_id": pid,
            "gpg": 0.1 * pid,
            "hgpg": 0.2,
            "five_gpg": 0.4,
            "hppg": 0.05,
        }
        for pid in (1, 2, 3, 4)
    }


@pytest.mark.usefixtures("ledger")
def test_sync_copies_the_morning_pregame_inputs(monkeypatch):
    source = [{**row, "power_play_goals": 1 if row["player_id"] == 1 else 0} for row in _source()]
    monkeypatch.setattr(sync_mod, "fetch_source", lambda lo, hi: source)
    monkeypatch.setattr(sync_mod, "fetch_snapshots", lambda lo, hi: _snapshots())
    # player 2 already carries a reconstructed rate: never overwritten
    mls.upsert_rows(sync_mod.PLAYER_TABLE, [{"date": DAY, "player_id": 2, "gpg": 0.77}])
    summary = sync_mod.sync(DAY)
    assert summary["opp_goalies"] == 1 and summary["snapshots"] == 4
    with mls.connect() as con:
        players = {r["player_id"]: dict(r) for r in con.execute("SELECT * FROM player_snapshots_backtrack")}
        teams = {r["team_abbrev"]: dict(r) for r in con.execute("SELECT * FROM team_stats_backtrack")}
        goalies = [dict(r) for r in con.execute("SELECT * FROM goalie_snapshots_backtrack")]
    assert players[1]["gpg"] == pytest.approx(0.1) and players[1]["tims"] == 2 and players[1]["home"] == 1
    assert players[1]["game_ppg"] == 1 and players[3]["game_ppg"] == 0
    # actual lineup stays in lineup_unit, the morning projection goes beside it
    assert (players[1]["lineup_unit"], players[1]["proj_lineup_unit"]) == ("F1", "F2")
    assert (players[1]["pp_unit"], players[1]["proj_pp_unit"], players[1]["proj_lineup_status"]) == (
        "PP1",
        "PP2",
        "PROJECTED",
    )
    assert players[2]["gpg"] == pytest.approx(0.77) and players[2]["proj_lineup_unit"] is None
    assert players[3]["gpg"] == pytest.approx(0.3)  # created row gets its rates too
    # TOR's own rates land on its team row; MTL had no skater snapshot rows
    assert (teams["TOR"]["tgpg"], teams["TOR"]["otga"], teams["TOR"]["otshga"]) == (3.1, 2.9, 0.1)
    assert teams["MTL"]["tgpg"] is None
    # the projected opposing goalie (G2, id 31 from the box score) with the line the model saw,
    # and the goalie who actually started (G1, id 30) with his own line (a debut here: NULLs)
    by_id = {g["player_id"]: g for g in goalies}
    assert set(by_id) == {30, 31}
    goalie = by_id[31]
    assert (goalie["player_id"], goalie["team_abbrev"], goalie["name"], goalie["games_played"]) == (31, "MTL", "G2", 8)
    assert by_id[30]["name"] == "G1" and by_id[30]["games_played"] is None
    # idempotent
    sync_mod.sync(DAY)
    with mls.connect() as con:
        assert con.execute("SELECT COUNT(*) FROM goalie_snapshots_backtrack").fetchone()[0] == 2


def test_goalie_id_falls_back_to_a_stable_negative_id():
    first = sync_mod._goalie_id("Not Dressed", _source(), DAY, "MTL")
    assert first < 0 and first == sync_mod._goalie_id(" not dressed ", _source(), DAY, "MTL")


def _game(day, game_id, team, goalies):
    """goalie_starts rows for one club in one game: (player_id, started,
    minutes, shots, saves, goals_against, decision)."""
    return [
        {
            "date": day,
            "game_id": game_id,
            "player_id": pid,
            "team_abbrev": team,
            "name": f"G{pid}",
            "started": started,
            "toi_min": minutes,
            "shots_against": shots,
            "saves": saves,
            "goals_against": against,
            "decision": decision,
        }
        for pid, started, minutes, shots, saves, against, decision in goalies
    ]


def test_starter_line_rebuilds_the_season_to_date_line():
    log = [
        *_game("2026-10-08", 1, "MTL", [(30, 1, 60.0, 30, 30, 0, "W"), (31, 0, 0.0, 0, 0, 0, None)]),
        *_game("2026-10-10", 2, "MTL", [(30, 1, 30.0, 15, 12, 3, None), (31, 0, 30.0, 10, 10, 0, "W")]),
        *_game("2026-10-12", 3, "MTL", [(30, 1, 65.0, 20, 18, 2, "O")]),
        *_game("2026-10-14", 4, "MTL", [(31, 1, 60.0, 25, 25, 0, "W")]),  # 30 rested
        *_game("2026-10-16", 5, "MTL", [(30, 1, 60.0, 0, 0, 0, None)]),
    ]
    rows, report = sync_mod.starter_line_rows(log, {"2026-10-08", "2026-10-14", "2026-10-16"})
    lines = {(r["player_id"], r["date"]): r for r in rows}
    assert report == {"written": 3, "kept": 0, "corrected": 0, "mismatched": 0, "incomplete": 0, "gp_offsets": {}}
    debut = lines[(30, "2026-10-08")]
    assert debut["games_played"] is None and debut["gaa"] is None and debut["record"] is None
    # 31 shared game 2 in relief (his W, no shutout credit: 30 played too)
    backup = lines[(31, "2026-10-14")]
    assert backup["games_played"] == 1 and backup["record"] == "1-0-0" and backup["shutouts"] == 0
    assert backup["gaa"] == 0.0 and backup["save_pct"] == 1.0
    starter = lines[(30, "2026-10-16")]
    assert starter["games_played"] == 3 and starter["record"] == "1-0-1" and starter["shutouts"] == 1
    assert starter["gaa"] == pytest.approx(60.0 * 5 / 155.0)
    assert starter["save_pct"] == pytest.approx(60 / 65)
    assert (starter["season"], starter["team_abbrev"], starter["team_name"]) == ("20262027", "MTL", "Montréal")


def test_starter_line_keeps_stored_rows_and_skips_an_incomplete_log():
    log = [
        *_game("2026-10-08", 1, "MTL", [(30, 1, 60.0, 30, 28, 2, None)]),  # no decision stored yet
        *_game("2026-10-10", 2, "MTL", [(30, 1, 60.0, 30, 28, 2, "L")]),
        *_game("2026-10-10", 3, "TOR", [(40, 1, 60.0, 30, 30, 0, "W")]),
    ]
    existing = {("20262027", 40, "2026-10-10"): (None, None), ("20262027", 30, "2026-10-10"): (2, "0-1-0")}
    rows, report = sync_mod.starter_line_rows(log, {"2026-10-10"}, existing)
    assert rows == []
    # 40's stored debut line matches; 30's differs but his log has an undecided game
    assert report == {"written": 0, "kept": 1, "corrected": 0, "mismatched": 1, "incomplete": 0, "gp_offsets": {1: 1}}


def test_starter_line_corrects_a_stored_line_that_is_a_game_off():
    log = [
        *_game("2026-10-08", 1, "MTL", [(30, 1, 60.0, 30, 28, 2, "W")]),
        *_game("2026-10-10", 2, "MTL", [(30, 1, 60.0, 30, 27, 3, "L")]),
        *_game("2026-10-12", 3, "MTL", [(30, 1, 60.0, 30, 30, 0, "W")]),
        *_game("2026-10-12", 4, "TOR", [(40, 1, 60.0, 30, 29, 1, "W")]),
    ]
    existing = {
        # a snapshot taken before the NHL counted his 10-10 game
        ("20262027", 30, "2026-10-12"): (1, "1-0-0"),
        # a debut whose snapshot already holds a line
        ("20262027", 40, "2026-10-12"): (1, "1-0-0"),
    }
    rows, report = sync_mod.starter_line_rows(log, {"2026-10-12"}, existing)
    lines = {r["player_id"]: r for r in rows}
    assert (lines[30]["games_played"], lines[30]["record"]) == (2, "1-1-0")
    assert lines[40]["games_played"] is None
    assert report == {
        "written": 0,
        "kept": 0,
        "corrected": 2,
        "mismatched": 0,
        "incomplete": 0,
        "gp_offsets": {-1: 1, 1: 1},
    }


def test_sync_writes_the_actual_starter_line_from_the_ledger_log(monkeypatch, ledger):
    earlier = "2026-12-12"
    mls.upsert_rows(
        sync_mod.TEAM_TABLE, [{"season": "20262027", "team_abbrev": "MTL", "date": earlier, "game_id": 2026020400}]
    )
    mls.upsert_rows(
        sync_mod.GOALIE_STARTS_TABLE,
        _game(earlier, 2026020400, "MTL", [(30, 1, 60.0, 31, 29, 2, "W")]),
    )
    source = [
        {**row, "shots_against": 20, "saves": 17, "goals_against": 3, "decision": "L"}
        if row["player_id"] == 30
        else row
        for row in _source()
    ]
    monkeypatch.setattr(sync_mod, "fetch_source", lambda lo, hi: source)
    assert sync_mod.sync(DAY)["starter_lines"] == 1
    with mls.connect() as con:
        line = dict(con.execute("SELECT * FROM goalie_snapshots_backtrack WHERE player_id = 30").fetchone())
        logged = dict(con.execute("SELECT * FROM goalie_starts WHERE player_id = 30 AND date = ?", (DAY,)).fetchone())
    assert (line["date"], line["games_played"], line["record"], line["gaa"]) == (DAY, 1, "1-0-0", 2.0)
    assert line["save_pct"] == pytest.approx(29 / 31)
    assert (logged["saves"], logged["goals_against"], logged["decision"]) == (17, 3, "L")


@pytest.mark.usefixtures("ledger")
def test_season_goalie_log_reads_each_season_once():
    games = [
        ("2021-07-05", 2020030411, "20202021"),  # the delayed 2020-21 final, played in July
        ("2021-10-12", 2021020001, "20212022"),
        ("2022-10-07", 2022020001, "20222023"),
    ]
    mls.upsert_rows(
        sync_mod.TEAM_TABLE,
        [{"season": season, "team_abbrev": "MTL", "date": day, "game_id": game} for day, game, season in games],
    )
    mls.upsert_rows(
        sync_mod.GOALIE_STARTS_TABLE,
        [row for day, game, _ in games for row in _game(day, game, "MTL", [(30, 1, 60.0, 30, 28, 2, "W")])],
    )
    log, short = sync_mod.season_goalie_log({"20212022", "20222023"}, "2026-12-16")
    # one row per game, no season read twice, and the July final neither joins
    # 2021-22's log nor makes it look like it starts late
    assert sorted(r["game_id"] for r in log) == [2021020001, 2022020001]
    assert short == []


def test_starter_line_ignores_preseason_games():
    log = [
        *_game("2026-10-01", 2026010001, "NYR", [(30, 1, 60.0, 30, 28, 2, "W")]),  # preseason
        *_game("2026-10-08", 2026020001, "NYR", [(30, 1, 60.0, 30, 29, 1, "W")]),
        *_game("2026-10-10", 2026020002, "NYR", [(30, 1, 60.0, 30, 30, 0, "W")]),
    ]
    rows, report = sync_mod.starter_line_rows(log, {"2026-10-01", "2026-10-08", "2026-10-10"})
    lines = {r["date"]: r for r in rows}
    assert set(lines) == {"2026-10-08", "2026-10-10"}  # no line for the preseason start itself
    assert lines["2026-10-08"]["games_played"] is None  # the opener is his club debut
    assert lines["2026-10-10"]["games_played"] == 1 and lines["2026-10-10"]["gaa"] == 1.0


def test_starter_line_skips_a_goalie_with_an_earlier_start_missing_its_box_score():
    log = [
        # stored before the box score line was kept: no goals against
        *_game("2026-10-08", 1, "MTL", [(30, 1, None, None, None, None, None)]),
        *_game("2026-10-10", 2, "MTL", [(30, 1, 60.0, 30, 28, 2, "W")]),
        *_game("2026-10-12", 3, "MTL", [(30, 1, 60.0, 30, 30, 0, "W")]),
    ]
    rows, report = sync_mod.starter_line_rows(log, {"2026-10-12"}, {("20262027", 30, "2026-10-12"): (5, "3-1-1")})
    assert rows == []
    assert report["mismatched"] == 1 and report["corrected"] == 0
    rows, report = sync_mod.starter_line_rows(log, {"2026-10-12"})
    assert rows == [] and report["incomplete"] == 1

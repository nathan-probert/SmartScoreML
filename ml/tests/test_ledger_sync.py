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
    assert summary == {"skaters": 4, "goalies": 2, "teams": 2, "dates": 1}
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
    assert sync_mod.sync(DAY) == {"skaters": 4, "goalies": 2, "teams": 0, "dates": 1}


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
    assert sync_mod.sync(DAY) == {"skaters": 0, "goalies": 0, "teams": 0, "dates": 0}
    assert "could not read" in capsys.readouterr().out


def test_sync_skips_off_the_sqlite_backend(monkeypatch):
    monkeypatch.setenv("ML_HISTORY_BACKEND", "supabase")
    monkeypatch.setattr(sync_mod, "fetch_source", lambda lo, hi: pytest.fail("must not read"))
    assert sync_mod.sync(DAY) == {"skaters": 0, "goalies": 0, "teams": 0, "dates": 0}


def test_sync_window(monkeypatch, ledger):
    seen = {}
    monkeypatch.setattr(sync_mod, "fetch_source", lambda lo, hi: seen.update(lo=lo, hi=hi) or [])
    sync_mod.sync(DAY, lookback_days=7)
    assert seen == {"lo": "2026-12-08", "hi": DAY}

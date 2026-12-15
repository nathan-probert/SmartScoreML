"""actual_lineups_sync: SmartScore's Lineups-Actual rows -> the ledger's
skater lineup columns (existing rows only) and goalie_starts."""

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
sync_mod = _load("actual_lineups_sync")

DAY = "2026-12-14"


def _source():
    base = {"date": DAY, "game_id": 2026020500, "team_abbrev": "TOR", "opponent_abbrev": "MTL", "toi_min": 20.0}
    return [
        {
            **base,
            "player_id": 1,
            "name": "A",
            "position": "C",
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
        # not on the ledger: never created by the sync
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
        # shift chart not in yet: nothing to top up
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
def test_sync_tops_up_skaters_and_records_goalies(monkeypatch):
    monkeypatch.setattr(sync_mod, "fetch_source", lambda lo, hi: _source())
    summary = sync_mod.sync(DAY)
    assert summary == {"skaters": 2, "goalies": 2}
    with mls.connect() as con:
        players = {
            r["player_id"]: dict(r)
            for r in con.execute(
                "SELECT player_id, lineup_unit, pp_unit, lineup_status, r10_shots_pg FROM player_snapshots_backtrack"
            )
        }
        goalies = {r["player_id"]: r["started"] for r in con.execute("SELECT * FROM goalie_starts")}
    assert set(players) == {1, 2, 4}  # player 3 was not created
    assert players[2]["lineup_unit"] == "D2" and players[1]["pp_unit"] == "PP1"
    assert players[1]["r10_shots_pg"] == 9.9  # published columns untouched
    assert players[4]["lineup_unit"] is None
    assert goalies == {30: 1, 31: 0}
    # idempotent
    assert sync_mod.sync(DAY) == {"skaters": 2, "goalies": 2}


@pytest.mark.usefixtures("ledger")
def test_sync_read_failure_is_a_warning(monkeypatch, capsys):
    def _boom(lo, hi):
        raise RuntimeError("PGRST205")

    monkeypatch.setattr(sync_mod, "fetch_source", _boom)
    assert sync_mod.sync(DAY) == {"skaters": 0, "goalies": 0}
    assert "could not read" in capsys.readouterr().out


def test_sync_skips_off_the_sqlite_backend(monkeypatch):
    monkeypatch.setenv("ML_HISTORY_BACKEND", "supabase")
    monkeypatch.setattr(sync_mod, "fetch_source", lambda lo, hi: pytest.fail("must not read"))
    assert sync_mod.sync(DAY) == {"skaters": 0, "goalies": 0}


def test_sync_window(monkeypatch, ledger):
    seen = {}
    monkeypatch.setattr(sync_mod, "fetch_source", lambda lo, hi: seen.update(lo=lo, hi=hi) or [])
    sync_mod.sync(DAY, lookback_days=7)
    assert seen == {"lo": "2026-12-08", "hi": DAY}

"""backfill_goalie_starts: copy pre-ledger goalie starts from the raw store."""

import importlib.util
import sqlite3
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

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


bgs = _load("backfill_goalie_starts")


def _app(game_id, player_id, team, started, date="2016-01-05", decision="W", toi="60:00"):
    return {
        "game_date": date,
        "game_id": game_id,
        "player_id": player_id,
        "team_abbrev": team,
        "opponent_abbrev": "BOS" if team != "BOS" else "TOR",
        "name": f"G{player_id}",
        "games_started": started,
        "toi": toi,
        "shots_against": 30,
        "saves": 28,
        "goals_against": 2,
        "decision": decision,
    }


def test_start_rows_copies_flag_and_box_score_line():
    rows, report = bgs.start_rows(
        [
            _app(2015020600, 1, "TOR", 1),
            _app(2015020600, 2, "TOR", 0, decision=None, toi="12:30"),
            _app(2015020600, 3, "BOS", 1, decision="L"),
        ]
    )
    assert [r["started"] for r in rows] == [1, 0, 1]
    assert rows[1]["toi_min"] == 12.5 and rows[1]["decision"] is None
    assert rows[0]["shots_against"] == 30 and rows[0]["date"] == "2016-01-05"
    assert report["written"] == 3 and report["team_games"] == 2 and report["team_games_one_starter"] == 2


def test_start_rows_keeps_existing_skips_preseason_and_never_guesses():
    rows, report = bgs.start_rows(
        [
            _app(2015020600, 1, "TOR", 1),
            _app(2015010001, 4, "TOR", 1),  # preseason
            _app(2015020601, 5, "MTL", None),  # no starter flag
        ],
        existing={(2015020600, 1)},
    )
    assert [r["player_id"] for r in rows] == [5]
    assert rows[0]["started"] is None
    assert report["kept"] == 1 and report["other_game_type"] == 1
    assert report["no_flag"] == 1 and report["team_games_no_starter"] == 1


def test_raw_appearances_reads_goalie_appearances_before_the_cutoff(tmp_path):
    db = tmp_path / "raw.sqlite"
    con = sqlite3.connect(db)
    con.execute(
        "CREATE TABLE player_games (game_date TEXT, game_id INTEGER, player_id INTEGER, team_abbrev TEXT, "
        "opponent_abbrev TEXT, name TEXT, position TEXT, games_started INTEGER, toi TEXT, shots_against INTEGER, "
        "saves INTEGER, goals_against INTEGER, decision TEXT)"
    )
    con.executemany(
        "INSERT INTO player_games VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
        [
            ("2016-01-05", 2015020600, 1, "TOR", "BOS", "A", "G", 1, "60:00", 30, 28, 2, "W"),
            ("2016-01-05", 2015020600, 2, "TOR", "BOS", "B", "G", 0, "00:00", None, None, None, None),  # dressed only
            ("2016-01-05", 2015020600, 9, "TOR", "BOS", "C", "C", None, "18:00", None, None, None, None),  # skater
            ("2021-10-12", 2021020001, 1, "TOR", "MTL", "A", "G", 1, "60:00", 25, 24, 1, "W"),  # after cutoff
        ],
    )
    con.commit()
    con.close()
    apps = bgs.raw_appearances("2021-10-01", db)
    assert [(a["game_id"], a["player_id"]) for a in apps] == [(2015020600, 1)]

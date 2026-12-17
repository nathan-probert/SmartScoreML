"""The research PP ice time block: prior-games-only rates, shares and the
opponent's shorthanded time."""

import sqlite3
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml"))

patch("supabase.create_client", return_value=MagicMock()).start()

import ml_pp_features  # noqa: E402


def three_games():
    """Club AAA (team id 1) plays BBB (2), CCC (3), BBB on days 1-3.
    Player 10 is on AAA's PP for 60/120, 120/240, 0/60 seconds; player 20 (BBB)
    plays games 1 and 3. BBB is shorthanded 120 s in game 1, 60 s in game 3;
    CCC 240 s in game 2."""
    games = pd.DataFrame(
        [
            (101, 10, "2025-10-01", "20252026", "AAA", "BBB"),
            (102, 10, "2025-10-02", "20252026", "AAA", "CCC"),
            (103, 10, "2025-10-03", "20252026", "AAA", None),  # NULL opponent, repaired
            (101, 20, "2025-10-01", "20252026", "BBB", "AAA"),
            (103, 20, "2025-10-03", "20252026", "BBB", "AAA"),
        ],
        columns=["game_id", "player_id", "date", "season", "club", "opp"],
    )
    players = pd.DataFrame(
        [
            (101, 10, 1, 600, 60, 0),
            (102, 10, 1, 720, 120, 0),
            (103, 10, 1, 540, 0, 0),
            (101, 20, 2, 900, 0, 100),
            (103, 20, 2, 840, 30, 0),
        ],
        columns=["game_id", "player_id", "team_id", "even", "pp", "pk"],
    )
    teams = pd.DataFrame(
        [
            (101, 1, 3000, 120, 0),
            (101, 2, 3000, 0, 120),
            (102, 1, 3000, 240, 60),
            (102, 3, 3000, 60, 240),
            (103, 1, 3000, 60, 120),
            (103, 2, 3000, 120, 60),
        ],
        columns=["game_id", "team_id", "even", "pp", "pk"],
    )
    return games, players, teams


def test_features_use_only_earlier_games():
    games, players, teams = three_games()
    games["opp"] = ml_pp_features._repair_opponents(games)
    out = ml_pp_features.pp_features_from_rows(players, teams, games).set_index(["date", "player_id"])
    first = out.loc[("2025-10-01", 10)]
    assert np.isnan(first["pp_toi_pg"]) and np.isnan(first["r10_pp_share"])
    third = out.loc[("2025-10-03", 10)]
    assert third["pp_toi_pg"] == pytest.approx((1 + 2) / 2)
    assert third["r10_ev_toi_pg"] == pytest.approx((10 + 12) / 2)
    assert third["r10_pp_share"] == pytest.approx(180 / 360)
    # AAA's PP minutes before game 3: (2 + 4) / 2.
    assert third["team_pp_min_pg"] == pytest.approx(3.0)
    # Opponent BBB (repaired from the NULL) was shorthanded 2 minutes in its one earlier game.
    assert third["opp_pk_min_pg"] == pytest.approx(2.0)
    assert third["exp_pp_min"] == pytest.approx(0.5 * (3.0 + 2.0) / 2)


def test_add_pp_features_merges_by_date_and_player(monkeypatch):
    games, players, teams = three_games()
    games["opp"] = ml_pp_features._repair_opponents(games)
    block = ml_pp_features.pp_features_from_rows(players, teams, games)
    monkeypatch.setattr(ml_pp_features, "pp_features", lambda refresh=False: block)
    frame = pd.DataFrame({"date": ["2025-10-03", "2025-10-03", "2025-10-04"], "player_id": [10, 20, 10]})
    out = ml_pp_features.add_pp_features(frame)
    assert len(out) == 3
    assert list(out.columns[-len(ml_pp_features.PP_FEATURES) :]) == ml_pp_features.PP_FEATURES
    assert out["pp_toi_pg"].isna().tolist() == [False, False, True]


def test_strength_rows_sweep_every_game_in_the_raw_store(tmp_path):
    sys.path.insert(0, str(ROOT / "ml" / "tests"))
    from test_backtrack_lineup_reconstruct import _game  # noqa: PLC0415

    shifts, positions = _game()
    db = tmp_path / "raw.sqlite"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE player_games (game_id INTEGER, player_id INTEGER, position TEXT)")
    con.execute(
        "CREATE TABLE shifts (game_id INTEGER, player_id INTEGER, team_id INTEGER, period INTEGER,"
        " start_time TEXT, end_time TEXT)"
    )
    for game_id in (7, 8):
        con.executemany(
            "INSERT INTO player_games VALUES (?, ?, ?)", [(game_id, pid, pos) for pid, pos in positions.items()]
        )
        con.executemany(
            "INSERT INTO shifts VALUES (?, ?, ?, ?, ?, ?)",
            [(game_id, s["playerId"], s["teamId"], s["period"], s["startTime"], s["endTime"]) for s in shifts],
        )
    con.commit()
    con.close()
    players, teams = ml_pp_features.strength_rows(db)
    assert sorted(players["game_id"].unique()) == [7, 8]
    assert len(players) == 2 * len(positions)
    home = teams[(teams["game_id"] == 8) & (teams["team_id"] == 100)].iloc[0]
    assert home["pp"] == 120

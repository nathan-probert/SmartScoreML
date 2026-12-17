"""Research block: power-play and even-strength ice time from the shift charts.

Hypothesis: who gets the power-play minutes, and how many power-play minutes
tonight's game is likely to offer, carries signal the box score rates miss.
The model already sees total TOI (sd_toi_pg, r10_toi_pg) and PP goals (ppg,
hppg), but not PP usage itself.

Per-game strength TOI comes from the raw store's ``shifts`` table through
lineup_reconstruct.strength_seconds (the same sweep that builds the actual
lineups), joined to ``player_games`` for the date and club. Every feature is
built from strictly earlier games:

  pp_toi_pg       season-to-date PP minutes per game
  r10_pp_toi_pg   PP minutes per game over the last 10 games
  r10_ev_toi_pg   even-strength minutes per game over the last 10 games
  r10_pp_share    share of the club's PP time the player was on for, last 10
  team_pp_min_pg  club's PP minutes per game, season to date
  opp_pk_min_pg   opponent's shorthanded minutes per game, season to date
  exp_pp_min      r10_pp_share x mean(team_pp_min_pg, opp_pk_min_pg): the PP
                  minutes he can expect tonight

Research only: this path reads the raw store (``make backtrack-load``), which
holds the seasons in the Storage dumps, not the current one. If the block
earns its place it moves into the ledger like the shot block, so the nightly
publisher computes it the same way.
"""

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

import ml_data
from lineup_reconstruct import strength_seconds

PP_FEATURES = [
    "pp_toi_pg",
    "r10_pp_toi_pg",
    "r10_ev_toi_pg",
    "r10_pp_share",
    "team_pp_min_pg",
    "opp_pk_min_pg",
    "exp_pp_min",
]

CACHE = Path(__file__).resolve().parents[1] / "data" / "ml" / "strength_toi.csv.gz"


def strength_rows(raw_db=None):
    """(player rows, team rows) of per-game strength seconds for every game
    in the raw store that has shifts. Player rows: game_id, player_id,
    team_id, even, pp, pk. Team rows: game_id, team_id, even, pp, pk."""
    con = sqlite3.connect(f"file:{raw_db or ml_data.RAW_DB}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    positions = {}
    for r in con.execute("SELECT game_id, player_id, position FROM player_games"):
        positions.setdefault(r["game_id"], {})[r["player_id"]] = r["position"]
    players, teams = [], []
    current, shifts = None, []

    def flush(game_id, shifts):
        if not shifts:
            return
        game_players, game_teams = strength_seconds(shifts, positions.get(game_id, {}))
        players.extend({"game_id": game_id, "player_id": pid, **row} for pid, row in game_players.items())
        teams.extend({"game_id": game_id, "team_id": tid, **row} for tid, row in game_teams.items())

    for r in con.execute(
        "SELECT game_id, player_id, team_id, period, start_time, end_time FROM shifts ORDER BY game_id"
    ):
        if r["game_id"] != current:
            flush(current, shifts)
            current, shifts = r["game_id"], []
        shifts.append(
            {
                "playerId": r["player_id"],
                "teamId": r["team_id"],
                "period": r["period"],
                "startTime": r["start_time"],
                "endTime": r["end_time"],
            }
        )
    flush(current, shifts)
    con.close()
    return pd.DataFrame(players), pd.DataFrame(teams)


def _prior_mean(frame, keys, col, window=None):
    """Mean of ``col`` over each key's strictly earlier rows (frame sorted)."""
    group = frame.groupby(keys, sort=False)[col]
    if window is None:
        return group.transform(lambda s: s.shift(1).expanding().mean())
    return group.transform(lambda s: s.shift(1).rolling(window, min_periods=1).mean())


def pp_features_from_rows(players, teams, games):
    """The PP_FEATURES per (date, player_id).

    ``games`` is player_games' (game_id, player_id, date, season, club, opp).
    Club identity comes from player_games (the abbreviations), never from the
    shift feed's numeric team ids."""
    games = games.copy()
    games["date"] = games["date"].astype(str)
    games["season"] = games["season"].astype("Int64").astype(str)

    rows = games.merge(players, on=["game_id", "player_id"], how="inner")
    # The club's own clock time on the PP that game (shift team id -> team row).
    rows = rows.merge(
        teams[["game_id", "team_id", "pp"]].rename(columns={"pp": "team_pp"}),
        on=["game_id", "team_id"],
        how="left",
    )
    rows = rows.sort_values(["player_id", "date", "game_id"]).reset_index(drop=True)
    rows["pp_min"] = rows["pp"] / 60
    rows["ev_min"] = rows["even"] / 60
    rows["pp_toi_pg"] = _prior_mean(rows, ["player_id", "season"], "pp_min")
    rows["r10_pp_toi_pg"] = _prior_mean(rows, ["player_id"], "pp_min", window=10)
    rows["r10_ev_toi_pg"] = _prior_mean(rows, ["player_id"], "ev_min", window=10)
    player = rows.groupby("player_id", sort=False)
    pp_sum = player["pp"].transform(lambda s: s.shift(1).rolling(10, min_periods=1).sum())
    team_sum = player["team_pp"].transform(lambda s: s.shift(1).rolling(10, min_periods=1).sum())
    rows["r10_pp_share"] = pp_sum / team_sum.replace(0, np.nan)

    # Team grain: one row per club per game, abbreviations from player_games.
    club_ids = rows.drop_duplicates(["game_id", "team_id"])[["game_id", "team_id", "date", "season", "club"]]
    team_games = club_ids.merge(teams, on=["game_id", "team_id"], how="inner")
    team_games = team_games.sort_values(["club", "date", "game_id"]).reset_index(drop=True)
    team_games["pp_min"] = team_games["pp"] / 60
    team_games["pk_min"] = team_games["pk"] / 60
    team_games["team_pp_min_pg"] = _prior_mean(team_games, ["club", "season"], "pp_min")
    team_games["team_pk_min_pg"] = _prior_mean(team_games, ["club", "season"], "pk_min")
    team_rates = team_games.drop_duplicates(["date", "club"], keep="last")[
        ["date", "club", "team_pp_min_pg", "team_pk_min_pg"]
    ]

    out = rows[["date", "player_id", "club", "opp", "pp_toi_pg", "r10_pp_toi_pg", "r10_ev_toi_pg", "r10_pp_share"]]
    out = out.merge(team_rates[["date", "club", "team_pp_min_pg"]], on=["date", "club"], how="left")
    out = out.merge(
        team_rates[["date", "club", "team_pk_min_pg"]].rename(
            columns={"club": "opp", "team_pk_min_pg": "opp_pk_min_pg"}
        ),
        on=["date", "opp"],
        how="left",
    )
    tonight = out[["team_pp_min_pg", "opp_pk_min_pg"]].mean(axis=1)
    out["exp_pp_min"] = out["r10_pp_share"] * tonight
    return out.drop_duplicates(["date", "player_id"], keep="last")[["date", "player_id", *PP_FEATURES]]


def pp_features(refresh=False):
    """PP_FEATURES from the raw store, the strength sweep cached under data/ml/."""
    if CACHE.exists() and not refresh:
        cached = pd.read_csv(CACHE)
        players = cached[cached["kind"] == "player"].drop(columns="kind")
        teams = cached[cached["kind"] == "team"].drop(columns=["kind", "player_id"])
    else:
        players, teams = strength_rows()
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        pd.concat([players.assign(kind="player"), teams.assign(kind="team")], ignore_index=True).to_csv(
            CACHE, index=False
        )
    print(f"strength TOI: {len(players):,} player-games, {len(teams):,} team-games", flush=True)
    games = ml_data.club_map()
    games["opp"] = _repair_opponents(games)
    return pp_features_from_rows(players, teams, games)


def _repair_opponents(games):
    """player_games leaves opponent_abbrev NULL on some rows (MODEL_NOTES
    gotcha 1); every game has exactly two clubs, so take the other one."""
    clubs = games.dropna(subset=["club"]).groupby("game_id")["club"].unique()
    other = {}
    for game_id, pair in clubs.items():
        if len(pair) == 2:
            other[(game_id, pair[0])] = pair[1]
            other[(game_id, pair[1])] = pair[0]
    filled = [other.get((g, c)) for g, c in zip(games["game_id"], games["club"], strict=True)]
    return games["opp"].where(games["opp"].notna(), pd.Series(filled, index=games.index))


def add_pp_features(frame, refresh=False):
    """Merge PP_FEATURES onto the training frame by (date, player_id)."""
    block = pp_features(refresh=refresh)
    frame = frame.drop(columns=PP_FEATURES, errors="ignore").merge(
        block, on=["date", "player_id"], how="left", validate="many_to_one"
    )
    covered = frame["r10_pp_toi_pg"].notna().mean() if len(frame) else 0.0
    print(f"PP ice time block: {covered:.1%} of rows covered", flush=True)
    return frame

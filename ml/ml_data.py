"""Data loading for training and backtests: the history tables and the raw store.

Reads the ledger tables (``Player-Snapshots-backtrack-{ENV}``,
``Team-Stats-backtrack-{ENV}``, ``Goalie-Snapshots-backtrack-{ENV}``), the
recorded goalie starters, and the raw NHL store's club map. Every read is
cached as a CSV under data/ml/ so repeat runs never touch the network.

``ML_HISTORY_BACKEND=sqlite`` reads the local ledger instead of PostgREST.
No feature math lives here; see ml_features.py.
"""

import os
import sqlite3
import time
from pathlib import Path

import pandas as pd

import ml_history_store
import ml_ledger
from ml_config import SUPABASE_ADMIN_CLIENT

CACHE_DIR = Path(__file__).resolve().parents[1] / "data" / "ml"
RAW_DB = Path(__file__).resolve().parents[1] / "data" / "raw_nhl.sqlite"
PAGE = 10_000


GOALIE_STARTS_TABLE = "Goalie-Starts-prod"


def player_table(env):
    return f"Player-Snapshots-backtrack-{env}"


def team_stats_table(env):
    return f"Team-Stats-backtrack-{env}"


def goalie_table(env):
    return f"Goalie-Snapshots-backtrack-{env}"


def _month_windows(min_date, max_date):
    """Half-open month windows covering [min_date, max_date]."""
    start = pd.Timestamp(min_date).normalize().replace(day=1)
    end = pd.Timestamp(max_date)
    while start <= end:
        nxt = start + pd.offsets.MonthBegin(1)
        yield start.strftime("%Y-%m-%d"), nxt.strftime("%Y-%m-%d")
        start = nxt


def _fetch_window(table, order_cols, lo, hi, chunk):
    """Fetch one date window; small offsets avoid PostgREST statement timeouts."""
    query = SUPABASE_ADMIN_CLIENT.table(table).select("*").gte("date", lo).lt("date", hi)
    for col in order_cols:
        query = query.order(col)
    frames = []
    offset = 0
    while True:
        rows = query.range(offset, offset + chunk - 1).execute().data
        if not rows:
            break
        frames.append(pd.DataFrame(rows))
        offset += len(rows)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def fetch_table(table, order_cols, refresh=False, chunk=PAGE):
    """One history table as a DataFrame.

    ``ML_HISTORY_BACKEND=sqlite`` (use_ledger) reads the local ledger with
    one SELECT and no cache. The supabase backend downloads through
    PostgREST in month windows into a CSV cache under data/ml/."""
    if ml_history_store.backend() == "sqlite":
        # The local ledger is the source itself; a CSV copy would only go
        # stale behind the nightly ledger job.
        frame = ml_history_store.fetch_window(
            table, columns=["*"], lo="0000-01-01", hi="9999-12-31", order_cols=order_cols
        )
        if frame.empty:
            raise RuntimeError(f"{table} is empty in the ledger - wrong --env, or the ledger was not pulled")
        return frame

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / f"{table.lower().replace('-', '_')}.csv"
    if path.exists() and not refresh:
        return pd.read_csv(path)

    print(f"fetching {table} ...", flush=True)
    start = time.time()
    first = SUPABASE_ADMIN_CLIENT.table(table).select("date").order("date").limit(1).execute().data
    last = SUPABASE_ADMIN_CLIENT.table(table).select("date").order("date", desc=True).limit(1).execute().data
    if not first or not last:
        raise RuntimeError(f"{table} is empty - wrong --env, or nothing was published to it")

    # A single ordered range over 600k+ rows trips PostgREST's statement
    # timeout (57014). Month windows keep each offset small while preserving
    # the CSV's columns and values.
    frames = []
    for lo, hi in _month_windows(first[0]["date"], last[0]["date"]):
        part = _fetch_window(table, order_cols, lo, hi, chunk)
        if not part.empty:
            frames.append(part)
    if not frames:
        raise RuntimeError(f"{table} is empty - wrong --env, or nothing was published to it")
    frame = pd.concat(frames, ignore_index=True)
    frame.to_csv(path, index=False)
    print(f"  {len(frame):,} rows in {time.time() - start:.0f}s -> {path.name}")
    return frame


def load_frames(env, refresh=False):
    players = fetch_table(player_table(env), ["date", "player_id"], refresh)
    teams = fetch_table(team_stats_table(env), ["season", "team_abbrev", "game_id"], refresh)
    goalies = fetch_table(goalie_table(env), ["season", "player_id", "date"], refresh)
    return players, teams, goalies


def load_starters():
    """The goalie_starts ledger (date, team_abbrev, player_id, started) the
    nightly backfill writes from the box score's starter flag. Only the
    sqlite ledger carries it; any other backend yields an empty frame, so
    build_frame falls back to the most-games-played proxy everywhere."""
    columns = ["date", "team_abbrev", "player_id", "started"]
    if ml_history_store.backend() != "sqlite":
        print("goalie starters: the sqlite ledger is not selected - using the regular-starter proxy", flush=True)
        return pd.DataFrame(columns=columns)
    frame = ml_history_store.fetch_window(
        GOALIE_STARTS_TABLE, columns=columns, lo="0000-01-01", hi="9999-12-31", order_cols=["date"]
    )
    print(f"goalie starters: {int((frame['started'] == 1).sum()):,} recorded starts", flush=True)
    return frame


def club_map():
    """(date, player_id) -> club, opponent, game_id, season, from the raw store.

    The Supabase name column renders both New York clubs as "New York", so a
    name merge cannot resolve which club a player skated for on a shared date.
    ``player_games`` holds team_abbrev / opponent_abbrev boxed per player per
    game - the audit trail the migrations designate as the source of truth.
    """
    con = sqlite3.connect(f"file:{RAW_DB}?mode=ro", uri=True)
    frame = pd.read_sql_query(
        "SELECT game_date AS date, player_id, game_id, season, team_abbrev AS club, "
        "opponent_abbrev AS opp FROM player_games",
        con,
    )
    con.close()
    # player_games.season is INTEGER; the Supabase CSVs carry it as TEXT.
    frame["season"] = frame["season"].astype("Int64").astype(str)
    return frame


def raw_player_games():
    """One row per player per game from the raw store's ``player_games``:
    player_id, date, season, goals, shots, toi (the shot/TOI block's input)."""
    con = sqlite3.connect(f"file:{RAW_DB}?mode=ro", uri=True)
    games = pd.read_sql_query(
        "SELECT player_id, game_date AS date, season, goals, shots, toi FROM player_games",
        con,
    )
    con.close()
    return games


def use_ledger(path=None):
    """Point every history read at the SQLite ledger (the training source).

    ``path`` is an existing ledger file; without it the per-season files are
    pulled from Storage and materialized (ml_ledger.pull). The Postgres
    backtrack tables the supabase backend would read were dropped in the
    Nov 2026 cutover, so training always reads the ledger. Returns the path.
    """
    os.environ["ML_HISTORY_BACKEND"] = "sqlite"
    if path is None:
        path = ml_ledger.pull()
    os.environ["ML_HISTORY_DB"] = str(path)
    print(f"history reads: ledger {path}", flush=True)
    return Path(path)

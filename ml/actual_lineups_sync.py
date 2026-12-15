"""Copy the actual lineups SmartScore records into the training ledger.

SmartScore's morning Backfill step (smartscore/actual_lineups.py there)
writes ``Lineups-Actual-prod``: one row per player per completed game, with
skater units rebuilt from the shift chart (F1-F4 / D1-D3, PP1/PP2,
lineup_status ACTUAL) and the box score's starter flag for goalies. That
table is the source of truth; this module only mirrors it into the ledger
the model trains on:

* skater units are topped up onto ``player_snapshots_backtrack``'s lineup
  columns, for (date, player_id) rows the ledger already holds - nothing else
  on the row is touched and no row is created;
* goalies go to ``goalie_starts`` (date, game_id, player_id, started, ...).

It re-reads the last :data:`LOOKBACK_DAYS` days on every run (upserts are
idempotent), so a lineup SmartScore records a day late still lands. Runs on
the sqlite ledger backend only, after the nightly backfill.
"""

import datetime

import ml_history_store
from ml_config import SUPABASE_ADMIN_CLIENT

SOURCE_TABLE = "Lineups-Actual-prod"
PLAYER_TABLE = "Player-Snapshots-backtrack-prod"
GOALIE_STARTS_TABLE = "Goalie-Starts-prod"
LINEUP_COLUMNS = ("lineup_unit", "lineup_position_group", "pp_unit", "lineup_status")
GOALIE_COLUMNS = ("date", "game_id", "player_id", "team_abbrev", "opponent_abbrev", "name", "toi_min")
LOOKBACK_DAYS = 7
PAGE = 1000


def fetch_source(lo, hi):
    """Lineups-Actual rows with lo <= date <= hi."""
    rows, offset = [], 0
    while True:
        page = (
            SUPABASE_ADMIN_CLIENT.table(SOURCE_TABLE)
            .select("*")
            .gte("date", lo)
            .lte("date", hi)
            .order("game_id")
            .order("player_id")
            .range(offset, offset + PAGE - 1)
            .execute()
            .data
            or []
        )
        rows.extend(page)
        if len(page) < PAGE:
            return rows
        offset += PAGE


def split_rows(source_rows, ledger_keys):
    """(skater top-ups, goalie rows) from Lineups-Actual rows.

    ``ledger_keys`` is {date: set(player_id)} of rows the ledger holds."""
    skaters, goalies = [], []
    for row in source_rows:
        player_id = int(row["player_id"])
        if row.get("position") == "G":
            goalies.append(
                {
                    **{col: row.get(col) for col in GOALIE_COLUMNS},
                    "player_id": player_id,
                    "started": None if row.get("started") is None else int(bool(row["started"])),
                }
            )
        elif row.get("lineup_unit") and player_id in ledger_keys.get(row["date"], set()):
            skaters.append({"date": row["date"], "player_id": player_id, **{c: row.get(c) for c in LINEUP_COLUMNS}})
    return skaters, goalies


def sync(through_date, lookback_days=LOOKBACK_DAYS):
    """Mirror the window ending at ``through_date`` into the ledger. Returns
    {"skaters": n, "goalies": n}; a read failure warns and returns zeros (the
    lineups are training data, never a reason to fail the nightly run)."""
    summary = {"skaters": 0, "goalies": 0}
    if ml_history_store.backend() != "sqlite":
        print("actual lineups: the sqlite ledger is not selected - skipping the sync", flush=True)
        return summary
    hi = datetime.date.fromisoformat(through_date)
    lo = (hi - datetime.timedelta(days=lookback_days - 1)).isoformat()
    try:
        source = fetch_source(lo, hi.isoformat())
    except Exception as exc:  # noqa: BLE001 - see docstring
        print(f"WARNING: actual lineups: could not read {SOURCE_TABLE} ({type(exc).__name__}: {exc})", flush=True)
        return summary
    dates = sorted({row["date"] for row in source})
    ledger_keys = {day: ml_history_store.existing_player_keys(PLAYER_TABLE, day) for day in dates}
    skaters, goalies = split_rows(source, ledger_keys)
    summary["skaters"] = ml_history_store.upsert_rows(PLAYER_TABLE, skaters)
    summary["goalies"] = ml_history_store.upsert_rows(GOALIE_STARTS_TABLE, goalies)
    print(
        f"actual lineups {lo}..{hi}: {summary['skaters']} skater row(s) topped up, "
        f"{summary['goalies']} goalie row(s) from {SOURCE_TABLE}",
        flush=True,
    )
    return summary

"""Copy SmartScore's per-game records into the training ledger.

SmartScore's morning Backfill step (smartscore/actual_lineups.py there) is
the only place game results are read from the NHL. It writes
``Lineups-Actual-prod``: one row per player per completed game, with the
actual lineup (F1-F4 / D1-D3, PP1/PP2 from the shift chart), the goalie
starter flag and the box score line (goals, shots, points, ice time, ...).
This module mirrors that table into the ledger the model trains on:

* skaters -> ``player_snapshots_backtrack``: a row the ledger already holds
  gets the raw block (game_goals / game_shots / game_points / game_toi_min)
  and the actual lineup columns, nothing else; a row it lacks is created
  with the identity columns (name, team, opponent, scored) as well;
* goalies -> ``goalie_starts`` (date, game_id, player_id, started, ...);
* teams -> one ``team_stats_backtrack`` row per club per game after the
  table's latest date (rest-day features read the (date, team) pairs; the
  rates stay NULL, the live snapshot carries today's);
* every date with skater stat rows gets a ``player_game_raw_markers`` row.

It re-reads the last :data:`LOOKBACK_DAYS` days on every run (all writes are
idempotent upserts), so a game SmartScore records a day late still lands.
Rows SmartScore stored before it kept the box score line (``goals`` NULL)
contribute only their lineup and starter. Runs on the sqlite ledger backend
only; a read failure warns and writes nothing, never failing the job.
"""

import datetime

import ml_history_store
import ml_ledger
import team_map
from ml_config import SUPABASE_ADMIN_CLIENT

SOURCE_TABLE = "Lineups-Actual-prod"
PLAYER_TABLE = "Player-Snapshots-backtrack-prod"
TEAM_TABLE = "Team-Stats-backtrack-prod"
GOALIE_STARTS_TABLE = "Goalie-Starts-prod"
MARKER_TABLE = "Player-Game-Raw-Markers-prod"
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


def _has_stats(row):
    return row.get("goals") is not None


def _raw_block(row):
    return {
        "game_goals": int(row.get("goals") or 0),
        "game_shots": int(row.get("shots") or 0),
        "game_points": int(row.get("points") or 0),
        "game_toi_min": row.get("toi_min"),
    }


def skater_rows(source_rows, ledger_keys):
    """Ledger player rows from Lineups-Actual skater rows.

    ``ledger_keys`` is {date: set(player_id)} of rows the ledger holds. An
    existing row gets only the raw block and lineup columns; a missing one
    is created with its identity columns too. A source row with neither a
    stat line nor a lineup unit has nothing to give and is skipped."""
    rows = []
    for row in source_rows:
        if row.get("position") == "G":
            continue
        stats = _has_stats(row)
        if not stats and not row.get("lineup_unit"):
            continue
        player_id = int(row["player_id"])
        out = {"date": row["date"], "player_id": player_id}
        if row.get("lineup_unit"):
            out.update({col: row.get(col) for col in LINEUP_COLUMNS})
        if stats:
            out.update(_raw_block(row))
        if player_id not in ledger_keys.get(row["date"], set()):
            if not stats:
                # no stat line yet: never create a row from a lineup alone
                continue
            out.update(
                {
                    "name": row.get("name") or f"player-{player_id}",
                    "team_abbrev": row.get("team_abbrev"),
                    "opponent_abbrev": row.get("opponent_abbrev"),
                    "scored": 1 if out["game_goals"] > 0 else 0,
                }
            )
        rows.append(out)
    return rows


def goalie_rows(source_rows):
    return [
        {
            **{col: row.get(col) for col in GOALIE_COLUMNS},
            "player_id": int(row["player_id"]),
            "started": None if row.get("started") is None else int(bool(row["started"])),
        }
        for row in source_rows
        if row.get("position") == "G"
    ]


def team_rows(source_rows, after_date):
    """One team row per (club, game) on dates after ``after_date``."""
    seen, rows = set(), []
    for row in source_rows:
        club, day, game_id = row.get("team_abbrev"), row["date"], row.get("game_id")
        if not club or not game_id or (after_date and day <= after_date) or (club, game_id) in seen:
            continue
        seen.add((club, game_id))
        rows.append(
            {
                "season": ml_ledger.season_of(day),
                "team_abbrev": club,
                "team_name": team_map.to_place(club),
                "date": day,
                "game_id": int(game_id),
                "tgpg": None,
                "otga": None,
                "otshga": None,
            }
        )
    return rows


def marker_rows(source_rows):
    """{date: (games, player_games)} for dates with skater stat lines."""
    games, players = {}, {}
    for row in source_rows:
        if row.get("position") == "G" or not _has_stats(row):
            continue
        games.setdefault(row["date"], set()).add(row.get("game_id"))
        players[row["date"]] = players.get(row["date"], 0) + 1
    return {day: (len(games[day]), players[day]) for day in games}


def sync(through_date, lookback_days=LOOKBACK_DAYS):
    """Mirror the window ending at ``through_date`` into the ledger.

    Returns {"skaters", "goalies", "teams", "dates"} counts."""
    summary = {"skaters": 0, "goalies": 0, "teams": 0, "dates": 0}
    if ml_history_store.backend() != "sqlite":
        print("ledger sync: the sqlite ledger is not selected - skipping", flush=True)
        return summary
    hi = datetime.date.fromisoformat(through_date)
    lo = (hi - datetime.timedelta(days=lookback_days - 1)).isoformat()
    try:
        source = fetch_source(lo, hi.isoformat())
    except Exception as exc:  # noqa: BLE001 - see module docstring
        print(f"WARNING: ledger sync: could not read {SOURCE_TABLE} ({type(exc).__name__}: {exc})", flush=True)
        return summary
    if not source:
        print(f"WARNING: ledger sync: {SOURCE_TABLE} has no rows for {lo}..{hi}", flush=True)
        return summary

    dates = sorted({row["date"] for row in source})
    ledger_keys = {day: ml_history_store.existing_player_keys(PLAYER_TABLE, day) for day in dates}
    summary["skaters"] = ml_history_store.upsert_rows(PLAYER_TABLE, skater_rows(source, ledger_keys))
    summary["goalies"] = ml_history_store.upsert_rows(GOALIE_STARTS_TABLE, goalie_rows(source))
    summary["teams"] = ml_history_store.upsert_rows(
        TEAM_TABLE, team_rows(source, ml_history_store.latest_date(TEAM_TABLE))
    )
    for day, (games, players) in sorted(marker_rows(source).items()):
        ml_history_store.marker_upsert(MARKER_TABLE, {"date": day, "games": games, "player_games": players})
        summary["dates"] += 1

    missing = [day for day in dates if day not in marker_rows(source)]
    if missing:
        print(f"WARNING: ledger sync: no box score lines yet for {missing}", flush=True)
    print(
        f"ledger sync {lo}..{hi} from {SOURCE_TABLE}: {summary['skaters']} skater row(s), "
        f"{summary['goalies']} goalie row(s), {summary['teams']} team row(s), {summary['dates']} date(s) marked",
        flush=True,
    )
    return summary

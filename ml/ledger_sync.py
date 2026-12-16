"""Copy SmartScore's per-game records into the training ledger.

SmartScore's morning Backfill step (smartscore/actual_lineups.py there) is
the only place game results are read from the NHL. It writes
``Lineups-Actual-prod``: one row per player per completed game, with the
actual lineup (F1-F4 / D1-D3, PP1/PP2 from the shift chart), the goalie
starter flag and the box score line (goals, shots, points, ice time, ...).
This module mirrors that table into the ledger the model trains on:

* skaters -> ``player_snapshots_backtrack``: a row the ledger already holds
  gets the raw block (game_goals / game_shots / game_points / game_toi_min /
  game_ppg) and the actual lineup columns; a row it lacks is created with
  the identity columns (name, team, opponent, scored) as well;
* goalies -> ``goalie_starts`` (date, game_id, player_id, started, ...);
* teams -> one ``team_stats_backtrack`` row per club per game (rest-day
  features read the (date, team) pairs);
* every date with skater stat rows gets a ``player_game_raw_markers`` row.

It also copies the PRE-GAME inputs the live model saw that morning from
SmartScore's ``Player-Snapshots-prod`` (fetch_snapshots), so training rows
for these games carry exactly what was served:

* player rates (gpg, hgpg, five_gpg, hppg), tims, home, injury fields;
* the projected lineup into proj_lineup_unit / proj_pp_unit /
  proj_lineup_status (the actual lineup stays in lineup_unit / pp_unit);
* the club rates (tgpg, otga, otshga) onto the team rows;
* the projected opposing goalie's line into ``goalie_snapshots_backtrack``.

Values the ledger already holds (the reconstructed history) are never
overwritten; only missing ones are filled.

It re-reads the last :data:`LOOKBACK_DAYS` days on every run (all writes are
idempotent upserts), so a game SmartScore records a day late still lands.
Rows SmartScore stored before it kept the box score line (``goals`` NULL)
contribute only their lineup and starter. Runs on the sqlite ledger backend
only; a read failure warns and writes nothing, never failing the job.
"""

import datetime
import zlib

import ml_history_store
import ml_ledger
import team_map
from ml_config import SUPABASE_ADMIN_CLIENT

SOURCE_TABLE = "Lineups-Actual-prod"
SNAPSHOT_TABLE = "Player-Snapshots-prod"
GOALIE_SNAPSHOT_TABLE = "Goalie-Snapshots-backtrack-prod"
RATE_COLUMNS = ("gpg", "hgpg", "five_gpg", "hppg", "tims", "home", "injury_status", "injury_desc", "team_name")
TEAM_RATE_COLUMNS = ("tgpg", "otga", "otshga")
PROJECTED_COLUMNS = {
    "lineup_unit": "proj_lineup_unit",
    "pp_unit": "proj_pp_unit",
    "lineup_status": "proj_lineup_status",
}
OPP_GOALIE_COLUMNS = {
    "opp_goalie_gaa": "gaa",
    "opp_goalie_save_pct": "save_pct",
    "opp_goalie_record": "record",
    "opp_goalie_shutouts": "shutouts",
    "opp_goalie_games_played": "games_played",
}
SNAPSHOT_COLUMNS = (
    "date",
    "player_id",
    *RATE_COLUMNS,
    *TEAM_RATE_COLUMNS,
    *PROJECTED_COLUMNS,
    "opp_goalie_name",
    *OPP_GOALIE_COLUMNS,
)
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


def fetch_snapshots(lo, hi):
    """{(date, player_id): Player-Snapshots-prod row} with lo <= date <= hi:
    the morning pre-game inputs the live model scored."""
    rows, offset = [], 0
    while True:
        page = (
            SUPABASE_ADMIN_CLIENT.table(SNAPSHOT_TABLE)
            .select(",".join(SNAPSHOT_COLUMNS))
            .gte("date", lo)
            .lte("date", hi)
            .order("date")
            .order("player_id")
            .range(offset, offset + PAGE - 1)
            .execute()
            .data
            or []
        )
        rows.extend(page)
        if len(page) < PAGE:
            break
        offset += PAGE
    return {(row["date"], int(row["player_id"])): row for row in rows}


def _known(value):
    return value is not None and value != ""


def _has_stats(row):
    return row.get("goals") is not None


def _raw_block(row):
    return {
        "game_goals": int(row.get("goals") or 0),
        "game_shots": int(row.get("shots") or 0),
        "game_points": int(row.get("points") or 0),
        "game_toi_min": row.get("toi_min"),
        "game_ppg": None if row.get("power_play_goals") is None else int(row["power_play_goals"]),
    }


def skater_rows(source_rows, ledger_keys, snapshots=None, rated=frozenset()):
    """Ledger player rows from Lineups-Actual skater rows.

    ``ledger_keys`` is {date: set(player_id)} of rows the ledger holds. An
    existing row gets only the raw block and lineup columns; a missing one
    is created with its identity columns too. A source row with neither a
    stat line nor a lineup unit has nothing to give and is skipped.

    ``snapshots`` ({(date, player_id): Player-Snapshots-prod row}) adds the
    pre-game rates and projected lineup, except on rows in ``rated`` (keys
    whose ledger row already carries rates)."""
    snapshots = snapshots or {}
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
        snap = snapshots.get((row["date"], player_id))
        if snap and (row["date"], player_id) not in rated:
            out.update({col: snap[col] for col in RATE_COLUMNS if _known(snap.get(col))})
            out.update({dst: snap[src] for src, dst in PROJECTED_COLUMNS.items() if _known(snap.get(src))})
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


def _club_snapshots(source_rows, snapshots):
    """{(date, club): one of its skaters' snapshot rows} - the club rates and
    the opposing goalie are the same on every row of a club's slate."""
    out = {}
    for row in source_rows:
        club = row.get("team_abbrev")
        snap = snapshots.get((row["date"], int(row["player_id"])))
        if club and snap and (row["date"], club) not in out:
            out[(row["date"], club)] = snap
    return out


def team_rows(source_rows, after_date, snapshots=None, rated=frozenset()):
    """One team row per (club, game). New games (after ``after_date``) are
    created; any game gets the club's pre-game rates from the snapshot unless
    its (date, club) is in ``rated`` (already carries them)."""
    by_club = _club_snapshots(source_rows, snapshots or {})
    seen, rows = set(), []
    for row in source_rows:
        club, day, game_id = row.get("team_abbrev"), row["date"], row.get("game_id")
        if not club or not game_id or (club, game_id) in seen:
            continue
        seen.add((club, game_id))
        snap = by_club.get((day, club))
        rates = (
            {col: snap[col] for col in TEAM_RATE_COLUMNS if _known(snap.get(col))}
            if snap and (day, club) not in rated
            else {}
        )
        is_new = not after_date or day > after_date
        if not is_new and not rates:
            continue
        out = {"season": ml_ledger.season_of(day), "team_abbrev": club, "date": day, "game_id": int(game_id)}
        if is_new:
            out["team_name"] = team_map.to_place(club)
        out.update(rates)
        rows.append(out)
    return rows


def _goalie_id(name, source_rows, day, club):
    """The opposing goalie's player_id: the Lineups-Actual goalie of that
    club and date with the same name, or a stable negative id from the name
    when the projected goalie did not dress (his line was still the input)."""
    key = (name or "").strip().lower()
    for row in source_rows:
        if (
            row.get("position") == "G"
            and row["date"] == day
            and row.get("team_abbrev") == club
            and (row.get("name") or "").strip().lower() == key
        ):
            return int(row["player_id"])
    return -(zlib.crc32(key.encode()) % 1_000_000_000) - 1


def goalie_snapshot_rows(source_rows, snapshots, covered=frozenset()):
    """One goalie_snapshots_backtrack row per (date, club) for the goalie the
    morning snapshot projected against that club's opponent, with the stat
    line the model scored. (date, club) pairs in ``covered`` already have a
    goalie row and are skipped."""
    rows = []
    for (day, club), snap in _club_snapshots(source_rows, snapshots).items():
        opp = next(
            (
                row.get("opponent_abbrev")
                for row in source_rows
                if row["date"] == day and row.get("team_abbrev") == club
            ),
            None,
        )
        if not opp or (day, opp) in covered or not _known(snap.get("opp_goalie_name")):
            continue
        covered = covered | {(day, opp)}
        out = {
            "season": ml_ledger.season_of(day),
            "player_id": _goalie_id(snap["opp_goalie_name"], source_rows, day, opp),
            "team_abbrev": opp,
            "team_name": team_map.to_place(opp),
            "date": day,
            "name": snap["opp_goalie_name"],
        }
        out.update({dst: snap[src] for src, dst in OPP_GOALIE_COLUMNS.items() if _known(snap.get(src))})
        rows.append(out)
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


def _rated(table, columns, lo, hi, key, value_col=None):
    """Keys of ledger rows in [lo, hi) that already exist (or, with
    ``value_col``, already carry that value) - never overwritten."""
    frame = ml_history_store.fetch_window(table, columns, lo, hi, list(key))
    if frame.empty:
        return frozenset()
    if value_col:
        frame = frame[frame[value_col].notna()]
    return frozenset(
        (row[0], int(row[1]) if key[1] == "player_id" else row[1]) for row in frame[list(key)].itertuples(index=False)
    )


def sync(through_date, lookback_days=LOOKBACK_DAYS):
    """Mirror the window ending at ``through_date`` into the ledger.

    Returns {"skaters", "goalies", "teams", "dates"} counts."""
    summary = {"skaters": 0, "goalies": 0, "teams": 0, "opp_goalies": 0, "snapshots": 0, "dates": 0}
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

    try:
        snapshots = fetch_snapshots(lo, hi.isoformat())
    except Exception as exc:  # noqa: BLE001 - the box score copy still runs
        print(f"WARNING: ledger sync: could not read {SNAPSHOT_TABLE} ({type(exc).__name__}: {exc})", flush=True)
        snapshots = {}

    dates = sorted({row["date"] for row in source})
    end = (hi + datetime.timedelta(days=1)).isoformat()
    ledger_keys = {day: ml_history_store.existing_player_keys(PLAYER_TABLE, day) for day in dates}
    rated_players = _rated(PLAYER_TABLE, ["date", "player_id", "gpg"], lo, end, ("date", "player_id"), "gpg")
    rated_teams = _rated(TEAM_TABLE, ["date", "team_abbrev", "tgpg"], lo, end, ("date", "team_abbrev"), "tgpg")
    covered_goalies = _rated(GOALIE_SNAPSHOT_TABLE, ["date", "team_abbrev", "gaa"], lo, end, ("date", "team_abbrev"))
    summary["skaters"] = ml_history_store.upsert_rows(
        PLAYER_TABLE, skater_rows(source, ledger_keys, snapshots, rated_players)
    )
    summary["goalies"] = ml_history_store.upsert_rows(GOALIE_STARTS_TABLE, goalie_rows(source))
    summary["teams"] = ml_history_store.upsert_rows(
        TEAM_TABLE, team_rows(source, ml_history_store.latest_date(TEAM_TABLE), snapshots, rated_teams)
    )
    summary["opp_goalies"] = ml_history_store.upsert_rows(
        GOALIE_SNAPSHOT_TABLE, goalie_snapshot_rows(source, snapshots, covered_goalies)
    )
    summary["snapshots"] = len(snapshots)
    for day, (games, players) in sorted(marker_rows(source).items()):
        ml_history_store.marker_upsert(MARKER_TABLE, {"date": day, "games": games, "player_games": players})
        summary["dates"] += 1

    missing = [day for day in dates if day not in marker_rows(source)]
    if missing:
        print(f"WARNING: ledger sync: no box score lines yet for {missing}", flush=True)
    print(
        f"ledger sync {lo}..{hi} from {SOURCE_TABLE}: {summary['skaters']} skater row(s), "
        f"{summary['goalies']} goalie row(s), {summary['teams']} team row(s), "
        f"{summary['opp_goalies']} opposing-goalie row(s) from {summary['snapshots']} snapshot row(s), "
        f"{summary['dates']} date(s) marked",
        flush=True,
    )
    return summary

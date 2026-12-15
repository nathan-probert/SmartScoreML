"""Gap-filler: top up Player-Snapshots-backtrack-prod for the recent completed
game days the nightly publish has not covered yet.

THE SHARED LEDGER RULE: there is exactly ONE history ledger now
(Player-Snapshots-backtrack-prod - the dev backtracking snapshot tables were
deleted, docs/backtrack_dev_deleted.md). The backfill ALWAYS targets the
shared ledger INDEPENDENT of the ``--env`` argument: a dev-mode run heals the
same shared history the prod nightly publishes (self-healing; no false
"bootstrap wall" for dev). Only the LIVE snapshot table
(Player-Snapshots-{env}) and the Picks table stay env-resolved, and this
helper touches neither of them. The arg is kept for CLI/workflow
compatibility only (ml-picks.yml still passes --env).

WHY (stage-2 exactness): the daily picks pass recomputes today's rolling/
career shot features EXACTLY from the published per-game raw columns
(game_goals / game_shots / game_points / game_toi_min on Player-Snapshots-
backtrack-prod, added by supabase/migrations/20261027_add_per_game_raw_
columns_player_snapshots_backtrack.sql). A published day with no rows would
silently leave those games out of every player's shift(1)/rolling window, so
this helper - the run's FIRST step of the day (run_daily_picks.run invokes it
before any history is read; the ml-picks workflow runs it as its own first
step too, where the per-date markers make the second call a no-op skip):

  1. Reads the table's latest published date L (one query) and the dates the
     marker table (Player-Game-Raw-Markers-prod - the shared ledger's marker
     shelf, same migration) already
     recorded as fully backfilled.
  2. For EVERY game date strictly after L, up to ``--through-date``
     (default: ET-yesterday; usually exactly one day), NOT yet marked:
       * one schedule request for that date (nhl_client.fetch_schedule), games
         filtered to gameType 2/3 AND an explicitly-terminal game state
         (FINAL/OFF - the fetch_boxscore cache-hostage guard: a box score is
         never requested for a LIVE/FUT game, so no in-flight line-up can be
         cached as final);
       * one FRESH boxscore request per FINAL game - the cache-hostage
         hazard cuts both ways: a boxscore file cached while the game was
         still LIVE (an earlier crawl that raced the clock) would otherwise
         be served forever, so the helper DELETES any existing
         ``boxscore-<id>.json`` cache file before every fetch and lets
         fetch_boxscore re-GET and re-cache the final data (nhl_client is
         not modified; the override lives entirely here);
       * every SKATER row (position != 'G' - goalies live on
         Goalie-Snapshots-backtrack, matching local_store.publish) becomes an
         upsert keyed (date, player_id), in two lanes so no published column
         is ever clobbered:
           - a row the table already owns gets ONLY the raw block
             (game_shots/game_goals/game_points/game_toi_min) - PostgREST
             merge-duplicates updates exactly the payload's keys, so the 16
             precomputed rolling columns and every other published column
             are untouched;
           - a row the table lacks is CREATED as a minimal snapshot shape:
             identity columns (date, player_id, name, team_abbrev,
             opponent_abbrev, scored) + the raw block, with the rolling
             cells left NULL for the nightly publish to fill forward. No
             ``season`` value ships - the backtracking tables carry no
             season column and never have (run_daily_picks derives the
             season label from the date at recompute time), so a season
             key would be an unmapped-column PostgREST 400 (PGRST204).
       * the game's ACTUAL lineups follow the raw rows: one shift-chart
         request per game (cache dropped first, like the box score) is
         reconstructed into F1-F4 / D1-D3 / PP1-PP2 and topped up onto the
         lineup columns (lineup_status ACTUAL); both teams' goalies, with
         the box score's starter flag, go to goalie_starts (sqlite ledger
         only). A missing shift chart costs only that game's lineups, never
         the date;
       * a per-date marker row is written AFTER the upserts land - a date
         whose games were not all final, or whose writes failed, stays
         UNMARKED and is retried by a later pass; a marked date costs the
         next run NOTHING (no schedule request, no writes): the
         first-run-of-day backfill runs once and every same-day re-run is a
         pure skip.
  3. DOES NOT recompute the 16 rolling columns: those belong to the training-
     side history the nightly publish/attach carries.

Retry envelope per the repo's patterns: three tries per batch with
exponential backoff (nhl_client._get_json's shape); one failed batch fails
the DATE (unmarked, retried later), never the whole run.

Sweep bounds: at most MAX_MISSING_DAYS calendar days are processed in one run
(a longer gap needs the local-store top-up path, publish_shot_cols.py, not an
API crawl); each missing day costs 1 schedule request + 1 request per FINAL
game played that day (~12-16 games/night worst case). Progress logs every
5,000 upserted rows.

Usage (the ml-picks workflow's first step, before inference)::

    uv run python ml/backfill_missing_days.py --env prod
    uv run python ml/backfill_missing_days.py --env prod --dry
    uv run python ml/backfill_missing_days.py --env prod --through-date 2026-10-27
"""

import argparse
import datetime
import sys
import time
from pathlib import Path
from zoneinfo import ZoneInfo

_here = Path(__file__).resolve()
_root = _here.parents[1]
sys.path.insert(0, str(_here.parent))
sys.path.insert(1, str(_here.parent))

import ml_history_store  # noqa: E402
import nhl_client  # noqa: E402
from lineup_reconstruct import reconstruct_game  # noqa: E402
from ml_config import SUPABASE_ADMIN_CLIENT  # noqa: E402
from nhl_client import CACHE_DIR, fetch_boxscore, fetch_schedule, fetch_shiftcharts  # noqa: E402

# The only game states this backfill will fetch a box score for. FINAL and OFF
# both mean completed (nhl_client.season_games lines 221-222); anything else -
# including an in-flight LIVE whose box score the fetch_boxscore cache would
# then hold hostage for the rest of the day - is skipped and re-processed on a
# later pass once it finishes.
TERMINAL_GAME_STATES = {"FINAL", "OFF"}
REGULAR_SEASON, PLAYOFFS = nhl_client.REGULAR_SEASON, nhl_client.PLAYOFFS

MAX_MISSING_DAYS = 14
UPSERT_BATCH = 500
UPSERT_RETRIES = 3
PROGRESS_EVERY = 5_000

# The per-game RAW block this helper writes (migration 20261027) - exactly
# what run_daily_picks.shot_block_from_history feeds model
# .shot_features_from_games (goals/shots/toi; points rides along as the
# per-game provenance the migration ships).
RAW_BLOCK_COLUMNS = ("game_shots", "game_goals", "game_points", "game_toi_min")

MARKER_TABLE_PREFIX = "Player-Game-Raw-Markers-"

# THE ONE shared history ledger (+ its marker shelf): the dev backtracking
# snapshot tables were deleted (docs/backtrack_dev_deleted.md), so EVERY
# backfill - whatever picks env the job runs in - writes up to and heals the
# shared prod ledger; only the LIVE snapshot table (Player-Snapshots-{env})
# and the Picks table stay env-resolved (neither is touched here).
SHARED_HISTORY_LEDGER = "Player-Snapshots-backtrack-prod"
SHARED_HISTORY_MARKERS = f"{MARKER_TABLE_PREFIX}prod"

# What actually happened, for training (the morning pipeline stores the
# PROJECTION on the live snapshot; these are the answers it is graded and
# trained against). Skater lines/pairs/PP units come from the shift chart via
# lineup_reconstruct and land on the ledger's existing lineup columns with
# lineup_status ACTUAL; goalie starters come from the box score into the
# SQLite-only goalie_starts table.
LINEUP_COLUMNS = ("lineup_unit", "lineup_position_group", "pp_unit", "lineup_status")
GOALIE_STARTS_TABLE = "Goalie-Starts-prod"

_RAW_SCHEMA_PROBE: dict[str, bool] = {}


def raw_columns_landed(table, probe_column="game_shots"):
    """True once migration 20261027's per-game raw columns exist on ``table``.

    Pre-migration runs must NOT send the raw keys (PostgREST 400s any request
    naming an unknown column) and the marker table may not exist either, so
    this probe is the graceful-degrade gate: until the DDL lands (deploy.yml's
    migrate job applies it on merge to main; label a 'deploy' PR for dev) the
    helper skips with ONE loud warning and zero writes - the authorized
    first-run backfill becomes possible with the same one command post-merge.
    Cached per table for the process lifetime.

    The SQLite backend always returns True: ml_history_store.SCHEMA ships the
    raw columns (and the marker shelf) from the first connection - there is
    no staged-migration state to probe on the local store."""
    if ml_history_store.backend() == "sqlite":
        return True
    placed = _RAW_SCHEMA_PROBE.get(table)
    if placed is None:
        try:
            SUPABASE_ADMIN_CLIENT.table(table).select(probe_column).limit(1).execute()
            placed = True
        except Exception:  # noqa: BLE001 - any failure means "not landed yet"
            placed = False
        _RAW_SCHEMA_PROBE[table] = placed
    return placed


def player_table(env):
    """The backfill's write target: ALWAYS the shared history ledger.

    ``env`` is accepted (and ignored) so callers/tests keep their signature -
    the ledger is shared, dev backtrack tables are deleted
    (docs/backtrack_dev_deleted.md), and a dev-mode run must heal the same
    ledger the prod nightly publishes (no suffix routing)."""
    return SHARED_HISTORY_LEDGER


def marker_table(env):
    """The backfill's marker shelf, ALSO shared (aligned with the ledger)."""
    return SHARED_HISTORY_MARKERS


def yesterday_et(now=None):
    """Yesterday's date in ET - the default ``--through-date``."""
    now = now or datetime.datetime.now(tz=ZoneInfo("America/Toronto"))
    return (now.date() - datetime.timedelta(days=1)).isoformat()


def latest_published_date(env):
    """The newest date with any published snapshot row in the SHARED ledger
    (None when the ledger is EMPTY - the bootstrap state, fail-loud)."""
    if ml_history_store.backend() == "sqlite":
        return ml_history_store.latest_date(player_table(env))
    rows = (
        SUPABASE_ADMIN_CLIENT.table(player_table(env)).select("date").order("date", desc=True).limit(1).execute().data
        or []
    )
    return rows[0]["date"] if rows else None


def marked_dates(env, after_date):
    """Dates the marker table records as fully backfilled (>= after_date).

    The read is the cheap witness later runs consult INSTEAD of re-crawling;
    an unknown/absent marker table (pre-migration envs - the table ships in
    the same 20261027 migration as the columns) surfaces as no markers, which
    just means the dates are attempted - the upserts are idempotent by PK
    either way (an unknown/absent marker surface = no markers = dates attempted)."""
    if ml_history_store.backend() == "sqlite":
        return ml_history_store.marked_dates(marker_table(env), after_date)
    table = marker_table(env)
    rows = []
    offset = 0
    while True:
        try:
            page = (
                SUPABASE_ADMIN_CLIENT.table(table)
                .select("date")
                .gte("date", after_date)
                .range(offset, offset + 999)
                .execute()
            )
        except Exception:  # noqa: BLE001 - PGRST205 (table absent) etc. => no markers yet
            if offset == 0:
                print(f"markers: {table} not readable yet (pre-migration?) - treating as no markers", flush=True)
                return set()
            raise
        data = page.data or []
        if not data:
            break
        rows.extend(data)
        offset += len(data)
    return {row["date"] for row in rows}


def existing_player_keys(table, day):
    """The player_id set the snapshot table already owns for one date."""
    if ml_history_store.backend() == "sqlite":
        return ml_history_store.existing_player_keys(table, day)
    ids = []
    offset = 0
    while True:
        page = (
            SUPABASE_ADMIN_CLIENT.table(table).select("player_id").eq("date", day).range(offset, offset + 999).execute()
        )
        data = page.data or []
        if not data:
            break
        ids.extend(int(row["player_id"]) for row in data)
        offset += len(data)
    return set(ids)


def _toi_minutes(toi):
    """``MM:SS`` -> decimal minutes (the parsing model._toi_minutes runs);
    a None/blank toi stays None - an honest unknown the inference core
    drops with a warning rather than inventing a zero."""
    if isinstance(toi, str) and ":" in toi:
        minutes, seconds = toi.split(":")[:2]
        return int(minutes) + int(seconds) / 60
    return None if toi in (None, "") else float(toi)


def _record_rows(game, records):
    """Per-player raw upsert rows for one game's boxscore records.

    Skaters only (position != 'G'), matching local_store.publish's shape
    (goalies live on Goalie-Snapshots-backtrack). Returns
    (update_rows, create_rows): the UPDATE lane carries ONLY the raw block
    (an existing published row is top-upped, never overwritten - a payload
    key absent from an upsert would be an explicit NULL on PostgREST, which
    would wipe a published column); the CREATE lane adds the identity
    columns a minimal snapshot shape needs (the publish later completes the
    row: backfill adds raw numbers, publish owns the rates/aggregates).
    """
    home = (game.get("homeTeam") or {}).get("abbrev") or game.get("home")
    away = (game.get("awayTeam") or {}).get("abbrev") or game.get("away")
    day = game.get("gameDate") or game.get("date")
    update_rows, create_rows = [], []
    for record in records:
        position = record.get("position")
        if position == "G":
            continue
        row_date = record.get("game_date") or day
        if not row_date:
            raise RuntimeError(f"boxscore request returned a player row with no game_date (game {game.get('id')})")
        team = record.get("team_abbrev")
        opponent = away if team == home else (home if team == away else None)
        raw = {
            "date": row_date,
            "player_id": int(record["player_id"]),
            "game_goals": int(record.get("goals") or 0),
            "game_shots": int(record.get("shots") or 0),
            "game_points": int(record.get("points") or 0),
            "game_toi_min": _toi_minutes(record.get("toi")),
        }
        goals = raw["game_goals"]
        if team:
            create_rows.append(
                {
                    **raw,
                    "name": record.get("name") or f"player-{record['player_id']}",
                    "team_abbrev": team,
                    "opponent_abbrev": opponent,
                    "scored": 1 if goals > 0 else 0,
                }
            )
        else:
            # No club evidence: still create the row (name is NOT NULL on the
            # table), just without the club columns - the publish completes them.
            create_rows.append(
                {
                    **raw,
                    "name": record.get("name") or f"player-{record['player_id']}",
                }
            )
        update_rows.append(raw)
    return update_rows, create_rows


def _upsert_rows(table, rows, batch_size=UPSERT_BATCH):
    """Merge-duplicates upsert, 500-batch, with the repo's retry envelope.

    Three tries per batch with exponential backoff (nhl_client._get_json's
    shape); one failed batch raises (the caller fails the DATE - unmarked,
    retried by a later pass - never the whole run). Every row set must share
    ONE key signature: a mixed payload would turn a missing key into an
    explicit NULL on PostgREST, wiping a published column.

    SQLite backend: ml_history_store.upsert_rows takes over - its single
    ON CONFLICT DO UPDATE names only the row's own columns, so the lane
    split above stays meaningful, and when ML_HISTORY_DUAL_WRITE=1 the
    same rows mirror to Supabase (loud-continue on mirror failure) so the
    GitHub Actions path keeps reading fresh data during parity."""
    if not rows:
        return 0
    if ml_history_store.backend() == "sqlite":
        return ml_history_store.upsert_rows(table, rows, batch_size=batch_size)
    shapes = {tuple(sorted(row)) for row in rows}
    if len(shapes) != 1:
        raise RuntimeError(
            f"upsert rows mix key signatures {[sorted(s) for s in shapes]} - "
            "split update/create lanes and upsert each lane separately"
        )
    written = 0
    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        error = None
        for attempt in range(UPSERT_RETRIES):
            try:
                client_call = SUPABASE_ADMIN_CLIENT.table(table).upsert(
                    batch, on_conflict="date,player_id", returning="minimal"
                )
                client_call.execute()
                error = None
                break
            except Exception as exc:  # noqa: BLE001 - retried below, then surfaced
                error = exc
                if attempt == UPSERT_RETRIES - 1:
                    break
                time.sleep(2.0 * (attempt + 1))
        if error is not None:
            raise RuntimeError(f"backfill upsert failed ({table}, batch {start // batch_size}): {error!r}")
        written += len(batch)
    return written


def _fetch_boxscore_fresh(game_id, delay_seconds=None, dry=False, started_utc=None):
    """fetch_boxscore with the cached-LIVE hazard explicitly overridden.

    nhl_client.fetch_boxscore serves ``data/cache/boxscore-<id>.json`` whenever
    it exists - and a file written while the game was still LIVE (an earlier
    crawl that raced the final horn) would be served forever as if final. The
    helper therefore DELETES any existing cache file before every fetch so the
    request below is a guaranteed fresh GET of the FINAL box score (which
    re-caches the final data, healing the file for every other consumer).
    nhl_client itself is NOT modified (task constraint); the override lives
    entirely here. A dry run performs no unlink (read-only); instead it FLAGS
    a cache file that predates the game's likely completion (start + 3h) as a
    possibly-partial LIVE read - the real pass overrides it with a fresh GET."""
    path = Path(CACHE_DIR) / f"boxscore-{game_id}.json"
    if dry:
        if path.exists():
            try:
                age_ok = not started_utc or path.stat().st_mtime >= _start_plus_hours(started_utc, 3).timestamp()
            except OSError:
                age_ok = True
            if not age_ok:
                print(
                    f"WARNING (dry): game {game_id}'s cached boxscore file predates the game's completion - "
                    "it may hold partial LIVE data; the real pass deletes it and re-GETs fresh",
                    flush=True,
                )
    elif path.exists():
        try:
            path.unlink()
        except OSError:
            print(f"WARNING: could not remove stale boxscore cache {path.name}; fetching anyway", flush=True)
    kwargs = {} if delay_seconds is None else {"delay_seconds": delay_seconds}
    return fetch_boxscore(game_id, **kwargs)


def _fetch_shiftcharts_fresh(game_id, delay_seconds=None, dry=False):
    """fetch_shiftcharts with the same cached-LIVE override as the box score:
    a shift chart cached mid-game would otherwise be served forever, so the
    real pass drops the cache file first (a dry pass reads whatever is
    there)."""
    path = Path(CACHE_DIR) / f"shiftcharts-{game_id}.json"
    if not dry and path.exists():
        try:
            path.unlink()
        except OSError:
            print(f"WARNING: could not remove stale shift-chart cache {path.name}; fetching anyway", flush=True)
    kwargs = {} if delay_seconds is None else {"delay_seconds": delay_seconds}
    return fetch_shiftcharts(game_id, **kwargs)


def _lineup_rows(day, records, shifts):
    """Actual skater deployment for one game as ledger top-up rows.

    Each row is (date, player_id) plus the four lineup columns, so the upsert
    touches nothing else on the row. Skaters the reconstruction could not
    place (no shifts) are left out rather than written as NULLs. An empty
    shift chart (the feed has none for the game yet) yields no rows."""
    if not shifts:
        return []
    positions = {int(r["player_id"]): r.get("position") for r in records if r.get("player_id") is not None}
    skaters = {pid for pid, position in positions.items() if position != "G"}
    assignments = reconstruct_game(shifts, positions)
    rows = []
    for raw_id, entry in assignments.items():
        player_id = int(raw_id)
        if player_id not in skaters:
            continue
        rows.append({"date": day, "player_id": player_id, **{col: entry.get(col) for col in LINEUP_COLUMNS}})
    return rows


def _goalie_start_rows(game, records):
    """One goalie_starts row per goalie who appeared in the game.

    ``started`` is the box score's starter flag. When a payload carries no
    flag at all for a team, the goalie with the most ice time stands in as
    the starter (an early hook is the rare case that heuristic misses, which
    is why the flag wins whenever it is present)."""
    home = (game.get("homeTeam") or {}).get("abbrev") or game.get("home")
    away = (game.get("awayTeam") or {}).get("abbrev") or game.get("away")
    day = game.get("gameDate") or game.get("date")
    goalies = [r for r in records if r.get("position") == "G" and r.get("player_id") is not None]
    by_team: dict = {}
    for record in goalies:
        by_team.setdefault(record.get("team_abbrev"), []).append(record)
    rows = []
    for team, team_goalies in by_team.items():
        flagged = any(r.get("starter") is not None for r in team_goalies)
        top_toi = max(team_goalies, key=lambda r: _toi_minutes(r.get("toi")) or 0.0)
        for record in team_goalies:
            started = bool(record.get("starter")) if flagged else record is top_toi
            rows.append(
                {
                    "date": record.get("game_date") or day,
                    "game_id": int(record.get("game_id") or game["id"]),
                    "player_id": int(record["player_id"]),
                    "team_abbrev": team,
                    "opponent_abbrev": away if team == home else (home if team == away else None),
                    "name": record.get("name"),
                    "started": 1 if started else 0,
                    "toi_min": _toi_minutes(record.get("toi")),
                }
            )
    return rows


def _record_actual_lineups(table, game, day, records, delay_seconds=None, dry=False):
    """Write one game's actual skater lineups and goalie starters.

    Runs after the raw rows land (so every skater row exists to top up).
    Never fails the date: the raw block is what the picks pass needs, and a
    shift chart the feed has not published yet only costs that game's
    lineups. Returns (lineup_rows, goalie_rows) written (or that a dry run
    would write)."""
    try:
        shifts = _fetch_shiftcharts_fresh(game["id"], delay_seconds=delay_seconds, dry=dry)
        lineup_rows = _lineup_rows(day, records, shifts)
    except Exception as exc:  # noqa: BLE001 - lineups are best-effort, see docstring
        print(
            f"WARNING: game {game['id']}: actual lineups not recorded ({type(exc).__name__}: {str(exc)[:200]})",
            flush=True,
        )
        lineup_rows = []
    if not lineup_rows:
        print(f"{day}: game {game['id']} has no shift chart yet - actual lineups not recorded", flush=True)
    goalie_rows = _goalie_start_rows(game, records)
    if dry:
        return len(lineup_rows), len(goalie_rows)
    written_lineups = _upsert_rows(table, lineup_rows)
    written_goalies = 0
    if goalie_rows:
        if ml_history_store.backend() == "sqlite":
            written_goalies = ml_history_store.upsert_rows(GOALIE_STARTS_TABLE, goalie_rows)
        else:
            # goalie_starts lives only in the Storage ledger (no Supabase twin).
            print(f"{day}: goalie starters are recorded on the sqlite ledger backend only - skipped", flush=True)
    return written_lineups, written_goalies


def _start_plus_hours(start_utc, hours):
    """A UTC ISO start stamp + ``hours``, as an aware datetime (the same
    parsing run_daily_picks._start_plus_hours runs)."""
    stamp = datetime.datetime.fromisoformat(str(start_utc).replace("Z", "+00:00"))
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=datetime.timezone.utc)
    return stamp + datetime.timedelta(hours=hours)


def days_between(lo, through):
    """One day strictly after ``lo`` through ``through`` inclusive, ascending,
    bounded (a sweep guard: only ``MAX_MISSING_DAYS`` days per run)."""
    missing = []
    cursor = datetime.date.fromisoformat(lo) + datetime.timedelta(days=1) if lo else datetime.date.max
    final = datetime.date.fromisoformat(through)
    while cursor <= final:
        missing.append(cursor.isoformat())
        cursor += datetime.timedelta(days=1)
    return missing[:MAX_MISSING_DAYS]


def backfill(env, through_date=None, dry=False, delay_seconds=None):
    """The chain (read latest -> markers -> schedule per day -> FRESH boxscore
    per FINAL game -> two-lane upserts -> marker row) - targeting the SHARED
    history ledger whatever ``env`` says (env is kept for signature/CLI
    compatibility only).

    Returns a summary dict: {status, games, rows, created, backfilled,
    skipped, failed_days, pending}. ``dry`` performs ZERO writes (no upserts,
    no marker rows) - it reads the schedule/boxscores and logs what WOULD be
    written; the cache-unlink is skipped too, and a cached boxscore file that
    predates the game's completion is read but flagged (the fresh GET happens
    on the real pass).
    """
    table = player_table(env)
    through = through_date or yesterday_et()
    if not raw_columns_landed(table):
        print(
            f"WARNING: the per-game raw columns are not landed on {table} yet (migration 20261027 - "
            "deploy.yml's migrate job applies it on merge to main) - skipping the gap-fill; the picks "
            "pass likewise fails loud naming the migration until the DDL + the one-shot top-up land. "
            "Zero writes performed.",
            flush=True,
        )
        return {
            "status": "skipped-columns",
            "games": 0,
            "rows": 0,
            "created": 0,
            "backfilled": [],
            "skipped": [],
            "failed_days": [],
            "pending": [],
            "lineups": 0,
            "goalie_starts": 0,
        }
    latest = latest_published_date(env)
    if latest is None:
        # The ONLY fail-loud gate left in this helper - and it names the SHARED
        # ledger's true bootstrap state (never the deleted-dev-shell routing
        # the old publish-era guard surfaced: that false wall hit dev-mode
        # runs whose ledger is the shared -prod one; a dev-mode run now
        # self-heals against the shared ledger like any other).
        raise RuntimeError(
            f"the shared history ledger ({SHARED_HISTORY_LEDGER}) is empty: "
            + (
                "bootstrap the local store first: uv run python ml/ml_history_store.py --bootstrap"
                if ml_history_store.backend() == "sqlite"
                else "run the publish/bootstrap chain once (make backtrack-publish ENV=prod) - "
                "the helper never bootstraps"
            )
        )
    summary = {
        "status": "ok",
        "games": 0,
        "rows": 0,
        "created": 0,
        "backfilled": [],
        "skipped": [],
        "failed_days": [],
        "pending": [],
        "lineups": 0,
        "goalie_starts": 0,
    }
    if latest >= through:
        summary["status"] = "up-to-date"
        print(f"{table}'s latest published date is {latest} (through {through}): nothing to backfill")
        return summary
    missing = days_between(latest, through)
    if not missing:
        print(f"{table}: no completed-game window between {latest} and {through}")
        summary["status"] = "up-to-date"
        return summary
    if len(missing) == MAX_MISSING_DAYS:
        print(
            f"WARNING: a {MAX_MISSING_DAYS}-day gap between {latest} and {through} stays OPEN at its tail - "
            "walls of >14 missing days need the offline local-store top-up (publish_shot_cols.py), "
            "not this bounded helper",
            flush=True,
        )
    done = marked_dates(env, missing[0])
    delay = nhl_client.DEFAULT_DELAY_SECONDS if delay_seconds is None else float(delay_seconds)
    written_total = 0
    for day in missing:
        if day in done:
            summary["skipped"].append(day)
            print(f"{day}: already marked backfilled - skipping (idempotent re-run: 0 writes)")
            continue
        try:
            payload = fetch_schedule(day, delay_seconds=delay)
            week_games = [
                game
                for week in payload.get("gameWeek") or []
                for game in week.get("games") or []
                if week.get("date") == day and game.get("gameType") in (REGULAR_SEASON, PLAYOFFS)
            ]
            day_games = [game for game in week_games if str(game.get("gameState", "")).upper() in TERMINAL_GAME_STATES]
            pending = len(week_games) - len(day_games)
            if pending:
                summary["pending"].append(day)
                print(
                    f"{day}: skipping {pending} game(s) in a non-terminal state (FINAL-only guard; "
                    "the date stays unmarked for a later pass)",
                    flush=True,
                )
            if not day_games:
                continue
            day_written, day_created = 0, 0
            for game in day_games:
                records = _fetch_boxscore_fresh(
                    game["id"], delay_seconds=delay, dry=dry, started_utc=game.get("startTimeUTC")
                )
                update_rows, create_rows = _record_rows(game, records)
                if not update_rows:
                    continue
                summary["games"] += 1
                if dry:
                    print(
                        f"{day}: game {game['id']} dry-read of {len(update_rows)} skater row(s) - no write "
                        "(the real pass splits top-up vs create by the table's existing keys)",
                        flush=True,
                    )
                    day_written += len(update_rows)
                    lineups, goalies = _record_actual_lineups(table, game, day, records, delay_seconds=delay, dry=True)
                    print(f"{day}: game {game['id']} dry-read {lineups} lineup row(s), {goalies} goalie row(s)")
                    continue
                existing = existing_player_keys(table, day)
                create_lane = [row for row in create_rows if row["player_id"] not in existing]
                update_lane = [row for row in update_rows if row["player_id"] in existing]
                game_written = _upsert_rows(table, update_lane)
                game_written += _upsert_rows(table, create_lane)
                day_written += game_written
                day_created += len(create_lane)
                lineups, goalies = _record_actual_lineups(table, game, day, records, delay_seconds=delay)
                summary["lineups"] += lineups
                summary["goalie_starts"] += goalies
                if written_total // PROGRESS_EVERY < (written_total + game_written) // PROGRESS_EVERY:
                    print(f"progress: {written_total + game_written} rows upserted so far", flush=True)
                written_total += game_written
            summary["rows"] += day_written
            summary["created"] += day_created
            if not dry:
                if ml_history_store.backend() == "sqlite":
                    ml_history_store.marker_upsert(
                        marker_table(env),
                        {"date": day, "games": len(day_games), "player_games": day_written},
                    )
                else:
                    SUPABASE_ADMIN_CLIENT.table(marker_table(env)).upsert(
                        [{"date": day, "games": len(day_games), "player_games": day_written}],
                        on_conflict="date",
                        returning="minimal",
                    ).execute()
            summary["backfilled"].append(day)
            print(
                f"{day}: {len(day_games)} FINAL game(s), {day_written} player-game row(s) "
                f"({day_created} created absent, {day_written - day_created} topped up)"
                f"{'; marker written' if not dry else '; DRY: no marker written'}",
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001 - one failed date must not fail the run
            summary["failed_days"].append(day)
            print(
                f"WARNING: the backfill of {day} failed ({type(exc).__name__}: {str(exc)[:240]}) - "
                "the date stays UNMARKED and is retried by the next pass; continuing",
                flush=True,
            )
    if summary["failed_days"]:
        summary["status"] = "partial"
    print(
        f"backfill {'(dry)' if dry else ''}: {summary['games']} game(s), {summary['rows']} player-game row(s) "
        f"({summary['created']} created), {summary['lineups']} actual lineup row(s), "
        f"{summary['goalie_starts']} goalie start row(s), status {summary['status']}"
    )
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--env",
        default="prod",
        choices=["dev", "prod"],
        help=(
            "picks environment label - VESTIGIAL for the backfill: it always targets the SHARED "
            "history ledger (Player-Snapshots-backtrack-prod) whatever this is; kept so the "
            "ml-picks.yml wiring does not have to special-case the flag"
        ),
    )
    parser.add_argument(
        "--through-date",
        default=None,
        help="last date to backfill through, YYYY-MM-DD (default: ET-yesterday)",
    )
    parser.add_argument(
        "--dry", action="store_true", help="read-only: no upserts, no marker rows, log what WOULD be written"
    )
    parser.add_argument("--delay", type=float, help="seconds between NHL API requests (default: nhl_client's)")
    args = parser.parse_args(argv)
    summary = backfill(args.env, through_date=args.through_date, dry=args.dry, delay_seconds=args.delay)
    return 0 if summary["status"] in ("ok", "up-to-date", "skipped-columns") else 1


if __name__ == "__main__":
    sys.exit(main())

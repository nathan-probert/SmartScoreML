#!/usr/bin/env python
"""Fill the ledger's ``goalie_starts`` for seasons SmartScore never recorded.

The nightly ledger job copies goalie starters from SmartScore's
``Lineups-Actual-prod``, which only holds games from 2021-22 on. Training
rows go back to 2013-14, so every older row has no recorded starter and
its opposing-goalie features are NaN (ml_features.opposing_goalie_rows
never stands anyone in for him).

The raw store (``data/raw_nhl.sqlite``, rebuilt from the season dumps by
``dump_store.py --pull`` then ``--load``) already holds every goalie appearance of those
seasons from the NHL game log: ``games_started`` is the game log's own
starter flag, with the goalie's box score line (shots against, saves,
goals against, W/L/O decision). This one-off copies those appearances into
``goalie_starts`` for every date before the first one the ledger already
covers, so older games get the goalie who actually started. Nothing is
guessed: an appearance with no starter flag is copied with ``started``
NULL, and team-games without exactly one starter are reported.

The season-to-date lines those starters need are already in
``goalie_snapshots_backtrack`` (the reconstructed history), so only
``goalie_starts`` changes. Rows the ledger already holds are never touched.
No NHL calls.

Usage::

    uv run python ml/backfill_goalie_starts.py --dry   # pull + report, no writes
    uv run python ml/backfill_goalie_starts.py         # write + push the changed season files
"""

import argparse
import os
import sqlite3
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import ledger_sync  # noqa: E402
import ml_history_store  # noqa: E402
import ml_ledger  # noqa: E402

RAW_DB = Path(__file__).resolve().parents[1] / "data" / "raw_nhl.sqlite"
#: Regular season and playoffs; the store holds no other game types, but a
#: preseason row must never count as a start.
GAME_TYPES = (2, 3)
APPEARANCES_SQL = """
    SELECT game_date, game_id, player_id, team_abbrev, opponent_abbrev, name,
           games_started, toi, shots_against, saves, goals_against, decision
    FROM player_games
    WHERE position = 'G' AND goals_against IS NOT NULL AND game_date < ?
    ORDER BY game_date, game_id, player_id
"""


def toi_minutes(toi):
    """'MM:SS' game-log ice time -> minutes (None when absent)."""
    if not toi or ":" not in str(toi):
        return None
    minutes, seconds = str(toi).split(":", 1)
    return round(int(minutes) + int(seconds) / 60, 2)


def raw_appearances(before, raw_db=RAW_DB):
    """Every goalie appearance in the raw store dated before ``before``."""
    con = sqlite3.connect(f"file:{raw_db}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        return [dict(row) for row in con.execute(APPEARANCES_SQL, (before,))]
    finally:
        con.close()


def start_rows(appearances, existing=frozenset()):
    """goalie_starts rows for the appearances whose (game_id, player_id) the
    ledger lacks, plus a report of what was copied."""
    rows, report = [], Counter()
    for app in appearances:
        game_id, player_id = int(app["game_id"]), int(app["player_id"])
        if (game_id // 10_000) % 100 not in GAME_TYPES:
            report["other_game_type"] += 1
            continue
        if (game_id, player_id) in existing:
            report["kept"] += 1
            continue
        flag = app["games_started"]
        decision = app["decision"] if app["decision"] in ledger_sync.DECISIONS else None
        rows.append(
            {
                "date": str(app["game_date"]),
                "game_id": game_id,
                "player_id": player_id,
                "team_abbrev": app["team_abbrev"],
                "opponent_abbrev": app["opponent_abbrev"],
                "name": app["name"],
                "started": None if flag is None else int(bool(flag)),
                "toi_min": toi_minutes(app["toi"]),
                "shots_against": app["shots_against"],
                "saves": app["saves"],
                "goals_against": app["goals_against"],
                "decision": decision,
            }
        )
        report["written"] += 1
        report["no_flag" if flag is None else ("starts" if flag else "relief")] += 1
    starters = Counter((r["game_id"], r["team_abbrev"]) for r in rows if r["started"] == 1)
    clubs = {(r["game_id"], r["team_abbrev"]) for r in rows}
    report["team_games"] = len(clubs)
    report["team_games_one_starter"] = sum(1 for key in clubs if starters[key] == 1)
    report["team_games_no_starter"] = sum(1 for key in clubs if starters[key] == 0)
    report["team_games_two_starters"] = sum(1 for key in clubs if starters[key] > 1)
    return rows, dict(report)


def _existing_keys(before):
    frame = ml_history_store.fetch_window(
        ledger_sync.GOALIE_STARTS_TABLE, ["game_id", "player_id"], "0000-01-01", before, ["game_id"]
    )
    return {(int(g), int(p)) for g, p in zip(frame["game_id"], frame["player_id"], strict=True)}


def run(before=None, dry=False, raw_db=RAW_DB):
    if not Path(raw_db).exists():
        raise SystemExit(f"{raw_db} is missing: rebuild it first: dump_store.py --pull, then --load")
    os.environ["ML_HISTORY_BACKEND"] = "sqlite"
    working = ml_ledger.pull()
    os.environ["ML_HISTORY_DB"] = str(working)
    before = before or ml_history_store.first_date(ledger_sync.GOALIE_STARTS_TABLE)
    if not before:
        raise SystemExit("goalie_starts is empty: pass --before")
    rows, report = start_rows(raw_appearances(before, raw_db), _existing_keys(before))
    seasons = sorted({ml_ledger.season_of(r["date"]) for r in rows})
    print(f"goalie starts before {before}: {report}", flush=True)
    print(f"seasons: {seasons}", flush=True)
    if dry:
        return {"before": before, "dry": True, "report": report, "pushed": []}
    ml_history_store.upsert_rows(ledger_sync.GOALIE_STARTS_TABLE, rows)
    pushed = ml_ledger.push()
    changed = [season for season, (status, _) in pushed.items() if status == "uploaded"]
    print(f"ledger push: {len(changed)} season file(s) changed: {changed}", flush=True)
    return {"before": before, "dry": False, "report": report, "pushed": changed}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--before", default=None, help="copy appearances dated before this (default: first date in goalie_starts)"
    )
    parser.add_argument("--dry", action="store_true", help="pull and report only: no ledger writes, no upload")
    args = parser.parse_args(argv)
    run(args.before, args.dry)
    return 0


if __name__ == "__main__":
    sys.exit(main())

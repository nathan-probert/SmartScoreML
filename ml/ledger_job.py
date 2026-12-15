#!/usr/bin/env python
"""Nightly ledger job: keep the training ledger current. No ML here.

The training history lives in Supabase Storage as one gzipped SQLite file
per season (ml/ledger/, ml_ledger.py). Each night this job:

    1. pull - download the season files and materialize one working ledger;
    2. sync - copy the last week of SmartScore's Lineups-Actual-prod rows
              (box score lines, actual lineups, goalie starters) into it
              (ledger_sync.py). SmartScore reads the games from the NHL; this
              job never calls the NHL API;
    3. push - re-split the ledger and upload the season files whose bytes
              changed (gzip is deterministic: old seasons are skipped).

The features job (publish_daily_features.py) runs after it and only reads.

Usage::

    uv run python ml/ledger_job.py                 # through yesterday (ET)
    uv run python ml/ledger_job.py --through-date 2026-12-14
    uv run python ml/ledger_job.py --dry           # pull + report, no writes
    uv run python ml/ledger_job.py --since 2021-10-01   # re-copy a longer window (backfills)
"""

import argparse
import datetime
import os
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parent))

import ledger_sync  # noqa: E402
import ml_history_store  # noqa: E402
import ml_ledger  # noqa: E402


def yesterday_et(now=None):
    now = now or datetime.datetime.now(tz=ZoneInfo("America/Toronto"))
    return (now.date() - datetime.timedelta(days=1)).isoformat()


def run(through_date=None, dry=False, since=None):
    through = through_date or yesterday_et()
    lookback = ledger_sync.LOOKBACK_DAYS
    if since:
        lookback = (datetime.date.fromisoformat(through) - datetime.date.fromisoformat(since)).days + 1
    os.environ["ML_HISTORY_BACKEND"] = "sqlite"
    working = ml_ledger.pull()
    os.environ["ML_HISTORY_DB"] = str(working)
    latest = ml_history_store.latest_date(ledger_sync.PLAYER_TABLE)
    print(f"ledger_job: through={through} dry={dry} ledger={working} latest game date={latest}", flush=True)
    if dry:
        return {"statusCode": 200, "through": through, "dry": True, "pushed": []}

    summary = ledger_sync.sync(through, lookback)
    pushed = ml_ledger.push()
    changed = [season for season, (status, _) in pushed.items() if status == "uploaded"]
    print(f"ledger push: {len(changed)} season file(s) changed: {changed}", flush=True)
    return {"statusCode": 200, "through": through, "dry": False, "sync": summary, "pushed": changed}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--through-date", default=None, help="last game date to copy (default: yesterday in ET)")
    parser.add_argument("--dry", action="store_true", help="pull and report only: no ledger writes, no upload")
    parser.add_argument(
        "--since",
        default=None,
        help=f"first game date to copy (default: the last {ledger_sync.LOOKBACK_DAYS} days); for backfills",
    )
    args = parser.parse_args(argv)
    return 0 if run(args.through_date, args.dry, args.since)["statusCode"] == 200 else 1


if __name__ == "__main__":
    sys.exit(main())

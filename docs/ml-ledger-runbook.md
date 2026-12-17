# The ML ledger: per-season files in Storage, features in a small table

> **Dec 2026 update: three jobs.** The old single nightly pass is split:
>
> 1. **ledger** (`nightly.yml`, `ml/ledger_job.py`): pull the ledger, copy
>    the last 7 days of SmartScore's `Lineups-Actual-prod` into it
>    (`ml/ledger_sync.py`: raw game columns + lineups onto
>    `player_snapshots_backtrack`, team rows, `goalie_starts`, date
>    markers), push. No NHL API calls: SmartScore's morning Backfill reads
>    the box scores. Replaces `backfill_missing_days.py`,
>    `actual_lineups_sync.py` and the team-row top-up.
> 2. **features** (`nightly.yml`, `ml/publish_daily_features.py`): pull the
>    ledger read-only, publish `ML-Daily-Features-prod`. Never writes the
>    ledger.
> 3. **picks** (`ml-picks.yml`): unchanged, minus its dead backfill step.
>    Its self-heal gate runs 1 and 2 first when the slate has no features.
>
> Where the text below says "nightly job" or "backfill", read it as these.

> What this is: the full backtrack history moves out of the Supabase
> DATABASE (it was ~560 MB JSON-encoded against the free plan's 500 MB
> cap) into per-season compressed SQLite files in Supabase STORAGE, and
> the daily picks run reads a small precomputed feature table instead of
> the big tables. Everything runs on servers: one nightly GitHub Actions
> job + the existing kicks. The owner's machine is only for training
> (as always).
>
> Status: **cutover prepared.** PR #155 merged (ledger in Storage, small
> feature table, self-activating daily path); #156/#157/#158 fixed the
> first live runs. THIS branch executes the cutover: migrations retired,
> the run's fallback removed, the picks job's gap-fill step deleted. The
> only remaining manual step is `docs/cutover-drop-tables.sql` (owner-run
> psql) after this PR merges and a final clean slate day confirms the
> features path.

## The quota math (free plan, verified)

| Quota | Limit | This design uses |
|---|---|---|
| Database size | 500 MB | small tables only (website + `ML-Daily-Features`, ~150k rows/season of 20 doubles) |
| File storage | 1 GB, **50 MB max per file** | 14 season files, **4-6.1 MB each** (measured: 71.9 MB total) |
| Egress | 5 GB + 5 GB cached / month | nightly: ~72 MB download (all seasons - career features span them) + ~6 MB upload (only the current season changes) ≈ **2.4 GB/month** |
| Existing bucket usage | - | model artifacts ~7.9 MB (3 × ~2.6 MB joblib) |

## The pieces

| Piece | Role |
|---|---|
| `ml_ledger.py` | the Storage ledger: `seed` (one-time Supabase→bucket copy), `pull` (bucket → materialized working SQLite), `push` (re-split + upload changed files), `verify`. Season split via `season_of` (the COVID-exception rule `run_daily_picks.season_label` delegates to). |
| `ml_history_store.py` | the SQLite schema/upsert layer the ledger files are built on (schema mirrors the migrations; `ML_HISTORY_BACKEND=sqlite` routes the run's history reads at a local store). |
| `ledger_job.py` / `ledger_sync.py` | the ledger job: pull → copy the last 7 days of `Lineups-Actual-prod` into the ledger → push. |
| `publish_daily_features.py` | the features job: pull (read-only) → compute the slate's features (the run's OWN pipeline: `history_rows` → `shot_block_from_history` → `build_frame` → `add_history_features`, over the ledger) → upsert `ML-Daily-Features-prod`. |
| `ML-Daily-Features-{env}` | the small table: one row per likely slate player per date with the 20 history-derived features (14 shot/TOI + prev2/prev3 goals + games_since_goal + days_since_game + club/opp rest days) + club/opp/name (migration `20261118_add_ml_daily_features.sql`). |
| `run_daily_picks.py` | TWO paths, chosen by data: features rows exist → read live snapshot + the small table ONLY; rows absent → the original full-ledger path (the transition fallback, until the first publish lands). |

## Flow

```
daily (ml-picks.yml, on the first kick of the day from SmartScore's 3 AM run; nightly.yml runs the same steps by hand):
  ledger job:
    Storage: ml/ledger/<season>.sqlite.gz (14 files, write-once for history)
    -> pull: materialize the working ledger (~183 MB SQLite on the runner)
    -> sync: last 7 days of Lineups-Actual-prod (written by SmartScore)
    -> push: re-split; upload only the season files whose bytes changed
  features job (after the ledger job):
    -> pull (read-only) -> compute: today's slate features (nightly.yml by hand: tomorrow's unless --date)
    -> publish: ML-Daily-Features-prod upsert (~700 rows)

daily kicks (unchanged schedule, ~15/day):
  Player-Snapshots-prod (live) + ML-Daily-Features-prod (small)
    -> build_frame + add_projected_lineup_features + add_rank_features
    -> ensemble -> stat patch on Picks-{env}

self-heal (ml-picks.yml's features gate step): a kick whose slate date has
no ML-Daily-Features-prod rows runs the ledger and features steps FIRST for that date
(one PostgREST read gates it), then picks - so a dropped cron (2026-12-01)
no longer breaks a slate day. On a healthy day the gate skips in seconds.
```

To copy a longer window (after SmartScore backfills Lineups-Actual-prod for
past seasons with its `smartscore/scripts/backfill_actual_lineups.py`), run the
ledger job by hand with `--since`:

```
uv run python ml/ledger_job.py --through-date 2026-12-14 --since 2021-10-01
```

Each sync also copies the morning pre-game inputs from `Player-Snapshots-prod`
for the same games: player rates (gpg, hgpg, five_gpg, hppg, tims, home,
injury), the projected lineup into `proj_lineup_unit` / `proj_pp_unit` /
`proj_lineup_status`, the club rates onto the team rows and the projected
opposing goalie into `goalie_snapshots_backtrack`. Values the ledger already
holds are never overwritten. `game_ppg` (power-play goals) lets the feature
build continue each player's `ppg` past the reconstructed history, so run
the `--since` copy once after this change to fill it for past seasons.

Training uses the goalie who actually started, not the projected one. Each
sync therefore also rebuilds every actual starter's season-to-date line
(GAA, save %, W-L-OTL record, shutouts, games played) from the season's
goalie box scores in `goalie_starts` and writes it to
`goalie_snapshots_backtrack` wherever that goalie has no row yet
(`ledger_sync.starter_line_rows`, the same formulas as the reconstructed
history). It needs the whole season's goalie log, including SmartScore's W/L/O
`decision` column, so after SmartScore starts storing decisions:

1. refill this season's `Lineups-Actual` once in SmartScore
   (`backfill_actual_lineups.py --from <season opener> --to <yesterday>`);
2. run `ledger_job.py --since <season opener>`.

The log line `starter goalie lines: ...` reports what was written, kept
and skipped. A season whose goalie log doesn't start at the season's first
game, or an earlier game with no decision yet, is skipped with a warning
rather than written with an undercounted line.

A goalie whose projection was right already has a stored line: the one the
morning snapshot copied from NHL club stats (`club-stats/<team>/now`). That
line can be a game off. SmartScore refetches club stats on every daytime run
and re-saves the snapshot, so a run after an earlier game that day has
finished, or one that reads the stats before the NHL has counted last
night's game, stores a line one game ahead or behind. Training uses only what
really happened, so the sync replaces any stored line whose games played or
record disagrees with the box scores (`corrected` in the log line, with the
stored-minus-box-score offsets). A line whose log is still missing a decision
is left as is and counted as `can't be checked yet`.

The first such run (Dec 16, 2026) corrected 111 lines: 9 were the
snapshot's line one game behind, and 102 were 2 to 27 games short. Those 102
were written by the overnight run earlier that day, while the ledger's older
starts for this season had no box score line yet (the full re-copy hadn't
been uploaded), so only the last week's games were counted. A start with
no box score line now makes the goalie's later lines `incomplete` instead
of undercounted.

`Lineups-Actual` only covers 2021-22 on, so older seasons get their starters
once from the raw store instead (the NHL game log's own `games_started` flag
and box score line, already in the season dumps; no NHL calls):

```bash
uv run python ml/dump_store.py --pull && uv run python ml/dump_store.py --load   # if data/raw_nhl.sqlite is missing
uv run python ml/backfill_goalie_starts.py --dry      # report only
uv run python ml/backfill_goalie_starts.py            # write goalie_starts + push
```

It copies every goalie appearance dated before the ledger's first
`goalie_starts` date and never touches rows the ledger already holds. Those
seasons' starter lines already exist in the reconstructed history.

## What moved where vs the old flow

| Was (Supabase DB) | Now |
|---|---|
| `Player-Snapshots-backtrack-prod` (~629k rows) | `ml/ledger/<season>.sqlite.gz` files |
| `Team-Stats-backtrack-prod` (34,636) | same |
| `Goalie-Snapshots-backtrack-prod` (37,044) | same |
| `Player-Game-Raw-Markers-prod` (24) | same (the markers ride the ledger) |
| daily-run's full-ledger PostgREST reads | the small features table read |
| nightly compute (was inline in the kicks' backfill step) | the `nightly` job |

## Activation

1. Merge (this PR). Nothing changes: no season files exist yet, so the
   daily run keeps using the full-ledger path.
2. Apply the migration (deploy.yml's migrate job does it on merge).
3. Seed the bucket once (one-time, ~10 minutes, ~130 MB of PostgREST
   reads - idempotent, re-runnable):
   ```bash
   uv run python ml/ml_ledger.py seed
   uv run python ml/ml_ledger.py verify
   ```
4. Run the nightly job once by hand (Actions → ML Daily Picks → nightly →
   run workflow): it publishes the first `ML-Daily-Features` rows.
5. The next kick picks the features path automatically ("features path:"
   in its log). Watch one slate day for parity (stat values vs the
   fallback path's), then let the cron own it.

## Cutover (THIS branch + one manual SQL step)

1. ~~Delete the picks job's Stage-2 gap-fill step~~ — done in this PR.
2. ~~Pin/retire the backtrack-family migration files~~ — done in this PR
   (the 6 backtrack DDL files are deleted; the standing migrate job
   re-applies what remains, which never names a backtrack table - the
   `test_backtrack_migrations_are_retired` guard enforces it).
3. `DROP TABLE` — `docs/cutover-drop-tables.sql` (owner-run psql, after
   this PR merges + one clean slate day). Keeps the `-dev` live-table
   twins until dev deploys retire.
4. ~~Remove the full-ledger fallback from `run_daily_picks.py`~~ — done in
   this PR (the path is gone; a missing nightly publish fails LOUD naming
   the job).

## Known follow-ups (non-blocking)

- The offline top-up tools (`publish_shot_cols.py`, `topup_raw_game_cols.py`,
  `reconstruct.py`, `local_store.py --publish*`) were the one-shot builders
  of the pre-cutover Supabase copies. They were removed in Dec 2026; the
  ledger is maintained by the nightly ledger job. Rebuilding the ledger from
  the raw store (dumps) would need a new tool that writes the SQLite ledger.
- The daily kicks' parity with the fallback path was validated live
  (2026-11-21 dry dispatch: full features-path run, 3 picks assembled).

## Rollback

Merging this PR is safe to sit on: nothing breaks until the DROP SQL runs,
and until then the Storage ledger + ML-Daily-Features keep serving the
site. If you must fully revert the design, the ledger's season files
recreate the tables (ml_history_store.SCHEMA + the dumps) - the data is
not lost, only relocated.

# SmartScoreML

The ML side of [SmartScore](https://github.com/nathan-probert/SmartScore): the
nightly feature ledger, the daily ML picks that fill `stat` on the site's
`Picks-{ENV}` table, model training, and the tooling that built the historical
store.

This repo replaced its 2025 contents (a Torch/ONNX Lambda that never went live)
in Dec 2026, when the ML code moved here out of SmartScore. History for files
under `ml/` before that move lives in SmartScore (`smartscore/scripts/backtrack/`).

## How it connects

SmartScore's AWS pipeline writes `Player-Snapshots`, `Picks` and the other
site tables in Supabase. This repo reads them, and writes `stat` on `Picks`,
`ML-Daily-Features-prod`, `Historic-Picks`, and the ledger + model artifact in
Supabase Storage. The two repos share no code; the Supabase schema is the
contract, and its migrations stay in SmartScore.

| Trigger | Runs |
| --- | --- |
| Nightly cron, 09:30 UTC (`nightly.yml`) | **ledger** job: `ml/ledger_job.py` copies yesterday's games from SmartScore's `Lineups-Actual-prod` into the ledger. Then **features** job: `ml/publish_daily_features.py` publishes `ML-Daily-Features-prod` |
| Per game: SmartScore's `MLPicksKick` Lambda sends `repository_dispatch` `ml-picks-game` (`ml-picks.yml`) | **picks** job: `ml/run_daily_picks.py`. If the slate has no features yet, the ledger and features steps run first |
| Manual `workflow_dispatch` | Any of them, for a chosen date |

SmartScore collects all game data from the NHL (box score lines, actual
lineups, starting goalies) into `Lineups-Actual-prod`. This repo never calls
the NHL API on a schedule; the ledger job only copies those rows.

See [`ml/README.md`](ml/README.md) for which files are live and which are
offline tools, and [`docs/ml-picks-runbook.md`](docs/ml-picks-runbook.md) for
operations.

## Development

```bash
make install   # uv sync --all-groups
make test      # pytest ml/tests
make lint      # ruff via pre-commit
```

The features and picks jobs add `lightgbm` with `uv run --with lightgbm==4.7.0`.

## Data

Everything lives in the SmartScore Supabase project, in the private
`ml-artifacts` bucket (`ML_STORAGE_BUCKET`) and in Postgres:

| What | Where |
| --- | --- |
| ML ledger, one gzipped SQLite file per season | Storage `ml/ledger/` |
| Model artifact | Storage, dated prefix (see the runbook) |
| Raw NHL store, one gzipped SQL dump per season (about 150 MB total) | Storage `nhl/dumps/`, pulled by `make backtrack-load` |
| Daily snapshots incl. projected lineups (forward lines F1-F4, defence pairs D1-D3, `pp_unit`) and the projected opposing goalie (`opp_goalie_*`) | Postgres `Player-Snapshots-prod`, written by SmartScore's pipeline |
| Per-game box score lines (goals, shots, points, ice time, ...), actual lineups and starting goalies (F1-F4, D1-D3, PP1/PP2 from NHL shift charts; box score starter flag) | Postgres `Lineups-Actual-prod`, written each morning by SmartScore's Backfill step (the source of truth) |
| The same, mirrored for training | Ledger `player_snapshots_backtrack` (raw game columns incl. `game_ppg` + actual lineup columns), `team_stats_backtrack`, `goalie_starts` (with each goalie's box score line and W/L/O decision) and the date markers, copied nightly by `ml/ledger_sync.py`; the actual starter's season-to-date line is rebuilt from `goalie_starts` into `goalie_snapshots_backtrack` |
| The morning pre-game inputs the live model scored, kept for training | Ledger player rates + `proj_*` lineup columns, team rates and `goalie_snapshots_backtrack`, copied nightly from `Player-Snapshots-prod` by `ml/ledger_sync.py` (never overwriting the reconstructed history) |

Training and backtests always use what really happened: the opposing goalie
is the actual starter (`goalie_starts`), and `--lineup actual` adds the
actual lineup units. Only the deployed daily run scores the projected
lineup and goalie from the morning snapshot, because nothing else is known
before the game. The lineup features are not in production until a retrain
with them beats the current model.

## Judging a new feature

What counts is the #1 pick per Tims group, so **pick accuracy decides**. It
is noisy: on the ~1,500 picks of the default three-season walk-forward its
standard error is about 1.2 points, more than any single feature has moved
it. So every comparison now comes with a paired date bootstrap: a 95%
interval for the difference and P(better), the share of resamples in which
the candidate's #1 picks beat the base's. Supporting metrics over every
challenge row (mean within-group AUC, top-3 hit rate, log loss for
probability columns) are printed too; they help explain a result but never
adopt a feature on their own, since a better ranking lower in the group need
not change the #1 pick. Everything is saved in the run's `metrics.json`.

To test a feature, run the backtest without and with it over every Tims
season, then compare the two run folders:

    uv run python ml/model.py --test-seasons all --note base
    uv run python ml/model.py --test-seasons all --note candidate   # with the feature
    uv run python ml/compare_runs.py data/runs/<candidate> data/runs/<base>

Adopt a feature only when pick accuracy goes up with P(better) of at least
0.90 (`compare_runs` prints the verdict).

No prod key on a local machine is needed: the manual **Backtest** workflow
(`.github/workflows/backtest.yml`) runs the base and an optional candidate
backtest in Actions, compares them, and puts the result in the job summary.
It only reads Storage.

## Cutover

SmartScore keeps running its own copy of this workflow until the switch, and
stays as the fallback afterwards. The two must never both act (they share
the ledger and the Picks `stat` column), so both copies check a repository
variable, `ML_PICKS_ACTIVE`: this repo acts on the cron and kicks (both workflows) only when
it is `true`, SmartScore unless it is `false`. SmartScore's `MLPicksKick`
sends every kick to both repos. Manual runs are never gated.

1. Upload the dumps once from a SmartScore checkout that still has
   `data/dumps/`: `cp -r ../SmartScore/data/dumps data/ && make dumps-push`
   (needs `SUPABASE_URL` + `SUPABASE_SERVICE_ROLE_KEY` in `.env`).
2. Add the repo secrets the workflow reads: `SUPABASE_URL`,
   `SUPABASE_SERVICE_ROLE_KEY`, `SUPABASE_API_KEY` and `ML_STORAGE_BUCKET`.
3. Merge this repo's PR. With `ML_PICKS_ACTIVE` unset nothing runs on its own.
4. Give SmartScore's dispatch token (`MLPICKS_DISPATCH_TOKEN`) access to
   this repo too (Actions and Contents read & write), and merge SmartScore's
   switch PR so the kick goes to both repos.
5. Run this workflow once by hand with `dry: true` and check the job summary.
6. Switch: set `ML_PICKS_ACTIVE=false` in SmartScore and `true` here. To roll
   back, flip them the other way. No deploy either way.
7. After a week or so of clean runs, delete `ml/`, `ml-picks.yml`,
   `data/dumps/` and the backtrack Makefile targets from SmartScore.

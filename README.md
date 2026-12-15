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
| Nightly cron (09:30 UTC) | `ml/backfill_missing_days.py`, `ml/publish_daily_features.py` |
| Per game: SmartScore's `MLPicksKick` Lambda sends `repository_dispatch` `ml-picks-game` | `ml/run_daily_picks.py` |
| Manual `workflow_dispatch` | Either, for a chosen date |

See [`ml/README.md`](ml/README.md) for which files are live and which are
offline tools, and [`docs/ml-picks-runbook.md`](docs/ml-picks-runbook.md) for
operations.

## Development

```bash
make install   # uv sync --all-groups
make test      # pytest ml/tests
make lint      # ruff via pre-commit
```

The nightly job adds `lightgbm` with `uv run --with lightgbm==4.7.0`.

## Cutover

The workflow lands with its `schedule` and `repository_dispatch` triggers
commented out so it can't double-run alongside SmartScore's copy. To switch over:

1. Add the repo secrets the workflow reads: `SUPABASE_URL`,
   `SUPABASE_SERVICE_ROLE_KEY`, `SUPABASE_API_KEY` and `ML_STORAGE_BUCKET`.
2. Run the workflow once by hand with `dry: true` and check the job summary.
3. Create a fine-grained token with Actions: write on this repo, and store it
   as SmartScore's `MLPICKS_DISPATCH_TOKEN`. Set `GITHUB_REPO=SmartScoreML`
   on the `MLPicksKick` Lambda in SmartScore's template.
4. In one go: uncomment both triggers here, and delete `ml/`,
   `.github/workflows/ml-picks.yml` and the backtrack Makefile targets from
   SmartScore.

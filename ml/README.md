# SmartScore ML

The ML side of SmartScore: the nightly feature ledger, the daily picks that
fill `stat` on `Picks-{ENV}`, model training, and the offline tools that built
the historical store. It runs from `.github/workflows/ml-picks.yml` and talks to SmartScore only
through Supabase.

Nothing on the live path imports from `smartscore/`: `ml_config.py` holds its
own Supabase client and `name_keys.py` its own copy of the player-name join key.
One offline tool is not runnable here yet: `snapshot_projected.py` lazily
imports SmartScore's `nhl_lineups.py` lineup scrapers. Its consumers are
`fidelity_tracker.py` and `daily_sanity.py`. Either vendor the scrapers or
retire the three tools (they were dormant at the move).

| Live path (run by `ml-picks.yml`) | Role |
| --- | --- |
| `backfill_missing_days.py` | Nightly: pull the ledger, backfill missed days |
| `publish_daily_features.py` | Nightly: publish `ML-Daily-Features-prod` |
| `run_daily_picks.py` | Per slate: score the slate, write `stat` |
| `ml_ledger.py`, `ml_history_store.py`, `model.py`, `lineup_project.py`, `nhl_client.py`, `team_map.py` | Imported by the three above |
| `train_export.py` | Owner-run training and artifact upload |

Everything else (`local_store.py`, `reconstruct.py`, `fidelity_tracker.py`,
`validate.py`, `publish_shot_cols.py`, `topup_raw_game_cols.py`,
`snapshot_projected.py`, `daily_sanity.py`, `run_background.py`, ...) is offline
tooling. Several of these still name the backtrack tables dropped in the Nov 2026
cutover (#159).

Tests live in `ml/tests/` (`make test`).
Runbooks: `MODEL_NOTES.md`, `DAILY_DATA_RUNBOOK.md`, `FEED_FIDELITY_RUNBOOK.md`,
`PROJECTED_LINEUP_RUNBOOK.md` here, plus `docs/ml-picks-runbook.md` and
`docs/ml-ledger-runbook.md`.

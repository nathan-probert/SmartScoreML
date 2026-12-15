# SmartScore ML

The ML side of SmartScore: the nightly feature ledger, the daily picks that
fill `stat` on `Picks-{ENV}`, model training, and the offline tools that built
the historical store. It runs from `.github/workflows/ml-picks.yml` and talks to SmartScore only
through Supabase.


| Live path (run by `ml-picks.yml`) | Role |
| --- | --- |
| `backfill_missing_days.py` | Nightly: pull the ledger, backfill missed days |
| `publish_daily_features.py` | Nightly: publish `ML-Daily-Features-prod` |
| `run_daily_picks.py` | Per slate: score the slate, write `stat` |
| `ml_ledger.py`, `ml_history_store.py`, `model.py`, `lineup_project.py`, `nhl_client.py`, `team_map.py` | Imported by the three above |
| `train_export.py` | Owner-run training and artifact upload |

Everything else (`local_store.py`, `dump_store.py`, `refresh_store.py`,
`validate.py`, `lineup_reconstruct.py`, ...) is offline tooling for the raw
NHL store that training reads. The tools that published into the Supabase
backtrack tables dropped in the Nov 2026 cutover (`reconstruct.py`,
`publish_shot_cols.py`, `topup_raw_game_cols.py`, `run_background.py`,
`deleted_env_tables.py` and `local_store.py --publish*`) were removed in
Dec 2026.

The raw NHL store's per-season dumps live in Supabase Storage
(`$ML_STORAGE_BUCKET/nhl/dumps/`, beside the ledger). `make backtrack-load`
pulls them and rebuilds `data/raw_nhl.sqlite`; `make backtrack-export dumps-push`
writes them back after a crawl.

Tests live in `ml/tests/` (`make test`).
Runbooks: `MODEL_NOTES.md` and `DAILY_DATA_RUNBOOK.md` here, plus `docs/ml-picks-runbook.md` and
`docs/ml-ledger-runbook.md`.

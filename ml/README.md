# SmartScore ML

The ML side of SmartScore: the nightly feature ledger, the daily picks that
fill `stat` on `Picks-{ENV}`, model training, and the offline tools that built
the historical store. It runs from `.github/workflows/nightly.yml` (ledger, then features) and
`.github/workflows/ml-picks.yml` (picks), and talks to SmartScore only
through Supabase.


| Live path | Role |
| --- | --- |
| `ledger_job.py` (+ `ledger_sync.py`) | Nightly ledger job: pull the ledger, copy the last week of `Lineups-Actual-prod` into it, push. Data only, no NHL calls |
| `publish_daily_features.py` | Nightly features job: read the ledger, publish `ML-Daily-Features-prod` |
| `run_daily_picks.py` | Per slate: score the slate, write `stat` |
| `ml_ledger.py`, `ml_history_store.py`, `lineup_project.py`, `nhl_client.py`, `team_map.py` | Imported by the above |
| `train_export.py` | Owner-run training and artifact upload |

The training framework is split by stage:

| Stage | File |
| --- | --- |
| Data loading (history tables, raw store, CSV cache) | `ml_data.py` |
| Feature engineering and encoding (`build_frame`, `add_derived`, `FeatureSet`, `encode`) | `ml_features.py` |
| Models and hyperparameters (`fit_member` -> `FittedMember`, `ensemble_rank`) | `ml_models.py` |
| Evaluation (daily pick sim, baselines, folds, report) | `ml_eval.py` |
| Backtest command line | `model.py` |
| Fit on everything and export the artifact | `train_export.py` |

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

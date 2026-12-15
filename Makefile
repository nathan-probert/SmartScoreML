install:
	@uv sync --all-groups

lint:
	@uv run pre-commit run -a

test:
	@uv run pytest -v

# Backtrack: reconstructing season-to-date stats from NHL game logs.
#
# The raw store is the source of truth. It is not committed: one gzipped SQL dump
# per season (~12 MB each) lives in Supabase Storage at
# $ML_STORAGE_BUCKET/nhl/dumps/, and `backtrack-load` pulls them into data/dumps/
# and rebuilds the working database. A fresh clone therefore needs no crawl to
# query the data or derive a new stat.
#
#   make backtrack-load              pull the dumps, rebuild data/raw_nhl.sqlite
#   make backtrack-crawl SEASON=...  fetch a season from the NHL API
#   make backtrack-store SEASON=...  load the HTTP cache into the raw store
#   make backtrack-derive SEASON=... recompute the derived features
#   make backtrack-publish SEASON=... ENV=...  publish player and team rows
#   make backtrack-validate ENV=...  compare the local store against the archive
#   make backtrack-export            write the gzipped dumps to data/dumps/
#   make dumps-push                  upload changed dumps to Storage
#   make backtrack-stats             summarise what the raw store holds
BACKTRACK := ml

backtrack-load:
	@echo "Fetching the dumps from Supabase Storage and rebuilding the raw store"
	@uv run python $(BACKTRACK)/dump_store.py --pull
	@uv run python $(BACKTRACK)/dump_store.py --load

dumps-push:
	@echo "Uploading changed dumps in data/dumps/ to Supabase Storage"
	@uv run python $(BACKTRACK)/dump_store.py --push

backtrack-crawl:
	@echo "Crawling $(SEASON) from the NHL API (slow: ~15 min per season)"
	@ENV=$(ENV) uv run python $(BACKTRACK)/reconstruct.py --season $(SEASON) --write

backtrack-store:
	@echo "Loading $(SEASON) into the raw store from the HTTP cache"
	@uv run python $(BACKTRACK)/local_store.py --build $(SEASON)

backtrack-derive:
	@echo "Recomputing derived features for $(SEASON) from the raw store"
	@uv run python $(BACKTRACK)/local_store.py --derive $(SEASON)

backtrack-validate:
	@echo "Comparing the local store against Player-Snapshots-$(ENV)"
	@ENV=$(ENV) uv run python $(BACKTRACK)/validate.py $(if $(ENV),--env $(ENV),) $(if $(SEASON),--season $(SEASON),)

backtrack-export:
	@echo "Writing gzipped dumps to data/dumps/ (then make dumps-push)"
	@uv run python $(BACKTRACK)/dump_store.py --export

backtrack-stats:
	@uv run python $(BACKTRACK)/dump_store.py --list
	@uv run python $(BACKTRACK)/local_store.py --stats

# Publish from the raw store - that is what makes it the source of truth.
# --derive runs first so the SQL, not a stale table, is what ships; it is pure
# SQLite and takes seconds. All three writes upsert (player rows on
# (date, player_id), team rows on (season, team_abbrev, game_id), goalie rows on
# (season, player_id, date)), so re-running is safe.
backtrack-publish:
	@echo "Publishing $(SEASON) from the raw store into Supabase"
	@$(MAKE) backtrack-derive SEASON=$(SEASON)
	@ENV=$(ENV) uv run python $(BACKTRACK)/local_store.py --publish $(SEASON)
	@ENV=$(ENV) uv run python $(BACKTRACK)/local_store.py --publish-team $(SEASON)
	@ENV=$(ENV) uv run python $(BACKTRACK)/local_store.py --publish-goalies $(SEASON)

# Owner-run ONE-SHOT top-up (stage-2 RAW per-game columns, migration 20261027):
# fills game_shots/game_goals/game_points/game_toi_min for ALL historical rows
# of Player-Snapshots-backtrack-$(ENV) from the local raw store
# (data/raw_nhl.sqlite player_games). Preconditions: the migration landed on
# the target tables (deploy.yml's migrate job, or owner psql) AND the local
# store is loaded/derived (make backtrack-load SEASON=... first). Idempotent
# (PK upserts on (date, player_id)); no DDL is performed here.
#   make topup-raw-game-cols ENV=dev   # dev first, spot-check, then ENV=prod
#   make topup-raw-game-cols ENV=prod SPOT_CHECK=1  # verify-and-exit
# Runbook: docs/ml-picks-runbook.md (stage-2 apply paths).
topup-raw-game-cols:
	@uv run python $(BACKTRACK)/topup_raw_game_cols.py --env $(if $(ENV),$(ENV),dev) $(if $(SPOT_CHECK),--spot-check,) $(if $(SKIP_SPOT_CHECK),--skip-spot-check,)
.PHONY: topup-raw-game-cols

# Owner-side OFFLINE store utility (no ML-picks role anymore): since the
# stage-2 raw-column change the picks path reads Supabase alone (the daily
# gap-fill is backfill_missing_days.py), but the local store still feeds
# train_export/publish_shot_cols. This target is the old refresh chain, kept
# for local store maintenance only: dump load + current-season crawl.
backtrack-refresh:
	@echo "Refreshing the local raw store (dumps + current season crawl) - owner-side only"
	@uv run python $(BACKTRACK)/refresh_store.py $(if $(THROUGH),--through $(THROUGH),)

# ---------------- On-demand ML artifact refresh --------------------------
# Owner-run, on-demand only: training NEVER happens on AWS or in CI, and no
# target here is scheduled. The workflow (.github/workflows/ml-picks.yml) is
# predict-only and reads the artifact this target's upload produces.
#   docs: docs/ml-picks-runbook.md
MLS3_BUCKET      ?= $(if $(ML_S3_BUCKET),$(ML_S3_BUCKET),smartscore-ml-artifacts)

# Local dry training + export + upload (the on-demand artifact refresh): the
# artifact-fact convention is s3://$(MLS3_BUCKET)/predict/ml/artifact_<through>_<seed>.joblib
# (names sort by vintage; the daily workflow reads the lexically latest .joblib).
#   make train-ml-export ENV=prod SEASON=2023 THROUGH=2026-06-14 SEED=0
train-ml-export:
	ENV=$(ENV) uv run --with lightgbm==4.7.0 python $(BACKTRACK)/train_export.py \
	  --env $(ENV) $(if $(SEASON),--season $(SEASON),) $(if $(THROUGH),--through-date $(THROUGH),) \
	  --seed $(if $(SEED),$(SEED),0) --upload --s3-bucket $(MLS3_BUCKET)
.PHONY: train-ml-export backtrack-refresh

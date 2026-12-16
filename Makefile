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
#   make backtrack-store SEASON=...  load the HTTP cache into the raw store
#   make backtrack-derive SEASON=... recompute the derived features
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

# Local training: writes a CANDIDATE artifact to data/ml/ with its promotion
# check, and never uploads. Deploying is a separate, explicit step after review
# (the daily workflow reads the lexically latest .joblib under predict/ml/).
#   make train-ml-export THROUGH=2026-12-15 SEED=0
#   make deploy-ml ARTIFACT=data/ml/artifact_2026-12-15_0.joblib
train-ml-export:
	uv run python $(BACKTRACK)/train_export.py \
	  $(if $(THROUGH),--through-date $(THROUGH),) --seed $(if $(SEED),$(SEED),0)

deploy-ml:
	uv run python $(BACKTRACK)/deploy_artifact.py $(ARTIFACT)
.PHONY: train-ml-export deploy-ml backtrack-refresh

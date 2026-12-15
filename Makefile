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

# Local dry training + export + upload (the on-demand artifact refresh): the
# artifact-fact convention is s3://$(MLS3_BUCKET)/predict/ml/artifact_<through>_<seed>.joblib
# (names sort by vintage; the daily workflow reads the lexically latest .joblib).
#   make train-ml-export ENV=prod SEASON=2023 THROUGH=2026-06-14 SEED=0
train-ml-export:
	ENV=$(ENV) uv run --with lightgbm==4.7.0 python $(BACKTRACK)/train_export.py \
	  --env $(ENV) $(if $(SEASON),--season $(SEASON),) $(if $(THROUGH),--through-date $(THROUGH),) \
	  --seed $(if $(SEED),$(SEED),0) --upload --s3-bucket $(MLS3_BUCKET)
.PHONY: train-ml-export backtrack-refresh

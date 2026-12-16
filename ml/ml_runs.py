"""The run log: every backtest and every training run is saved automatically.

Each run gets a folder ``data/runs/<run_id>/`` (run_id = UTC time + kind):

  config.json   - the command line, git commit, feature list, data range
  metrics.json  - the per-method summary (pooled pick accuracy, per fold)
  picks.csv.gz  - the out-of-fold rows with every method's score (backtests)

and one line in ``data/runs/index.csv`` so runs can be compared without
opening them. ``push`` copies a run folder to Supabase Storage
(``$ML_STORAGE_BUCKET/ml/runs/<run_id>/``), which train_export does for
every uploaded artifact.
"""

import csv
import datetime
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

RUNS_DIR = Path(__file__).resolve().parents[1] / "data" / "runs"
RUNS_PREFIX = "ml/runs"
INDEX_FIELDS = ["run_id", "kind", "git_commit", "split", "lineup", "goalie", "headline_method", "headline_acc", "note"]


def git_commit():
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],  # noqa: S607
            capture_output=True,
            text=True,
            check=True,
            cwd=Path(__file__).resolve().parent,
        ).stdout.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def _default(value):
    """json.dumps fallback: numpy scalars, paths, sets."""
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return None if np.isnan(value) else float(value)
    if isinstance(value, (set, tuple)):
        return list(value)
    return str(value)


def _dump(data):
    return json.dumps(_clean(data), indent=2, sort_keys=True, default=_default)


def _clean(value):
    """NaN floats -> None so the files stay strict JSON."""
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, float) and np.isnan(value):
        return None
    return value


def record_run(kind, config, metrics, picks=None, headline=None, note="", runs_dir=None, now=None):
    """Write one run folder and its index line. Returns the folder.

    ``config`` and ``metrics`` are plain dicts (argparse namespaces become
    dicts via vars()); ``headline`` is (method, accuracy %) for the index.
    """
    runs_dir = Path(runs_dir or os.environ.get("ML_RUNS_DIR") or RUNS_DIR)
    now = now or datetime.datetime.now(datetime.timezone.utc)
    run_id = f"{now.strftime('%Y%m%dT%H%M%SZ')}_{kind}"
    folder = runs_dir / run_id
    suffix = 1
    while folder.exists():
        suffix += 1
        folder = runs_dir / f"{run_id}_{suffix}"
    folder.mkdir(parents=True)
    run_id = folder.name
    config = {"run_id": run_id, "kind": kind, "git_commit": git_commit(), **config}
    (folder / "config.json").write_text(_dump(config))
    (folder / "metrics.json").write_text(_dump(metrics))
    if picks is not None:
        picks.to_csv(folder / "picks.csv.gz", index=False, compression="gzip")

    index = runs_dir / "index.csv"
    new = not index.exists()
    with index.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=INDEX_FIELDS)
        if new:
            writer.writeheader()
        method, acc = headline or ("", "")
        writer.writerow(
            {
                "run_id": run_id,
                "kind": kind,
                "git_commit": config["git_commit"],
                "split": config.get("split", ""),
                "lineup": config.get("lineup", ""),
                "goalie": config.get("goalie", ""),
                "headline_method": method,
                "headline_acc": "" if acc == "" else round(float(acc), 3),
                "note": note,
            }
        )
    print(f"run saved: {folder}", flush=True)
    return folder


def summary_metrics(summary, per_fold):
    """metrics.json shape from ml_eval.report's summary and per-fold tables."""
    return {
        "pooled": summary.reset_index().to_dict("records"),
        "per_fold": per_fold.reset_index().to_dict("records"),
    }


def push(folder, bucket=None):
    """Upload a run folder to Storage under ml/runs/<run_id>/."""
    from ml_config import SUPABASE_ADMIN_CLIENT  # noqa: PLC0415  (service-role client)

    bucket = bucket or os.environ.get("ML_STORAGE_BUCKET", "ml-artifacts")
    folder = Path(folder)
    for path in sorted(folder.iterdir()):
        key = f"{RUNS_PREFIX}/{folder.name}/{path.name}"
        SUPABASE_ADMIN_CLIENT.storage.from_(bucket).upload(
            key, path.read_bytes(), {"upsert": "true", "content-type": "application/octet-stream"}
        )
    print(f"run pushed: {bucket}/{RUNS_PREFIX}/{folder.name}/", flush=True)


def load_index(runs_dir=None):
    """The run index as a DataFrame (empty when no run was saved yet)."""
    index = Path(runs_dir or os.environ.get("ML_RUNS_DIR") or RUNS_DIR) / "index.csv"
    return pd.read_csv(index) if index.exists() else pd.DataFrame(columns=INDEX_FIELDS)

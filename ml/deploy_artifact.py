"""Put a reviewed candidate artifact live: the ONLY deploy step.

train_export.py never uploads. It writes a candidate under data/ml/ with
its promotion check in the metadata. After reviewing it, the owner runs

    uv run python ml/deploy_artifact.py data/ml/artifact_<through>_<seed>.joblib

which prints the candidate's metadata and promotion result, refuses a
candidate that failed (or was never checked) unless --force, uploads it to
the prefix the daily run reads the lexically latest artifact from, and
pushes its training run folder to Storage ml/runs/.

Rollback: deploy the older artifact file again with --force, or remove the
newer key from the prefix.
"""

import argparse
import os
import sys
from pathlib import Path

import joblib

sys.path.insert(0, str(Path(__file__).resolve().parent))

import ml_runs  # noqa: E402


def upload_artifact(path, args):
    if args.storage_bucket:
        from ml_config import SUPABASE_ADMIN_CLIENT  # noqa: PLC0415  (service-role client; .env / CI secrets)

        prefix = (args.s3_prefix or "predict/ml").rstrip("/")
        key = f"{prefix}/{path.name}"
        payload = path.read_bytes()
        SUPABASE_ADMIN_CLIENT.storage.from_(args.storage_bucket).upload(
            key, payload, {"upsert": "true", "content-type": "application/octet-stream"}
        )
        print(f"uploaded: {args.storage_bucket}/{key} (Supabase Storage)", flush=True)
        return

    import boto3  # noqa: PLC0415  (boto3 only loads when the owner asks for S3)

    bucket = args.s3_bucket or os.environ.get("ML_S3_BUCKET", "")
    prefix = args.s3_prefix or os.environ.get("ML_S3_PREFIX", "predict/ml")
    if not bucket:
        raise SystemExit("S3 upload needs --s3-bucket (or ML_S3_BUCKET env); or pass --storage-bucket")
    key = f"{prefix.rstrip('/')}/{path.name}"
    boto3.client("s3").upload_file(str(path), bucket, key)
    print(f"uploaded: s3://{bucket}/{key}", flush=True)


def check(bundle, force=False):
    """Print the candidate's facts; return True when it may be deployed."""
    meta = bundle.get("metadata") or {}
    promotion = meta.get("promotion") or {"passed": None, "reason": "no promotion check recorded"}
    for key in ("train_through", "seed", "lineup_mode", "rank_mode", "goalie_mode", "rows", "git_hash", "run_id"):
        print(f"  {key}: {meta.get(key)}", flush=True)
    print(f"  calibration: {meta.get('calibration')}", flush=True)
    print(f"  promotion: passed={promotion.get('passed')} - {promotion.get('reason')}", flush=True)
    if promotion.get("passed") is True:
        return True
    if force:
        print("  deploying anyway (--force)", flush=True)
        return True
    print("refused: the candidate did not pass its promotion check (--force to deploy anyway)", flush=True)
    return False


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("artifact", type=Path, help="the candidate .joblib train_export.py wrote")
    parser.add_argument("--force", action="store_true", help="deploy a candidate that failed or skipped its check")
    parser.add_argument("--storage-bucket", default=os.environ.get("ML_STORAGE_BUCKET", "ml-artifacts"))
    parser.add_argument("--s3-bucket", default=os.environ.get("ML_S3_BUCKET", ""))
    parser.add_argument("--s3-prefix", default=os.environ.get("ML_S3_PREFIX", "predict/ml"))
    args = parser.parse_args(argv)

    bundle = joblib.load(args.artifact)
    print(f"candidate: {args.artifact}", flush=True)
    if not check(bundle, force=args.force):
        return 1
    upload_artifact(args.artifact, args)
    run_id = (bundle.get("metadata") or {}).get("run_id")
    folder = ml_runs.RUNS_DIR / run_id if run_id else None
    if folder and folder.exists():
        ml_runs.push(folder, args.storage_bucket or None)
    return 0


if __name__ == "__main__":
    sys.exit(main())

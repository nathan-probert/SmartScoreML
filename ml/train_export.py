"""On-demand, LOCAL training of the SmartScore ensemble -> ONE export artifact.

GOAL (owner rules, binding)

Training NEVER runs on AWS or in CI. The owner runs this script locally on
demand, it produces a versioned artifact, and (with --upload) puts that
artifact on S3 for the **predict-only daily pass** (the scheduled
.github/workflows/ml-picks.yml job via run_daily_picks.py).
Nothing in this file is scheduled; nothing daily runs locally either - this
is an owner-invoked, one-shot command.

RAMBLE FREE / NO FORKING

Every hyperparameter lives in ``ml/ml_models.py`` (make_* builders) and
every feature in ``ml/ml_features.py``. This script reuses both verbatim
(ml_models.fit_member) and adds one thing only: the deployment mode, where ALL scored
rows through --through-date are ONE training fold (no held-out test, no fold
sim), then exports everything a predict-only inference process needs.

SEED + MEASURED NUMBERS

The fitted estimators are always pinned random_state=0 inside ml_models.py;
--seed only drives the k-fold date shuffle when --oof measures THIS bundle.
Canonical deployment seed is 0 - the best of the repo's pooled out-of-fold
sweep (pooled OOF pick accuracy, one pick per tims group per day):
seed 0 = 29.92%, seed 1 = 29.41%, seed 3 = 29.82% (96f0ff2 cache/MODEL_NOTES.md).
The table is recorded in the artifact metadata so any vintage traces to a
measured expected accuracy. Regenerating the ensemble on the current cache
(617,310 rows incl. the V15 2013-17 rows) measured seeds 1/3 at 29.28/29.82%;
era table lives in the runbook (docs/ml-picks-runbook.md).

ARTIFACT

``data/ml/artifact_<train_through>_<seed>.joblib`` (zlib-compressed joblib),
emitting BOTH agreed designs at once (run_daily_picks.normalise_bundle reads
either; joblib dedupes the shared estimator references):

    version                      1
    train_through / seed
    git_hash / generated_at
    feature_order                the EXACT ordered feature list the frame must
                                 be rebuilt in (the daily pass asserts this)
    categorical_maps             {col: [values]} per CATEGORICAL_FEATURE -
                                 the trained vocabulary the prediction encoding
                                 step needs
    derived_params               the documented ensemble scoring recipe:
                                 mean of within-(date, tims) rank(pct=True)
                                 across {hgb, lgbm, logreg}, fillna(0) before
                                 ranking, ranker excluded, daily_picks takes
                                 the per-group max
    models                       {hgb, lgbm, logreg, ranker} fitted estimators.
                                 ARTIFACT VERSION 2: ``logreg`` is the FULL
                                 fitted sklearn Pipeline
                                 (SimpleImputer(median) -> StandardScaler ->
                                 LogisticRegression) exactly as fit_logreg
                                 produced it - live frames carry NaNs and the
                                 member runs on them unharmed. v1 artifacts
                                 exported the bare inner LR (broken on NaNs
                                 and scaling at inference); readers auto-patch
                                 v1 with a LOUD retrain warning.

    legacy aliases (same objects): hgb, lgbm, logreg, ranker,
    numeric_features / categorical_features / all_features, categories,
    required_snapshot_columns (the 16 Supabase columns the frame reads,
    docs/supabase_shot_columns.md), metadata (train_through, seed, git hash,
    rows, dates, fit seconds, library versions, expected OOF accuracy table)

USAGE (owner-run, from the repo root; .env supplies Supabase config when
the ledger pull; --source sqlite uses data/raw_nhl.sqlite)

    uv run python ml/train_export.py \
        [--through-date YYYY-MM-DD] [--seed 0] [--env prod] [--ledger PATH]
        [--source supabase|sqlite] [--lineup none|actual] [--oof] [--upload]
        [--s3-bucket ML_S3_BUCKET] [--s3-prefix predict/ml]

--upload uploads via boto3 bucket/prefix from --s3-bucket/--s3-prefix (or the
ML_S3_BUCKET / ML_S3_PREFIX environment variables). DEFAULT IS NO UPLOAD - an
owner-run by itself never touches AWS.
"""

import argparse
import datetime
import os
import subprocess
import sys
import time
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import ml_data  # noqa: E402
import ml_eval  # noqa: E402
import ml_features  # noqa: E402
import ml_models  # noqa: E402
import ml_runs  # noqa: E402

CACHE_DIR = ROOT / "data" / "ml"

# Pooled out-of-fold 3-picks-per-day accuracy by seed (96f0ff2 cache,
# MODEL_NOTES.md). Quoted - never tuned - by the deployment number table.
EXPECTED_OOF = {0: 29.92, 1: 29.41, 3: 29.82}
DEPLOYMENT_SEED = 0
LGBM_CONFIG = "a"


def git_commit():
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],  # noqa: S607
            capture_output=True,
            text=True,
            check=True,  # noqa: S607
        ).stdout.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def load_frame(args):
    """The through-date frame via ml_features' builders - no fork."""
    print(f"loading frames (env={args.env}, source={args.source}) ...", flush=True)
    if args.source == "supabase":
        ml_data.use_ledger(args.ledger)
    players, teams, goalies = ml_data.load_frames(args.env, refresh=args.refresh)
    # The live API can return empty strings for the rate columns on rows the
    # publish wrote before a rate existed (pandas infers object dtype, and
    # lightgbm refuses object columns outright - the CSV round-trip used to
    # mask this by writing "" and re-reading it as NaN). Coerce every
    # numeric-expected column back to numbers: "" -> NaN, the same value the
    # CSV path always trained on.
    numeric = set(ml_features.SHOT_FEATURES) | {
        "gpg",
        "hgpg",
        "five_gpg",
        "hppg",
        "ppg",
        "tgpg",
        "otga",
        "otshga",
        "home",
        "tims",
        "scored",
        "gaa",
        "save_pct",
        "shutouts",
        "games_played",
    }
    for frame in (players, teams, goalies):
        for column in frame.columns:
            if column in numeric and frame[column].dtype == object:
                frame[column] = pd.to_numeric(frame[column], errors="coerce")
    # Always the actual starting goalie (and actual lineups with --lineup
    # actual); projections are only ever scored by the deployed daily run.
    frame = ml_features.training_frame(players, teams, goalies, source=args.source, starters=ml_data.load_starters())
    frame = frame[frame["scored"].notna()].reset_index(drop=True)
    if args.through_date:
        frame = frame[frame["date"].astype(str) <= args.through_date].reset_index(drop=True)
    print(f"training rows: {len(frame):,} through {frame['date'].max()}", flush=True)
    return frame


def fit_bundle(frame, args):
    """Fit on ONE fold that is the whole scored frame (all through-date rows).

    Each member comes from ml_models.fit_member, so hyperparameters and the
    category encoding are exactly the ones the backtest measured. The
    artifact stores the bare estimators (and the logreg Pipeline) that
    run_daily_picks reads.
    """
    features = ml_features.feature_set(getattr(args, "lineup", "none"))
    timings = {}
    fitted = {}
    for name in ml_models.ENSEMBLE_MEMBERS:
        start = time.time()
        fitted[name] = ml_models.fit_member(name, frame, features, lgbm_config=args.lgbm_config)
        timings[f"{name}_s"] = round(time.time() - start, 1)

    # The lambdarank ranker ships for traceability only (never in the
    # ensemble); without lightgbm the bundle carries None.
    start = time.time()
    ranker_member = ml_models.fit_ranker(frame, features)
    ranker = ranker_member.estimator if ranker_member.kind == "ranker" else None
    if ranker is None:
        print("ranker: lightgbm unavailable; bundle ships without it", flush=True)
    timings["ranker_s"] = round(time.time() - start, 1)

    hgb = fitted["hgb"].estimator
    lgbm = fitted["lgbm"].estimator
    # ARTIFACT v2: logreg is the FULL fitted Pipeline (SimpleImputer(median)
    # -> StandardScaler -> LogisticRegression), so live NaN-bearing frames
    # are imputed and scaled exactly as in training.
    logreg = fitted["logreg"].estimator

    # Calibrated probability (see fit_calibrator). Strictly monotonic, so it
    # never ties or reorders picks.
    calibrator, calibration = fit_calibrator(frame, features, args, fitted)

    vocab = fitted["hgb"].vocab

    bundle = {
        # --- ARTIFACT CONTRACT keys (sibling-agreed; the daily pass reads both
        # --- designs via normalise_bundle) ------------------------------
        # version 2: the logreg member carries its train-time preprocessing
        # pipeline (documented in the module docstring and
        # docs/ml-picks-runbook.md); v1 artifacts auto-patch with a warning.
        "version": 2,
        "train_through": str(frame["date"].max()),
        "seed": args.seed,
        "git_hash": (g := git_commit()),
        "generated_at": (generated_at := datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")),
        "feature_order": features.all,
        "categorical_maps": vocab,
        # The documented ensemble scoring recipe, verbatim the daily pass must
        # reproduce: per ml_eval.run_folds' ensemble column - predict each
        # member, fillna(0), rank(pct=True) within (date, tims), MEAN across
        # the {hgb, lgbm, logreg} ranks (the ranker is exported for
        # traceability only, never in the ensemble mean), then daily_picks
        # takes each group's max - exactly one pick per tims group per date.
        "derived_params": {
            "ensemble_recipe": "mean of within-(date, tims) rank(pct=True) across members {hgb, lgbm, logreg}",
            "ensemble_members": ["hgb", "lgbm", "logreg"],
            "ranker_in_ensemble": False,
            "fillna_before_rank": 0.0,
            "logreg_features": list(features.numeric),
            "pick_rule": "ml_eval.daily_picks: max ensemble value within each "
            "(date, tims in {1,2,3}); exactly one pick per group per date",
            "required_snapshot_columns": list(FRAME_SOURCE_COLUMNS[args.source]),
        },
        "models": {
            "hgb": hgb,
            "lgbm": lgbm,
            "logreg": logreg,
            "ranker": ranker,
            "calibrator": calibrator,
        },
        "calibrator": calibrator,
        # --- legacy envelope keys (same objects; the legacy reader path
        # --- and any older reader keep working) --------------------------
        "hgb": hgb,
        "lgbm": lgbm,
        "logreg": logreg,
        "ranker": ranker,
        "numeric_features": list(features.numeric),
        "categorical_features": list(features.categorical),
        "all_features": features.all,
        "categories": vocab,
        "required_snapshot_columns": FRAME_SOURCE_COLUMNS[args.source],
        "metadata": {
            "train_through": str(frame["date"].max()),
            "seed": args.seed,
            "version": 2,
            "generated_at": generated_at,
            "expected_oof_pct": {str(k): v for k, v in EXPECTED_OOF.items()},
            "oof_measured": False,
            "git_hash": (g := git_commit()),
            "git_commit": g,
            "frame_source": args.source,
            "rows": int(len(frame)),
            "dates": int(frame["date"].nunique()),
            "fit_seconds": timings,
            "lgbm_config": args.lgbm_config,
            "lineup_mode": getattr(args, "lineup", "none"),
            "goalie_mode": "actual",
            "calibration": calibration,
            "trained_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        },
    }
    return bundle


def fit_calibrator(frame, features, args, fitted=None):
    """Fit the probability calibrator (Platt scaling, ml_models.make_calibrator).

    Platt is strictly increasing, so the published ``stat`` ranks players
    exactly like the raw mean probability: no ties, no reordering (the old
    isotonic fit's flat steps tied top players and left the site's pick to
    row order).

    Default (no ``--calibration-days``): fitted on the final members'
    predictions for their own training rows (``fitted``), so training time
    is unchanged. Those scores are overfit, so the shown number runs high,
    but the ranking is unaffected. With ``--calibration-days N`` the members
    are fitted again on rows older than N days and the calibrator on their
    predictions for the newer rows, which makes the number an honest
    probability at roughly double the training time.

    Returns (calibrator, summary). The summary compares the raw and
    calibrated probability of the deployed top picks with their real hit
    rate on the rows the calibrator was fitted on.
    """
    days = getattr(args, "calibration_days", None)
    if days is None:
        if fitted is None:
            raise ValueError("in-sample calibration needs the fitted members")
        cutoff = None
        late = frame.copy()
        for name in ml_models.ENSEMBLE_MEMBERS:
            late[name] = fitted[name].predict(late).fillna(0.0)
        print(f"calibration: in-sample on {len(late):,} training rows", flush=True)
    else:
        dates = pd.to_datetime(frame["date"])
        cutoff = (dates.max() - pd.Timedelta(days=days)).strftime("%Y-%m-%d")
        early = frame[frame["date"].astype(str) <= cutoff]
        late = frame[frame["date"].astype(str) > cutoff].copy()
        if early.empty or late["scored"].nunique() < 2:
            print(f"WARNING: calibrator skipped: no usable held-out window after {cutoff}", flush=True)
            return None, {"skipped": True, "cutoff": cutoff}
        print(f"calibration: members fitted through {cutoff}, scored on {len(late):,} later rows", flush=True)
        for name in ml_models.ENSEMBLE_MEMBERS:
            member = ml_models.fit_member(name, early, features, lgbm_config=args.lgbm_config)
            late[name] = member.predict(late).fillna(0.0)
    late["raw"] = ml_models.mean_probability(late)
    y = late["scored"].astype(int)
    calibrator = ml_models.make_calibrator().fit(late[["raw"]].rename(columns={"raw": "prob"}), y)
    late["cal"] = calibrator.predict_proba(late[["raw"]].rename(columns={"raw": "prob"}))[:, 1]

    challenge = late[late["tims"].isin(ml_eval.CHALLENGE_GROUPS)]
    picks = ml_eval.deployed_picks(challenge, "cal") if not challenge.empty else pd.DataFrame()
    summary = {
        "method": "platt (logit of mean member probability)",
        "fit_on": "training rows (in-sample)" if cutoff is None else f"held-out rows after {cutoff}",
        "cutoff": cutoff,
        "rows": int(len(late)),
        "observed_rate": round(float(y.mean()), 4),
        "brier_raw": round(float(((late["raw"] - y) ** 2).mean()), 5),
        "brier_calibrated": round(float(((late["cal"] - y) ** 2).mean()), 5),
    }
    if not picks.empty:
        summary.update(
            top_picks=int(len(picks)),
            top_pick_hit_rate=round(float(picks["scored"].mean()), 4),
            top_pick_mean_raw=round(float(picks["raw"].mean()), 4),
            top_pick_mean_calibrated=round(float(picks["cal"].mean()), 4),
        )
    print(f"calibration: {summary}", flush=True)
    return calibrator, summary


# The 16 shot/TOI + club columns the frame reads per env path
# (docs/supabase_shot_columns.md); sqlite covers them from the raw store.
FRAME_SOURCE_COLUMNS = {
    "supabase": [
        "sd_shots_pg",
        "sd_goals_pg",
        "sd_toi_pg",
        "sd_sh_pct",
        "r5_shots_pg",
        "r5_goals_pg",
        "r10_shots_pg",
        "r10_goals_pg",
        "r10_toi_pg",
        "ewm_goals",
        "ewm_shots",
        "career_games",
        "career_goals_pg",
        "career_shots_pg",
        "team_abbrev",
        "opponent_abbrev",
    ],
    "sqlite": [],
}


def run_oof(frame, args):
    """Measure THIS bundle seed's pooled OOF pick accuracy via ml_eval.run_folds.

    Slow by design (a full k-fold sim; seeds 1/3 measured ~29.28/29.82% on the
    current cache). Skipped by default; the metadata seed table is the quoted
    number meanwhile.
    """

    class _Args:  # ml_eval.run_folds expects the argparse surface of model.main()
        refresh = False
        env = args.env
        split = "kfold"
        splits = args.oof_splits
        test_start = ml_eval.TEST_START
        min_season = None
        seed = args.seed
        train_subset = "all"
        model = "ensemble"
        ranker = "none"
        lgbm_config = args.lgbm_config

    print(f"oof: {args.oof_splits}-fold sim at seed {args.seed} (slow) ...", flush=True)
    start = time.time()
    _, pooled, _, _ = ml_eval.run_folds(frame, _Args(), ml_features.feature_set(getattr(args, "lineup", "none")))
    picks = pd.concat(pooled["ensemble"], ignore_index=True)
    result = ml_eval.score_picks(picks, "ensemble_oof")
    print(
        f"oof pooled seed {args.seed}: {result['hits']}/{result['total']} "
        f"= {result['acc']:.2f}% over {result['days']} dates ({time.time() - start:.0f}s)",
        flush=True,
    )
    return result


def deployed_config(args):
    """The live artifact's training config, read from its metadata (None
    when no artifact is deployed or it cannot be read)."""
    import run_daily_picks  # noqa: PLC0415  (the same loader the daily run uses)
    from ml_config import SUPABASE_ADMIN_CLIENT  # noqa: PLC0415

    try:
        key, bundle = run_daily_picks.load_artifact_storage(
            SUPABASE_ADMIN_CLIENT, args.storage_bucket or "ml-artifacts", args.s3_prefix or "predict/ml"
        )
    except Exception as exc:  # noqa: BLE001
        print(f"promotion check: no deployed artifact readable ({type(exc).__name__}: {exc})", flush=True)
        return None
    meta = bundle.get("metadata") or {}
    return {
        "artifact": key,
        "lineup": meta.get("lineup_mode") or "none",
        "lgbm_config": meta.get("lgbm_config") or LGBM_CONFIG,
    }


def walkforward_picks(frame, lineup, lgbm_config):
    """Pooled deployed-rule picks of one config on the walk-forward folds."""

    class _Args:
        split = "walkforward"
        test_seasons = None
        min_season = None
        train_subset = "all"
        model = "ensemble"
        ranker = "none"

    _Args.lgbm_config = lgbm_config
    _, pooled, _, _ = ml_eval.run_folds(frame, _Args(), ml_features.feature_set(lineup))
    return pd.concat(pooled["deployed"], ignore_index=True)


def promotion_check(frame, args, deployed=None):
    """May this artifact replace the deployed one?

    A data refresh (same lineup / LightGBM config as the deployed artifact)
    always passes. A config change must match or beat the deployed config
    on the walk-forward backtest, both trained and scored with the site's
    pick rule on the actual lineups and starting goalies of the same frame,
    by at least
    --min-gain points. The result goes into the artifact metadata and the
    run log either way.
    """
    candidate = {"lineup": args.lineup, "lgbm_config": args.lgbm_config}
    if deployed is None:
        return {"passed": True, "reason": "no deployed artifact to compare with", "candidate": candidate}
    base = {key: deployed[key] for key in candidate}
    if base == candidate:
        return {"passed": True, "reason": "same config as the deployed artifact (data refresh)", "candidate": candidate}

    print(f"promotion check: walk-forward {candidate} vs deployed {base} (slow) ...", flush=True)
    picks_new = walkforward_picks(frame, args.lineup, args.lgbm_config)
    picks_old = walkforward_picks(frame, base["lineup"], base["lgbm_config"])
    new, old = ml_eval.score_picks(picks_new, "candidate"), ml_eval.score_picks(picks_old, "deployed")
    a_only, b_only, p_value = ml_eval.mcnemar(picks_new, picks_old)
    gain = float(new["acc"] - old["acc"])
    result = {
        "passed": gain >= args.min_gain,
        "reason": f"walk-forward deployed-rule accuracy {new['acc']:.2f}% vs {old['acc']:.2f}% "
        f"({gain:+.2f}pp; needs {args.min_gain:+.2f}pp; McNemar {a_only}-{b_only}, p={p_value:.3f})",
        "candidate": candidate,
        "deployed": deployed,
        "candidate_acc": round(float(new["acc"]), 3),
        "deployed_acc": round(float(old["acc"]), 3),
        "gain_pp": round(gain, 3),
        "mcnemar": {"candidate_only": a_only, "deployed_only": b_only, "p": round(p_value, 4)},
    }
    print(f"promotion check: {'PASS' if result['passed'] else 'FAIL'} - {result['reason']}", flush=True)
    return result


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
        raise SystemExit("--upload needs --s3-bucket (or ML_S3_BUCKET env, or --storage-bucket)")
    key = f"{prefix.rstrip('/')}/{path.name}"
    boto3.client("s3").upload_file(str(path), bucket, key)
    print(f"uploaded: s3://{bucket}/{key}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--env", default="prod", help="history table suffix (the ledger holds prod)")
    parser.add_argument("--refresh", action="store_true", help="re-download the table CSV caches")
    parser.add_argument(
        "--source",
        choices=ml_features.FRAME_SOURCES,
        default="supabase",
        help="supabase (default): the ledger, the same rows the nightly publisher reads; "
        "sqlite: the raw NHL store's player_games for clubs and the shot block (research only).",
    )
    parser.add_argument(
        "--ledger",
        type=Path,
        default=None,
        help="an already-materialized ledger SQLite file (default: pull the ledger from Storage)",
    )
    parser.add_argument(
        "--lineup",
        choices=list(ml_features.LINEUP_MODES),
        default="none",
        help="none (default, the deployed model's features) or actual: add lineup_unit / pp_unit, "
        "trained on the actual lineups; the deployed daily run scores the morning projection",
    )
    parser.add_argument(
        "--through-date", default=None, help="last training date YYYY-MM-DD (default: the store/cache's latest date)"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEPLOYMENT_SEED,
        help="fold-shuffle seed for --oof + metadata (default 0 = the measured best: "
        "29.92%% vs 29.41%% s1 / 29.82%% s3)",
    )
    parser.add_argument(
        "--oof", action="store_true", help="run the k-fold sim after fitting (slow; measures this seed)"
    )
    parser.add_argument("--oof-splits", type=int, default=5)
    parser.add_argument(
        "--calibration-days",
        type=int,
        default=None,
        help="fit the calibrator on held-out predictions for the last N days (honest probabilities, about "
        "double the training time); default: in-sample, ranking identical either way",
    )
    parser.add_argument("--lgbm-config", choices=list(ml_models.LGBM_CONFIGS), default=LGBM_CONFIG)
    parser.add_argument(
        "--out", default=None, help="override the artifact path (default data/ml/artifact_<through>_<seed>.joblib)"
    )
    parser.add_argument(
        "--upload",
        action="store_true",
        help="push the artifact to Supabase Storage (--storage-bucket) or S3 (default: OFF)",
    )
    parser.add_argument(
        "--storage-bucket",
        default=os.environ.get("ML_STORAGE_BUCKET", ""),
        help="Supabase Storage bucket for --upload (no AWS; the dailies read it back with the same SUPABASE_* secrets)",
    )
    parser.add_argument(
        "--min-gain",
        type=float,
        default=0.0,
        help="promotion check: points of walk-forward accuracy a config change must gain (default 0)",
    )
    parser.add_argument(
        "--force-upload", action="store_true", help="upload without the promotion check (rollback / emergencies)"
    )
    parser.add_argument("--note", default="", help="a short note for the run index (data/runs/index.csv)")
    parser.add_argument("--s3-bucket", default=os.environ.get("ML_S3_BUCKET", ""))
    parser.add_argument("--s3-prefix", default=os.environ.get("ML_S3_PREFIX", "predict/ml"))
    args = parser.parse_args()

    frame = load_frame(args)
    if frame.empty:
        raise SystemExit("no scored rows after filters; check --through-date / --env / the cache")

    bundle = fit_bundle(frame, args)
    bundle["metadata"]["oof_measured"] = args.oof
    path = (
        Path(args.out)
        if args.out
        else CACHE_DIR / (f"artifact_{bundle['metadata']['train_through']}_{args.seed}.joblib")
    )
    if str(path.parent) == str(CACHE_DIR):
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path, compress=("zlib", 3))
    print(f"artifact: {path} ({path.stat().st_size / 1_000_000:.1f} MB)", flush=True)
    print(f"metadata: {bundle['metadata']}", flush=True)

    if args.oof:
        result = run_oof(frame, args)
        bundle["metadata"]["oof_measured_acc_pct"] = round(float(result["acc"]), 2)
        joblib.dump(bundle, path, compress=("zlib", 3))

    promotion = None
    if args.upload:
        promotion = (
            {"passed": True, "reason": "skipped (--force-upload)"}
            if args.force_upload
            else promotion_check(frame, args, deployed_config(args))
        )
        bundle["metadata"]["promotion"] = promotion
        joblib.dump(bundle, path, compress=("zlib", 3))

    # Every training run is saved (data/runs/), uploaded or not.
    metadata = bundle["metadata"]
    hit_rate = (metadata.get("calibration") or {}).get("top_pick_hit_rate")
    folder = ml_runs.record_run(
        "train",
        {**vars(args), "features": bundle["all_features"], "artifact": path.name},
        {
            "metadata": {k: v for k, v in metadata.items() if k not in ("promotion",)},
            "promotion": promotion,
        },
        headline=("calibration_top_pick_hit_rate", "" if hit_rate is None else 100 * hit_rate),
        note=args.note,
    )

    if not args.upload:
        print("upload skipped (no --upload; owner rules: on-demand only)", flush=True)
    elif not promotion["passed"]:
        print(f"upload BLOCKED by the promotion check: {promotion['reason']} (--force-upload overrides)", flush=True)
    else:
        upload_artifact(path, args)
        ml_runs.push(folder, args.storage_bucket or None)


if __name__ == "__main__":
    main()

"""Evaluation: the daily pick sim, baselines, fold splits and the report.

The metric that counts: per game date, one pick per tims group (1/2/3), the
argmax of a method's score; a pick is a hit iff that player scored. Baselines
are scored the same way: straight gpg, straight hgpg, the old hand-tuned
weights (``live``) and a random pick.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from ml_features import DEFAULT_FEATURES
from ml_models import ENSEMBLE_MEMBERS, ensemble_rank, fit_member

# The old hand-tuned weights (the Rust scorer); the baseline to beat.
LIVE_WEIGHTS = {
    "hgpg": 0.600,
    "gpg": 0.190,
    "tgpg": 0.110,
    "five_gpg": 0.060,
    "otga": 0.040,
}

# Backtest mode: train before the 2024-25 season, test 2024-25 and 2025-26.
TEST_START = "2024-08-01"


PICK_FILE_COLUMNS = [
    "date",
    "player_id",
    "name",
    "team_name",
    "home",
    "tims",
    "scored",
    "gpg",
    "hgpg",
    "live",
    "hgb",
    "logreg",
]


def daily_picks(sim, score_col):
    """Per date per tims group: the row with the highest score_col.

    Rows whose score is NaN (a player-side column genuinely missing, e.g. the
    opposing stats of a team-debut row) cannot be ranked; a group whose every
    member is NaN produces no pick.
    """
    picks = []
    for _, day in sim.groupby("date", sort=True):
        for tims in (1, 2, 3):
            members = day[day["tims"] == tims]
            finite = members[members[score_col].notna()]
            if finite.empty:
                continue
            picks.append(finite.loc[finite[score_col].idxmax()])
    return pd.DataFrame(picks)


def score_picks(picks, tag):
    hits = int((picks["scored"] == 1).sum())
    total = len(picks)
    per_day = picks.groupby("date")["scored"].sum()
    return {
        "method": tag,
        "total": total,
        "hits": hits,
        "acc": 100 * hits / total if total else np.nan,
        "hits_day": per_day.mean() if len(per_day) else np.nan,
        "days3": int((per_day == 3).sum()),
        "days0": int((per_day == 0).sum()),
        "days": len(per_day),
    }


def live_score(frame, train_frame):
    """Min-max normalisation of the hand-tuned weights, like the live scorer.

    Extrema come from the training rows only; pass the training frame, not a
    mask onto ``frame`` - a mask applied to the test frame selects nothing and
    silently degrades every score to 0.0.
    """
    score = pd.Series(0.0, index=frame.index)
    for col, weight in LIVE_WEIGHTS.items():
        lo, hi = train_frame[col].min(), train_frame[col].max()
        if hi > lo:
            score += weight * (frame[col] - lo) / (hi - lo)
    return score


def fold_blocks(dates, splits_count, seed):
    """Shuffled, contiguous date blocks - one block per fold's test side."""
    dates = np.array(sorted(dates))
    detector = np.random.default_rng(seed)
    detector.shuffle(dates)
    return np.array_split(dates, splits_count)


def run_folds(frame, args, features=DEFAULT_FEATURES):
    """Train + simulate each fold; collect per-method pick tables and stats.

    ``args`` needs: split, splits, seed, train_subset, model, lgbm_config,
    ranker, and optionally test_start / min_season (seasons split)."""
    challenge = frame["tims"].isin([1, 2, 3]) & frame["scored"].notna()

    if args.split == "seasons":
        test_start = getattr(args, "test_start", TEST_START)
        blocks = [frame.loc[frame["date"] >= test_start, "date"].unique()]
    else:
        challenge_dates = frame.loc[challenge, "date"].unique()
        blocks = fold_blocks(challenge_dates, args.splits, args.seed)

    stats = []
    point_name = args.model
    if point_name == "ensemble":
        method_order = ["gpg", "hgpg", "live", "hgb", "logreg", "lgbm", "ensemble"]
    else:
        method_order = ["gpg", "hgpg", "live", point_name, "logreg"]
    if args.ranker != "none":
        method_order.append("ranker")
    method_order.append("random")
    pooled = {method: [] for method in method_order}
    out_rows = []
    aucs = []

    def fit_predict(name, train, test):
        member = fit_member(name, train, features, lgbm_config=args.lgbm_config)
        return member.predict(test)

    for number, block_dates in enumerate(blocks, start=1):
        test_dates = pd.Index(block_dates)
        test_all = frame[frame["date"].isin(test_dates)]
        # Sim rows: challenge rows on the held-out dates.
        test = test_all[test_all["tims"].isin([1, 2, 3]) & test_all["scored"].notna()].copy()
        if args.split == "kfold":
            train_all = frame[~frame["date"].isin(test_dates) & frame["scored"].notna()]
        else:
            train_all = frame[(frame["date"] < getattr(args, "test_start", TEST_START)) & frame["scored"].notna()]
            if getattr(args, "min_season", None) is not None:
                season_start = pd.to_numeric(train_all["season"].astype(str).str[:4], errors="coerce")
                train_all = train_all[season_start >= args.min_season]
        train = train_all[train_all["tims"].isin([1, 2, 3])] if args.train_subset == "challenge" else train_all

        sim = test.copy()
        for tag, col in (("gpg", "gpg"), ("hgpg", "hgpg")):
            baseline = test[col].astype(float).fillna(-np.inf)
            sim[tag] = baseline
            pooled[tag].append(daily_picks(sim, tag))

        rng = np.random.default_rng(1000 + number)
        sim["random"] = rng.random(len(sim))
        pooled["random"].append(daily_picks(sim, "random"))

        sim["live"] = live_score(test, train)
        pooled["live"].append(daily_picks(sim, "live"))

        if point_name == "ensemble":
            for name in ENSEMBLE_MEMBERS:
                sim[name] = fit_predict(name, train, test).fillna(0).values
            sim["ensemble"] = ensemble_rank(sim)
            for method in ("hgb", "logreg", "lgbm", "ensemble"):
                pooled[method].append(daily_picks(sim, method))
            aucs.append(roc_auc_score(test["scored"].astype(int), sim["ensemble"]))
        else:
            prob_point = fit_predict(point_name, train, test)
            sim[point_name] = prob_point.fillna(0).values
            pooled[point_name].append(daily_picks(sim, point_name))
            aucs.append(roc_auc_score(test["scored"].astype(int), prob_point))

            sim["logreg"] = fit_predict("logreg", train, test).fillna(0).values
            pooled["logreg"].append(daily_picks(sim, "logreg"))

        if args.ranker != "none":
            sim["ranker"] = fit_predict("ranker", train, test).fillna(0).values
            pooled["ranker"].append(daily_picks(sim, "ranker"))

        for method, picks in pooled.items():
            stats.append({"fold": number, "method": method, **score_picks(picks[-1], method)})
        if point_name == "ensemble":
            out_cols = [col for col in PICK_FILE_COLUMNS if col != "hgb"] + ["hgb", "lgbm", "ensemble"]
        else:
            out_cols = [point_name if col == "hgb" else col for col in PICK_FILE_COLUMNS]
        out_cols += (["ranker"] if args.ranker != "none" else []) + ["random"]
        out_rows.append(sim[out_cols].assign(fold=number))
        print(f"  fold {number}: {len(sim):,} sim rows across {test['date'].nunique()} dates", flush=True)

    return stats, pooled, pd.concat(out_rows, ignore_index=True), aucs


def report(stats, pooled, aucs, cover, args, out_rows=None):
    tag = f"{args.split} (k={args.splits})" if args.split == "kfold" else args.split
    print("\n=== join coverage ===")
    for key, value in cover.items():
        print(f"  {key}: {value}")

    print(f"\n=== {tag} | mean held-out AUC: {np.mean(aucs):.4f} +- {np.std(aucs):.4f} ===")

    per_fold = pd.DataFrame(stats).pivot(index="fold", columns="method", values="acc")
    methods = list(pooled.keys())
    per_fold = per_fold[methods]
    print("\nper-fold pick accuracy (%):")
    print(per_fold.round(1).to_string())

    pooled_picks = {method: pd.concat(parts, ignore_index=True) for method, parts in pooled.items()}
    summary_rows = []
    for method in methods:
        picks = pooled_picks[method]
        row = score_picks(picks, method)
        row["acc_std"] = per_fold[method].std()
        row["acc_mean"] = per_fold[method].mean()
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows).set_index("method")
    cols = ["acc_mean", "acc_std", "acc", "hits", "total", "hits_day", "days3", "days0", "days"]
    print("\npooled out-of-fold picks (acc_mean +/- acc_std over folds; pooled = all folds):")
    print(summary[cols].round(3).to_string())

    print("\nper-group (pooled picks, hit-%):")
    for method in methods:
        picks = pooled_picks[method]
        groups = picks.groupby("tims")["scored"].agg(["count", "sum"])
        g_txt = " ".join(f"g{int(tims)}={100 * row['sum'] / row['count']:.1f}" for tims, row in groups.iterrows())
        years = picks.assign(year=picks["date"].str[:4]).groupby("year")["scored"].agg(["count", "sum"])
        y_txt = " ".join(f"{year}={100 * row['sum'] / row['count']:.1f}" for year, row in years.iterrows())
        print(f"  {method:7s} {g_txt} | {y_txt}")

    if out_rows is not None:
        args.model_file.parent.mkdir(parents=True, exist_ok=True)
        out_rows.to_csv(args.model_file, index=False)
        print(f"\nsaved {len(out_rows):,} out-of-fold rows to {args.model_file}")

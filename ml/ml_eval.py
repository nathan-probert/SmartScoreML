"""Evaluation: the daily pick sim, baselines, fold splits and the report.

The metric that counts: per game date, one pick per tims group (1/2/3), the
argmax of a method's score; a pick is a hit iff that player scored. Baselines
are scored the same way: straight gpg, straight hgpg, the old hand-tuned
weights (``live``) and a random pick.

Two pick rules are scored for the ensemble:

  * ``ensemble`` - argmax of the mean within-group rank percentile (the
    research rule the MODEL_NOTES numbers use)
  * ``deployed`` - the rule the site actually applies (``deployed_picks``):
    argmax of the mean member probability, skipping injured players. This is
    the number that predicts what the site will do.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from ml_features import DEFAULT_FEATURES, FeatureSet
from ml_models import ENSEMBLE_MEMBERS, ensemble_rank, fit_member, mean_probability

CHALLENGE_GROUPS = (1, 2, 3)

# Evaluation splits. walkforward is the headline: each test season is scored
# by a model trained only on earlier seasons, the way the deployed model runs.
SPLITS = ("walkforward", "kfold", "seasons")
WALKFORWARD_SEASONS = 3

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


def deployed_picks(sim, score_col="prob"):
    """THE live pick rule, shared with run_daily_picks.site_top_picks.

    SmartScore-UI's Top Picks panel sorts the slate by ``stat`` (the
    published probability) and takes each tims group's first non-INJURIED
    row, falling back to the group's top row when everyone is injured. Rows
    with a NaN score cannot be ranked; a group with no finite score yields no
    pick. ``injury_status`` is optional (history rows do not carry it).
    """
    picks = []
    for _, day in sim.groupby("date", sort=True):
        for tims in CHALLENGE_GROUPS:
            members = day[day["tims"] == tims]
            if members.empty:
                continue
            if "injury_status" in members:
                healthy = members[members["injury_status"].fillna("").astype(str).str.upper() != "INJURIED"]
                pool = healthy if not healthy.empty else members
            else:
                pool = members
            pool = pool[pool[score_col].notna()]
            if pool.empty:
                continue
            picks.append(pool.loc[pool[score_col].idxmax()])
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


def fold_plan(frame, args):
    """[(label, train_rows, test_dates)] for the chosen split.

    walkforward - one fold per test season (``args.test_seasons``, default
                  the last WALKFORWARD_SEASONS seasons with challenge
                  picks); each trains on every scored row dated before that
                  season's first game, so nothing from the test season or
                  later is ever seen.
    kfold       - shuffled date blocks; trains on the other blocks, which
                  includes LATER dates. Kept for comparing with MODEL_NOTES.
    seasons     - one fold: train before ``test_start``, test from it on.

    ``min_season`` (walkforward / seasons) drops training seasons that start
    before that year. ``train_subset=challenge`` keeps only tims-group rows.
    """
    scored = frame["scored"].notna()
    challenge = frame["tims"].isin(CHALLENGE_GROUPS) & scored
    season = frame["season"].astype(str)
    plan = []
    if args.split == "walkforward":
        seasons = sorted(season[challenge].unique())
        wanted = getattr(args, "test_seasons", None) or seasons[-WALKFORWARD_SEASONS:]
        if list(wanted) == ["all"]:
            wanted = seasons
        for label in wanted:
            in_season = season == str(label)
            test_dates = frame.loc[challenge & in_season, "date"].unique()
            if not len(test_dates):
                raise ValueError(f"walkforward: no challenge dates in season {label}")
            start = frame.loc[in_season, "date"].min()
            plan.append((str(label), frame[scored & (frame["date"] < start)], test_dates))
    elif args.split == "kfold":
        blocks = fold_blocks(frame.loc[challenge, "date"].unique(), args.splits, args.seed)
        for number, block in enumerate(blocks, start=1):
            plan.append((str(number), frame[scored & ~frame["date"].isin(block)], block))
    elif args.split == "seasons":
        test_start = getattr(args, "test_start", None) or TEST_START
        test_dates = frame.loc[frame["date"] >= test_start, "date"].unique()
        plan.append(("1", frame[scored & (frame["date"] < test_start)], test_dates))
    else:
        raise ValueError(f"unknown split: {args.split}")

    min_season = getattr(args, "min_season", None)
    out = []
    for label, train_rows, test_dates in plan:
        keep = pd.Series(True, index=train_rows.index)
        if min_season is not None and args.split != "kfold":
            start_year = pd.to_numeric(train_rows["season"].astype(str).str[:4], errors="coerce")
            keep &= start_year >= min_season
        if args.train_subset == "challenge":
            keep &= train_rows["tims"].isin(CHALLENGE_GROUPS)
        out.append((label, train_rows[keep], pd.Index(test_dates)))
    return out


def usable_features(features, train, label=""):
    """``features`` minus numeric columns with no value in ``train``.

    A column that is entirely missing in a fold's training rows (a feature
    whose data only starts in a later season) carries no information there,
    and HistGradientBoosting cannot even bin it. It is left out of that
    fold's models, loudly, so the gap is visible; every arm of a comparison
    drops the same columns."""
    empty = [col for col in features.numeric if col in train and train[col].notna().sum() == 0]
    if not empty:
        return features
    print(f"  fold {label}: WARNING no training values for {empty}; left out of this fold", flush=True)
    return FeatureSet(tuple(c for c in features.numeric if c not in empty), features.categorical)


def run_folds(frame, args, features=DEFAULT_FEATURES):
    """Train + simulate each fold; collect per-method pick tables and stats.

    ``args`` needs: split, train_subset, model, lgbm_config, ranker; plus
    splits/seed (kfold), test_seasons (walkforward, optional), test_start
    (seasons) and min_season (optional). See fold_plan."""
    stats = []
    point_name = args.model
    if point_name == "ensemble":
        method_order = ["gpg", "hgpg", "live", "hgb", "logreg", "lgbm", "ensemble", "deployed"]
    else:
        method_order = ["gpg", "hgpg", "live", point_name, "logreg"]
    if args.ranker != "none":
        method_order.append("ranker")
    method_order.append("random")
    pooled = {method: [] for method in method_order}
    out_rows = []
    aucs = []

    fold_features = features

    def fit_predict(name, train, test):
        member = fit_member(name, train, fold_features, lgbm_config=args.lgbm_config)
        return member.predict(test)

    for number, (label, train, test_dates) in enumerate(fold_plan(frame, args), start=1):
        fold_features = usable_features(features, train, label)
        test_all = frame[frame["date"].isin(test_dates)]
        # Sim rows: challenge rows on the held-out dates.
        test = test_all[test_all["tims"].isin(CHALLENGE_GROUPS) & test_all["scored"].notna()].copy()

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
            sim["deployed"] = mean_probability(sim)
            pooled["deployed"].append(deployed_picks(sim, "deployed"))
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
            stats.append({"fold": label, "method": method, **score_picks(picks[-1], method)})
        if point_name == "ensemble":
            out_cols = [col for col in PICK_FILE_COLUMNS if col != "hgb"] + ["hgb", "lgbm", "ensemble", "deployed"]
        else:
            out_cols = [point_name if col == "hgb" else col for col in PICK_FILE_COLUMNS]
        out_cols += (["ranker"] if args.ranker != "none" else []) + ["random"]
        out_rows.append(sim[out_cols].assign(fold=label))
        print(
            f"  fold {label}: trained on {len(train):,} rows through {train['date'].max()}; "
            f"{len(sim):,} sim rows across {test['date'].nunique()} dates",
            flush=True,
        )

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

    if out_rows is not None and getattr(args, "model_file", None):
        args.model_file.parent.mkdir(parents=True, exist_ok=True)
        out_rows.to_csv(args.model_file, index=False)
        print(f"\nsaved {len(out_rows):,} out-of-fold rows to {args.model_file}")
    return summary, per_fold


def mcnemar(picks_a, picks_b):
    """Paired comparison of two pick tables on the same (date, tims) slots:
    (a_only hits, b_only hits, exact two-sided p) - the MODEL_NOTES test."""
    from scipy.stats import binomtest  # noqa: PLC0415

    keys = ["date", "tims"]
    paired = picks_a[[*keys, "scored"]].merge(picks_b[[*keys, "scored"]], on=keys, suffixes=("_a", "_b"))
    a_only = int(((paired["scored_a"] == 1) & (paired["scored_b"] != 1)).sum())
    b_only = int(((paired["scored_b"] == 1) & (paired["scored_a"] != 1)).sum())
    n = a_only + b_only
    p_value = binomtest(a_only, n, 0.5).pvalue if n else 1.0
    return a_only, b_only, float(p_value)


# ---------------------------------------------------------------------------
# Confidence for the deciding metric, plus supporting metrics. The goal is
# the #1 pick per tims group (pick_acc), and that stays the deciding number.
# On ~1,500 picks its standard error is ~1.2 points and a paired difference
# between two models is still ~1 point, so every comparison carries a paired
# bootstrap interval and P(better). The supporting metrics score every
# challenge row; they are less noisy but can reward a better ranking lower
# down the group that never changes the #1 pick:
#
#   group_auc - mean over (date, tims) groups of the within-group AUC: the
#               chance a scorer in the group is ranked above a non-scorer.
#               Rank-only, so it applies to baselines (hgpg) and models alike.
#   top3      - hit rate of each group's top three by score (3x the picks).
#   logloss   - mean log loss over challenge rows, probability columns only.
#
# paired_bootstrap resamples whole dates (one slate's groups stay together)
# and reports the A-minus-B difference, a 95% interval and P(better) for
# each metric.
# ---------------------------------------------------------------------------

PROBABILITY_METHODS = ("hgb", "logreg", "lgbm", "deployed", "extratrees")
BOOTSTRAP_SAMPLES = 2000


def _group_row(scores, scored):
    """One (date, tims) group's contribution: auc (NaN without both a scorer
    and a non-scorer), pick hit (first max, the daily_picks rule) and top-3 hits."""
    scores = np.where(np.isnan(scores), -np.inf, scores)
    n_pos = int(scored.sum())
    n_neg = len(scored) - n_pos
    if n_pos and n_neg:
        ranks = pd.Series(scores).rank(method="average").to_numpy()
        auc = (ranks[scored == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    else:
        auc = np.nan
    order = np.argsort(-scores, kind="stable")
    top = order[:3]
    return auc, int(scored[order[0]]), int(scored[top].sum()), len(top)


def date_table(rows, col):
    """Per-date sums of every low-noise metric for one score column.

    Columns: auc_sum / auc_n (groups with an AUC), picks / hits, top3 /
    top3_hits, ll_sum / ll_n (log loss, only when ``col`` is a probability).
    Summing per date lets paired_bootstrap resample dates cheaply."""
    rows = rows[rows["tims"].isin(CHALLENGE_GROUPS) & rows["scored"].notna()]
    is_prob = col in PROBABILITY_METHODS
    out = []
    for date, day in rows.groupby("date", sort=True):
        rec = {"date": date, "auc_sum": 0.0, "auc_n": 0, "picks": 0, "hits": 0, "top3": 0, "top3_hits": 0}
        for _, group in day.groupby("tims"):
            scores = group[col].astype(float).to_numpy()
            scored = group["scored"].astype(int).to_numpy()
            if np.isnan(scores).all():
                continue
            auc, hit, top_hits, top_n = _group_row(scores, scored)
            if not np.isnan(auc):
                rec["auc_sum"] += auc
                rec["auc_n"] += 1
            rec["picks"] += 1
            rec["hits"] += hit
            rec["top3"] += top_n
            rec["top3_hits"] += top_hits
        if is_prob:
            prob = day[col].astype(float).clip(1e-6, 1 - 1e-6)
            y = day["scored"].astype(int)
            ok = prob.notna()
            rec["ll_sum"] = float(-(y[ok] * np.log(prob[ok]) + (1 - y[ok]) * np.log(1 - prob[ok])).sum())
            rec["ll_n"] = int(ok.sum())
        out.append(rec)
    return pd.DataFrame(out).set_index("date")


def _metrics_from(table):
    totals = table.sum()
    metrics = {
        "pick_acc": 100 * totals["hits"] / totals["picks"] if totals["picks"] else np.nan,
        "group_auc": totals["auc_sum"] / totals["auc_n"] if totals["auc_n"] else np.nan,
        "top3_acc": 100 * totals["top3_hits"] / totals["top3"] if totals["top3"] else np.nan,
    }
    if "ll_sum" in table and totals.get("ll_n", 0):
        metrics["logloss"] = totals["ll_sum"] / totals["ll_n"]
    return metrics


def rank_metrics(rows, methods):
    """{method: {group_auc, pick_acc, top3_acc[, logloss]}} on the same rows."""
    return {method: _metrics_from(date_table(rows, method)) for method in methods if method in rows}


def paired_bootstrap(table_a, table_b, samples=BOOTSTRAP_SAMPLES, seed=0):
    """A minus B for each shared metric, resampling dates both tables share.

    Returns {metric: {"diff", "lo", "hi", "p_better"}}: the 95% percentile
    interval and the share of resamples where A beats B (higher is better
    for every metric except logloss, where lower is). pick_acc - the #1 pick
    per group - is the deciding metric; the rest are supporting evidence."""
    dates = table_a.index.intersection(table_b.index)
    if not len(dates):
        raise ValueError("paired_bootstrap: the two tables share no dates")
    a = table_a.loc[dates]
    b = table_b.loc[dates]
    ma, mb = _metrics_from(a), _metrics_from(b)
    base = {k: float(ma[k] - mb[k]) for k in ma if k in mb}
    rng = np.random.default_rng(seed)
    a_vals = a.to_numpy(dtype=float)
    b_vals = b.reindex(columns=a.columns).to_numpy(dtype=float)
    cols = list(a.columns)
    draws = {k: [] for k in base}
    for _ in range(samples):
        idx = rng.integers(0, len(dates), len(dates))
        sa = pd.Series(a_vals[idx].sum(axis=0), index=cols)
        sb = pd.Series(b_vals[idx].sum(axis=0), index=cols)
        ma, mb = _metrics_from(sa.to_frame().T), _metrics_from(sb.to_frame().T)
        for k, values in draws.items():
            values.append(ma[k] - mb[k])
    return {
        k: {
            "diff": base[k],
            "lo": float(np.percentile(v, 2.5)),
            "hi": float(np.percentile(v, 97.5)),
            "p_better": float(np.mean(np.array(v) < 0) if k == "logloss" else np.mean(np.array(v) > 0)),
        }
        for k, v in draws.items()
    }


def report_rank_metrics(out_rows, methods, baseline="hgpg", samples=BOOTSTRAP_SAMPLES):
    """Print the low-noise table and every method vs ``baseline``; returns
    (metrics, comparisons) for the run log."""
    metrics = rank_metrics(out_rows, methods)
    print("\npick_acc (#1 per group, deciding) and supporting metrics (group_auc = mean within-group AUC):")
    print(pd.DataFrame(metrics).T.round(4).to_string())
    comparisons = {}
    if baseline in out_rows:
        base_table = date_table(out_rows, baseline)
        print(f"\npaired date bootstrap vs {baseline} (diff [95% interval], {samples} samples):")
        for method in methods:
            if method == baseline or method not in out_rows:
                continue
            result = paired_bootstrap(date_table(out_rows, method), base_table, samples=samples)
            comparisons[method] = result
            txt = "  ".join(
                f"{k} {v['diff']:+.4f} [{v['lo']:+.4f}, {v['hi']:+.4f}] P(better)={v['p_better']:.2f}"
                for k, v in result.items()
            )
            print(f"  {method:9s} {txt}")
    return metrics, comparisons

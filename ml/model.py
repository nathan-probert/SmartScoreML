"""Train and score a goal-probability model on the backtracked archive.

GOAL

``Player-Snapshots-backtrack-{ENV}`` reconstructs season-to-date player stats
from NHL game logs; ``Team-Stats-backtrack-{ENV}`` and
``Goalie-Snapshots-backtrack-{ENV}`` hold the team and opponent-goalie rates at
their honest grains. This script joins all three into one row per player per
game, fits a model of ``scored``, and evaluates it the only way that matters:
per game date, one pick from each of the three tims challenge groups, counted
by whether the picks scored.

THE JOIN

  * player -> club: `(date, player_id)` against ``player_games`` in the raw
    store (data/raw_nhl.sqlite). The Supabase name column cannot do this: both
    New York clubs publish "New York", which leaves 3.4% of rows ambiguous when
    they share a date. The raw store is the audit trail the migrations designate
    for exactly this - it is the one place the club per player per game exists;
    every feature itself still comes from the Supabase tables.
  * player -> team rates: (date, team_abbrev) against
    ``Team-Stats-backtrack-{ENV}`` for the club's own tgpg / otga / otshga.
  * player -> opposing goalie: (date, opponent_abbrev) against
    ``Goalie-Snapshots-backtrack-{ENV}``, keeping the goalie the box score
    says actually started (the ledger's goalie_starts). Training and every
    backtest use the actual starter and the actual lineups; only the
    deployed daily run scores the projected ones.

LEAKAGE POLICY

Every feature column is a pre-game value by construction (the reconstruction
cut-offs are strictly before the row's game), and the daily pick sim only
consumes the pre-game tims group membership. Three split modes:

  * walkforward - the default and the headline. One fold per test season
                 (``--test-seasons``, default the last three with challenge
                 picks); each trains only on rows dated before that season
                 starts, exactly how a deployed model meets new games.
  * kfold      - the MODEL_NOTES protocol. Dates are shuffled and cut into ``--splits``
                 blocks; each fold trains on the other blocks and simulates
                 picks on its held-out dates. Blocking by date (not by row)
                 keeps one slate's team / opponent / goalie context on the same
                 side of the split, so a fold's headline reads like real
                 deployment on unseen days. The report gives per-fold accuracy,
                 the fold spread, and pooled out-of-fold hits. Training folds
                 include LATER dates than the test block, so season-level
                 drift leaks forward; compare against walkforward.
  * seasons    - the deployment-shaped backtest: train everything before
                 TEST_START, test 2024-25 and 2025-26 only.

Either way the live-weights baseline normalises with train-fold extrema only.
Test categorical values unseen in a fold's training rows become NaN, which
HistGradientBoosting treats natively and the logistic pipeline imputes.

THE DAILY SIM

For every held-out date, keep rows whose ``tims`` is 1, 2 or 3, sort each group
by the metric being evaluated and pick the top one; the pick is a hit iff
``scored`` is 1. Baselines evaluated the same way:

  * gpg   - the straight GPG pick: highest season-to-date rate per group.
  * hgpg  - straight historic rate, same rule.
  * live  - the deployed hand-tuned weights (calculate_accuracy.py),
    min-max normalised with the fold's training extrema.
  * random- one uniformly random member per group (a floor).

The ensemble is scored under two pick rules: ``ensemble`` (mean rank
percentile, the MODEL_NOTES rule) and ``deployed`` (mean member probability,
skipping injured players - the rule the site's Top Picks panel applies, via
the same ml_eval.deployed_picks function run_daily_picks calls).

CODE LAYOUT

This file is the backtest command line only. The stages live in:

  * ml_data.py     - loading the history tables and the raw store (cached CSVs)
  * ml_features.py - build_frame, the derived features, FeatureSet, encoding
  * ml_models.py   - hyperparameters, fit_member -> FittedMember, the ensemble
  * ml_eval.py     - daily pick sim, baselines, fold splits, report

USAGE

    uv run python ml/model.py --env prod \
        [--refresh] [--split walkforward|kfold|seasons] [--test-seasons 20242025,20252026|all] \
        [--splits 5] [--test-start DATE] [--min-season YEAR] \
        [--train-subset challenge|all] [--model ensemble|hgb|lgbm|extratrees] [--lgbm-config a|b|c]
        [--lineup none|actual] [--extra pp_toi,linemates,vacated] [--rank-mode group|day|fabricated]
        [--seed N]
        [--ranker none|lambdarank] [--model-file PATH]

Defaults: walkforward over the last three challenge seasons, train-subset all.

``--model-file PATH`` saves the pooled out-of-fold rows with every method's
score appended. Requires SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY in the
environment (from .env via config.py). The three tables are ~476k rows total;
downloads are cached as CSVs under data/ml/ so repeat runs never touch the
network.
"""

import argparse
from pathlib import Path

import ml_data
import ml_eval
import ml_runs
from ml_config import ENV
from ml_features import FRAME_SOURCES, LINEUP_MODES, RANK_MODES, FeatureSet, feature_set, training_frame
from ml_models import LGBM_CONFIGS

EXTRA_BLOCKS = ("pp_toi", "linemates", "vacated")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--refresh", action="store_true", help="re-download the cached table CSVs")
    parser.add_argument(
        "--env",
        default=(ENV or "prod"),
        help="environment suffix of the backtrack tables (dev or prod)",
    )
    parser.add_argument(
        "--split",
        choices=ml_eval.SPLITS,
        default="walkforward",
        help="walkforward (default: each test season trained only on earlier seasons), kfold (shuffled date "
        "blocks, the MODEL_NOTES protocol) or seasons (one train/test cut at --test-start)",
    )
    parser.add_argument(
        "--test-seasons",
        type=lambda value: [part.strip() for part in value.split(",") if part.strip()],
        default=None,
        help="walkforward: comma-separated season ids to score, e.g. 20232024,20242025, or 'all' for every "
        f"season with challenge picks (default: the last {ml_eval.WALKFORWARD_SEASONS})",
    )
    parser.add_argument("--splits", type=int, default=5, help="number of k-fold blocks (kfold mode)")
    parser.add_argument(
        "--test-start",
        default=ml_eval.TEST_START,
        help="seasons split: first held-out date (default 2024-08-01).",
    )
    parser.add_argument(
        "--min-season",
        type=int,
        default=None,
        help="walkforward/seasons split: drop training seasons starting before this year.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="date-shuffle seed for kfold (default 42; V3d and earlier used 0)",
    )
    parser.add_argument(
        "--train-subset",
        choices=["challenge", "all"],
        default="all",
        help="train on every scored row ('all', default - stronger under CV) or only tims-group rows "
        "('challenge', distribution-matched but weaker)",
    )
    parser.add_argument(
        "--model",
        choices=["ensemble", "hgb", "lgbm", "extratrees"],
        default="ensemble",
        help="rank ensemble hgb+logreg+lgbm (default), or a single pointwise model.",
    )
    parser.add_argument(
        "--lgbm-config",
        choices=list(LGBM_CONFIGS),
        default="a",
        help="LightGBM config when --model lgbm: a=400/0.03/31 (default), b=600/0.02/15/reg5, c=800/0.02/63.",
    )
    parser.add_argument(
        "--lineup",
        choices=list(LINEUP_MODES),
        default="none",
        help="lineup block: none (default) or actual (lineup_unit / pp_unit, the actual lineups in training and test).",
    )
    parser.add_argument(
        "--ledger",
        type=Path,
        default=None,
        help="an already-materialized ledger SQLite file (default: pull the ledger from Storage)",
    )
    parser.add_argument(
        "--ranker",
        choices=["none", "lambdarank"],
        default="none",
        help="add a within-(date,tims)-group ranking model. 'lambdarank' uses LightGBM's "
        "LGBMRanker when installed, else pairwise logistic on positive/negative pairs.",
    )
    parser.add_argument(
        "--source",
        choices=FRAME_SOURCES,
        default="supabase",
        help="supabase (default): the ledger, the same rows the nightly publisher reads; "
        "sqlite: the raw NHL store's player_games for clubs and the shot block (research only).",
    )
    parser.add_argument(
        "--rank-mode",
        choices=list(RANK_MODES),
        default="day",
        help="within-day rank features: day (default, adopted 2026-12-17: within everyone playing that day), "
        "group (within the real tims group, none before 2021-12) or fabricated (real groups, or Tims-like "
        "groups on days without).",
    )
    parser.add_argument(
        "--extra",
        type=lambda value: [part.strip() for part in value.split(",") if part.strip()],
        default=[],
        help="comma-separated research feature blocks on top of the feature set: pp_toi (power-play / "
        "even-strength ice time from the raw store's shift charts, ml_pp_features; needs make backtrack-load), "
        "linemates and vacated (actual-lineup blocks, ml_lineup_features).",
    )
    parser.add_argument("--model-file", type=Path, help="also save pooled out-of-fold rows with predictions here")
    parser.add_argument("--note", default="", help="a short note for the run index (data/runs/index.csv)")
    parser.add_argument("--push-run", action="store_true", help="also upload the run folder to Storage ml/runs/")
    args = parser.parse_args()

    features = feature_set(args.lineup)

    if args.source == "supabase":
        ml_data.use_ledger(args.ledger)
    players, teams, goalies = ml_data.load_frames(args.env, refresh=args.refresh)
    frame = training_frame(
        players, teams, goalies, source=args.source, starters=ml_data.load_starters(), rank_mode=args.rank_mode
    )
    unknown = sorted(set(args.extra) - set(EXTRA_BLOCKS) - {"none"})
    if unknown:
        parser.error(f"unknown --extra block(s): {unknown}; choose from {list(EXTRA_BLOCKS)}")
    if "pp_toi" in args.extra:
        import ml_pp_features  # noqa: PLC0415  (research block, reads the raw store)

        frame = ml_pp_features.add_pp_features(frame)
        features = FeatureSet(features.numeric + tuple(ml_pp_features.PP_FEATURES), features.categorical)
    lineup_blocks = [block for block in args.extra if block in ("linemates", "vacated")]
    if lineup_blocks:
        import ml_lineup_features  # noqa: PLC0415  (research blocks on the actual lineups)

        frame = ml_lineup_features.add_lineup_features(frame, lineup_blocks)
        added = (ml_lineup_features.LINEMATE_FEATURES if "linemates" in lineup_blocks else []) + (
            ml_lineup_features.VACATED_FEATURES if "vacated" in lineup_blocks else []
        )
        features = FeatureSet(features.numeric + tuple(added), features.categorical)

    cover = {
        "date range": f"{frame['date'].min()} .. {frame['date'].max()}",
        "player rows": f"{len(frame):,}",
        "rows with team stats": f"{frame['tgpg'].notna().sum():,}",
        "rows with opp goalie": f"{frame['opp_gaa'].notna().sum():,}",
        "rows with hgpg": f"{frame['hgpg'].notna().sum():,}",
        "rows with rank features": f"{frame['rank_gpg'].notna().sum():,}",
        "rows with clubs joined": f"{frame['club'].notna().sum():,}",
        "rows with shot features": f"{frame['sd_shots_pg'].notna().sum():,}",
        "rows in tims groups": f"{(frame['tims'].isin([1, 2, 3])).sum():,}",
    }

    stats, pooled, out_rows, aucs = ml_eval.run_folds(frame, args, features)
    summary, per_fold = ml_eval.report(stats, pooled, aucs, cover, args, out_rows)
    rank_metrics, vs_hgpg = ml_eval.report_rank_metrics(out_rows, list(pooled.keys()))
    print("\npicks hit = the chosen player scored in that game; 3 picks per date (one per tims group).")

    # Every backtest is saved (data/runs/), so results never have to be
    # copied into MODEL_NOTES by hand to survive.
    headline = "deployed" if "deployed" in summary.index else args.model
    folder = ml_runs.record_run(
        "backtest",
        {**vars(args), "features": features.all, "coverage": cover},
        {
            **ml_runs.summary_metrics(summary, per_fold),
            "mean_auc": float(sum(aucs) / len(aucs)) if aucs else None,
            "rank_metrics": rank_metrics,
            "vs_hgpg": vs_hgpg,
        },
        picks=out_rows,
        headline=(headline, summary.loc[headline, "acc"]),
        note=args.note,
    )
    if args.push_run:
        ml_runs.push(folder)


if __name__ == "__main__":
    main()

"""Compare two saved backtests on the low-noise metrics, paired by date.

A feature is judged by running the backtest twice (without and with it) and
comparing the two run folders' out-of-fold rows:

    uv run python ml/compare_runs.py data/runs/<candidate> data/runs/<base> \
        [--method deployed] [--base-method deployed] [--samples 2000]

Prints pick_acc (the #1 pick per tims group, the deciding metric) and the
supporting group_auc / top3_acc (and logloss for probability columns) for
each run, then candidate-minus-base with a 95% interval and P(better) from a
paired bootstrap over the dates both runs scored. Only rows present in both
runs (same date, player, tims group) are compared, so a run whose frame
dropped or added players is still compared like for like.

Adoption rule (see the README): pick_acc goes up with P(better) >= 0.90.
The supporting metrics explain a result; they never adopt a feature on
their own.
"""

import argparse
import json
from pathlib import Path

import pandas as pd

import ml_eval

KEYS = ["date", "player_id", "tims"]
# A candidate is adopted when its #1-pick accuracy beats the base in at least
# this share of the paired bootstrap resamples.
ADOPT_P_BETTER = 0.90


def load_rows(run):
    path = Path(run)
    if path.is_dir():
        path = path / "picks.csv.gz"
    return pd.read_csv(path, dtype={"date": str})


def paired_rows(rows_a, col_a, rows_b, col_b):
    """One frame with both runs' scores on their shared (date, player, tims) rows."""
    a = rows_a[[*KEYS, "scored", col_a]].rename(columns={col_a: "score_a"})
    b = rows_b[[*KEYS, col_b]].rename(columns={col_b: "score_b"})
    return a.merge(b, on=KEYS, how="inner")


def compare(rows_a, rows_b, method="deployed", base_method=None, samples=ml_eval.BOOTSTRAP_SAMPLES, seed=0):
    base_method = base_method or method
    both = paired_rows(rows_a, method, rows_b, base_method)
    # date_table decides log loss by column name; keep the method names.
    table_a = ml_eval.date_table(both.rename(columns={"score_a": method}), method)
    if base_method == method:
        table_b = ml_eval.date_table(both.rename(columns={"score_b": method}).drop(columns="score_a"), method)
    else:
        table_b = ml_eval.date_table(both.rename(columns={"score_b": base_method}), base_method)
    return {
        "rows": len(both),
        "dates": both["date"].nunique(),
        "candidate": ml_eval._metrics_from(table_a),
        "base": ml_eval._metrics_from(table_b),
        "diff": ml_eval.paired_bootstrap(table_a, table_b, samples=samples, seed=seed),
        "adopt_rule": f"pick_acc diff > 0 and P(better) >= {ADOPT_P_BETTER}",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("candidate", help="run folder (or picks.csv.gz) with the new feature")
    parser.add_argument("base", help="run folder (or picks.csv.gz) to compare against")
    parser.add_argument("--method", default="deployed", help="score column in the candidate run (default deployed)")
    parser.add_argument("--base-method", default=None, help="score column in the base run (default: --method)")
    parser.add_argument("--samples", type=int, default=ml_eval.BOOTSTRAP_SAMPLES)
    parser.add_argument("--json", action="store_true", help="print the result as JSON")
    args = parser.parse_args()

    result = compare(load_rows(args.candidate), load_rows(args.base), args.method, args.base_method, args.samples)
    if args.json:
        print(json.dumps(result, indent=2, default=float))
        return
    print(f"{result['rows']:,} shared challenge rows over {result['dates']} dates")
    print(pd.DataFrame({"candidate": result["candidate"], "base": result["base"]}).round(4).to_string())
    print("\ncandidate - base (diff [95% interval], P(candidate better); logloss: lower is better):")
    for key, value in result["diff"].items():
        role = "deciding" if key == "pick_acc" else "supporting"
        print(
            f"  {key:9s} {value['diff']:+.4f} [{value['lo']:+.4f}, {value['hi']:+.4f}] "
            f"P(better)={value['p_better']:.2f}  ({role})"
        )
    pick = result["diff"]["pick_acc"]
    verdict = "ADOPT" if pick["diff"] > 0 and pick["p_better"] >= ADOPT_P_BETTER else "do not adopt"
    print(f"\nverdict on #1-pick accuracy: {verdict} (needs a gain with P(better) >= {ADOPT_P_BETTER:.2f})")


if __name__ == "__main__":
    main()

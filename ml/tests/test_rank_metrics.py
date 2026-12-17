"""The low-noise backtest metrics: within-group AUC, top-3, log loss and
the paired date bootstrap, plus the run-vs-run comparison."""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml"))

patch("supabase.create_client", return_value=MagicMock()).start()

import compare_runs  # noqa: E402
import ml_eval  # noqa: E402


def rows_from(groups):
    """groups: {(date, tims): [(score, scored), ...]} -> challenge rows."""
    out = []
    player = 0
    for (date, tims), members in groups.items():
        for score, scored in members:
            out.append({"date": date, "tims": tims, "player_id": player, "scored": scored, "m": score})
            player += 1
    return pd.DataFrame(out)


def test_group_auc_pick_and_top3_on_a_hand_worked_group():
    # Scores 4,3,2,1 with scorers at 3 and 1: pairs (3>2, 3<4, 1<4, 1<2) -> 1 of 4 ordered right.
    rows = rows_from({("2025-01-01", 1): [(4, 0), (3, 1), (2, 0), (1, 1)]})
    metrics = ml_eval.rank_metrics(rows, ["m"])["m"]
    assert metrics["group_auc"] == pytest.approx(0.25)
    assert metrics["pick_acc"] == 0.0
    assert metrics["top3_acc"] == pytest.approx(100 / 3)
    assert "logloss" not in metrics


def test_ties_count_half_and_nan_scores_rank_last():
    rows = rows_from({("2025-01-01", 1): [(1, 1), (1, 0), (np.nan, 0)]})
    assert ml_eval.rank_metrics(rows, ["m"])["m"]["group_auc"] == pytest.approx(0.75)


def test_groups_without_both_outcomes_have_no_auc_but_still_pick():
    rows = rows_from(
        {
            ("2025-01-01", 1): [(2, 1), (1, 1)],
            ("2025-01-01", 2): [(2, 1), (1, 0)],
        }
    )
    table = ml_eval.date_table(rows, "m")
    assert table.loc["2025-01-01", "auc_n"] == 1
    assert table.loc["2025-01-01", "picks"] == 2
    assert table.loc["2025-01-01", "hits"] == 2


def test_log_loss_only_for_probability_columns():
    rows = rows_from({("2025-01-01", 1): [(0.8, 1), (0.2, 0)]}).rename(columns={"m": "deployed"})
    metrics = ml_eval.rank_metrics(rows, ["deployed"])["deployed"]
    assert metrics["logloss"] == pytest.approx(-np.log(0.8))


def random_rows(seed, n_dates=60, signal=1.0):
    rng = np.random.default_rng(seed)
    out = []
    for d in range(n_dates):
        for tims in (1, 2, 3):
            for p in range(20):
                talent = rng.normal()
                scored = int(rng.random() < 1 / (1 + np.exp(-(talent - 1.5))))
                out.append(
                    {
                        "date": f"2025-{1 + d // 28:02d}-{1 + d % 28:02d}",
                        "tims": tims,
                        "player_id": d * 100 + tims * 20 + p,
                        "scored": scored,
                        "good": talent * signal + rng.normal() * 0.3,
                        "noise": rng.normal(),
                    }
                )
    return pd.DataFrame(out)


def test_paired_bootstrap_finds_a_real_gap_and_not_a_fake_one():
    rows = random_rows(0)
    good = ml_eval.date_table(rows, "good")
    noise = ml_eval.date_table(rows, "noise")
    gap = ml_eval.paired_bootstrap(good, noise, samples=300)
    assert gap["group_auc"]["lo"] > 0
    assert gap["pick_acc"]["p_better"] > 0.95
    same = ml_eval.paired_bootstrap(good, good, samples=50)
    assert same["pick_acc"] == {"diff": 0.0, "lo": 0.0, "hi": 0.0, "p_better": 0.0}


def test_paired_bootstrap_needs_shared_dates():
    rows = random_rows(1, n_dates=4)
    a = ml_eval.date_table(rows[rows["date"] < "2025-01-03"], "good")
    b = ml_eval.date_table(rows[rows["date"] >= "2025-01-03"], "good")
    with pytest.raises(ValueError, match="share no dates"):
        ml_eval.paired_bootstrap(a, b)


def test_report_rank_metrics_compares_each_method_with_hgpg(capsys):
    rows = random_rows(2).rename(columns={"noise": "hgpg"})
    metrics, comparisons = ml_eval.report_rank_metrics(rows, ["hgpg", "good"], samples=100)
    assert set(metrics) == {"hgpg", "good"}
    assert set(comparisons) == {"good"}
    assert comparisons["good"]["group_auc"]["diff"] > 0
    assert "paired date bootstrap vs hgpg" in capsys.readouterr().out


def test_compare_runs_pairs_only_shared_rows(tmp_path):
    rows = random_rows(3).rename(columns={"good": "deployed"})
    base = rows.assign(deployed=rows["noise"])
    # The candidate run lost one date's rows; comparison uses the shared ones.
    candidate = rows[rows["date"] != rows["date"].iloc[0]]
    (tmp_path / "a").mkdir()
    candidate.to_csv(tmp_path / "a" / "picks.csv.gz", index=False, compression="gzip")
    result = compare_runs.compare(compare_runs.load_rows(tmp_path / "a"), base, method="deployed", samples=100)
    assert result["dates"] == rows["date"].nunique() - 1
    assert result["rows"] == len(candidate)
    assert result["diff"]["group_auc"]["lo"] > 0
    assert result["diff"]["pick_acc"]["p_better"] >= compare_runs.ADOPT_P_BETTER
    assert result["diff"]["logloss"]["p_better"] > 0.5  # lower log loss counts as better
    assert "logloss" in result["diff"]


def test_walkforward_all_scores_every_challenge_season():
    frame = pd.DataFrame(
        {
            "date": ["2022-01-01", "2023-01-01", "2024-01-01", "2025-01-01"],
            "season": ["20212022", "20222023", "20232024", "20242025"],
            "tims": [1, 1, 1, 1],
            "scored": [1, 0, 1, 0],
        }
    )
    args = type("A", (), {"split": "walkforward", "test_seasons": ["all"], "train_subset": "all"})()
    plan = ml_eval.fold_plan(frame, args)
    assert [label for label, _, _ in plan] == ["20212022", "20222023", "20232024", "20242025"]


def test_usable_features_drops_columns_empty_in_training(capsys):
    from ml_features import FeatureSet  # noqa: PLC0415

    features = FeatureSet(("a", "b"), ("c",))
    train = pd.DataFrame({"a": [1.0, 2.0], "b": [np.nan, np.nan], "c": ["x", "y"]})
    kept = ml_eval.usable_features(features, train, "20212022")
    assert kept.numeric == ("a",) and kept.categorical == ("c",)
    assert "no training values for ['b']" in capsys.readouterr().out
    assert ml_eval.usable_features(features, train.assign(b=1.0)) is features

"""The training stack end to end on a small synthetic frame: encoding,
fit_member, the k-fold sim and the exported bundle the daily run reads."""

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml"))

patch("supabase.create_client", return_value=MagicMock()).start()

import ml_eval  # noqa: E402
import ml_features  # noqa: E402
import ml_models  # noqa: E402
import run_daily_picks  # noqa: E402
import train_export  # noqa: E402


def synthetic_frame(n_dates=24, per_date=50, seed=0):
    """Rows shaped like the training frame: every feature, a label that
    depends on gpg + hgpg, tims groups 0-3 and an F/D/missing position."""
    rng = np.random.default_rng(seed)
    rows = []
    for date in pd.date_range("2024-10-01", periods=n_dates).strftime("%Y-%m-%d"):
        for player in range(per_date):
            row = {col: rng.normal() for col in ml_features.NUMERIC_FEATURES}
            row.update(
                date=date,
                player_id=player,
                name=f"p{player}",
                team_name="X",
                home=float(player % 2),
                tims=int(rng.choice([0, 1, 2, 3])),
                lineup_position_group=rng.choice(["F", "D", None]),
                season="20242025",
            )
            row["scored"] = int(rng.random() < 1 / (1 + np.exp(-(row["gpg"] + row["hgpg"] - 1.5))))
            rows.append(row)
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def frame():
    return synthetic_frame()


def test_feature_set_modes_do_not_mutate_the_default():
    projected = ml_features.feature_set("projected")
    oracle = ml_features.feature_set("oracle")
    assert "proj_line_conf" in projected.numeric
    assert "lineup_unit" in oracle.categorical
    assert ml_features.DEFAULT_FEATURES.all == ml_features.DATASET_FEATURES
    with pytest.raises(ValueError, match="unknown lineup mode"):
        ml_features.feature_set("bogus")


def test_encode_maps_unseen_categories_to_nan_on_the_training_vocabulary(frame):
    vocab = ml_features.vocabulary(frame)
    assert vocab["lineup_position_group"] == ["D", "F"]
    test = frame.head(3).copy()
    test["lineup_position_group"] = ["F", "Z", None]
    x = ml_features.encode(test, vocab)
    assert list(x.columns) == ml_features.DATASET_FEATURES
    assert list(x["lineup_position_group"].cat.categories) == ["D", "F"]
    assert x["lineup_position_group"].tolist()[0] == "F"
    assert x["lineup_position_group"].isna().tolist()[1:] == [True, True]


@pytest.mark.parametrize("name", ["hgb", "lgbm", "logreg", "extratrees", "ranker"])
def test_fit_member_returns_a_fitted_model_that_scores_new_rows(frame, name):
    train = frame[frame["date"] < "2024-10-20"]
    test = frame[frame["date"] >= "2024-10-20"]
    member = ml_models.fit_member(name, train)
    assert member.name == name
    scores = member.predict(test)
    assert scores.index.equals(test.index)
    assert scores.notna().all()
    # Prediction is a pure function of the fitted member.
    pd.testing.assert_series_equal(scores, member.predict(test))


def test_run_folds_ensemble_produces_one_pick_per_group_per_date(frame):
    args = SimpleNamespace(
        split="kfold", splits=3, seed=1, train_subset="all", model="ensemble", lgbm_config="a", ranker="none"
    )
    stats, pooled, out_rows, aucs = ml_eval.run_folds(frame, args)
    picks = pd.concat(pooled["ensemble"], ignore_index=True)
    assert not picks.duplicated(["date", "tims"]).any()
    assert set(picks["tims"]) <= {1, 2, 3}
    assert len(aucs) == 3
    assert {"gpg", "hgpg", "live", "random", "ensemble"} <= set(pooled)
    assert set(out_rows["fold"]) == {1, 2, 3}


def test_exported_bundle_scores_through_the_daily_run(frame):
    args = SimpleNamespace(seed=0, lgbm_config="a", source="supabase")
    bundle = train_export.fit_bundle(frame, args)
    assert bundle["feature_order"] == ml_features.DATASET_FEATURES
    assert bundle["categories"] == ml_features.vocabulary(frame)
    # The daily run's scoring must reproduce the training members exactly.
    today = synthetic_frame(n_dates=1, seed=7)
    sim = run_daily_picks.ensemble_scores(run_daily_picks.normalise_bundle(bundle), today)
    expected = ml_models.fit_member("hgb", frame).predict(today)
    np.testing.assert_allclose(sim["hgb"].to_numpy(), expected.to_numpy())
    assert sim["prob"].between(0, 1).all()

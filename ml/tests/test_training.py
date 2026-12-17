"""The training stack end to end on a small synthetic frame: encoding,
fit_member, the k-fold sim and the exported bundle the daily run reads."""

import json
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
    actual = ml_features.feature_set("actual")
    assert "lineup_unit" in actual.categorical and "pp_unit" in actual.categorical
    assert "lineup_unit" not in ml_features.DEFAULT_FEATURES.categorical
    assert ml_features.DEFAULT_FEATURES.all == ml_features.DATASET_FEATURES
    for retired in ("bogus", "projected", "oracle"):
        with pytest.raises(ValueError, match="unknown lineup mode"):
            ml_features.feature_set(retired)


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
    assert set(out_rows["fold"]) == {"1", "2", "3"}
    assert "deployed" in pooled


def _seasons_frame():
    """Three short seasons of synthetic rows (seasons 2022-23 .. 2024-25)."""
    parts = []
    for number, (season, start) in enumerate(
        (("20222023", "2022-10-10"), ("20232024", "2023-10-10"), ("20242025", "2024-10-08"))
    ):
        part = synthetic_frame(n_dates=10, per_date=40, seed=number)
        offset = pd.to_datetime(part["date"]) - pd.Timestamp("2024-10-01") + pd.Timestamp(start)
        parts.append(part.assign(date=offset.dt.strftime("%Y-%m-%d"), season=season))
    return pd.concat(parts, ignore_index=True)


def test_walkforward_trains_only_on_earlier_seasons():
    frame = _seasons_frame()
    args = SimpleNamespace(split="walkforward", test_seasons=None, train_subset="all", min_season=None)
    plan = ml_eval.fold_plan(frame, args)
    assert [label for label, _, _ in plan] == ["20222023", "20232024", "20242025"][-ml_eval.WALKFORWARD_SEASONS :]
    for label, train, test_dates in plan:
        season_start = frame.loc[frame["season"] == label, "date"].min()
        assert train.empty or train["date"].max() < season_start
        assert set(frame.loc[frame["date"].isin(test_dates), "season"]) == {label}

    args.test_seasons = ["20242025"]
    ((label, train, _),) = ml_eval.fold_plan(frame, args)
    assert set(train["season"]) == {"20222023", "20232024"}
    args.min_season = 2023
    ((_, train, _),) = ml_eval.fold_plan(frame, args)
    assert set(train["season"]) == {"20232024"}


def test_walkforward_run_folds_reports_per_season():
    frame = _seasons_frame()
    args = SimpleNamespace(
        split="walkforward",
        test_seasons=["20232024", "20242025"],
        train_subset="all",
        model="ensemble",
        lgbm_config="a",
        ranker="none",
    )
    stats, pooled, out_rows, _ = ml_eval.run_folds(frame, args)
    assert set(out_rows["fold"]) == {"20232024", "20242025"}
    assert {row["fold"] for row in stats} == {"20232024", "20242025"}


def test_deployed_picks_is_the_site_rule():
    sim = pd.DataFrame(
        {
            "date": ["2025-01-01"] * 4,
            "tims": [1, 1, 2, 2],
            "prob": [0.4, 0.3, np.nan, 0.2],
            "injury_status": ["INJURIED", None, None, None],
            "player_id": [1, 2, 3, 4],
        }
    )
    picks = ml_eval.deployed_picks(sim)
    assert picks["player_id"].tolist() == [2, 4]
    # Everyone injured: fall back to the group's top row.
    sim.loc[1, "injury_status"] = "INJURIED"
    assert ml_eval.deployed_picks(sim)["player_id"].tolist() == [1, 4]
    # History rows carry no injury column at all.
    assert ml_eval.deployed_picks(sim.drop(columns="injury_status"))["player_id"].tolist() == [1, 4]
    pd.testing.assert_frame_equal(run_daily_picks.site_top_picks(sim), ml_eval.deployed_picks(sim))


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


def test_calibrator_is_fitted_on_held_out_rows_and_keeps_the_order(frame):
    args = SimpleNamespace(seed=0, lgbm_config="a", source="supabase", calibration_days=8)
    calibrator, summary = train_export.fit_calibrator(frame, ml_features.DEFAULT_FEATURES, args)
    assert summary["cutoff"] == "2024-10-16"
    assert summary["rows"] == int((frame["date"] > "2024-10-16").sum())
    grid = pd.DataFrame({"prob": np.linspace(0.0, 1.0, 101)})
    calibrated = calibrator.predict_proba(grid)[:, 1]
    assert np.all(np.diff(calibrated) > 0)  # strictly increasing: no ties, no reordering
    assert 0 < calibrated.min() and calibrated.max() < 1

    bundle = train_export.fit_bundle(frame, args)
    assert bundle["metadata"]["calibration"]["method"].startswith("platt")
    today = synthetic_frame(n_dates=1, seed=9)
    sim = run_daily_picks.ensemble_scores(run_daily_picks.normalise_bundle(bundle), today)
    raw = sim[["hgb", "lgbm", "logreg"]].mean(axis=1)
    # The published probability ranks players exactly like the raw mean.
    assert (sim["prob"].rank(method="first") == raw.rank(method="first")).all()


def test_calibrator_defaults_to_in_sample_without_refitting(frame, monkeypatch):
    args = SimpleNamespace(seed=0, lgbm_config="a", source="supabase")
    fitted = {name: ml_models.fit_member(name, frame) for name in ml_models.ENSEMBLE_MEMBERS}
    monkeypatch.setattr(ml_models, "fit_member", lambda *a, **k: pytest.fail("no extra fit in-sample"))
    calibrator, summary = train_export.fit_calibrator(frame, ml_features.DEFAULT_FEATURES, args, fitted)
    assert summary["cutoff"] is None and summary["rows"] == len(frame)
    calibrated = calibrator.predict_proba(pd.DataFrame({"prob": np.linspace(0, 1, 51)}))[:, 1]
    assert np.all(np.diff(calibrated) > 0)


def test_calibrator_is_skipped_without_a_held_out_window(frame):
    args = SimpleNamespace(seed=0, lgbm_config="a", source="supabase", calibration_days=365)
    calibrator, summary = train_export.fit_calibrator(frame, ml_features.DEFAULT_FEATURES, args)
    assert calibrator is None and summary["skipped"]


def test_fill_ppg_continues_the_season_rate_from_per_game_pp_goals():
    frame = pd.DataFrame(
        {
            "player_id": [1] * 6 + [2] * 2,
            "date": [
                "2026-10-08",
                "2026-10-10",
                "2026-10-12",
                "2026-10-14",
                "2026-10-16",
                "2026-10-18",
                "2026-10-08",
                "2026-10-10",
            ],
            # rows 0-1 reconstructed; 2+ only have game_ppg
            "ppg": [0.0, 1.0, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan],
            "game_ppg": [np.nan, 1, 0, np.nan, 1, np.nan, 2, np.nan],
        }
    )
    out = ml_features.fill_ppg(frame)
    p1 = out[out["player_id"] == 1]["ppg"].tolist()
    # entering game 3: anchor 1.0 x 1 prior game + 1 PP goal in game 2 = 2 over 2 games
    assert p1[2] == pytest.approx(1.0)
    assert p1[3] == pytest.approx(2 / 3)  # + 0 in game 3
    # game 4 has no line: the chain breaks, the last known value carries forward
    assert p1[4] == pytest.approx(2 / 3) and p1[5] == pytest.approx(2 / 3)
    p2 = out[out["player_id"] == 2]["ppg"].tolist()
    assert p2 == [0.0, 2.0]  # season start with no reconstructed rows
    untouched = frame.assign(ppg=0.5)
    pd.testing.assert_frame_equal(ml_features.fill_ppg(untouched), untouched)


def test_record_run_writes_the_folder_and_index(tmp_path):
    import ml_runs  # noqa: PLC0415

    picks = pd.DataFrame({"date": ["2025-01-01"], "tims": [1], "scored": [1]})
    folder = ml_runs.record_run(
        "backtest",
        {"split": "walkforward", "lineup": "actual", "goalie": "actual", "model_file": Path("x.csv")},
        {"pooled": [{"method": "deployed", "acc": np.float64(31.2), "acc_std": float("nan")}]},
        picks=picks,
        headline=("deployed", 31.2),
        note="first",
        runs_dir=tmp_path,
    )
    assert folder.parent == tmp_path and folder.name.endswith("_backtest")
    assert (folder / "picks.csv.gz").exists()
    metrics = json.loads((folder / "metrics.json").read_text())
    assert metrics["pooled"][0]["acc"] == 31.2 and metrics["pooled"][0]["acc_std"] is None
    config = json.loads((folder / "config.json").read_text())
    assert config["lineup"] == "actual" and config["model_file"] == "x.csv"
    second = ml_runs.record_run("train", {}, {}, runs_dir=tmp_path)
    index = ml_runs.load_index(tmp_path)
    assert index["run_id"].tolist() == [folder.name, second.name]
    assert index.loc[0, "headline_acc"] == 31.2 and index.loc[0, "note"] == "first"


def test_mcnemar_counts_disagreeing_slots():
    keys = {"date": ["d1", "d1", "d2", "d2"], "tims": [1, 2, 1, 2]}
    a = pd.DataFrame({**keys, "scored": [1, 1, 0, 1]})
    b = pd.DataFrame({**keys, "scored": [0, 1, 0, 0]})
    a_only, b_only, p_value = ml_eval.mcnemar(a, b)
    assert (a_only, b_only) == (2, 0) and p_value == pytest.approx(0.5)


def _gate_args(**overrides):
    base = dict(lineup="none", lgbm_config="a", rank_mode="group", min_gain=0.0)
    return SimpleNamespace(**{**base, **overrides})


def test_promotion_check_passes_a_data_refresh_without_a_backtest(frame, monkeypatch):
    monkeypatch.setattr(train_export, "walkforward_picks", lambda *a: pytest.fail("no backtest for a refresh"))
    deployed = {"artifact": "a.joblib", "lineup": "none", "lgbm_config": "a"}
    assert train_export.promotion_check(frame, _gate_args(), deployed)["passed"]
    assert train_export.promotion_check(frame, _gate_args(), None)["passed"]


def test_promotion_check_blocks_a_config_change_that_loses(frame, monkeypatch):
    keys = {"date": ["d1", "d1", "d2"], "tims": [1, 2, 1]}
    better = pd.DataFrame({**keys, "scored": [1, 1, 0]})
    worse = pd.DataFrame({**keys, "scored": [1, 0, 0]})
    deployed = {"artifact": "a.joblib", "lineup": "none", "lgbm_config": "a"}
    calls = []

    def fake(frame, lineup, lgbm_config, rank_mode):
        calls.append(lineup)
        return worse if lineup == "actual" else better

    monkeypatch.setattr(train_export, "walkforward_picks", fake)
    result = train_export.promotion_check(frame, _gate_args(lineup="actual"), deployed)
    assert calls == ["actual", "none"]
    assert not result["passed"] and result["gain_pp"] < 0
    monkeypatch.setattr(
        train_export, "walkforward_picks", lambda f, lineup, c, r: better if lineup == "actual" else worse
    )
    assert train_export.promotion_check(frame, _gate_args(lineup="actual"), deployed)["passed"]


def test_promotion_check_treats_a_rank_mode_change_as_a_config_change(frame, monkeypatch):
    keys = {"date": ["d1", "d1", "d2"], "tims": [1, 2, 1]}
    better = pd.DataFrame({**keys, "scored": [1, 1, 0]})
    worse = pd.DataFrame({**keys, "scored": [1, 0, 0]})
    # an artifact from before rank modes carries no rank_mode: it ranked within groups
    deployed = {"artifact": "a.joblib", "lineup": "none", "lgbm_config": "a"}
    calls = []

    def fake(frame, lineup, lgbm_config, rank_mode):
        calls.append(rank_mode)
        return better if rank_mode == "day" else worse

    monkeypatch.setattr(train_export, "walkforward_picks", fake)
    result = train_export.promotion_check(frame, _gate_args(rank_mode="day"), deployed)
    assert calls == ["day", "group"]
    assert result["passed"] and result["gain_pp"] > 0
    assert result["candidate"]["rank_mode"] == "day"


def test_deploy_refuses_a_candidate_that_did_not_pass(monkeypatch, tmp_path):
    import deploy_artifact  # noqa: PLC0415

    uploads = []
    monkeypatch.setattr(deploy_artifact, "upload_artifact", lambda path, args: uploads.append(path))
    for passed, force, expected in ((False, False, 1), (None, False, 1), (False, True, 0), (True, False, 0)):
        path = tmp_path / f"artifact_{passed}_{force}.joblib"
        import joblib  # noqa: PLC0415

        joblib.dump({"metadata": {"promotion": {"passed": passed, "reason": "test"}}}, path)
        argv = [str(path), *(["--force"] if force else [])]
        assert deploy_artifact.main(argv) == expected
    assert len(uploads) == 2


def test_train_export_has_no_upload_path():
    source = Path(train_export.__file__).read_text()
    assert "upload_artifact" not in source and "--upload" not in source

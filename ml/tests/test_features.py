"""The feature math on small hand-built frames: every feature is pre-game
(nothing from the row's own game or later games leaks in), the opposing
goalie is the actual starter, and the helpers the training and eval code
lean on (ranks, picks, folds, month windows) do what they say."""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml"))

patch("supabase.create_client", return_value=MagicMock()).start()

import ml_data  # noqa: E402
import ml_eval  # noqa: E402
import ml_features  # noqa: E402
import ml_models  # noqa: E402

# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------


def _games(rows):
    """player_games-shaped frame from (player_id, date, season, goals, shots, toi)."""
    return pd.DataFrame(rows, columns=["player_id", "date", "season", "goals", "shots", "toi"])


def _row(frame, player_id, date):
    hit = frame[(frame["player_id"] == player_id) & (frame["date"] == date)]
    assert len(hit) == 1, f"expected one row for {player_id} on {date}, got {len(hit)}"
    return hit.iloc[0]


# --------------------------------------------------------------------------
# Parsing helpers
# --------------------------------------------------------------------------


def test_toi_minutes_parses_clock_strings_and_passes_numbers_through():
    series = pd.Series(["12:30", "0:45", 17.5, None, "bad", np.nan], dtype=object)
    out = ml_features._toi_minutes(series)
    assert out.iloc[0] == pytest.approx(12.5)
    assert out.iloc[1] == pytest.approx(0.75)
    assert out.iloc[2] == pytest.approx(17.5)
    assert out.iloc[3:].isna().all()


def test_since_last_goal_counts_games_after_a_goal_and_caps_at_15():
    history = pd.Series([np.nan, 0, 1, 0, 0, 1, 0])
    out = ml_features._since_last_goal(history).tolist()
    # Never scored yet -> NaN; reset to 0 on a goal; count up after it.
    assert np.isnan(out[0]) and np.isnan(out[1])
    assert out[2:] == [0.0, 1.0, 2.0, 0.0, 1.0]

    long_drought = pd.Series([1] + [0] * 30)
    assert ml_features._since_last_goal(long_drought).max() == 15.0


# --------------------------------------------------------------------------
# Shot / TOI block: prior games only
# --------------------------------------------------------------------------


@pytest.fixture
def two_seasons():
    return _games(
        [
            (1, "2024-04-10", 20232024, 1, 4, "15:00"),
            (1, "2024-10-10", 20242025, 0, 2, "18:00"),
            (1, "2024-10-12", 20242025, 2, 5, "20:00"),
            (1, "2024-10-14", 20242025, 1, 3, "16:00"),
            (2, "2024-10-10", 20242025, 0, 1, "10:00"),
        ]
    )


def test_shot_block_matches_hand_worked_prior_game_values(two_seasons):
    out = ml_features.shot_features_from_games(two_seasons)

    first_of_season = _row(out, 1, "2024-10-10")
    # Season-to-date resets at a new season; career carries over.
    assert np.isnan(first_of_season["sd_goals_pg"]) and np.isnan(first_of_season["sd_shots_pg"])
    assert first_of_season["career_games"] == 1
    assert first_of_season["career_goals_pg"] == pytest.approx(1.0)
    assert first_of_season["r5_shots_pg"] == pytest.approx(4.0)

    third = _row(out, 1, "2024-10-14")
    # Two earlier games this season: goals 0+2, shots 2+5, toi 18+20.
    assert third["sd_goals_pg"] == pytest.approx(1.0)
    assert third["sd_shots_pg"] == pytest.approx(3.5)
    assert third["sd_toi_pg"] == pytest.approx(19.0)
    assert third["sd_sh_pct"] == pytest.approx(2 / 7)
    # Last 5 across seasons: shots 4, 2, 5.
    assert third["r5_shots_pg"] == pytest.approx(11 / 3)
    assert third["career_games"] == 3
    assert third["career_goals_pg"] == pytest.approx(1.0)

    debut = _row(out, 2, "2024-10-10")
    assert debut["career_games"] == 0
    assert np.isnan(debut["r5_goals_pg"]) and np.isnan(debut["career_goals_pg"])


def test_shot_block_never_sees_the_rows_own_game_or_later_ones(two_seasons):
    base = ml_features.shot_features_from_games(two_seasons).set_index(["player_id", "date"])

    changed = two_seasons.copy()
    last = (changed["player_id"] == 1) & (changed["date"] == "2024-10-14")
    changed.loc[last, ["goals", "shots", "toi"]] = [9, 30, "40:00"]
    after = ml_features.shot_features_from_games(changed).set_index(["player_id", "date"])

    # The changed game's own features and every earlier row are untouched.
    pd.testing.assert_frame_equal(base.sort_index(), after.sort_index())


def test_shot_block_does_not_depend_on_input_order(two_seasons):
    shuffled = two_seasons.sample(frac=1, random_state=3)
    a = ml_features.shot_features_from_games(two_seasons).sort_values(["player_id", "date"]).reset_index(drop=True)
    b = ml_features.shot_features_from_games(shuffled).sort_values(["player_id", "date"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)


def test_ledger_shot_block_uses_a_placeholder_for_the_slate_and_drops_missing_box_scores(capsys):
    rows = pd.DataFrame(
        {
            "date": ["2024-10-10", "2024-10-12", "2024-10-14", "2024-10-16"],
            "player_id": [1, 1, 1, 1],
            "game_goals": [1, np.nan, 0, np.nan],
            "game_shots": [3, np.nan, 2, np.nan],
            "game_toi_min": [15.0, np.nan, 17.0, np.nan],
        }
    )
    out = ml_features.ledger_shot_features(rows, pregame_date="2024-10-16")

    # 10-12 has no box score and is not the slate: left out entirely.
    assert "2024-10-12" not in set(out["date"])
    assert "WARNING" in capsys.readouterr().out
    # The slate row gets features from the two real games before it.
    slate = _row(out, 1, "2024-10-16")
    assert slate["career_games"] == 2
    assert slate["sd_shots_pg"] == pytest.approx(2.5)
    assert slate["sd_toi_pg"] == pytest.approx(16.0)


# --------------------------------------------------------------------------
# Opposing goalie: the actual starter
# --------------------------------------------------------------------------


@pytest.fixture
def goalies():
    return pd.DataFrame(
        {
            "date": ["2024-10-10"] * 3 + ["2024-10-12"],
            "team_abbrev": ["TOR", "TOR", "MTL", "TOR"],
            "player_id": [30, 31, 40, 30],
            "gaa": [2.5, 3.1, 2.8, 2.4],
            "save_pct": [0.915, 0.900, 0.910, 0.918],
            "record": ["5-2-1", "1-3-0", "4-4-0", "6-2-1"],
            "shutouts": [1, 0, 0, 1],
            "games_played": [8, 4, 8, 9],
        }
    )


def test_opposing_goalie_rows_keep_only_the_actual_starter(goalies):
    starters = pd.DataFrame(
        {
            "date": ["2024-10-10", "2024-10-10", "2024-10-10"],
            "team_abbrev": ["TOR", "TOR", "MTL"],
            "player_id": [30, 31, 40],
            "started": [0, 1, 1],
        }
    )
    rows = ml_features.opposing_goalie_rows(goalies, starters).set_index(["date", "team_abbrev"])
    # The backup (31) started for TOR, not the goalie with the most games.
    assert rows.loc[("2024-10-10", "TOR"), "gaa"] == pytest.approx(3.1)
    assert rows.loc[("2024-10-10", "MTL"), "gaa"] == pytest.approx(2.8)
    # No recorded starter on 10-12: no row, so the features stay NaN.
    assert ("2024-10-12", "TOR") not in rows.index


def test_opposing_goalie_rows_need_player_ids_to_match_starters(goalies):
    starters = pd.DataFrame({"date": ["2024-10-10"], "team_abbrev": ["TOR"], "player_id": [30], "started": [1]})
    with pytest.raises(ValueError, match="player_id"):
        ml_features.opposing_goalie_rows(goalies.drop(columns="player_id"), starters)


def test_attach_opposing_goalie_splits_the_record_and_leaves_unknowns_nan(goalies):
    joined = pd.DataFrame({"date": ["2024-10-10", "2024-10-20"], "opp": ["MTL", "MTL"]})
    goalie_rows = ml_features.opposing_goalie_rows(goalies)
    out = ml_features.attach_opposing_goalie(joined, goalie_rows)
    first, unknown = out.iloc[0], out.iloc[1]
    assert (first["opp_wins"], first["opp_losses"], first["opp_otl"]) == (4, 4, 0)
    assert first["opp_gaa"] == pytest.approx(2.8)
    assert unknown[ml_features.OPP_GOALIE_FEATURES].isna().all()
    assert "opp_record" not in out


# --------------------------------------------------------------------------
# The full feature build (build_frame + add_derived) on a tiny ledger
# --------------------------------------------------------------------------

DATES = ["2024-10-10", "2024-10-12", "2024-10-14", "2024-10-16"]


def tiny_ledger():
    """Two TOR forwards and one MTL forward playing each other on four dates."""
    players, teams, goalies, starters = [], [], [], []
    roster = [(1, "TOR", "MTL", 1), (2, "TOR", "MTL", 2), (3, "MTL", "TOR", 1)]
    for d, date in enumerate(DATES):
        for pid, club, opp, tims in roster:
            players.append(
                {
                    "date": date,
                    "player_id": pid,
                    "name": f"p{pid}",
                    "team_abbrev": club,
                    "opponent_abbrev": opp,
                    "home": club == "TOR",
                    "tims": tims,
                    "scored": int((pid + d) % 2 == 0),
                    "gpg": 0.2 + 0.1 * pid,
                    "five_gpg": 0.1 * pid,
                    "ppg": np.nan if d else 0.0,
                    "game_ppg": 0.0,
                    "hgpg": 0.3,
                    "hppg": 0.1,
                    "lineup_position_group": "F",
                    "lineup_unit": "F1" if pid != 2 else "F2",
                    "pp_unit": "PP1",
                    "game_goals": (pid + d) % 2 == 0,
                    "game_shots": 2 + pid,
                    "game_toi_min": 15.0 + pid,
                }
            )
        for club, gid in (("TOR", 30), ("MTL", 40)):
            teams.append(
                {"date": date, "team_abbrev": club, "season": 20242025, "tgpg": 3.0, "otga": 2.9, "otshga": 30.0}
            )
            goalies.append(
                {
                    "date": date,
                    "team_abbrev": club,
                    "player_id": gid,
                    "gaa": 2.5,
                    "save_pct": 0.91,
                    "record": "3-1-0",
                    "shutouts": 0,
                    "games_played": 4 + d,
                }
            )
            starters.append({"date": date, "team_abbrev": club, "player_id": gid, "started": 1})
    players = pd.DataFrame(players)
    players["game_goals"] = players["game_goals"].astype(int)
    return players, pd.DataFrame(teams), pd.DataFrame(goalies), pd.DataFrame(starters)


def _build(players, teams, goalies, starters):
    frame = ml_features.training_frame(players, teams, goalies, source="supabase", starters=starters)
    return frame.set_index(["player_id", "date"]).sort_index()


def test_training_frame_builds_every_model_feature_one_row_per_player_game():
    players, teams, goalies, starters = tiny_ledger()
    frame = _build(players, teams, goalies, starters)
    assert len(frame) == len(players)
    missing = set(ml_features.feature_set("actual").all) - set(frame.columns)
    assert not missing
    assert not [c for c in frame.columns if c.endswith(("_x", "_y"))]

    row = frame.loc[(1, "2024-10-14")]
    assert row["club"] == "TOR" and row["opp"] == "MTL"
    assert row["season"] == "20242025"
    assert row["tgpg"] == pytest.approx(3.0)
    assert row["opp_games_played"] == 6
    assert row["days_since_game"] == 2 and row["club_rest_days"] == 2 and row["opp_rest_days"] == 2
    # Player 1 scored on d=1 (10-12) and not on d=0 (10-10).
    assert row["prev2_goals"] == 1 and row["games_since_goal"] == 0


def test_training_frame_features_do_not_change_when_later_games_change():
    """The core leakage guard: rewrite everything about the last date
    (labels, box scores, goalie lines) and every earlier row's features,
    and that date's own history features, stay identical."""
    players, teams, goalies, starters = tiny_ledger()
    base = _build(players, teams, goalies, starters)

    last = players["date"] == DATES[-1]
    changed = players.copy()
    changed.loc[last, "scored"] = 1 - changed.loc[last, "scored"]
    changed.loc[last, ["game_goals", "game_shots", "game_toi_min"]] = [5, 20, 30.0]
    after = _build(changed, teams, goalies, starters)

    history_cols = ["prev2_goals", "prev3_goals", "games_since_goal", "days_since_game", *ml_features.SHOT_FEATURES]
    pd.testing.assert_frame_equal(base[history_cols], after[history_cols])
    model_cols = [c for c in ml_features.DEFAULT_FEATURES.all if c in base.columns]
    earlier = base.index.get_level_values("date") < DATES[-1]
    pd.testing.assert_frame_equal(base.loc[earlier, model_cols], after.loc[earlier, model_cols])


def test_build_frame_rejects_snapshots_without_club_columns_and_unknown_sources():
    players, teams, goalies, _ = tiny_ledger()
    with pytest.raises(RuntimeError, match="opponent_abbrev"):
        ml_features.build_frame(players.drop(columns="opponent_abbrev"), teams, goalies, source="supabase")
    with pytest.raises(ValueError, match="unknown frame source"):
        ml_features.build_frame(players, teams, goalies, source="csv")


def test_rank_features_rank_within_the_days_tims_group_only():
    frame = pd.DataFrame(
        {
            "date": ["d1"] * 4 + ["d2"],
            "tims": [1, 1, 2, 0, 1],
            "gpg": [0.1, 0.3, 0.9, 5.0, 0.2],
            "hgpg": [0.1] * 5,
            "five_gpg": [0.1] * 5,
            "ppg": [0.1] * 5,
        }
    )
    out = ml_features.add_rank_features(frame)
    assert out["rank_gpg"].tolist()[:3] == [0.5, 1.0, 1.0]
    assert np.isnan(out.loc[3, "rank_gpg"])  # tims 0 is not a challenge group
    assert out.loc[4, "rank_gpg"] == 1.0  # another day is its own group


# --------------------------------------------------------------------------
# Ensemble scores, picks and folds
# --------------------------------------------------------------------------


def test_ensemble_rank_and_mean_probability():
    sim = pd.DataFrame(
        {
            "date": ["d1"] * 3,
            "tims": [1, 1, 1],
            "hgb": [0.1, 0.2, 0.3],
            "lgbm": [0.3, 0.2, 0.1],
            "logreg": [0.1, 0.3, 0.2],
        }
    )
    members = ["hgb", "lgbm", "logreg"]
    ranks = ml_models.ensemble_rank(sim, members)
    assert ranks.tolist() == pytest.approx([(1 + 3 + 1) / 9, (2 + 2 + 3) / 9, (3 + 1 + 2) / 9])
    assert ml_models.mean_probability(sim, members).tolist() == pytest.approx([0.5 / 3, 0.7 / 3, 0.6 / 3])


def test_daily_picks_skip_groups_with_no_finite_score_and_score_picks_counts_days():
    sim = pd.DataFrame(
        {
            "date": ["d1", "d1", "d1", "d2", "d2"],
            "tims": [1, 1, 2, 1, 3],
            "score": [0.2, 0.5, np.nan, 0.9, 0.4],
            "scored": [0, 1, 1, 0, 1],
            "player_id": [1, 2, 3, 4, 5],
        }
    )
    picks = ml_eval.daily_picks(sim, "score")
    assert sorted(picks["player_id"].tolist()) == [2, 4, 5]
    stats = ml_eval.score_picks(picks, "score")
    assert stats["total"] == 3 and stats["hits"] == 2
    assert stats["acc"] == pytest.approx(200 / 3)
    assert stats["days"] == 2 and stats["days0"] == 0


def test_fold_blocks_partition_the_dates_and_are_seeded():
    dates = [f"2024-10-{d:02d}" for d in range(1, 21)]
    blocks = ml_eval.fold_blocks(dates, 4, seed=7)
    flat = [d for block in blocks for d in block]
    assert sorted(flat) == dates and len(flat) == len(set(flat))
    assert all(len(block) == 5 for block in blocks)
    again = ml_eval.fold_blocks(dates, 4, seed=7)
    assert all((a == b).all() for a, b in zip(blocks, again))


def test_month_windows_cover_the_range_half_open():
    windows = list(ml_data._month_windows("2024-10-15", "2025-01-02"))
    assert windows == [
        ("2024-10-01", "2024-11-01"),
        ("2024-11-01", "2024-12-01"),
        ("2024-12-01", "2025-01-01"),
        ("2025-01-01", "2025-02-01"),
    ]

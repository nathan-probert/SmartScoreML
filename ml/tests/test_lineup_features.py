"""Research blocks on the actual lineups: linemate quality and vacated usage."""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml"))

patch("supabase.create_client", return_value=MagicMock()).start()

import ml_lineup_features as lf  # noqa: E402


def row(date, pid, unit, pp=None, gpg=0.0, *, club="AAA", hgpg=None, ppg=0.0, shots=1.0):
    return {
        "date": date,
        "player_id": pid,
        "club": club,
        "lineup_unit": unit,
        "pp_unit": pp,
        "gpg": gpg,
        "hgpg": gpg if hgpg is None else hgpg,
        "ppg": ppg,
        "sd_shots_pg": shots,
    }


def test_linemate_means_exclude_the_player_and_skip_missing_values():
    frame = pd.DataFrame(
        [
            row("d1", 1, "F1", "PP1", gpg=0.5, ppg=0.2),
            row("d1", 2, "F1", "PP1", gpg=0.3, ppg=0.1),
            row("d1", 3, "F1", None, gpg=np.nan),
            row("d1", 4, "F2", None, gpg=0.1),
            row("d1", 5, None, None, gpg=0.9),
        ]
    )
    out = lf.linemate_features(frame).set_index("player_id")
    assert out.loc[1, "line_mates_gpg"] == pytest.approx(0.3)  # player 3 has no gpg
    assert out.loc[3, "line_mates_gpg"] == pytest.approx(0.4)
    assert np.isnan(out.loc[4, "line_mates_gpg"])  # alone on F2
    assert np.isnan(out.loc[5, "line_mates_gpg"])  # no unit
    assert out.loc[1, "pp_mates_ppg"] == pytest.approx(0.1)


def test_line_kept_compares_with_his_previous_game():
    frame = pd.DataFrame(
        [
            row("d1", 1, "F1"),
            row("d1", 2, "F1"),
            row("d1", 3, "F1"),
            row("d2", 1, "F1"),
            row("d2", 2, "F1"),
            row("d2", 4, "F1"),
        ]
    )
    out = lf.linemate_features(frame).set_index(["date", "player_id"])
    assert np.isnan(out.loc[("d1", 1), "line_kept"])
    assert out.loc[("d2", 1), "line_kept"] == pytest.approx(0.5)  # kept 2, lost 3 for 4
    assert np.isnan(out.loc[("d2", 4), "line_kept"])  # no previous game


def test_vacated_usage_counts_missing_regulars():
    rows = []
    days = [f"2025-10-{d:02d}" for d in range(1, 9)]
    for i, day in enumerate(days):
        rows.append(row(day, 10, "F2", "PP2" if i < 7 else "PP1", gpg=0.2))
        if i < 7:  # the star plays the first seven games, then sits out
            rows.append(row(day, 99, "F1", "PP1", gpg=0.6))
    out = lf.vacated_features(pd.DataFrame(rows)).set_index(["date", "player_id"])
    last = (days[-1], 10)
    assert out.loc[last, "vacated_gpg"] == pytest.approx(0.6)
    assert out.loc[last, "vacated_pp1"] == 1
    assert out.loc[last, "promoted_pp1"] == 1.0
    assert out.loc[(days[3], 10), "vacated_gpg"] == 0.0
    assert np.isnan(out.loc[(days[0], 10), "vacated_gpg"])
    assert out.loc[(days[3], 10), "promoted_pp1"] == 0.0


def test_add_lineup_features_merges_requested_blocks_only():
    frame = pd.DataFrame([row("d1", 1, "F1"), row("d1", 2, "F1")])
    out = lf.add_lineup_features(frame, ["linemates"])
    assert set(lf.LINEMATE_FEATURES) <= set(out.columns)
    assert not set(lf.VACATED_FEATURES) & set(out.columns)
    assert len(out) == 2

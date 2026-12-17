"""Within-day rank features: real groups, the whole day, or fabricated
Tims-like groups on days without real ones."""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml"))

patch("supabase.create_client", return_value=MagicMock()).start()

import ml_features  # noqa: E402


def day(date, hgpgs, groups=None):
    groups = groups or [0] * len(hgpgs)
    return pd.DataFrame(
        {
            "date": date,
            "player_id": range(len(hgpgs)),
            "hgpg": hgpgs,
            "gpg": hgpgs,
            "five_gpg": hgpgs,
            "ppg": hgpgs,
            "tims": groups,
        }
    )


def frame():
    # A real challenge day: 10 players, top 2 in group 1, next 2 in group 2, next 2 in group 3.
    real = day("2022-01-01", [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1], [1, 1, 2, 2, 3, 3, 0, 0, 0, 0])
    # A pre-challenge day with no groups.
    old = day("2019-01-01", [0.05, 0.5, 0.45, 0.4, 0.35, 0.3, 0.25, 0.2, 0.15, 0.1])
    return pd.concat([real, old], ignore_index=True)


def test_group_mode_leaves_days_without_groups_blank():
    out = ml_features.add_rank_features(frame(), "group")
    assert out.loc[out["date"] == "2019-01-01", "rank_gpg"].isna().all()
    real = out[out["date"] == "2022-01-01"]
    assert real["rank_gpg"].tolist()[:2] == [1.0, 0.5]
    assert real["rank_gpg"].iloc[6:].isna().all()


def test_day_mode_ranks_everyone_playing():
    out = ml_features.add_rank_features(frame(), "day")
    assert out["rank_gpg"].notna().all()
    old = out[out["date"] == "2019-01-01"]
    assert old["rank_gpg"].max() == 1.0 and old.loc[old["hgpg"] == 0.5, "rank_gpg"].item() == 1.0


def test_fabricated_mode_builds_tims_like_tiers_on_days_without_groups(capsys):
    f = frame()
    groups = ml_features.fabricated_groups(f)
    old = f["date"] == "2019-01-01"
    # Shares from the real day: 0.2 / 0.2 / 0.2 of 10 players -> tiers of 2 by hgpg.
    assert groups[old].tolist() == [0, 1, 1, 2, 2, 3, 3, 0, 0, 0]
    assert groups[~old].tolist() == f.loc[~old, "tims"].tolist()  # real groups untouched
    assert "100.0% of real group rows" in capsys.readouterr().out
    out = ml_features.add_rank_features(f, "fabricated")
    ranks = out.loc[old, "rank_gpg"].tolist()
    assert ranks[1:3] == [1.0, 0.5] and np.isnan(ranks[0])


def test_unknown_rank_mode_raises():
    with pytest.raises(ValueError, match="unknown rank mode"):
        ml_features.add_rank_features(frame(), "bogus")

"""Research blocks built on the actual lineups: linemate quality and
vacated usage.

Both read only columns the training frame already carries with
``--lineup actual`` (lineup_unit, pp_unit) plus each row's pre-game rates
(gpg, ppg, hgpg, sd_shots_pg), so every value is known before the game once
the lineup is. Training and backtests use the actual lineups; the deployed
daily run would score the morning projection, as for the unit columns.

LINEMATE_FEATURES (same date, club and unit, the player himself excluded)

  line_mates_gpg        mean pre-game gpg of tonight's linemates
  line_mates_hgpg       mean historic gpg of tonight's linemates
  line_mates_shots_pg   mean season shots per game of tonight's linemates
  pp_mates_ppg          mean pre-game PP goals per game of his PP-unit mates
  line_kept             share of tonight's linemates who were also his
                        linemates in his previous game

VACATED_FEATURES (per club and date)

  vacated_gpg           summed gpg (as of their last game) of the club's
                        regulars missing tonight; a regular dressed in at
                        least REGULAR_MIN of the club's last REGULAR_WINDOW
                        games
  vacated_pp1           how many of the missing regulars were on PP1 in
                        their last game
  promoted_pp1          1 when the player is on PP1 tonight but was not in
                        his previous game
"""

import numpy as np
import pandas as pd

LINEMATE_FEATURES = ["line_mates_gpg", "line_mates_hgpg", "line_mates_shots_pg", "pp_mates_ppg", "line_kept"]
VACATED_FEATURES = ["vacated_gpg", "vacated_pp1", "promoted_pp1"]

REGULAR_WINDOW = 10
REGULAR_MIN = 6


def _mates_mean(frame, keys, col):
    """Mean of ``col`` over the other rows sharing ``keys`` (NaNs skipped);
    NaN where a row has no mate with a value or its key is missing."""
    values = pd.to_numeric(frame[col], errors="coerce")
    has = values.notna().astype(float)
    group = pd.DataFrame({**{k: frame[k] for k in keys}, "v": values.fillna(0.0), "n": has})
    total = group.groupby(keys, dropna=False)["v"].transform("sum") - values.fillna(0.0)
    count = group.groupby(keys, dropna=False)["n"].transform("sum") - has
    out = total / count.replace(0, np.nan)
    missing = frame[keys].isna().any(axis=1)
    return out.where(~missing)


def linemate_features(frame):
    frame = frame[["date", "player_id", "club", "lineup_unit", "pp_unit", "gpg", "hgpg", "ppg", "sd_shots_pg"]].copy()
    out = frame[["date", "player_id"]].copy()
    line = ["date", "club", "lineup_unit"]
    out["line_mates_gpg"] = _mates_mean(frame, line, "gpg")
    out["line_mates_hgpg"] = _mates_mean(frame, line, "hgpg")
    out["line_mates_shots_pg"] = _mates_mean(frame, line, "sd_shots_pg")
    out["pp_mates_ppg"] = _mates_mean(frame, ["date", "club", "pp_unit"], "ppg")

    # line_kept: tonight's mates vs the mates of his previous game.
    units = frame.dropna(subset=["lineup_unit", "club"])
    mates = units.groupby(["date", "club", "lineup_unit"])["player_id"].agg(frozenset)
    unit_set = {key: mates[key] for key in mates.index}
    ordered = frame.sort_values(["player_id", "date"])
    prev_date = ordered.groupby("player_id")["date"].shift(1)
    prev_club = ordered.groupby("player_id")["club"].shift(1)
    prev_unit = ordered.groupby("player_id")["lineup_unit"].shift(1)
    kept = []
    for pid, day, club, unit, p_day, p_club, p_unit in zip(
        ordered["player_id"],
        ordered["date"],
        ordered["club"],
        ordered["lineup_unit"],
        prev_date,
        prev_club,
        prev_unit,
        strict=True,
    ):
        now = unit_set.get((day, club, unit)) if pd.notna(unit) else None
        before = unit_set.get((p_day, p_club, p_unit)) if pd.notna(p_unit) else None
        if now is None or before is None or len(now) < 2:
            kept.append(np.nan)
            continue
        others = now - {pid}
        kept.append(len(others & (before - {pid})) / len(others))
    out.loc[ordered.index, "line_kept"] = kept
    return out


def vacated_features(frame):
    rows = frame[["date", "player_id", "club", "lineup_unit", "pp_unit", "gpg"]].copy()
    dressed = rows[rows["lineup_unit"].notna() & rows["club"].notna()]
    out = frame[["date", "player_id"]].copy()

    ordered = rows.sort_values(["player_id", "date"])
    prev_pp = ordered.groupby("player_id")["pp_unit"].shift(1)
    promoted = (ordered["pp_unit"] == "PP1") & (prev_pp != "PP1") & ordered.groupby("player_id").cumcount().gt(0)
    out.loc[ordered.index, "promoted_pp1"] = promoted.astype(float)

    club_rows = []
    for club, games in dressed.groupby("club", sort=False):
        by_date = games.sort_values("date").groupby("date", sort=True)
        history = []  # [(players set, {pid: (gpg, pp_unit)})] for earlier club games
        for day, game in by_date:
            tonight = set(game["player_id"])
            window = history[-REGULAR_WINDOW:]
            counts = {}
            last = {}
            for players, info in window:
                for pid in players:
                    counts[pid] = counts.get(pid, 0) + 1
                last.update(info)
            missing = [pid for pid, n in counts.items() if n >= REGULAR_MIN and pid not in tonight]
            gpg_sum = float(np.nansum([last[pid][0] for pid in missing])) if missing else 0.0
            pp1 = sum(1 for pid in missing if last[pid][1] == "PP1")
            club_rows.append(
                {
                    "date": day,
                    "club": club,
                    "vacated_gpg": gpg_sum if window else np.nan,
                    "vacated_pp1": pp1 if window else np.nan,
                }
            )
            info = {pid: (g, p) for pid, g, p in zip(game["player_id"], game["gpg"], game["pp_unit"], strict=True)}
            history.append((tonight, info))
    club_table = pd.DataFrame(club_rows, columns=["date", "club", "vacated_gpg", "vacated_pp1"])
    merged = rows[["date", "club"]].merge(club_table, on=["date", "club"], how="left")
    out["vacated_gpg"] = merged["vacated_gpg"].to_numpy()
    out["vacated_pp1"] = merged["vacated_pp1"].to_numpy()
    return out[["date", "player_id", *VACATED_FEATURES]]


def add_lineup_features(frame, blocks):
    """Merge the requested blocks ("linemates", "vacated") onto the frame."""
    for block, builder, cols in (
        ("linemates", linemate_features, LINEMATE_FEATURES),
        ("vacated", vacated_features, VACATED_FEATURES),
    ):
        if block not in blocks:
            continue
        values = builder(frame)
        frame = frame.drop(columns=cols, errors="ignore").merge(
            values[["date", "player_id", *cols]], on=["date", "player_id"], how="left", validate="many_to_one"
        )
        print(f"{block} block: {frame[cols[0]].notna().mean():.1%} of rows covered", flush=True)
    return frame

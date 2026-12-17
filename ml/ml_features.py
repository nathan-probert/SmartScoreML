"""Feature engineering: one row per player per game, every column pre-game.

The single home of the feature math. Training (model.py / train_export.py),
the nightly publisher (publish_daily_features.py) and the daily picks run
(run_daily_picks.py) all build their frames with these functions:

  * build_frame        - join players, own-team rates and the opposing goalie
  * add_history_features - past-games context (streaks, rest, shot/TOI block)
  * add_rank_features  - same-day percentiles within each tims group
  * encode / categorise - the model matrix on a training vocabulary

``FeatureSet`` names which columns a model sees; ``feature_set(lineup)``
builds the default or actual-lineup set without mutating
module globals.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

import ml_data
import ml_ledger
from lineup_project import project as project_lineups

# The per-game box score columns the ledger stores on every player row (the
# nightly ledger job copies them from SmartScore's Lineups-Actual).
LEDGER_RAW_COLUMNS = ["game_goals", "game_shots", "game_toi_min"]

# Where the frame's shot/TOI block and club identity come from. "sqlite"
# computes them from the raw store via shot_features()/club_map(); "supabase"
# reads the columns already on the ledger's snapshot rows (the path the
# nightly publisher and the deployed artifact use).
FRAME_SOURCES = ("sqlite", "supabase")

SHOT_FEATURES = [
    "sd_shots_pg",
    "sd_goals_pg",
    "sd_toi_pg",
    "sd_sh_pct",
    "r5_shots_pg",
    "r5_goals_pg",
    "r10_shots_pg",
    "r10_goals_pg",
    "r10_toi_pg",
    "ewm_goals",
    "ewm_shots",
    "career_games",
    "career_goals_pg",
    "career_shots_pg",
]

NUMERIC_FEATURES = [
    "gpg",
    "five_gpg",
    "ppg",
    "hgpg",
    "hppg",
    "tgpg",
    "otga",
    "otshga",
    "home",
    "opp_gaa",
    "opp_save_pct",
    "opp_shutouts",
    "opp_games_played",
    "opp_wins",
    "opp_losses",
    "opp_otl",
    # V2 relative-context features (all pre-game, see add_derived).
    "rank_gpg",
    "rank_hgpg",
    "rank_five_gpg",
    "rank_ppg",
    "prev2_goals",
    "prev3_goals",
    "games_since_goal",
    "days_since_game",
    "club_rest_days",
    "opp_rest_days",
] + SHOT_FEATURES

CATEGORICAL_FEATURES = ["lineup_position_group", "tims"]

PROJECTED_LINEUP_CATEGORICAL = ["proj_lineup_unit_b", "proj_pp_unit_b"]
PROJECTED_LINEUP_NUMERIC = [
    "proj_line_conf",
    "proj_pp_conf",
    "linemate_prior_gpg_mean",
    "linemate_prior_ppg_mean",
    "pp_unit_prior_ppg_mean",
    "line_intact",
]

DATASET_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


@dataclass(frozen=True)
class FeatureSet:
    """The ordered columns a model is fitted on."""

    numeric: tuple
    categorical: tuple

    @property
    def all(self):
        return [*self.numeric, *self.categorical]


LINEUP_MODES = ("none", "actual")


def feature_set(lineup="none"):
    """The feature set for a lineup mode.

    none   - the deployed default (no lineup units)
    actual - adds the lineup units (lineup_unit, pp_unit). Training and
             backtests always use the actual lineups; only the deployed
             daily run scores the morning projection.
    """
    numeric = list(NUMERIC_FEATURES)
    categorical = list(CATEGORICAL_FEATURES)
    if lineup == "actual":
        categorical += ["lineup_unit", "pp_unit"]
    elif lineup != "none":
        raise ValueError(f"unknown lineup mode: {lineup}")
    return FeatureSet(tuple(numeric), tuple(categorical))


DEFAULT_FEATURES = feature_set()


GOALIE_COLUMNS = ["date", "team_abbrev", "gaa", "save_pct", "record", "shutouts", "games_played"]


def opposing_goalie_rows(goalies, starters=None):
    """One goalie row per (date, team_abbrev): the goalie who faced the club.

    Training and backtests pass ``starters`` (ml_data.load_starters) and get
    the goalie the box score says actually started. A team-date with no
    recorded starter, or whose starter has no stat row, gets no goalie row,
    so its opp_* features are NaN; nothing stands in for him.

    The deployed daily run passes no ``starters``: its goalie rows are the
    projected starters it injected (one per team-date), taken as given."""
    if starters is None:
        return goalies[GOALIE_COLUMNS].drop_duplicates(["date", "team_abbrev"], keep="last")
    if "player_id" not in goalies.columns:
        raise ValueError("matching the actual starter needs the goalie rows' player_id")
    started = starters.loc[starters["started"] == 1, ["date", "team_abbrev", "player_id"]].copy()
    started["date"] = started["date"].astype(str)
    started["player_id"] = started["player_id"].astype(int)
    rows = goalies.dropna(subset=["player_id"]).assign(
        date=lambda f: f["date"].astype(str), player_id=lambda f: f["player_id"].astype(int)
    )
    rows = rows.merge(started.drop_duplicates(), on=["date", "team_abbrev", "player_id"], how="inner")
    return rows.drop_duplicates(["date", "team_abbrev"], keep="last")[GOALIE_COLUMNS]


def build_frame(players, teams, goalies, source="sqlite", starters=None):
    """Join the three Supabase tables into one row per player per game.

    ``starters`` (load_starters' frame) picks the goalie who actually
    started; see opposing_goalie_rows. The deployed daily run passes none."""
    if source not in FRAME_SOURCES:
        raise ValueError(f"unknown frame source: {source}")
    players = players.copy()
    teams = teams.copy()
    goalies = goalies.copy()
    for copy in (players, teams, goalies):
        copy["date"] = copy["date"].astype(str)
        if "season" in copy:
            # CSV round-trips parse 20232024 as int64; keep it text like the DB.
            copy["season"] = copy["season"].astype("Int64").astype(str)
    # The player table carries tgpg / otga / otshga as null placeholders, moved
    # to Team-Stats at its own grain. Drop them so the merge owns the names.
    players = players.drop(columns=["tgpg", "otga", "otshga"], errors="ignore")

    if source == "supabase":
        # Club and opponent identity is published on the snapshot rows (the
        # shot-columns migration) - club := team_abbrev, opp := opponent_abbrev.
        # Never derive it from team_name: the place name collapses both New
        # York clubs. season is not a snapshot column; the team-stats join
        # below carries it in (one team season per (date, club) - the same
        # values club_map() would have supplied from player_games).
        missing = sorted({"team_abbrev", "opponent_abbrev"} - set(players.columns))
        if missing:
            raise RuntimeError(
                f"source=supabase but player snapshot lacks {missing}; "
                "the shot-columns migration/backfill has not run for this env"
            )
        players = players.rename(columns={"team_abbrev": "club", "opponent_abbrev": "opp"})
        players = players.merge(
            teams[["date", "team_abbrev", "season"]].rename(columns={"team_abbrev": "club"}),
            on=["date", "club"],
            how="left",
            validate="many_to_one",
        )
        players["season"] = players["season"].astype("Int64").astype(str)
    else:
        # Club and opponent identity per (date, player_id), from the raw store.
        players = players.merge(
            ml_data.club_map(),
            on=["date", "player_id"],
            how="left",
            validate="many_to_one",
        )

    # Own-team rates. A club plays at most once a date, so (date, club) is one
    # team row despite the PK carrying game_id.
    own = teams[["date", "team_abbrev", "tgpg", "otga", "otshga"]]
    joined = players.merge(
        own.rename(columns={"team_abbrev": "club"}),
        on=["date", "club"],
        how="left",
        validate="many_to_one",
    )

    # Opposing goalie. A club plays once a date, so (date, opponent) is one
    # game: the actual starter in training and backtests, the projected one
    # in the deployed daily run.
    joined = attach_opposing_goalie(joined, opposing_goalie_rows(goalies, starters))
    if starters is not None:
        found = joined["opp_gaa"].notna().mean() if len(joined) else 0.0
        print(f"opposing goalie: actual starter found for {found:.1%} of rows", flush=True)

    joined["home"] = joined["home"].astype(float)
    joined["tims"] = pd.to_numeric(joined["tims"], errors="coerce").fillna(0).astype(int)
    joined["scored"] = pd.to_numeric(joined["scored"], errors="coerce")

    return joined


OPP_GOALIE_FEATURES = [
    "opp_gaa",
    "opp_save_pct",
    "opp_shutouts",
    "opp_games_played",
    "opp_wins",
    "opp_losses",
    "opp_otl",
]


def attach_opposing_goalie(joined, goalie_rows, prefix="opp_"):
    """Merge one goalie row per (date, opp) onto the frame as
    ``{prefix}gaa`` / save_pct / shutouts / games_played / wins / losses / otl."""
    names = {
        "gaa": f"{prefix}gaa",
        "save_pct": f"{prefix}save_pct",
        "shutouts": f"{prefix}shutouts",
        "games_played": f"{prefix}games_played",
        "record": f"{prefix}record",
    }
    joined = joined.merge(
        goalie_rows.rename(columns={"team_abbrev": "opp", **names}),
        on=["date", "opp"],
        how="left",
        validate="many_to_one",
    )
    record = f"{prefix}record"
    spread = joined[record].fillna("--").str.split("-", expand=True).reindex(columns=range(3))
    joined[f"{prefix}wins"] = pd.to_numeric(spread[0], errors="coerce")
    joined[f"{prefix}losses"] = pd.to_numeric(spread[1], errors="coerce")
    joined[f"{prefix}otl"] = pd.to_numeric(spread[2], errors="coerce")
    return joined.drop(columns=record)


def _since_last_goal(history):
    """Consecutive past games without a goal, per player, capped at 15.

    ``history`` is the shift(1)ed scored series of one player, so value i is
    the label of the game immediately before feature row i. Never scored
    inside the coverage window -> NaN (mostly depth defencemen; NaN is the
    honest signal and HGB splits on it natively).
    """
    out = np.empty(len(history), dtype=float)
    streak = 0.0
    seen = False
    for i, value in enumerate(history):
        if value == 1:
            streak = 0.0
            seen = True
        elif seen:
            streak = min(streak + 1.0, 15.0)
        out[i] = streak if seen else np.nan
    return pd.Series(out, index=history.index)


def _toi_minutes(series):
    """toi -> minutes float: 'MM:SS' strings parse to m + s/60; numeric
    passthrough (the reconstructed-history path supplies minutes already).
    Same parsing shot_features always ran, split out so both the raw-store
    path and the reconstructed-history path share it verbatim."""

    def _parse(value):
        if isinstance(value, str) and ":" in value:
            minutes, seconds = str(value).split(":")[0], str(value).split(":")[1]
            return int(minutes) + int(seconds) / 60
        if isinstance(value, str):
            return np.nan
        return float(value) if value is not None and not pd.isna(value) else np.nan

    return series.apply(_parse)


def shot_features_from_games(games):
    """Prior-games-only shot / TOI / shooting-talent block - the pandas core.

    Single source of truth for the 14 SHOT_FEATURES: consumed BOTH by
    ``shot_features`` (local raw store path - ``player_games`` straight from
    data/raw_nhl.sqlite) and by run_daily_picks' live path
    (shot_block_from_history - a per-game series reconstructed from the
    published Player-Snapshots-backtrack raw columns). ``games`` needs exactly the columns the
    raw query selects: player_id, date, season, goals, shots, toi - one row
    per player per game, any prior-games-agnostic ordering (it is re-sorted
    here). Every column is an aggregate over that player's *strictly earlier*
    games: season-to-date (prefix sums minus the current row), last-5/10,
    exponentially weighted, and career-to-date. The current game's own line
    is never part of any feature, which keeps the block pre-game and
    fold-safe.
    """
    games = games.copy()
    games["date"] = games["date"].astype(str)
    games["season"] = games["season"].astype("Int64").astype(str)
    games = games.sort_values(["player_id", "date", "season"]).reset_index(drop=True)
    games["shots"] = pd.to_numeric(games["shots"], errors="coerce")
    games["goals"] = pd.to_numeric(games["goals"], errors="coerce")
    games["toi_min"] = _toi_minutes(games["toi"])

    season_group = games.groupby(["player_id", "season"], sort=False)
    prior_games = season_group.cumcount()
    goals_before = season_group["goals"].cumsum() - games["goals"]
    shots_before = season_group["shots"].cumsum() - games["shots"]
    toi_before = season_group["toi_min"].cumsum() - games["toi_min"]
    games["sd_goals_pg"] = goals_before / prior_games.replace(0, np.nan)
    games["sd_shots_pg"] = shots_before / prior_games.replace(0, np.nan)
    games["sd_toi_pg"] = toi_before / prior_games.replace(0, np.nan)
    games["sd_sh_pct"] = goals_before / shots_before.replace(0, np.nan)

    player_group = games.groupby("player_id", sort=False)
    for window in (5, 10):
        games[f"r{window}_shots_pg"] = player_group["shots"].transform(
            lambda series: series.shift(1).rolling(window, min_periods=1).mean()
        )
        games[f"r{window}_goals_pg"] = player_group["goals"].transform(
            lambda series: series.shift(1).rolling(window, min_periods=1).mean()
        )
    games["r10_toi_pg"] = player_group["toi_min"].transform(
        lambda series: series.shift(1).rolling(10, min_periods=1).mean()
    )
    games["ewm_goals"] = player_group["goals"].transform(
        lambda series: series.shift(1).ewm(halflife=5, min_periods=1).mean()
    )
    games["ewm_shots"] = player_group["shots"].transform(
        lambda series: series.shift(1).ewm(halflife=5, min_periods=1).mean()
    )
    games["career_games"] = player_group.cumcount()
    games["career_goals_pg"] = player_group["goals"].transform(lambda series: series.shift(1).expanding().mean())
    games["career_shots_pg"] = player_group["shots"].transform(lambda series: series.shift(1).expanding().mean())
    cols = ["date", "player_id"] + SHOT_FEATURES
    return games[cols]


def shot_features():
    """The shot/TOI block from the raw store (the local training path).

    Reads ``player_games`` (ml_data.raw_player_games) and hands the rows to
    the shared pandas core (``shot_features_from_games``) - the SAME function
    the nightly publisher feeds its ledger history, so the two paths cannot
    drift. See that function for the feature definitions.
    """
    return shot_features_from_games(ml_data.raw_player_games())


def ledger_shot_features(rows, pregame_date=None):
    """The 14 SHOT_FEATURES for every (date, player_id) in ``rows``, computed
    from the ledger's per-game box score columns (LEDGER_RAW_COLUMNS) with
    the shared core ``shot_features_from_games``.

    Training and the nightly publisher both call this, so a game's features
    are the same whether they were published the night before or rebuilt
    later for training.

    * Rows with a box score line (game_goals and game_shots known) form each
      player's game series.
    * Rows on ``pregame_date`` without a line (the publisher's slate rows,
      the game not played yet) get a placeholder zero line; features are
      prior-games-only, so the placeholder never enters its own row.
    * Any other row without a line (a game whose box score never landed)
      is left out of the series and gets NaN features.

    The season key is ml_ledger.season_of(date), the same rule the ledger
    files are split by.
    """
    rows = rows[["date", "player_id", *LEDGER_RAW_COLUMNS]].copy()
    rows["date"] = rows["date"].astype(str)
    known = rows["game_goals"].notna() & rows["game_shots"].notna()
    pregame = (rows["date"] == str(pregame_date)) & ~known if pregame_date else pd.Series(False, index=rows.index)
    dropped = rows[~known & ~pregame]
    if len(dropped):
        days = sorted(set(dropped["date"]))
        print(
            f"WARNING: shot block: {len(dropped)} ledger row(s) have no box score line "
            f"(game day(s) {days[:5]}{'...' if len(days) > 5 else ''}) - left out of the game series, "
            "their own shot features are NaN",
            flush=True,
        )
    games = pd.concat(
        [rows[known], rows[pregame].assign(game_goals=0, game_shots=0, game_toi_min=0)], ignore_index=True
    )
    games = games.drop_duplicates(["date", "player_id"], keep="first")
    games = games.rename(columns={"game_goals": "goals", "game_shots": "shots", "game_toi_min": "toi"})
    games["season"] = games["date"].map(ml_ledger.season_of)
    return shot_features_from_games(games)


def fill_ppg(frame):
    """Fill missing ``ppg`` (season-to-date power-play goals per prior game,
    0 entering a season's first game) from the ledger's per-game
    ``game_ppg``.

    Rows that already carry ppg (the reconstructed history) are kept and act
    as anchors: entering a row, PP goals so far = anchor ppg x games before
    the anchor, plus each later game's game_ppg. Where the chain breaks (a
    game with no game_ppg) the last known ppg is carried forward instead,
    which is one game stale - the publisher's old behaviour.
    """
    if "ppg" not in frame:
        return frame
    if "game_ppg" not in frame or frame["ppg"].notna().all():
        return frame
    frame = frame.sort_values(["player_id", "date"]).reset_index(drop=True)
    season = frame["date"].astype(str).map(ml_ledger.season_of).to_numpy()
    player = frame["player_id"].to_numpy()
    ppg = pd.to_numeric(frame["ppg"], errors="coerce").to_numpy(dtype=float).copy()
    game_ppg = pd.to_numeric(frame["game_ppg"], errors="coerce").to_numpy(dtype=float)
    pp_before = games_before = last_known = np.nan
    for i in range(len(frame)):
        if i == 0 or player[i] != player[i - 1] or season[i] != season[i - 1]:
            pp_before, games_before, last_known = 0.0, 0.0, np.nan
        elif not np.isnan(games_before):
            games_before += 1
        if not np.isnan(ppg[i]):
            if not np.isnan(games_before):
                pp_before = ppg[i] * games_before
        elif not np.isnan(pp_before):
            ppg[i] = pp_before / games_before if games_before else 0.0
        else:
            ppg[i] = last_known
        if not np.isnan(ppg[i]):
            last_known = ppg[i]
        # advance past this game
        if np.isnan(game_ppg[i]):
            pp_before = np.nan
        elif not np.isnan(pp_before):
            pp_before += game_ppg[i]
    frame["ppg"] = ppg
    return frame


def projected_lineup_features(frame):
    """Method-b projected units + prior-only linemate quality.

    ``lineup_project.project`` supplies the a/b/c projections; this wrapper
    keeps method b and computes line/PP mate means from the projected groups
    using the frame's pre-game gpg/ppg. ``line_intact`` compares the projected
    forward trio set with the player's previous-game actual trio.
    """
    source = frame.rename(columns={"club": "team"})[
        [
            "date",
            "player_id",
            "team",
            "season",
            "lineup_position_group",
            "lineup_unit",
            "pp_unit",
        ]
    ]
    projection = project_lineups(source)
    projected = projection[
        [
            "date",
            "player_id",
            "proj_lineup_unit_b",
            "proj_pp_unit_b",
            "proj_line_confidence_b",
            "proj_pp_confidence_b",
        ]
    ].rename(
        columns={
            "proj_line_confidence_b": "proj_line_conf",
            "proj_pp_confidence_b": "proj_pp_conf",
        }
    )
    merged = (
        frame.merge(projected, on=["date", "player_id"], how="left", validate="many_to_one")
        .sort_values(["player_id", "date"])
        .reset_index(drop=True)
    )

    n = len(merged)
    pos = merged["lineup_position_group"].to_numpy(dtype=object)
    gpg = pd.to_numeric(merged["gpg"], errors="coerce").to_numpy(dtype=float)
    ppg = pd.to_numeric(merged["ppg"], errors="coerce").to_numpy(dtype=float)
    date = merged["date"].to_numpy(dtype=object)
    club = merged["club"].to_numpy(dtype=object)
    unit = merged["lineup_unit"].to_numpy(dtype=object)
    proj_u = merged["proj_lineup_unit_b"].to_numpy(dtype=object)
    proj_p = merged["proj_pp_unit_b"].to_numpy(dtype=object)
    pid = merged["player_id"].to_numpy()

    line_gpg = np.full(n, np.nan)
    line_ppg = np.full(n, np.nan)
    pp_ppg = np.full(n, np.nan)
    proj_frame = pd.DataFrame({"date": date, "club": club, "unit": proj_u})
    proj_indices = proj_frame.groupby(["date", "club", "unit"], sort=False).indices
    for (_, _, group_unit), group_idx in proj_indices.items():
        if pd.isna(group_unit):
            continue
        for row in group_idx:
            others = [other for other in group_idx if other != row and pos[other] == pos[row]]
            if others:
                line_gpg[row] = np.nanmean(gpg[others])
                line_ppg[row] = np.nanmean(ppg[others])

    pp_frame = pd.DataFrame({"date": date, "club": club, "unit": proj_p})
    pp_indices = pp_frame.groupby(["date", "club", "unit"], sort=False).indices
    for (_, _, group_unit), group_idx in pp_indices.items():
        if pd.isna(group_unit):
            continue
        for row in group_idx:
            others = [other for other in group_idx if other != row]
            if others:
                pp_ppg[row] = np.nanmean(ppg[others])

    actual_sets = {}
    for (day, team, group_unit), idxs in merged.groupby(["date", "club", "lineup_unit"], sort=False).indices.items():
        if pd.notna(group_unit):
            actual_sets[(day, team, group_unit)] = set(pid[idxs])
    proj_sets = {}
    for (day, team, group_unit), idxs in proj_indices.items():
        if pd.notna(group_unit):
            proj_sets[(day, team, group_unit)] = set(pid[idxs])

    previous = np.full(n, -1, dtype=int)
    for _, positions in merged.groupby("player_id", sort=False).indices.items():
        for earlier, later in zip(positions[:-1], positions[1:]):
            previous[later] = earlier
    intact = np.zeros(n, dtype=float)
    for row in range(n):
        prev = previous[row]
        if prev < 0 or pd.isna(proj_u[row]):
            continue
        prev_unit = unit[prev]
        if pd.isna(prev_unit) or not str(prev_unit).startswith("F"):
            continue
        if not str(proj_u[row]).startswith("F"):
            continue
        old = actual_sets.get((date[prev], club[prev], prev_unit))
        new = proj_sets.get((date[row], club[row], proj_u[row]))
        intact[row] = int(old is not None and old == new)

    return pd.DataFrame(
        {
            "date": date,
            "player_id": pid,
            "proj_lineup_unit_b": proj_u,
            "proj_pp_unit_b": proj_p,
            "proj_line_conf": merged["proj_line_conf"].to_numpy(),
            "proj_pp_conf": merged["proj_pp_conf"].to_numpy(),
            "linemate_prior_gpg_mean": line_gpg,
            "linemate_prior_ppg_mean": line_ppg,
            "pp_unit_prior_ppg_mean": pp_ppg,
            "line_intact": intact,
        }
    )


def add_derived(frame, teams, source="sqlite", pregame_date=None, rank_mode="group"):
    """V2 features layered onto the joined frame. Everything stays pre-game.

    Composed of add_history_features (prevN/rest/shot block - the half the
    nightly publisher precomputes into ML-Daily-Features) then
    add_rank_features (the same-day percentiles, always computed live).
    Training runs the whole composition; the daily run's small-table path
    runs ONLY add_rank_features - the history half arrives published."""
    return add_rank_features(add_history_features(frame, teams, source=source, pregame_date=pregame_date), rank_mode)


def add_history_features(frame, teams, source="sqlite", pregame_date=None):
    """The history-derived half of add_derived: past-games context only.

    * prevN_goals / games_since_goal - past scored labels shifted one row per
      player, strictly earlier games only.
    * days_since_game (per player), club_rest_days / opp_rest_days (per club)
    * shot-* / rN_* / ewm_* / career_* - prior-games-only shot, TOI and
      shooting-talent block from the raw boxscore store (see shot_features);
      never includes the current game's line.
    """
    frame = frame.sort_values(["player_id", "date"]).reset_index(drop=True)
    n_rows = len(frame)
    player = frame.groupby("player_id", sort=False)

    shifted_label = player["scored"].shift(1)
    for window in (2, 3):
        frame[f"prev{window}_goals"] = shifted_label.groupby(frame["player_id"], sort=False).transform(
            lambda series: series.rolling(window, min_periods=1).sum()
        )
    frame["games_since_goal"] = shifted_label.groupby(frame["player_id"], sort=False).transform(_since_last_goal)
    frame["days_since_game"] = (pd.to_datetime(frame["date"]) - pd.to_datetime(player["date"].shift(1))).dt.days

    # Rest per club appearance; a club's rate context already carried its own
    # table rows, the rest days are what the player rows were missing.
    schedule = (
        teams[["date", "team_abbrev"]]
        .drop_duplicates(["date", "team_abbrev"])
        .sort_values(["team_abbrev", "date"])
        .reset_index(drop=True)
    )
    rest = schedule.groupby("team_abbrev", sort=False)["date"].transform(
        lambda series: (pd.to_datetime(series) - pd.to_datetime(series.shift(1))).dt.days
    )
    schedule = schedule.assign(rest_days=rest)

    frame = frame.merge(
        schedule[["date", "team_abbrev", "rest_days"]].rename(columns={"team_abbrev": "club"}),
        on=["date", "club"],
        how="left",
        validate="many_to_one",
    )
    frame = frame.rename(columns={"rest_days": "club_rest_days"})
    opp_rest = schedule[["date", "team_abbrev", "rest_days"]].rename(
        columns={"team_abbrev": "opp", "rest_days": "opp_rest_days"}
    )
    frame = frame.merge(
        opp_rest,
        on=["date", "opp"],
        how="left",
        validate="many_to_one",
    )

    # Prior-games-only shot / TOI / shooting block. The supabase (ledger)
    # source computes it from the ledger's per-game box score columns
    # (ledger_shot_features, the same call the nightly publisher makes);
    # frames without those columns must already carry the published block.
    # The sqlite source computes it from the raw store's player_games.
    if source == "supabase":
        if set(LEDGER_RAW_COLUMNS) <= set(frame.columns):
            frame = frame.drop(columns=SHOT_FEATURES, errors="ignore").merge(
                ledger_shot_features(frame, pregame_date=pregame_date),
                on=["date", "player_id"],
                how="left",
                validate="many_to_one",
            )
        missing = sorted(set(SHOT_FEATURES) - set(frame.columns))
        if missing:
            raise RuntimeError(
                f"source=supabase but the rows carry neither the ledger box score columns "
                f"{LEDGER_RAW_COLUMNS} nor the shot block {missing}"
            )
    else:
        # The snapshot rows may already carry the published shot columns;
        # the sqlite source computes the block itself, so never merge onto
        # its own names.
        frame = frame.drop(columns=SHOT_FEATURES, errors="ignore")
        frame = frame.merge(
            shot_features(),
            on=["date", "player_id"],
            how="left",
            validate="many_to_one",
        )

    # ppg for ledger rows that only carry the per-game PP goals.
    frame = fill_ppg(frame)

    # V9 stage 2: method-b projected units + prior-only linemate quality.
    frame = add_projected_lineup_features(frame)

    if len(frame) != n_rows:
        raise RuntimeError(f"add_history_features changed row count: {n_rows} -> {len(frame)}")
    suffixes = [col for col in frame.columns if col.endswith(("_x", "_y"))]
    if suffixes:
        raise RuntimeError(f"add_history_features leaked merge suffix columns: {suffixes}")
    return frame


def add_projected_lineup_features(frame):
    """The V9 stage-2 projected-units merge, split out of
    add_history_features so the daily run's small-table path can run it
    too: the same-day linemate priors need only the day's own rows (lineup
    units + rates live on the live snapshot rows), never the history."""
    # V9 stage 2: method-b projected units + prior-only linemate quality.
    return frame.merge(
        projected_lineup_features(frame),
        on=["date", "player_id"],
        how="left",
        validate="many_to_one",
    )


RANK_MODES = ("group", "day", "fabricated")
RANK_RATES = ("gpg", "hgpg", "five_gpg", "ppg")


def fabricated_groups(frame):
    """Tims-like groups for dates that have none (before 2021-12-09, and any
    day the challenge skipped), so the within-group ranks exist there too.

    Each date's players are ordered by a tier score (hgpg, falling back to
    gpg, highest first) and cut into contiguous groups 1, 2, 3; everyone
    after them is left out, as on a real challenge day. Group sizes are each
    group's median share of the day's players on the real challenge days.
    Real groups are never replaced. Returns the group per row (0 = none).
    """
    tims = frame["tims"].fillna(0).astype(int)
    day_size = frame.groupby("date")["player_id"].transform("size")
    real_days = frame.loc[tims.isin([1, 2, 3]), "date"].unique()
    on_real = frame["date"].isin(real_days)
    if not len(real_days):
        return tims
    shares = []
    for group in (1, 2, 3):
        per_day = (tims[on_real] == group).groupby(frame.loc[on_real, "date"]).mean()
        shares.append(float(per_day.median()))
    score = pd.to_numeric(frame["hgpg"], errors="coerce").fillna(pd.to_numeric(frame["gpg"], errors="coerce"))
    order = score.fillna(-np.inf).groupby(frame["date"]).rank(method="first", ascending=False)
    cut1 = (day_size * shares[0]).round()
    cut2 = cut1 + (day_size * shares[1]).round()
    cut3 = cut2 + (day_size * shares[2]).round()
    fabricated = np.select([order <= cut1, order <= cut2, order <= cut3], [1, 2, 3], default=0)
    fabricated = pd.Series(fabricated, index=frame.index)
    # How close the rule comes to the real groups, measured on the real days.
    real_rows = on_real & tims.isin([1, 2, 3])
    if real_rows.any():
        agree = (fabricated[real_rows] == tims[real_rows]).mean()
        print(
            f"fabricated groups: shares g1/g2/g3 = {shares[0]:.3f}/{shares[1]:.3f}/{shares[2]:.3f} of each day's "
            f"players; the rule puts {agree:.1%} of real group rows in their real group",
            flush=True,
        )
    return tims.where(on_real, fabricated)


def add_rank_features(frame, mode="group", pool=None):
    """The same-day half of add_derived: rank_* percentiles of the four
    rates. Only that day's pre-game stats enter the ranking, and a
    date-blocked fold holds the whole slate out together, so no train row
    ever contributes to a test row's rank.

    group      - within the day's real tims group (the original rule);
                 rows outside a group, and every day before the challenge
                 began, get no rank
    day        - within everyone playing that day, for every row
    fabricated - within the real group, or within a Tims-like group
                 (fabricated_groups) on days with none; a live slate always
                 has real groups, so live this is the same as group

    ``pool`` (day mode only) is a boolean mask of the rows that make up each
    day's ranking population. Training leaves it None: every row played.
    The daily run passes live_rank_pool, because the morning snapshot also
    lists injured and scratched skaters; rows outside the pool are placed
    where they would fall among the pool, so they still get a rank.
    """
    if mode not in RANK_MODES:
        raise ValueError(f"unknown rank mode: {mode}")
    n_rows = len(frame)
    if mode == "day":
        for col in RANK_RATES:
            if pool is None:
                frame[f"rank_{col}"] = frame.groupby("date")[col].rank(pct=True)
            else:
                frame[f"rank_{col}"] = _rank_against_pool(frame, col, pool)
    else:
        group = frame["tims"] if mode == "group" else fabricated_groups(frame)
        keys = [frame["date"], group]
        in_group = group.isin([1, 2, 3])
        for col in RANK_RATES:
            frame[f"rank_{col}"] = frame[col].where(in_group).groupby(keys).rank(pct=True)

    if len(frame) != n_rows:
        raise RuntimeError(f"add_rank_features changed row count: {n_rows} -> {len(frame)}")
    return frame


def _rank_against_pool(frame, col, pool):
    """Day percentile of ``col`` against the date's ``pool`` rows.

    Pool rows get exactly groupby("date").rank(pct=True) over the pool.
    Every other row gets the percentile it would have if it joined the pool
    (average rank among ties, out of pool size + 1). NaN stays NaN."""
    pool = pd.Series(pool, index=frame.index).fillna(False).astype(bool)
    values = pd.to_numeric(frame[col], errors="coerce")
    out = pd.Series(np.nan, index=frame.index, dtype=float)
    out[pool] = values[pool].groupby(frame.loc[pool, "date"]).rank(pct=True)
    outside = ~pool & values.notna()
    for date in frame.loc[outside, "date"].unique():
        on_date = frame["date"] == date
        ref = np.sort(values[pool & on_date].dropna().to_numpy())
        idx = frame.index[outside & on_date]
        v = values[idx].to_numpy()
        less = np.searchsorted(ref, v, side="left")
        equal = np.searchsorted(ref, v, side="right") - less
        out[idx] = (less + (equal + 2) / 2) / (len(ref) + 1)
    return out


def live_rank_pool(frame):
    """The live slate rows that match training's ranking population (the
    skaters who play): not INJURED, and on a projected line, except that a
    club with no projected line that day keeps all its healthy skaters."""
    pool = pd.Series(True, index=frame.index)
    if "injury_status" in frame.columns:
        pool &= frame["injury_status"].astype(str).str.upper().ne("INJURED")
    if "lineup_status" in frame.columns and "club" in frame.columns:
        projected = frame["lineup_status"].astype(str).str.upper().eq("PROJECTED")
        # dropna=False: a slate row with no club (no published feature row)
        # must not turn the mask into floats
        club_has = projected.groupby([frame["date"], frame["club"]], dropna=False).transform("any")
        pool &= projected | ~club_has.fillna(False).astype(bool)
    return pool


def vocabulary(frame, features=DEFAULT_FEATURES):
    """{categorical column: sorted string values} seen in ``frame``."""
    return {col: sorted(set(frame[col].dropna().astype(str))) for col in features.categorical}


def encode(frame, vocab, features=DEFAULT_FEATURES):
    """The model matrix for ``frame`` on a fixed category vocabulary.

    Columns come out in ``features.all`` order. Categorical values outside
    ``vocab`` become NaN (HistGradientBoosting and LightGBM split on missing
    natively; the logistic member only reads the numeric block), and every
    categorical carries the full vocabulary as its categories, so codes line
    up between training and prediction.
    """
    x = frame[features.all].copy()
    for col in features.categorical:
        values = x[col].astype(str)
        allowed = vocab.get(col, [])
        x[col] = pd.Categorical(values.where(values.isin(allowed)), categories=allowed)
    return x


def categorise(train, test, features=DEFAULT_FEATURES):
    """Train and test matrices encoded on the training vocabulary only."""
    vocab = vocabulary(train, features)
    return encode(train, vocab, features), encode(test, vocab, features)


def training_frame(players, teams, goalies, source="supabase", starters=None, pregame_date=None, rank_mode="group"):
    """The one feature build: join (build_frame) then every derived feature
    (add_derived). Training, the backtest and the nightly publisher all call
    this; the publisher passes ``pregame_date`` for its not-yet-played slate
    rows."""
    frame = build_frame(players, teams, goalies, source=source, starters=starters)
    return add_derived(frame, teams, source=source, pregame_date=pregame_date, rank_mode=rank_mode)

"""Unit tests for the Storage ledger + the daily run's features path.

Covers:
* ml_ledger: season split (COVID exceptions), materialize, deterministic
  gzip round-trip sizes (the change detector push relies on);
* run_daily_picks.features_rows: shape guard (the transition probe);
* run_daily_picks._merge_features / load_prediction_tables' features path;
* publish_daily_features.compute_features: the exact frame pipeline over a
  tiny synthetic ledger, with the NHL schedule stubbed.
"""

import importlib.util
import os
import sqlite3
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "smartscore"))
sys.path.insert(1, str(ROOT / "ml"))

patcher = patch("supabase.create_client", return_value=MagicMock())
patcher.start()


def _load(name):
    """Import once, reuse everywhere: re-executing a module that another
    test file already imported REPLACES it in sys.modules, silently
    detaching that file's monkeypatch targets (a test that
    patches ml_data.RAW_DB on the object IT imported - a re-exec'd twin
    would read the unpatched default and fail CI-only, where
    data/raw_nhl.sqlite does not exist)."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / "ml" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


mls = _load("ml_history_store")
ml = _load("ml_ledger")
pdf = _load("publish_daily_features")
rdp = _load("run_daily_picks")
model = _load("ml_features")

PLAYER_TABLE = "Player-Snapshots-backtrack-prod"
TEAM_TABLE = "Team-Stats-backtrack-prod"


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("ML_HISTORY_BACKEND", "sqlite")
    monkeypatch.setenv("ML_HISTORY_DB", str(tmp_path / "ml_history.sqlite"))
    monkeypatch.delenv("ML_HISTORY_DUAL_WRITE", raising=False)
    return mls


# ------------------------------------------------------------- ledger split


@pytest.mark.usefixtures("store")
def test_split_materialize_roundtrip(tmp_path):
    mls.upsert_rows(
        PLAYER_TABLE,
        [
            {"date": "2024-11-01", "player_id": 1, "name": "A", "game_shots": 2},
            {"date": "2025-11-01", "player_id": 1, "name": "A", "game_shots": 3},
            {"date": "2020-08-15", "player_id": 2, "name": "B", "game_shots": 1},  # COVID bubble
        ],
    )
    mls.upsert_rows(
        TEAM_TABLE,
        [
            {"season": "20242025", "team_abbrev": "TOR", "game_id": 9, "date": "2024-11-01", "tgpg": 3.0},
            {"season": "20252026", "team_abbrev": "TOR", "game_id": 10, "date": "2025-11-01", "tgpg": 3.1},
        ],
    )
    parts = ml.split_seasons(os.environ["ML_HISTORY_DB"], tmp_path / "split")
    assert sorted(parts) == ["20192020", "20242025", "20252026"]
    merged = ml.materialize(parts, tmp_path / "working.sqlite")
    con = sqlite3.connect(merged)
    counts = {t: con.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0] for t in mls.TABLE_MAP.values()}
    con.close()
    assert counts["player_snapshots_backtrack"] == 3
    assert counts["team_stats_backtrack"] == 2


class _FakeBucket:
    """In-memory stand-in for the Storage bucket: list/download/upload."""

    def __init__(self, files):
        self.files = dict(files)
        self.downloads = []

    def list(self, prefix):
        return [
            {"name": key.rsplit("/", 1)[1], "metadata": {"size": len(data)}}
            for key, data in self.files.items()
            if key.startswith(prefix + "/")
        ]

    def download(self, key):
        self.downloads.append(key)
        return self.files[key]

    def upload(self, key, payload, options=None):
        self.files[key] = payload


@pytest.mark.usefixtures("store")
def test_pull_downloads_only_seasons_missing_from_the_cache(tmp_path, monkeypatch):
    mls.upsert_rows(
        PLAYER_TABLE,
        [
            {"date": "2024-11-01", "player_id": 1, "name": "A", "game_shots": 2},
            {"date": "2025-11-01", "player_id": 1, "name": "A", "game_shots": 3},
        ],
    )
    parts = ml.split_seasons(os.environ["ML_HISTORY_DB"], tmp_path / "split")
    bucket = _FakeBucket({ml._key(season): ml._gzipped(path).read_bytes() for season, path in parts.items()})
    monkeypatch.setattr(ml, "_storage", lambda: bucket)
    monkeypatch.setattr(ml, "LEDGER_CACHE_DIR", tmp_path / "cache")

    ml.pull(tmp_path / "work1")
    assert sorted(bucket.downloads) == [ml._key("20242025"), ml._key("20252026")]

    bucket.downloads.clear()
    ml.pull(tmp_path / "work2")
    assert bucket.downloads == []  # everything served from the cache

    # A changed current season (different size) is the only download.
    mls.upsert_rows(PLAYER_TABLE, [{"date": "2025-11-02", "player_id": 2, "name": "B", "game_shots": 1}])
    parts = ml.split_seasons(os.environ["ML_HISTORY_DB"], tmp_path / "split2")
    bucket.files[ml._key("20252026")] = ml._gzipped(parts["20252026"]).read_bytes()
    working = ml.pull(tmp_path / "work3")
    assert bucket.downloads == [ml._key("20252026")]
    con = sqlite3.connect(working)
    assert con.execute('SELECT COUNT(*) FROM "player_snapshots_backtrack"').fetchone()[0] == 3
    con.close()


@pytest.mark.usefixtures("store")
def test_push_refreshes_the_cache_so_the_next_pull_downloads_nothing(tmp_path, monkeypatch):
    mls.upsert_rows(PLAYER_TABLE, [{"date": "2025-11-01", "player_id": 1, "name": "A", "game_shots": 3}])
    bucket = _FakeBucket({})
    monkeypatch.setattr(ml, "_storage", lambda: bucket)
    monkeypatch.setattr(ml, "LEDGER_CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(ml, "LEDGER_WORK_DIR", tmp_path / "ledger")

    pushed = ml.push(os.environ["ML_HISTORY_DB"])
    assert pushed["20252026"][0] == "uploaded"
    ml.pull(tmp_path / "work")
    assert bucket.downloads == []


@pytest.mark.usefixtures("store")
def test_goalie_box_score_columns_survive_split_and_materialize(tmp_path):
    row = {"date": "2026-11-01", "game_id": 2026020100, "player_id": 30, "team_abbrev": "MTL", "started": 1}
    mls.upsert_rows(
        "Goalie-Starts-prod", [{**row, "shots_against": 30, "saves": 28, "goals_against": 2, "decision": "W"}]
    )
    parts = ml.split_seasons(os.environ["ML_HISTORY_DB"], tmp_path / "split")
    merged = ml.materialize(parts, tmp_path / "working.sqlite")
    con = sqlite3.connect(merged)
    got = con.execute("SELECT shots_against, saves, goals_against, decision FROM goalie_starts").fetchall()
    con.close()
    assert got == [(30, 28, 2, "W")]


@pytest.mark.usefixtures("store")
def test_gzip_deterministic_same_bytes(tmp_path):
    """push()'s change detector: an unchanged season re-compresses to the
    identical byte count."""
    mls.upsert_rows(PLAYER_TABLE, [{"date": "2024-11-01", "player_id": 1, "name": "A"}])
    parts = ml.split_seasons(os.environ["ML_HISTORY_DB"], tmp_path / "a")
    size_a = ml._gzipped(parts["20242025"]).stat().st_size
    size_b = ml._gzipped(parts["20242025"]).stat().st_size
    assert size_a == size_b


def test_season_of_covid_exceptions():
    assert ml.season_of("2020-08-15") == "20192020"
    assert ml.season_of("2021-07-15") == "20202021"
    assert ml.season_of("2026-11-18") == "20262027"
    assert ml.season_of("2026-06-15") == "20252026"


# ------------------------------------------------------- features probe/merge


@pytest.mark.usefixtures("store")
def test_features_rows_shape_guard(monkeypatch):
    fake_client = MagicMock(name="supabase_admin")
    # a stub answering with a non-features shape (the pre-migration /
    # default-fake case) must fall back, not crash
    fake_client.table.return_value.select.return_value.eq.return_value.execute.return_value.data = [
        {"id": 1, "date": "2026-11-19"}
    ]
    monkeypatch.setattr(rdp, "SUPABASE_ADMIN_CLIENT", fake_client)
    assert rdp.features_rows("2026-11-19") is None


@pytest.mark.usefixtures("store")
def test_merge_features_resolves_club(monkeypatch):
    today = pd.DataFrame(
        [
            {"date": "2026-11-19", "player_id": 1, "name": "A", "home": True, "tims": 1, "scored": None},
        ]
    )
    features = pd.DataFrame(
        [
            {
                "date": "2026-11-19",
                "player_id": 1,
                "name": "A",
                "club": "TOR",
                "opp": "BOS",
                **{col: 0.5 for col in model.SHOT_FEATURES},
                **{col: 1.0 for col in pdf.STREAK_COLUMNS},
            }
        ]
    )
    merged = rdp._merge_features(today, features, "2026-11-19")
    assert merged.iloc[0]["team_abbrev"] == "TOR"
    assert merged.iloc[0]["opponent_abbrev"] == "BOS"
    assert merged.iloc[0]["sd_shots_pg"] == 0.5
    assert merged.iloc[0]["club_rest_days"] == 1.0


# ------------------------------------------------- the nightly feature compute


@pytest.mark.usefixtures("store")
def test_compute_features_over_synthetic_ledger(monkeypatch):
    """The full publisher pipeline over a tiny ledger with a stubbed NHL
    schedule: the published row must carry the EXACT values the training
    core computes for the synthetic pre-game row."""
    D = "2026-11-19"
    # ledger: player 1 scored 1 goal on 3 shots in ONE prior game on 11-17,
    # for TOR. add_derived over [prior row, synthetic D row] must yield
    # sd_goals_pg=1/1, sd_shots_pg=3/1, prev2_goals=1 (the prior label),
    # days_since_game=2.
    mls.upsert_rows(
        PLAYER_TABLE,
        [
            {
                "date": "2026-11-17",
                "player_id": 7,
                "name": "Test Player",
                "team_name": "Toronto",
                "home": True,
                "scored": 1,
                "gpg": 1.0,
                "game_shots": 3,
                "game_goals": 1,
                "game_toi_min": 15.0,
                "team_abbrev": "TOR",
                "opponent_abbrev": "MTL",
            }
        ],
    )
    mls.upsert_rows(
        TEAM_TABLE,
        [
            {"season": "20262027", "team_abbrev": "TOR", "game_id": 1, "date": "2026-11-17", "tgpg": 3.0},
        ],
    )
    mls.upsert_rows(
        "Goalie-Snapshots-backtrack-prod",
        [
            {
                "season": "20262027",
                "player_id": 99,
                "team_abbrev": "MTL",
                "team_name": "Montreal",
                "date": "2026-11-17",
                "name": "Test Goalie",
                "gaa": 2.9,
                "save_pct": 0.9,
                "record": "5-2-0",
                "shutouts": 1,
                "games_played": 10,
            }
        ],
    )
    monkeypatch.setattr(rdp, "SUPABASE_ADMIN_CLIENT", MagicMock(name="supabase_admin"))
    schedule = {
        "gameWeek": [
            {
                "date": D,
                "games": [
                    {
                        "gameType": 2,
                        "homeTeam": {"abbrev": "TOR"},
                        "awayTeam": {"abbrev": "MTL"},
                    }
                ],
            }
        ]
    }
    monkeypatch.setattr(pdf.nhl_client, "fetch_schedule", lambda date: schedule)

    published = pdf.compute_features(D, "prod", dry=True)
    assert published is not None and len(published) == 1
    row = published.iloc[0]
    assert row["player_id"] == 7
    assert row["club"] == "TOR"
    assert row["opp"] == "MTL"
    assert row["sd_goals_pg"] == pytest.approx(1.0)
    assert row["sd_shots_pg"] == pytest.approx(3.0)
    assert row["career_games"] == 1
    assert row["prev2_goals"] == 1.0
    assert row["days_since_game"] == 2


@pytest.mark.usefixtures("store")
def test_compute_features_no_slate(monkeypatch):
    monkeypatch.setattr(rdp, "SUPABASE_ADMIN_CLIENT", MagicMock(name="supabase_admin"))
    monkeypatch.setattr(pdf.nhl_client, "fetch_schedule", lambda date: {"gameWeek": []})
    assert pdf.compute_features("2026-11-19", "prod", dry=True) is None


# ------------------------------------------------------------ run features path


def test_load_prediction_tables_features_path(monkeypatch):
    """features_rows returning rows switches load_prediction_tables to the
    features path: history=None, club/opp resolved from the feature rows,
    NO big-table reads."""
    live = pd.DataFrame(
        [
            {
                "date": "2026-11-19",
                "player_id": 1,
                "name": "A",
                "team_name": "Toronto",
                "home": True,
                "tims": 1,
                "scored": None,
                "gpg": 0.5,
                "hgpg": 0.4,
                "five_gpg": 0.6,
                "ppg": 0.1,
                "hppg": 0.2,
                "tgpg": 3.0,
                "otga": 2.5,
                "otshga": 0.5,
                "injury_status": "HEALTHY",
                "injury_desc": "",
                "opp_goalie_name": "G",
                "opp_goalie_team": "MTL",
                "opp_goalie_gaa": 2.9,
                "opp_goalie_save_pct": 0.9,
                "opp_goalie_record": "5-2-0",
                "opp_goalie_shutouts": 1,
                "opp_goalie_games_played": 10,
                "lineup_unit": "F1",
                "lineup_position_group": "F",
                "pp_unit": "POWER PLAY #1",
                "lineup_status": "PROJECTED",
            }
        ]
    )
    features = pd.DataFrame(
        [
            {
                "date": "2026-11-19",
                "player_id": 1,
                "name": "A",
                "club": "TOR",
                "opp": "MTL",
                **{col: 1.0 for col in model.SHOT_FEATURES},
                **{col: 2.0 for col in pdf.STREAK_COLUMNS},
            }
        ]
    )
    monkeypatch.setattr(rdp, "features_rows", lambda on_date, player_ids=None: features)
    monkeypatch.setattr(rdp, "today_live_rows", lambda env, date: live.copy())
    loaded = rdp.load_prediction_tables("prod", "2026-11-19")
    today, players, teams, goalies, history = loaded
    assert history is None
    assert today.iloc[0]["team_abbrev"] == "TOR"
    assert today.iloc[0]["sd_shots_pg"] == 1.0
    # the injected context rows exist for build_frame's merges
    assert not teams.empty and not goalies.empty


def test_inject_today_context_dedupes_club_spellings():
    """The live slate can carry more than one team_name spelling per club;
    the injected context rows must stay one-per-club or build_frame's
    many_to_one season join raises MergeError (seen live: CBJ published two
    spellings; the first features-path run died on it)."""
    today = pd.DataFrame(
        [
            {
                "date": "2026-11-21",
                "player_id": 1,
                "name": "A",
                "team_name": "Columbus",
                "team_abbrev": "CBJ",
                "opponent_abbrev": "TOR",
                "tgpg": 3.0,
                "otga": 2.5,
                "otshga": 0.5,
                "home": True,
            },
            {
                "date": "2026-11-21",
                "player_id": 2,
                "name": "B",
                "team_name": "Columbus Blue Jackets",
                "team_abbrev": "CBJ",
                "opponent_abbrev": "TOR",
                "tgpg": 3.0,
                "otga": 2.5,
                "otshga": 0.5,
                "home": True,
            },
        ]
    )
    empty_teams = pd.DataFrame(columns=rdp.TEAM_FETCH_COLUMNS)
    empty_goalies = pd.DataFrame(columns=rdp.GOALIE_FETCH_COLUMNS)
    teams, goalies = rdp._inject_today_context(empty_teams, empty_goalies, today, "2026-11-21")
    assert len(teams) == 1
    assert teams.iloc[0]["team_abbrev"] == "CBJ"
    assert len(goalies) == 1


def test_features_rows_pages_past_the_1000_row_cap(monkeypatch):
    """PostgREST caps a single read at 1,000 rows: the 2026-11-21 slate's
    2,127 feature rows truncated silently and 506 live players lost their
    features (Caufield/Thompson/Barkov reshuffled the picks). The reader
    must page - and with the slate filter, fetch exactly the slate."""

    class FakePager:
        def __init__(self):
            self.calls = []

        def table(self, name):
            assert name == "ML-Daily-Features-prod"
            return self

        def select(self, cols):
            return self

        def eq(self, col, val):
            return self

        def in_(self, col, ids):
            self.ids = ids
            return self

        def range(self, lo, hi):
            self.calls.append((lo, hi))
            return self

        def execute(self):
            n_total = 2127
            lo = self.calls[-1][0]
            page = [
                {
                    "date": "2026-11-21",
                    "player_id": 1000 + i,
                    "club": "TOR",
                    "opp": "MTL",
                    "ppg": None,
                    **{c: 0.5 for c in model.SHOT_FEATURES},
                    **{c: 1.0 for c in pdf.STREAK_COLUMNS},
                }
                for i in range(lo, min(lo + 1000, n_total))
            ]
            if getattr(self, "ids", None) is not None:  # PostgREST honours the in_ filter
                page = [r for r in page if r["player_id"] in set(self.ids)]
            result = MagicMock()
            result.data = page
            return result

    pager = FakePager()
    monkeypatch.setattr(rdp, "SUPABASE_ADMIN_CLIENT", pager)
    rows = rdp.features_rows("2026-11-21", player_ids=list(range(1000, 2127)))
    assert len(rows) == 1127  # the in_-filtered tail that the first page used to lose
    assert pager.calls[0] == (0, 999) and pager.calls[1] == (1000, 1999)


@pytest.mark.usefixtures("store")
def test_materialize_tolerates_season_files_older_than_a_table(tmp_path):
    """A season file pushed before goalie_starts existed still merges; the
    working db carries the new table, empty."""
    old = tmp_path / "20242025.sqlite"
    con = sqlite3.connect(old)
    con.executescript(mls.SCHEMA.split('CREATE TABLE IF NOT EXISTS "goalie_starts"')[0])
    con.execute("INSERT INTO player_snapshots_backtrack (date, player_id, name) VALUES ('2024-11-01', 1, 'A')")
    con.commit()
    con.close()
    merged = ml.materialize({"20242025": old}, tmp_path / "working.sqlite")
    con = sqlite3.connect(merged)
    assert con.execute("SELECT COUNT(*) FROM player_snapshots_backtrack").fetchone()[0] == 1
    assert con.execute("SELECT COUNT(*) FROM goalie_starts").fetchone()[0] == 0
    con.close()


def test_opposing_goalie_is_always_the_actual_starter():
    goalies = pd.DataFrame(
        {
            "date": ["2026-11-01", "2026-11-01", "2026-11-02", "2026-11-02"],
            "team_abbrev": ["TOR", "TOR", "TOR", "TOR"],
            "player_id": [30, 31, 30, 31],
            "gaa": [2.5, 3.1, 2.5, 3.1],
            "save_pct": [0.91, 0.89, 0.91, 0.89],
            "record": ["5-2-1", "1-3-0", "5-2-1", "1-3-0"],
            "shutouts": [1, 0, 1, 0],
            "games_played": [8, 4, 8, 4],
        }
    )
    starters = pd.DataFrame({"date": ["2026-11-01"], "team_abbrev": ["TOR"], "player_id": [31], "started": [1]})
    actual = model.opposing_goalie_rows(goalies, starters).set_index("date")
    assert actual.loc["2026-11-01", "gaa"] == 3.1  # the backup who actually started
    # no recorded starter that day: no goalie at all, never a most-games stand-in
    assert "2026-11-02" not in actual.index
    with pytest.raises(ValueError, match="player_id"):
        model.opposing_goalie_rows(goalies.drop(columns="player_id"), starters)
    # the deployed daily run passes its projected starter (one row per team-date) as given
    projected = goalies[goalies["player_id"] == 31].drop(columns="player_id")
    assert list(model.opposing_goalie_rows(projected)["gaa"]) == [3.1, 3.1]


@pytest.mark.usefixtures("store")
def test_published_features_match_the_training_frame(monkeypatch):
    """Train/live parity: the features the nightly publisher writes for a
    slate the night before must equal what training rebuilds for the same
    games once they are in the ledger. Both go through
    ml_features.training_frame over the same ledger rows."""
    import ml_data  # noqa: PLC0415

    D = "2026-11-19"
    days = ["2026-11-10", "2026-11-12", "2026-11-14", "2026-11-17", D]
    rng = np.random.default_rng(3)
    players, teams, goalies = [], [], []
    for day in days:
        for club, opp, home in (("TOR", "MTL", True), ("MTL", "TOR", False)):
            teams.append({"season": "20262027", "team_abbrev": club, "game_id": days.index(day) + 1, "date": day})
            goalies.append(
                {
                    "season": "20262027",
                    "player_id": 90 if club == "TOR" else 91,
                    "team_abbrev": club,
                    "date": day,
                    "gaa": 2.5,
                    "save_pct": 0.91,
                    "record": "1-0-0",
                    "shutouts": 0,
                    "games_played": 5,
                }
            )
            for player_id in (7, 8) if club == "TOR" else (17,):
                goals = int(rng.integers(0, 2))
                row = {
                    "date": day,
                    "player_id": player_id,
                    "name": f"p{player_id}",
                    "team_name": "Toronto" if club == "TOR" else "Montreal",
                    "team_abbrev": club,
                    "opponent_abbrev": opp,
                    "home": home,
                    "scored": int(goals > 0),
                    "gpg": 0.3,
                    "ppg": 0.1,
                    "game_goals": goals,
                    "game_shots": int(rng.integers(1, 5)),
                    "game_toi_min": float(rng.uniform(10, 20)),
                }
                if player_id == 8 and day == "2026-11-12":
                    row.update(game_goals=None, game_shots=None, game_toi_min=None)  # box score never landed
                players.append(row)
    mls.upsert_rows(PLAYER_TABLE, players)
    mls.upsert_rows(TEAM_TABLE, teams)
    mls.upsert_rows("Goalie-Snapshots-backtrack-prod", goalies)

    monkeypatch.setattr(rdp, "SUPABASE_ADMIN_CLIENT", MagicMock(name="supabase_admin"))
    schedule = {
        "gameWeek": [
            {"date": D, "games": [{"gameType": 2, "homeTeam": {"abbrev": "TOR"}, "awayTeam": {"abbrev": "MTL"}}]}
        ]
    }
    monkeypatch.setattr(pdf.nhl_client, "fetch_schedule", lambda date: schedule)
    published = pdf.compute_features(D, "prod", dry=True).set_index("player_id").sort_index()

    history = ml_data.load_frames("prod")
    trained = model.training_frame(*history, source="supabase")
    trained = trained[trained["date"] == D].set_index("player_id").sort_index()

    columns = [*model.SHOT_FEATURES, *pdf.STREAK_COLUMNS]
    assert list(published.index) == [7, 8, 17]
    pd.testing.assert_frame_equal(
        published[columns].astype(float), trained[columns].astype(float), check_names=False, check_like=True
    )
    # The game with no box score is left out of player 8's series.
    assert published.loc[8, "career_games"] == 3 and published.loc[7, "career_games"] == 4

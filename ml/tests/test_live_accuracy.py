"""Unit tests for ml/live_accuracy.py (no Supabase: a fake table builder)."""

import pandas as pd
import pytest

import live_accuracy as la


class FakeQuery:
    def __init__(self, db, table):
        self.db, self.table, self.filters, self.op, self.payload, self.start, self.end = (
            db,
            table,
            [],
            "select",
            None,
            0,
            None,
        )

    # builder chain
    def select(self, *_):
        return self

    def order(self, *_):
        return self

    def eq(self, col, value):
        self.filters.append(lambda r: r.get(col) == value)
        return self

    def gte(self, col, value):
        self.filters.append(lambda r: r.get(col) is not None and r.get(col) >= value)
        return self

    def lt(self, col, value):
        self.filters.append(lambda r: r.get(col) is not None and r.get(col) < value)
        return self

    def is_(self, col, _none):
        self.filters.append(lambda r: r.get(col) is None)
        return self

    def in_(self, col, values):
        values = set(values)
        self.filters.append(lambda r: r.get(col) in values)
        return self

    def range(self, start, end):
        self.start, self.end = start, end
        return self

    def upsert(self, rows, on_conflict, ignore_duplicates):
        assert ignore_duplicates and on_conflict == "date,tims,method"
        self.op, self.payload = "upsert", rows
        return self

    def update(self, values):
        self.op, self.payload = "update", values
        return self

    def execute(self):
        rows = self.db.setdefault(self.table, [])
        hit = [r for r in rows if all(f(r) for f in self.filters)]
        if self.op == "upsert":
            keys = {(r["date"], r["tims"], r["method"]) for r in rows}
            for row in self.payload:
                if (row["date"], row["tims"], row["method"]) not in keys:
                    rows.append(dict(row))
            return type("R", (), {"data": []})()
        if self.op == "update":
            for r in hit:
                r.update(self.payload)
            return type("R", (), {"data": []})()
        end = len(hit) if self.end is None else self.end + 1
        return type("R", (), {"data": [dict(r) for r in hit[self.start : end]]})()


class FakeClient:
    def __init__(self, db=None):
        self.db = db or {}

    def table(self, name):
        return FakeQuery(self.db, name)


def slate():
    rows = []
    # group 1: model likes A, hgpg likes B, gpg likes C; D is injured with the best hgpg
    for pid, prob, hgpg, gpg, inj in [
        (1, 0.40, 0.30, 0.20, None),
        (2, 0.35, 0.45, 0.25, None),
        (3, 0.30, 0.35, 0.50, None),
        (4, 0.10, 0.90, 0.90, "INJURIED"),
    ]:
        rows.append(
            dict(
                date="2026-12-17",
                player_id=pid,
                name=f"P{pid}",
                team_name="T",
                tims=1,
                prob=prob,
                hgpg=hgpg,
                gpg=gpg,
                injury_status=inj,
            )
        )
    for tims, base in ((2, 10), (3, 20)):
        for k, prob in enumerate((0.3, 0.2)):
            pid = base + k
            rows.append(
                dict(
                    date="2026-12-17",
                    player_id=pid,
                    name=f"P{pid}",
                    team_name="T",
                    tims=tims,
                    prob=prob,
                    hgpg=prob,
                    gpg=prob,
                    injury_status=None,
                )
            )
    return pd.DataFrame(rows)


def model_picks(sim):
    return sim.loc[sim.groupby("tims")["prob"].idxmax()]


def test_lock_rows_freeze_baselines_with_the_live_rule():
    sim = slate()
    rows = la.lock_rows(sim, model_picks(sim), "2026-12-17", artifact="a.joblib")
    by = {(r["tims"], r["method"]): r for r in rows}
    assert len(rows) == 9
    assert by[(1, "model")]["player_id"] == 1 and by[(1, "model")]["score"] == pytest.approx(0.40)
    assert by[(1, "hgpg")]["player_id"] == 2  # the injured 0.90 is skipped
    assert by[(1, "gpg")]["player_id"] == 3
    assert all(r["scored"] is None and r["source"] == "lock" and r["artifact"] == "a.joblib" for r in rows)


def test_record_is_first_write_wins_then_grade_from_snapshots():
    client = FakeClient()
    sim = slate()
    la.record_lock(sim, model_picks(sim), "2026-12-17", "prod", client=client)
    sim2 = sim.assign(prob=sim["prob"][::-1].values)  # a later final kick must not overwrite
    la.record_lock(sim2, model_picks(sim2), "2026-12-17", "prod", client=client)
    stored = client.db["Pick-Results-prod"]
    assert len(stored) == 9
    assert {r["player_id"] for r in stored if r["method"] == "model" and r["tims"] == 1} == {1}

    client.db["Player-Snapshots-prod"] = [
        {"date": "2026-12-17", "player_id": 1, "scored": 1},
        {"date": "2026-12-17", "player_id": 2, "scored": 0},
        {"date": "2026-12-17", "player_id": 3, "scored": None},  # not graded yet
    ]
    assert la.grade("prod", "2026-12-17", client) == 0  # today is never graded
    assert la.grade("prod", "2026-12-18", client) == 2
    scored = {(r["tims"], r["method"]): r["scored"] for r in stored}
    assert scored[(1, "model")] == 1 and scored[(1, "hgpg")] == 0 and scored[(1, "gpg")] is None


def test_backfill_rebuilds_missing_days_from_historic_picks():
    client = FakeClient(
        {
            "Historic-Picks-prod": [
                {"date": "2026-12-16", "player_id": 9, "name": "Old", "team_name": "T", "tims": 1, "stat": 0.3},
                {"date": "2026-12-17", "player_id": 1, "name": "P1", "team_name": "T", "tims": 1, "stat": 0.4},
            ],
            "Player-Snapshots-prod": slate().drop(columns=["prob"]).to_dict("records"),
        }
    )
    assert la.backfill_missing("prod", "2026-12-18", client) == ["2026-12-17"]  # before LIVE_START skipped
    rows = client.db["Pick-Results-prod"]
    assert {(r["tims"], r["method"]) for r in rows} >= {(1, "model"), (1, "hgpg"), (1, "gpg")}
    assert all(r["source"] == "backfill" for r in rows)
    assert la.backfill_missing("prod", "2026-12-18", client) == []  # idempotent


def _result(date, tims, method, pid, scored):
    return {"date": date, "tims": tims, "method": method, "player_id": pid, "scored": scored}


def test_summarize_per_group_pooled_and_head_to_head():
    rows = [
        _result("2026-12-17", 1, "model", 1, 1),
        _result("2026-12-17", 1, "hgpg", 2, 0),
        _result("2026-12-17", 2, "model", 3, 0),
        _result("2026-12-17", 2, "hgpg", 3, 0),
        _result("2026-12-17", 3, "model", 5, 0),
        _result("2026-12-17", 3, "hgpg", 6, 1),
        _result("2026-12-18", 1, "model", 7, None),
    ]
    s = la.summarize(rows)
    assert s["days"] == 1 and s["ungraded"] == 1
    model = s["methods"]["model"]
    assert model["pooled"]["hits"] == 1 and model["pooled"]["total"] == 3
    assert model["groups"][1]["pct"] == 100.0 and model["groups"][2]["pct"] == 0.0
    h = s["head_to_head"]["hgpg"]
    assert (h["same"], h["differ"], h["wins"], h["losses"]) == (1, 2, 1, 1)
    assert h["p"] == pytest.approx(1.0)
    assert la.summarize(rows, since="2026-12-18")["days"] == 0


def test_sign_test():
    assert la.sign_test_p(0, 0) is None
    assert la.sign_test_p(10, 0) == pytest.approx(2 / 2**10)


def test_report_renders_with_and_without_data():
    empty = la.report([], "2026-12-18")
    assert "no graded days yet" in empty
    rows = [_result("2026-12-17", g, m, g, 1 if m == "model" else 0) for g in (1, 2, 3) for m in la.METHODS]
    text = la.report(rows, "2026-12-18")
    assert "| model | 100.0% (3/3)" in text and "backtest (model) | 30.1%" in text
    assert "Live model vs backtest: +69.9 pts" in text

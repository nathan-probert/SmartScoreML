"""Live pick accuracy: record each day's locked #1 pick per Tims group, grade
it, and report how the model is doing live against hgpg, gpg and the backtest.

Table ``Pick-Results-{env}`` (migration in SmartScore), one row per
(date, tims, method):

  * ``model`` - the ML pick, the same player Historic-Picks records;
  * ``hgpg`` / ``gpg`` - the group's top player by that stat, picked from the
    same scored slate at the same moment with the same rule
    (ml_eval.deployed_picks: highest value among the non-injured members).

Three steps:

  * record (``record_lock``) - called by run_daily_picks on the day's final
    run, right after the Historic-Picks write. Freezing the baselines at the
    lock keeps them honest: a later snapshot refresh can carry stats from
    games that finished that day.
  * backfill (``backfill_missing``) - any date >= LIVE_START that Historic-Picks
    has but Pick-Results does not (the lock-time write failed, or the day
    predates this table) is rebuilt from Historic-Picks + Player-Snapshots,
    marked source='backfill'.
  * grade (``grade``) - fills ``scored`` for past dates from
    Player-Snapshots-prod, which SmartScore's first run of the day marks.

``python ml/live_accuracy.py --env prod`` runs backfill + grade + report and
appends the report to $GITHUB_STEP_SUMMARY. ``--no-write`` only reports.
The deciding metric is #1-pick accuracy per Tims group; the pooled number is
what the backtest's ~30.1% is measured on.
"""

import argparse
import datetime
import math
import os
import sys

import numpy as np
import pandas as pd

METHODS = ("model", "hgpg", "gpg")
GROUPS = (1, 2, 3)
SOURCE_ENV = "prod"  # Player-Snapshots is read from prod whatever the write env
# The first day the picks were locked at lineup time (SmartScore #197).
LIVE_START = "2026-12-17"
# Pooled #1-pick accuracy of the deployed rule in the walk-forward backtest.
BACKTEST_PCT = 30.1
PAGE = 1000


def _client():
    from ml_config import SUPABASE_ADMIN_CLIENT  # noqa: PLC0415 (lazy: tests inject a fake)

    return SUPABASE_ADMIN_CLIENT


def results_table(env):
    return f"Pick-Results-{env}"


def _clean(value):
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _row(on_date, method, pick, score_col, artifact, source):
    score = _clean(pick.get(score_col))
    return {
        "date": on_date,
        "tims": int(pick["tims"]),
        "method": method,
        "player_id": int(pick["player_id"]),
        "name": _clean(pick.get("name")),
        "team_name": _clean(pick.get("team_name")),
        "score": None if score is None else float(score),
        "scored": None,
        "artifact": artifact,
        "source": source,
    }


def baseline_picks(slate):
    """hgpg and gpg #1 per group, with the live pick rule."""
    import ml_eval  # noqa: PLC0415 (pulls in the model stack; keep the CLI boot light)

    out = {}
    for method in ("hgpg", "gpg"):
        if method not in slate.columns:
            out[method] = pd.DataFrame()
            continue
        frame = slate.copy()
        frame[method] = pd.to_numeric(frame[method], errors="coerce")
        out[method] = ml_eval.deployed_picks(frame, method)
    return out


def lock_rows(sim, picks, on_date, artifact=None, source="lock"):
    """The Pick-Results rows for one locked day: the model's picks (already
    chosen, the Historic-Picks top 3) plus the baselines from the same slate."""
    rows = []
    for _, pick in picks.iterrows():
        row = _row(on_date, "model", pick, "prob", artifact, source)
        if row["score"] is not None:
            row["score"] = float(np.clip(row["score"], 0.0, 1.0))  # the published stat
        rows.append(row)
    day = sim[sim["date"].astype(str) == on_date] if "date" in sim.columns else sim
    for method, chosen in baseline_picks(day).items():
        for _, pick in chosen.iterrows():
            rows.append(_row(on_date, method, pick, method, artifact, source))
    return rows


def insert_rows(rows, env, client=None):
    """Insert, keeping any row already stored for (date, tims, method): the
    first record of a day stands, repeat final kicks are no-ops."""
    if not rows:
        return 0
    client = client or _client()
    client.table(results_table(env)).upsert(rows, on_conflict="date,tims,method", ignore_duplicates=True).execute()
    return len(rows)


def record_lock(sim, picks, on_date, env, artifact=None, client=None):
    rows = lock_rows(sim, picks, on_date, artifact=artifact)
    insert_rows(rows, env, client)
    methods = sorted({r["method"] for r in rows})
    print(f"{results_table(env)}: recorded {len(rows)} #1 picks for {on_date} ({', '.join(methods)})", flush=True)
    return rows


# ------------------------------------------------------------------ reads


def _select_all(query_factory):
    rows, start = [], 0
    while True:
        batch = query_factory().range(start, start + PAGE - 1).execute().data or []
        rows.extend(batch)
        if len(batch) < PAGE:
            return rows
        start += PAGE


def fetch_results(env, client=None):
    client = client or _client()
    return _select_all(lambda: client.table(results_table(env)).select("*").order("date"))


def snapshot_rows(on_date, columns, player_ids=None, client=None):
    client = client or _client()
    table = f"Player-Snapshots-{SOURCE_ENV}"

    def query():
        q = client.table(table).select(columns).eq("date", on_date)
        if player_ids is not None:
            q = q.in_("player_id", list(player_ids))
        return q.order("player_id")

    return _select_all(query)


# ------------------------------------------------------------------ backfill


def backfill_missing(env, today, client=None, since=LIVE_START):
    """Rebuild days Historic-Picks has but Pick-Results lacks (date >= since)."""
    client = client or _client()
    history = (
        client.table(f"Historic-Picks-{env}").select("date,player_id,name,team_name,tims,stat").gte("date", since)
    ).execute().data or []
    have = {r["date"] for r in fetch_results(env, client)}
    written = []
    for on_date in sorted({r["date"] for r in history if r.get("date")} - have):
        if on_date > today:
            continue
        model = pd.DataFrame([r for r in history if r["date"] == on_date])
        rows = [_row(on_date, "model", pick, "stat", None, "backfill") for _, pick in model.iterrows()]
        slate = pd.DataFrame(
            snapshot_rows(on_date, "date,player_id,name,team_name,tims,gpg,hgpg,injury_status", client=client)
        )
        if not slate.empty:
            for method, chosen in baseline_picks(slate).items():
                rows.extend(_row(on_date, method, pick, method, None, "backfill") for _, pick in chosen.iterrows())
        insert_rows(rows, env, client)
        written.append(on_date)
        print(f"{results_table(env)}: backfilled {len(rows)} rows for {on_date} from Historic-Picks", flush=True)
    return written


# ------------------------------------------------------------------ grade


def grade(env, today, client=None):
    """Copy `scored` from Player-Snapshots-prod onto ungraded past rows.
    Rows whose snapshot is ungraded or gone (postponed game) stay null."""
    client = client or _client()
    pending = (
        client.table(results_table(env)).select("date,tims,method,player_id").is_("scored", None).lt("date", today)
    ).execute().data or []
    graded = 0
    for on_date in sorted({r["date"] for r in pending}):
        day = [r for r in pending if r["date"] == on_date]
        ids = sorted({int(r["player_id"]) for r in day})
        snaps = snapshot_rows(on_date, "player_id,scored", ids, client)
        scored = {int(s["player_id"]): s["scored"] for s in snaps if s.get("scored") is not None}
        for r in day:
            value = scored.get(int(r["player_id"]))
            if value is None:
                continue
            (
                client.table(results_table(env))
                .update({"scored": int(value)})
                .eq("date", on_date)
                .eq("tims", r["tims"])
                .eq("method", r["method"])
                .execute()
            )
            graded += 1
    print(f"{results_table(env)}: graded {graded} of {len(pending)} pending rows", flush=True)
    return graded


# ------------------------------------------------------------------ report


def _rate(hits, total):
    if not total:
        return {"hits": 0, "total": 0, "pct": None, "se": None}
    p = hits / total
    return {"hits": int(hits), "total": int(total), "pct": 100 * p, "se": 100 * math.sqrt(p * (1 - p) / total)}


def sign_test_p(wins, losses):
    """Two-sided exact binomial p for wins vs losses at 50/50."""
    n = wins + losses
    if n == 0:
        return None
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def summarize(rows, since=None):
    """Accuracy per method (pooled and per group) over graded rows, plus the
    model-vs-hgpg record on group-days where they picked different players."""
    frame = pd.DataFrame(rows)
    out = {"days": 0, "ungraded": 0, "methods": {}, "head_to_head": {}}
    if frame.empty:
        return out
    if since:
        frame = frame[frame["date"] >= since]
    out["ungraded"] = int(frame["scored"].isna().sum())
    graded = frame[frame["scored"].notna()].copy()
    graded["scored"] = graded["scored"].astype(int)
    out["days"] = int(graded.loc[graded["method"] == "model", "date"].nunique())
    for method in METHODS:
        sub = graded[graded["method"] == method]
        out["methods"][method] = {
            "pooled": _rate(sub["scored"].sum(), len(sub)),
            "groups": {
                g: _rate(sub.loc[sub["tims"] == g, "scored"].sum(), int((sub["tims"] == g).sum())) for g in GROUPS
            },
        }
    for rival in ("hgpg", "gpg"):
        pair = graded[graded["method"] == "model"].merge(
            graded[graded["method"] == rival], on=["date", "tims"], suffixes=("_m", "_r")
        )
        differ = pair[pair["player_id_m"] != pair["player_id_r"]]
        wins = int(((differ["scored_m"] == 1) & (differ["scored_r"] == 0)).sum())
        losses = int(((differ["scored_m"] == 0) & (differ["scored_r"] == 1)).sum())
        out["head_to_head"][rival] = {
            "same": int(len(pair) - len(differ)),
            "differ": int(len(differ)),
            "wins": wins,
            "losses": losses,
            "p": sign_test_p(wins, losses),
        }
    return out


def _fmt(rate):
    if not rate["total"]:
        return "-"
    return f"{rate['pct']:.1f}% ({rate['hits']}/{rate['total']})"


def render(summary, title, backtest_pct=BACKTEST_PCT):
    lines = [f"### {title}", ""]
    if not summary["days"]:
        lines.append(f"- no graded days yet ({summary['ungraded']} rows waiting on results)")
        return "\n".join(lines) + "\n"
    lines += [
        f"{summary['days']} graded day(s); {summary['ungraded']} row(s) still ungraded.",
        "",
        "| Method | Pooled #1 pick | Tims 1 | Tims 2 | Tims 3 |",
        "|---|---|---|---|---|",
    ]
    for method in METHODS:
        m = summary["methods"][method]
        cells = [_fmt(m["groups"][g]) for g in GROUPS]
        lines.append(f"| {method} | {_fmt(m['pooled'])} | " + " | ".join(cells) + " |")
    lines.append(f"| backtest (model) | {backtest_pct:.1f}% | | | |")
    model = summary["methods"]["model"]["pooled"]
    if model["total"]:
        gap = model["pct"] - backtest_pct
        lines += [
            "",
            f"- Live model vs backtest: {gap:+.1f} pts "
            f"(live 95% CI ±{1.96 * model['se']:.1f} pts on {model['total']} picks)",
        ]
    for rival, h in summary["head_to_head"].items():
        p = "-" if h["p"] is None else f"{h['p']:.2f}"
        lines.append(
            f"- Model vs {rival}: same player on {h['same']} group-days; where they differ the model won "
            f"{h['wins']}, lost {h['losses']} (sign test p={p})"
        )
    return "\n".join(lines) + "\n"


def season_start(today):
    year, month = int(today[:4]), int(today[5:7])
    return f"{year if month >= 8 else year - 1}-08-01"


def report(rows, today, backtest_pct=BACKTEST_PCT):
    last30 = (datetime.date.fromisoformat(today) - datetime.timedelta(days=30)).isoformat()
    parts = [
        "## Live #1-pick accuracy",
        "",
        render(summarize(rows), "Since tracking began", backtest_pct),
        render(summarize(rows, season_start(today)), "This season", backtest_pct),
        render(summarize(rows, last30), "Last 30 days", backtest_pct),
    ]
    return "\n".join(parts)


def today_et():
    import pytz  # noqa: PLC0415

    return datetime.datetime.now(pytz.timezone("America/Toronto")).strftime("%Y-%m-%d")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--env", choices=("dev", "prod"), default=os.environ.get("ENV", "dev"))
    parser.add_argument("--date", help="today, YYYY-MM-DD (default: ET-today)")
    parser.add_argument("--no-write", action="store_true", help="report only: skip backfill and grading")
    parser.add_argument("--backtest-pct", type=float, default=BACKTEST_PCT)
    args = parser.parse_args(argv)
    today = args.date or today_et()
    client = _client()
    if not args.no_write:
        backfill_missing(args.env, today, client)
        grade(args.env, today, client)
    text = report(fetch_results(args.env, client), today, args.backtest_pct)
    print(text, flush=True)
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_path:
        with open(summary_path, "a", encoding="utf-8") as handle:
            handle.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())

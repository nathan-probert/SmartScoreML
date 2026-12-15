"""ledger_job: pull -> sync -> push, and a dry run that writes nothing."""

import datetime
import importlib.util
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml"))

patch("supabase.create_client", return_value=MagicMock()).start()


def _load(name):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / "ml" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


job = _load("ledger_job")


def _wire(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(job.ml_ledger, "pull", lambda: calls.append("pull") or tmp_path / "ledger.sqlite")
    monkeypatch.setattr(
        job.ml_ledger, "push", lambda: calls.append("push") or {"20262027": ("uploaded", 1), "20252026": ("same", 0)}
    )
    monkeypatch.setattr(
        job.ledger_sync, "sync", lambda through, lookback: calls.append(("sync", through, lookback)) or {"skaters": 1}
    )
    monkeypatch.setattr(job.ml_history_store, "latest_date", lambda table: "2026-12-13")
    return calls


def test_run_pulls_syncs_and_pushes(monkeypatch, tmp_path):
    calls = _wire(monkeypatch, tmp_path)
    result = job.run("2026-12-14")
    assert calls == ["pull", ("sync", "2026-12-14", 7), "push"]
    assert result["pushed"] == ["20262027"] and result["sync"] == {"skaters": 1}


def test_since_widens_the_window(monkeypatch, tmp_path):
    calls = _wire(monkeypatch, tmp_path)
    job.run("2026-12-14", since="2026-12-01")
    assert calls[1] == ("sync", "2026-12-14", 14)


def test_dry_run_only_pulls(monkeypatch, tmp_path):
    calls = _wire(monkeypatch, tmp_path)
    result = job.run("2026-12-14", dry=True)
    assert calls == ["pull"] and result["dry"] is True


def test_default_window_ends_yesterday_et():
    now = datetime.datetime(2026, 12, 15, 4, 30, tzinfo=ZoneInfo("America/Toronto"))
    assert job.yesterday_et(now) == "2026-12-14"

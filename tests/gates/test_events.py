"""Gate for v5/common/events.py (one JSON line per event). CPU, no network. Run: PYTHONPATH=. python -m pytest -q tests/gates/test_events.py"""
import json, os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from v5.common import events


def test_emit_writes_one_json_line_per_event(monkeypatch):
    with tempfile.TemporaryDirectory() as d:
        monkeypatch.setenv("V5_EVENTS_DIR", d); monkeypatch.setenv("RUN_ID", "r1")
        a = events.emit("save.start", step=3); b = events.emit("save.done", step=3, seconds=1.5)
        recs = events.read_all(d)
        assert [r["event"] for r in recs] == ["save.start", "save.done"] and recs[0]["schema"] == events.SCHEMA and recs[0]["run_id"] == "r1"
        assert a["step"] == 3 and b["seconds"] == 1.5


def test_no_events_dir_means_no_file_but_a_record(monkeypatch):
    monkeypatch.delenv("V5_EVENTS_DIR", raising=False)
    assert events.emit("x")["event"] == "x"


def test_torn_last_line_is_ignored(monkeypatch):
    with tempfile.TemporaryDirectory() as d:
        monkeypatch.setenv("V5_EVENTS_DIR", d); events.emit("ok", n=1)
        path = os.path.join(d, os.listdir(d)[0]); open(path, "a").write('{"schema": "v5-event/1", "time": "2026-')   # a process killed in the middle of a write
        assert [r["event"] for r in events.read_all(d)] == ["ok"]


def test_time_round_trip_and_timer():
    t = events.utc_now(); assert t.endswith("Z") and abs(events.parse_time(t) - __import__("time").time()) < 5
    tm = events.Timer(); assert tm.s() >= 0.0


def test_missing_directory_reads_empty():
    assert events.read_all("/nonexistent-dir-for-test") == []

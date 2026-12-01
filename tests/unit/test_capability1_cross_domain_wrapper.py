import json
from argparse import Namespace

import pytest

from scripts import run_capability1_cross_domain as wrapper


@pytest.fixture
def batch(tmp_path, monkeypatch):
    items = [("fixture", f"q{i}") for i in range(1, 4)]
    freeze = tmp_path / "freeze"
    freeze.mkdir()
    (freeze / "split-manifest.json").write_text(json.dumps({
        "domains": {"fixture": {"development": 3}},
    }))
    args = Namespace(freeze=freeze, output=tmp_path / "batch", through=3,
                     resume=False, preflight_only=False)
    monkeypatch.setattr(wrapper, "work_items", lambda *_: items)
    monkeypatch.setattr(wrapper, "verify_freeze", lambda *_: "image")
    monkeypatch.setattr(wrapper, "check", lambda *_: "running")
    return args


def record(uid, error="", diagnostics=()):
    return {"uuid": uid, "status": "error" if error else "success",
            "error": error, "diagnostics": list(diagnostics)}


def spend(ledger, uid, count):
    if not ledger.exists():
        ledger.write_text(json.dumps({"per_question": wrapper.QUESTION_LIMIT,
                                      "per_run": wrapper.GLOBAL_LIMIT}) + "\n")
    with ledger.open("a") as stream:
        stream.write((json.dumps(f"1:fixture:{uid}:0") + "\n") * count)


def test_question_failures_advance(batch, monkeypatch):
    attempted = []

    def run_question(output, split, domain, uid, attempt, ledger):
        attempted.append(uid)
        if uid == "q1":
            spend(ledger, uid, 4)
            return record(uid, "Question budget exhausted",
                          [{"channel": "provider", "phase": "blocked"}])
        return record(uid, "Agent timed out after 300 seconds" if uid == "q2" else "")

    monkeypatch.setattr(wrapper, "run_question", run_question)
    wrapper.run(batch)
    assert attempted == ["q1", "q2", "q3"]
    assert wrapper.load_checkpoint(batch.output / "fixture/q1/checkpoint.json", "q1")["status"] == "error"
    assert wrapper.load_checkpoint(batch.output / "fixture/q2/checkpoint.json", "q2")["status"] == "error"


def test_global_budget_stops(batch, monkeypatch):
    monkeypatch.setattr(wrapper, "GLOBAL_LIMIT", 4)
    attempted = []

    def run_question(output, split, domain, uid, attempt, ledger):
        attempted.append(uid)
        spend(ledger, uid, 4)
        return record(uid)

    monkeypatch.setattr(wrapper, "run_question", run_question)
    with pytest.raises(RuntimeError, match="Global provider request budget exhausted"):
        wrapper.run(batch)
    assert attempted == ["q1"]


def test_infrastructure_failure_stops_and_resume_preserves_accounting(batch, monkeypatch):
    attempted = []

    def run_question(output, split, domain, uid, attempt, ledger):
        attempted.append(uid)
        spend(ledger, uid, 1)
        if uid == "q2" and not batch.resume:
            return record(uid, "Connection error", [
                {"channel": "provider", "phase": "finish", "http_status": None},
            ])
        return record(uid)

    monkeypatch.setattr(wrapper, "run_question", run_question)
    with pytest.raises(RuntimeError, match="Provider transport failed"):
        wrapper.run(batch)
    original = (batch.output / "fixture/q1/checkpoint.json").read_bytes()
    assert not (batch.output / "fixture/q2/checkpoint.json").exists()
    batch.resume = True
    wrapper.run(batch)
    assert attempted == ["q1", "q2", "q2", "q3"]
    assert (batch.output / "fixture/q1/checkpoint.json").read_bytes() == original
    assert wrapper.read_ledger(batch.output / "provider-budget.jsonl") == {
        "1:fixture:q1:0": 1, "1:fixture:q2:0": 2, "1:fixture:q3:0": 1,
    }


def test_worker_cleanup_preserves_marker_and_is_idempotent(tmp_path, monkeypatch):
    from scripts import run_capability1_cross_domain as wrapper

    owner = "b" * 32
    wrapper.atomic_json(tmp_path / "mcp-worker-owner.json", owner)
    observed = []
    monkeypatch.setattr(wrapper, "cleanup_mcp_workers", observed.append)
    wrapper.cleanup_attempt(tmp_path)
    wrapper.cleanup_attempt(tmp_path)
    assert observed == [owner]
    assert (tmp_path / "mcp-worker-owner.json").exists()
    assert (tmp_path / "mcp-worker-cleaned.json").exists()

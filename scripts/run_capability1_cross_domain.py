"""Run one frozen Capability 1 split sequentially with resumable checkpoints."""

import argparse
from collections import Counter
from contextlib import contextmanager
import fcntl
from importlib import metadata
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from urllib.parse import urlparse
from uuid import uuid4

from dotenv import dotenv_values


SPLIT_ROOT = Path("data/capability1_local_split")
CONTAINER = "capability_1_bi_apis"
GLOBAL_LIMIT = 3200
QUESTION_LIMIT = 4
FROZEN_WRAPPER = "scripts/run_capability1_cross_domain.py"


def check(*command, **kwargs):
    return subprocess.check_output(command, text=True, timeout=30, **kwargs).strip()


def verify_freeze(freeze, split, domains):
    if check("git", "rev-parse", "HEAD") != (freeze / "git-head.txt").read_text().strip():
        raise RuntimeError("Git HEAD differs from the freeze.")
    check("sha256sum", "--check", "--quiet", "SHA256SUMS", cwd=freeze)
    frozen_files = (freeze / "workspace.sha256").read_text().splitlines()
    # The historical wrapper is checked in SHA256SUMS. Its operational replacement
    # can change without changing the frozen agent or the original archive.
    check("sha256sum", "--check", "--quiet", "-", input="\n".join(
        line for line in frozen_files if line.split("  ", 1)[1] != FROZEN_WRAPPER
    ) + "\n")
    versions = sorted((dist.metadata["Name"], dist.version)
                      for dist in metadata.distributions() if dist.metadata["Name"])
    if (freeze / "dependencies.txt").read_text() != "".join(f"{name}=={version}\n" for name, version in versions):
        raise RuntimeError("Python dependencies differ from the freeze.")
    tamu_url = os.environ.get("OPENAI_BASE_URL", dotenv_values(".env").get("OPENAI_BASE_URL"))
    if not tamu_url or urlparse(tamu_url).hostname != "chat-api.tamu.ai":
        raise RuntimeError("The configured OpenAI provider host is not TAMU.")
    if check("docker", "inspect", "--format", "{{.State.Status}}", CONTAINER) != "running":
        raise RuntimeError("Capability 1 container is not running.")
    mapping = SPLIT_ROOT / split / "mcp_tool_universes.json"
    mounts = []
    for line in frozen_files:
        sha, path = line.split("  ", 1)
        if path == str(mapping) or path.startswith("environment/m3/python_tools/"):
            mounts.append(f"{sha}  /app/{path}")
    check("docker", "exec", "-i", CONTAINER, "sha256sum", "--check", "--quiet", "-",
          input="\n".join(mounts) + "\n")
    check("docker", "exec", CONTAINER, "sh", "-ec",
          'for domain do test -r "/app/db/$domain/$domain.sqlite"; done', "verify-db", *domains)
    return check("docker", "inspect", "--format", "{{.Image}}", CONTAINER)


def work_items(manifest, split):
    items = []
    for domain, counts in sorted(manifest["domains"].items()):
        if not counts[split]:
            continue
        records = json.loads((SPLIT_ROOT / split / "input" / f"{domain}.json").read_text())
        if len(records) != counts[split] or any(r["domain"] != domain for r in records):
            raise RuntimeError(f"Incorrect split membership in {domain}.")
        items.extend((domain, record["uuid"]) for record in records)
    if len(items) != manifest["counts"][split] or len({uid for _, uid in items}) != len(items):
        raise RuntimeError("Incorrect split size or duplicate question IDs.")
    return items


def load_checkpoint(path, uid):
    result = json.loads(path.read_text())
    if len(result) != 1 or result[0]["uuid"] != uid or result[0]["status"] not in {"success", "error"}:
        raise RuntimeError(f"Invalid checkpoint {path}.")
    return result[0]


def read_ledger(path):
    if not path.exists():
        return Counter()
    limits, *attempts = map(json.loads, path.read_text().splitlines())
    if limits != {"per_question": QUESTION_LIMIT, "per_run": GLOBAL_LIMIT}:
        raise RuntimeError("Ledger limits differ from the frozen-run limits.")
    counts = Counter(attempts)
    if sum(counts.values()) > GLOBAL_LIMIT or max(counts.values(), default=0) > QUESTION_LIMIT:
        raise RuntimeError("Ledger contains more than the approved attempts.")
    return counts


def verify_attempt_history(output, ledger):
    """Reject a missing or truncated ledger when persisted transport traces exist."""
    attempts = ([json.loads(line) for line in ledger.read_text().splitlines()[1:]]
                if ledger.exists() else [])
    for path in output.glob("*/*/attempt-*/run.log"):
        key = f"1:{path.parents[2].name}:{path.parents[1].name}:0"
        for line in path.read_text(errors="replace").splitlines():
            if "BI diagnostic " not in line:
                continue
            event = json.loads(line.split("BI diagnostic ", 1)[1])
            if event["channel"] == "provider" and event["phase"] == "start":
                index = event["call_id"] - 1
                if not 0 <= index < len(attempts) or attempts[index] != key:
                    raise RuntimeError("Provider trace does not match the request ledger.")


@contextmanager
def run_lock(output):
    output.mkdir(parents=True, exist_ok=True)
    with (output / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def atomic_json(path, data):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(data, indent=2) + "\n")
    pending.replace(path)


def sample_resources():
    line = check("docker", "stats", "--no-stream", "--format",
                 "{{.MemPerc}}|{{.MemUsage}}|{{.CPUPerc}}", CONTAINER)
    percent, memory, cpu = line.split("|")
    free = shutil.disk_usage(".").free
    if float(percent.rstrip("%")) >= 80 or free < 10 * 1024**3:
        raise RuntimeError(f"Resource threshold reached ({line}, {free} bytes free).")
    return {"time": time.time(), "memory_percent": percent, "memory": memory,
            "cpu_percent": cpu, "workspace_free_bytes": free}


# Run in the container PID namespace. pidfds pin identity between inspection
# and signaling, including when a cleanup overlaps a process exiting.
_WORKER_CLEANUP = """
import os
from pathlib import Path
import select
import signal
import sys
import time

marker = b"VAKRA_MCP_WORKER_OWNER=" + sys.argv[1].encode("ascii")

def owned_workers():
    for entry in Path("/proc").glob("[0-9]*/environ"):
        pid = int(entry.parent.name)
        try:
            fd = os.pidfd_open(pid)
        except ProcessLookupError:
            continue
        try:
            if marker in entry.read_bytes().split(b"\\0"):
                yield fd
                continue
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            pass
        os.close(fd)

for sig, grace in ((signal.SIGTERM, 2), (signal.SIGKILL, 3)):
    workers = list(owned_workers())
    if not workers:
        break
    poll = select.poll()
    for fd in workers:
        try:
            signal.pidfd_send_signal(fd, sig)
        except ProcessLookupError:
            pass
        poll.register(fd, select.POLLIN)
    deadline = time.monotonic() + grace
    waiting = set(workers)
    while waiting and time.monotonic() < deadline:
        for fd, _ in poll.poll(max(0, int((deadline-time.monotonic())*1000))):
            waiting.discard(fd)
            poll.unregister(fd)
    for fd in workers:
        os.close(fd)
remaining = list(owned_workers())
for fd in remaining:
    os.close(fd)
if remaining:
    raise SystemExit("Owned MCP worker cleanup failed")
"""


def cleanup_mcp_workers(owner):
    check("docker", "exec", CONTAINER, "python", "-c", _WORKER_CLEANUP, owner)


def cleanup_attempt(attempt):
    owner_file = attempt / "mcp-worker-owner.json"
    cleaned = attempt / "mcp-worker-cleaned.json"
    if cleaned.exists():
        if json.loads(cleaned.read_text()) is not True:
            raise RuntimeError("Invalid MCP worker cleanup record.")
        return
    if owner_file.exists():
        owner = json.loads(owner_file.read_text())
        if not isinstance(owner, str) or len(owner) != 32 or any(c not in "0123456789abcdef" for c in owner):
            raise RuntimeError("Invalid MCP worker ownership marker.")
        cleanup_mcp_workers(owner)
        atomic_json(cleaned, True)


def run_question(output, split, domain, uid, attempt, ledger):
    owner = uuid4().hex
    atomic_json(attempt / "mcp-worker-owner.json", owner)
    env = os.environ | {
        "VAKRA_MCP_WORKER_OWNER": owner,
        "CAPABILITY_1_DIR": str((SPLIT_ROOT / split).resolve()),
        "MCP_TOOL_UNIVERSE_MAPPING": f"/app/{SPLIT_ROOT}/{split}/mcp_tool_universes.json",
        "VAKRA_MODEL_BUDGET_LEDGER": str(ledger),
    }
    command = [
        "timeout", "--kill-after=10s", "420s", sys.executable, "-B", "-u", "benchmark_runner.py",
        "--capability_id", "1", "--domain", domain, "--mcp-config", "benchmark/mcp_connection_config.yaml",
        "--provider", "openai", "--model", "protected.gpt-4.1-mini", "--question-uuid", uid,
        "--max-model-requests-per-question", str(QUESTION_LIMIT),
        "--max-model-requests-per-run", str(GLOBAL_LIMIT), "--output", str(attempt),
    ]
    with (attempt / "console.log").open("x") as console, (output / "resources.jsonl").open("a") as resources:
        resources.write(json.dumps({"uuid": uid, **sample_resources()}) + "\n")
        resources.flush()
        proc = subprocess.Popen(command, env=env, stdout=console, stderr=subprocess.STDOUT,
                                start_new_session=True)
        try:
            while proc.poll() is None:
                resources.write(json.dumps({"uuid": uid, **sample_resources()}) + "\n")
                resources.flush()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
            cleanup_attempt(attempt)
    if proc.returncode == 124:
        return {
            "uuid": uid, "domain": domain, "status": "error",
            "error": "Question timed out after the 420-second runner watchdog.",
            "duration_s": 420, "output": [],
            "diagnostics": [
                json.loads(line.split("BI diagnostic ", 1)[1])
                for line in (attempt / "console.log").read_text(errors="replace").splitlines()
                if line.startswith("[capability_1]     BI diagnostic {")
            ],
        }
    if proc.returncode:
        raise RuntimeError(f"Runner exited {proc.returncode}. See {attempt / 'console.log'}.")
    return load_checkpoint(attempt / f"{domain}.json", uid)


def check_infrastructure(record):
    events = record["diagnostics"]
    if any(e["channel"] == "provider" and e["phase"] == "finish"
           and (e.get("http_status") is None or e["http_status"] in {401, 403, 404, 407, 408, 429}
                or e["http_status"] >= 500) for e in events):
        raise RuntimeError("Provider transport failed. Attempt files preserved.")
    connectivity_errors = ("connection closed", "connection reset", "broken pipe", "endofstream",
                           "end of stream", "connection refused")
    if any(word in record["error"].lower() for word in connectivity_errors) or any(
        e["channel"] == "mcp" and e["phase"] == "finish" and e.get("status") == "error"
        and any(word in (e.get("result_preview") or "").lower() for word in connectivity_errors)
        for e in events
    ):
        raise RuntimeError("MCP connection failed. Attempt files preserved.")
    if record["status"] == "error":
        if check("docker", "inspect", "--format", "{{.State.Status}}", CONTAINER) != "running":
            raise RuntimeError("Capability 1 container is no longer running.")


def run(args):
    freeze = args.freeze.resolve()
    output = args.output.resolve()
    manifest = json.loads((freeze / "split-manifest.json").read_text())
    items = work_items(manifest, "development")
    selection = getattr(args, "selection", None)
    if selection is not None:
        if len(set(selection)) != len(selection) or not set(selection) <= set(items):
            raise RuntimeError("Selected questions must be unique members of the frozen development split.")
        items = selection
    if not 1 <= args.through <= len(items):
        raise RuntimeError("--through must be between 1 and the development question count.")
    image = verify_freeze(freeze, "development", sorted({domain for domain, _ in items}))
    if args.preflight_only:
        print(f"Verified {len(items)} development questions and Docker mounts. No questions executed.")
        return
    if not output.exists() and args.resume:
        raise RuntimeError("A resume requires an existing output directory.")
    if output.exists() and not args.resume:
        raise RuntimeError("Output exists. Use --resume after reviewing the previous run.")
    with run_lock(output):
        context = {"freeze": str(freeze), "split": "development",
                   "docker_image": image, "per_question": QUESTION_LIMIT, "global": GLOBAL_LIMIT}
        if selection is not None:
            context["selected_questions"] = [list(item) for item in selection]
        context_file = output / "run-context.json"
        if args.resume:
            if json.loads(context_file.read_text()) != context:
                raise RuntimeError("Run configuration changed.")
        else:
            atomic_json(context_file, context)
        ledger = output / "provider-budget.jsonl"
        if args.resume:
            verify_attempt_history(output, ledger)
            for owner_file in output.glob("*/*/attempt-*/mcp-worker-owner.json"):
                cleanup_attempt(owner_file.parent)
        allowed_keys = {f"1:{domain}:{uid}:0" for domain, uid in items}
        batch_keys = {f"1:{domain}:{uid}:0" for domain, uid in items[:args.through]}

        def checked_counts():
            counts = read_ledger(ledger)
            if counts.keys() - allowed_keys:
                raise RuntimeError("Ledger contains attempts outside the frozen split.")
            return counts

        planned = Counter(domain for domain, _ in items)
        summary = {domain: Counter(planned=count, success=0, error=0) for domain, count in planned.items()}
        try:
            for index, (domain, uid) in enumerate(items, 1):
                question = output / domain / uid
                checkpoint = question / "checkpoint.json"
                if checkpoint.exists():
                    record = load_checkpoint(checkpoint, uid)
                    summary[domain][record["status"]] += 1
                    continue
                if index > args.through:
                    continue
                counts = checked_counts()
                key = f"1:{domain}:{uid}:0"
                if sum(counts.values()) >= GLOBAL_LIMIT:
                    raise RuntimeError("Global provider request budget exhausted.")
                if sum(counts[key] for key in batch_keys) >= args.through * QUESTION_LIMIT:
                    raise RuntimeError("Approved batch request budget exhausted.")
                if counts[key] and not args.resume:
                    raise RuntimeError("Existing inference usage requires explicit resumption.")
                question.mkdir(parents=True, exist_ok=True)
                attempt = question / f"attempt-{len(list(question.glob('attempt-*'))) + 1:03d}"
                attempt.mkdir()
                print(f"[{index}/{len(items)}] {domain}/{uid}", flush=True)
                if counts[key] >= QUESTION_LIMIT:
                    record = {
                        "uuid": uid, "domain": domain, "status": "error", "output": [],
                        "error": "Question provider request budget exhausted in a previous attempt.",
                        "diagnostics": [],
                    }
                else:
                    record = run_question(output, "development", domain, uid, attempt, ledger)
                    check_infrastructure(record)
                atomic_json(checkpoint, [record])
                summary[domain][record["status"]] += 1
                if record["status"] == "error":
                    print(f"  Checkpointed question failure: {record['error']}", flush=True)
        finally:
            counts = checked_counts()
            for key, count in counts.items():
                domain = key.split(":")[1]
                summary[domain]["provider_attempts"] += count
            atomic_json(output / "summary.json", {
                "domains": summary, "provider_attempts": sum(counts.values()),
                "planned_questions": len(items),
            })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--through", type=int, default=1059,
                        help="Stop after this cumulative question index.")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    try:
        run(args)
    except (RuntimeError, OSError, ValueError, subprocess.SubprocessError) as error:
        parser.exit(1, f"Stopped: {error}\n")


if __name__ == "__main__":
    main()

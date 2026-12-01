"""Request accounting at the HTTP transport boundary of benchmark model clients."""

from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
import fcntl
import json
import os
from pathlib import Path
from threading import Lock
import time

import httpx


class ModelBudgetExhausted(RuntimeError):
    pass


class ModelRequestBudget:
    def __init__(self, per_question=8, per_run=512, ledger=None):
        if min(per_question, per_run) < 1:
            raise ValueError("Model request limits must be positive.")
        self.per_question = per_question
        self.per_run = per_run
        self.sent = 0
        self.usage = Counter()
        self._scope = ContextVar("benchmark_model_request", default=None)
        self._lock = Lock()
        ledger_path = ledger or os.getenv("VAKRA_MODEL_BUDGET_LEDGER")
        self.ledger = Path(ledger_path) if ledger_path else None

    @contextmanager
    def question(self, emit, key=None):
        active = self._scope.get()
        if active is not None:
            if key is not None and key != active["key"]:
                raise ValueError("Cannot switch benchmark question inside an active model request scope.")
            yield active
            return
        scope = {"emit": emit, "sent": 0, "blocked": None, "key": key, "open": True}
        token = self._scope.set(scope)
        try:
            yield scope
        finally:
            scope["open"] = False
            self._scope.reset(token)

    def reserve(self):
        scope = self._scope.get()
        if scope is None or not scope["open"]:
            raise ModelBudgetExhausted("Model request blocked outside a benchmark question.")
        with self._lock:
            if self.ledger:
                request, reason = self._reserve_in_ledger(scope["key"])
            else:
                reason = self._limit_reason(self.sent, scope["sent"])
                request = self.sent + 1
            if reason is None:
                self.sent += 1
                scope["sent"] += 1
        if reason:
            scope["blocked"] = reason
            scope["emit"]({"channel": "provider", "phase": "blocked", "reason": reason})
            raise ModelBudgetExhausted(reason)
        scope["emit"]({"channel": "provider", "phase": "start", "call_id": request})
        return scope, request

    def _limit_reason(self, run_count, question_count):
        if run_count >= self.per_run:
            return f"Run model request limit reached ({self.per_run})."
        if question_count >= self.per_question:
            return f"Question model request limit reached ({self.per_question})."
        return None

    def _reserve_in_ledger(self, key):
        if key is None:
            return None, "Persistent model budgets require a stable benchmark question key."
        with self.ledger.open("a+") as ledger:
            fcntl.flock(ledger, fcntl.LOCK_EX)
            ledger.seek(0)
            lines = [json.loads(line) for line in ledger]
            limits = {"per_question": self.per_question, "per_run": self.per_run}
            if not lines:
                ledger.write(json.dumps(limits) + "\n")
            elif lines[0] != limits:
                return None, "Model request limits differ from the existing run ledger."
            requests = lines[1:]
            reason = self._limit_reason(len(requests), requests.count(key))
            if reason is None:
                ledger.write(json.dumps(key) + "\n")
                ledger.flush()
                os.fsync(ledger.fileno())
            return len(requests) + 1, reason

    def finish(self, scope, request, started, status, body):
        usage = _token_usage(body)
        with self._lock:
            self.usage.update(usage)
        scope["emit"]({
            "channel": "provider", "phase": "finish", "call_id": request, "http_status": status,
            "duration_s": time.perf_counter() - started, "usage": usage or None,
        })

    def async_transport(self, transport=None):
        return _AsyncBudgetTransport(self, transport or httpx.AsyncHTTPTransport(retries=0))

    def sync_transport(self, transport=None):
        return _SyncBudgetTransport(self, transport or httpx.HTTPTransport(retries=0))


def _token_usage(body):
    if not body:
        return {}
    try:
        records = [json.loads(body)]
    except ValueError:
        records = []
        for line in body.splitlines():
            try:
                records.append(json.loads(line.removeprefix(b"data:").strip()))
            except ValueError:
                continue
    usage = {}
    for record in records:
        if not isinstance(record, dict):
            continue
        message = record.get("message")
        metrics = record.get("usage") or (message.get("usage") if isinstance(message, dict) else None) or record
        if not isinstance(metrics, dict):
            continue
        for key, aliases in {
            "prompt_tokens": ("prompt_tokens", "input_tokens", "prompt_eval_count"),
            "completion_tokens": ("completion_tokens", "output_tokens", "eval_count"),
            "total_tokens": ("total_tokens",),
        }.items():
            value = next((metrics[k] for k in aliases if type(metrics.get(k)) is int), None)
            if value is not None:
                usage[key] = value
    if usage and "total_tokens" not in usage:
        usage["total_tokens"] = usage.get("prompt_tokens", 0) + usage.get("completion_tokens", 0)
    return usage


def _request_context_size(scope, sequence, request):
    """Capture only sizes from the serialized provider request."""
    try:
        body = request.content
        payload = json.loads(body)
        if not isinstance(payload, dict):
            return
    except (ValueError, httpx.RequestNotRead):
        return
    tools = payload.get("tools")
    scope["emit"]({
        "channel": "model_context", "phase": "serialized", "call_id": sequence,
        "wire_body_bytes": len(body),
        "tool_schema_bytes": len(json.dumps(tools, ensure_ascii=False, separators=(",", ":")).encode()) if tools else 0,
    })


class _AsyncBudgetTransport(httpx.AsyncBaseTransport):
    def __init__(self, budget, transport):
        self.budget, self.transport = budget, transport

    async def handle_async_request(self, request):
        scope, sequence = self.budget.reserve()
        _request_context_size(scope, sequence, request)
        started = time.perf_counter()
        status, body = None, None
        try:
            response = await self.transport.handle_async_request(request)
            status = response.status_code
            body = await response.aread()
            return response
        finally:
            self.budget.finish(scope, sequence, started, status, body)

    async def aclose(self):
        await self.transport.aclose()


class _SyncBudgetTransport(httpx.BaseTransport):
    def __init__(self, budget, transport):
        self.budget, self.transport = budget, transport

    def handle_request(self, request):
        scope, sequence = self.budget.reserve()
        _request_context_size(scope, sequence, request)
        started = time.perf_counter()
        status, body = None, None
        try:
            response = self.transport.handle_request(request)
            status = response.status_code
            body = response.read()
            return response
        finally:
            self.budget.finish(scope, sequence, started, status, body)

    def close(self):
        self.transport.close()

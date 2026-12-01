import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

from agents.agent_interface import AgentResponse
from agents.llm import create_budgeted_llm
from agents.mcp_tool_wrapper import BIPlanningStalled, BIPlanProgress, MCPToolWrapper
from agents.request_budget import ModelBudgetExhausted, ModelRequestBudget
from benchmark_runner import _complete_pending_projection, _run_bi_selection_agent


def test_actual_failed_and_retried_requests_are_counted():
    budget = ModelRequestBudget(per_question=2, per_run=3)
    events = []
    sends = []

    def send(request):
        sends.append(request)
        if len(sends) == 1:
            return httpx.Response(503)
        return httpx.Response(200, json={"usage": {"prompt_tokens": 3, "completion_tokens": 1}})

    async def run():
        async with httpx.AsyncClient(transport=budget.async_transport(httpx.MockTransport(send))) as client:
            with budget.question(events.append, "first"):
                assert (await client.post("https://fixture.invalid")).status_code == 503
                with budget.question(events.append, "first"):
                    await client.post("https://fixture.invalid")
                with pytest.raises(ModelBudgetExhausted, match="Question model request limit"):
                    await client.post("https://fixture.invalid")
            with budget.question(events.append, "second"):
                await client.post("https://fixture.invalid")
                with pytest.raises(ModelBudgetExhausted, match="Run model request limit"):
                    await client.post("https://fixture.invalid")

    asyncio.run(run())
    assert len(sends) == budget.sent == 3
    assert budget.usage["total_tokens"] == 8
    assert [e["http_status"] for e in events if e["phase"] == "finish"] == [503, 200, 200]
    assert sum(e["phase"] == "blocked" for e in events) == 2


def test_budget_ledger_persists_across_retry_processes(tmp_path):
    path = tmp_path / "model-budget.jsonl"
    for index, key in enumerate(("same question", "same question", "another question", "third question")):
        budget = ModelRequestBudget(per_question=1, per_run=2, ledger=path)
        with budget.question(lambda event: None, key):
            if index == 1:
                with pytest.raises(ModelBudgetExhausted, match="Question model request limit"):
                    budget.reserve()
            elif index == 3:
                with pytest.raises(ModelBudgetExhausted, match="Run model request limit"):
                    budget.reserve()
            else:
                budget.reserve()


def test_openai_adapter_cannot_retry_or_send_past_budget(monkeypatch):
    requests = []
    budget = ModelRequestBudget(per_question=1, per_run=1)
    original = budget.sync_transport

    def send(request):
        requests.append(request)
        return httpx.Response(503, json={"error": {"message": "synthetic provider error"}})

    monkeypatch.setattr(budget, "sync_transport", lambda: original(httpx.MockTransport(send)))
    monkeypatch.setenv("OPENAI_BASE_URL", "https://fixture.invalid/api")
    llm = create_budgeted_llm(budget, provider="openai", api_key="synthetic")

    assert llm.root_async_client.max_retries == llm.root_client.max_retries == 0
    assert llm.root_async_client._client is llm.http_async_client
    with budget.question(lambda event: None, "synthetic") as scope:
        assert llm.http_client.post("https://fixture.invalid").status_code == 503
        with pytest.raises(ModelBudgetExhausted, match="Run model request limit"):
            llm.http_client.post("https://fixture.invalid")
        assert scope["blocked"] == "Run model request limit reached (1)."
    llm.http_client.close()
    asyncio.run(llm.http_async_client.aclose())
    assert len(requests) == 1


def test_equivalent_plan_is_blocked_before_mcp_request_and_trace_survives():
    events = []
    session = SimpleNamespace(call_tool=AsyncMock(return_value=SimpleNamespace(
        isError=True, content=[SimpleNamespace(text="Unknown column")],
    )))
    wrapper = MCPToolWrapper(session)
    wrapper.diagnostic_callback = events.append
    wrapper.plan_progress = BIPlanProgress()
    predicates = [{"column": "Region", "value": "North"}, {"column": "Year", "value": 2020}]

    async def run():
        await wrapper._call_mcp("execute_bi_plan", {"data_label": "root", "filters": predicates,
                                                    "project": ["Id"]})
        with pytest.raises(BIPlanningStalled, match="Repeated BI plan"):
            await wrapper._call_mcp("execute_bi_plan", {"data_label": "root", "filters": predicates[::-1],
                                                        "project": ["Id"], "rank": None})

    asyncio.run(run())
    session.call_tool.assert_awaited_once()
    assert [e["status"] for e in events if e["phase"] == "finish"] == ["error", "blocked"]


def test_distinct_plans_without_new_evidence_stop_recovery():
    progress = BIPlanProgress()
    for count in (1, 2):
        progress.start({"data_label": "root", "filters": [{"column": "Id", "value": count}]})
        progress.finish('{"project":["Id"],"values":[],"num_records":0}')
    progress.start({"data_label": "root", "filters": [{"column": "Id", "value": 3}]})
    with pytest.raises(BIPlanningStalled, match="without new execution evidence"):
        progress.finish('{"project":["Id"],"values":[],"num_records":0}')


def filtered(parent, handle, key, value):
    return {"tool_name": "select_data_equal_to",
            "arguments": {"data_label": parent, "key_name": key, "value": value},
            "result": json.dumps({"handle": handle, "num_records": 2})}


def getter(name, values):
    return SimpleNamespace(name=name, ainvoke=AsyncMock(return_value=json.dumps(values)))


def test_single_projection_is_completed_before_accepting_preview_answer():
    initial = {"handle": "root", "key_details": [{"name": "Product_Id"}, {"name": "Product_Category"}]}
    calls = [filtered("root", "filtered", "Product_Category", "Office")]
    product_ids = getter("get_Product_Ids", [4, 9])
    agent = SimpleNamespace(
        _initial_data_peek=initial, _initial_data_scope=None, _tools=[product_ids],
        run=AsyncMock(return_value=AgentResponse(content="An example is 4", tool_calls=calls)),
    )
    result = asyncio.run(_run_bi_selection_agent(
        agent, "Provide the product IDs that are in the Office category.", None, lambda _: None
    ))
    assert json.loads(result.content) == [4, 9]
    product_ids.ainvoke.assert_awaited_once_with({"data_label": "filtered"})
    agent.run.assert_awaited_once()


def test_multi_field_projection_preserves_alignment_after_two_filters():
    call = [filtered("root", "first", "Category", "Office"), filtered("first", "final", "Year", 2022)]
    fields = [getter("get_Names", ["Alpha", "Beta"]), getter("get_Locations", [None, "West"])]
    response = AgentResponse(content="Alpha", tool_calls=call)
    result = asyncio.run(_complete_pending_projection(response, "root", ["Name", "Location"], fields))
    assert json.loads(result.content) == [["Alpha", "Beta"], [None, "West"]]
    for tool in fields:
        tool.ainvoke.assert_awaited_once_with({"data_label": "final"})


def test_missing_or_conflicting_filter_evidence_cannot_finalize_answer():
    initial = {"handle": "root", "key_details": [{"name": "Product_Id"}]}
    calls = [filtered("root", "one", "Category", "Office"), filtered("root", "two", "Category", "Travel")]
    product_ids = getter("get_Product_Ids", [4, 9])
    agent = SimpleNamespace(
        _initial_data_peek=initial, _initial_data_scope=None, _tools=[product_ids],
        run=AsyncMock(return_value=AgentResponse(content="An example is 4", tool_calls=calls)),
    )
    with pytest.raises(RuntimeError, match="No complete BI result"):
        asyncio.run(_run_bi_selection_agent(agent, "List product IDs that fit the category.", None, lambda _: None))
    product_ids.ainvoke.assert_not_awaited()
    assert agent.run.await_count == 2

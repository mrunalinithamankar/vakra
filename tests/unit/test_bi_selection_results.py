import asyncio
import json
import os
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from agents.agent_interface import AgentResponse
from agents.mcp_tool_wrapper import MCPToolWrapper
from benchmark.mcp_client import create_client_and_connect, load_mcp_config
from benchmark_runner import (
    _authors_selection,
    _bi_list_intent,
    _bi_list_result,
    _bi_schema_selection,
    _execute_bi_selection,
    _finalize_bi_list,
    _resolve_bi_entity,
    _run_authors_agent,
    _run_bi_selection_agent,
)
from environment.m3.python_tools.mcp.mcp_server import INNINGS_EXTRAS_SQL


def tool_call(name, result, **arguments):
    return {"tool_name": name, "arguments": arguments, "result": json.dumps(result)}


@pytest.mark.parametrize(("subject", "operator", "expected"), [
    ("topic", "is", ("equal_to", "Paper_Keyword", "Graph theory")),
    ("keyword", "contains", ("contains", "Paper_Keyword", r"Graph\ theory")),
    ("title", "begins with", ("like", "Paper_Title", "Graph theory%")),
])
def test_intent_separates_filter_from_projection(subject, operator, expected):
    query = f"List author affiliations for papers whose {subject} {operator} Graph theory."
    columns = {"Paper_Title", "Paper_Keyword", "PaperAuthor_Affiliation"}
    intent = _bi_list_intent(query, columns)
    filters, fields, distinct, _, _ = _authors_selection(query, columns, intent)
    assert filters == [expected]
    assert fields == ["PaperAuthor_Affiliation"]
    assert not distinct


def test_generic_schema_selection():
    columns = {"Product_Name", "Product_Category"}
    query = "List all product names where product category equals 'Office'."
    intent = _bi_list_intent(query, columns)
    assert _bi_schema_selection(query, columns, intent) == (
        [("equal_to", "Product_Category", "Office")], ["Product_Name"], False, None, False,
    )
    assert _bi_list_intent("List the first 10 product names.", columns) is None


def test_entity_resolution_uses_unambiguous_source_labels():
    assert _resolve_bi_entity("St. Helen", ["St Helen", "Newport"]) == "St Helen"
    assert _resolve_bi_entity("A.B.", ["AB", "A B"]) is None
    assert _resolve_bi_entity("Springfild", ["Springfield", "Fairview"], allow_typo=True) == "Springfield"
    assert _resolve_bi_entity("Springfild", ["Springfield", "Fairview"]) is None


def test_innings_extras_average_counts_played_matches_with_no_extras():
    with sqlite3.connect(":memory:") as db:
        db.executescript("""
            CREATE TABLE Ball_by_Ball (Match_Id INTEGER, Innings_No INTEGER);
            CREATE TABLE Extra_Runs (Match_Id INTEGER, Innings_No INTEGER, Extra_Runs INTEGER);
            INSERT INTO Ball_by_Ball VALUES (1, 2), (1, 2), (2, 2), (3, 1);
            INSERT INTO Extra_Runs VALUES (1, 2, 1), (1, 2, 5), (3, 1, 10);
        """)
        assert db.execute(INNINGS_EXTRAS_SQL, (2, 2)).fetchone() == (2, 1, 6, 3.0)


def test_direct_string_lookup_keeps_scalar_structure():
    stored = "α's <sup>13</sup>C"
    table = {"handle": "initial", "key_details": [{"name": "Product_Name"}, {"name": "Product_Category"}]}
    exporter = SimpleNamespace(name="export_list", ainvoke=AsyncMock())
    agent = SimpleNamespace(_initial_data_peek=table, _tools=[
        SimpleNamespace(name="select_data_equal_to", ainvoke=AsyncMock(
            return_value=json.dumps({"handle": "filtered", "num_records": 1}),
        )),
        SimpleNamespace(name="get_Product_Names", ainvoke=AsyncMock(return_value=json.dumps([stored]))),
        exporter,
    ])
    result = asyncio.run(_run_bi_selection_agent(
        agent, 'What is the product name where product category equals "Home and Office"?', exporter, lambda _: None,
    ))
    assert result.content == stored
    assert result.tool_calls[0]["arguments"]["value"] == "Home and Office"


def test_inline_list_preserves_order_nulls_duplicates_and_title_markup():
    original = ["pH <i>in vitro</i> – <sup>13</sup>C", None, "α", "α"]
    calls = [tool_call("get_Paper_Titles", original, data_label="filtered")]
    intent = _bi_list_intent("State the titles of papers in the archive.")
    result = _bi_list_result(intent, calls)
    response = AgentResponse(content="Rewritten titles", tool_calls=calls)
    exporter = SimpleNamespace(name="export_list", ainvoke=AsyncMock())
    asyncio.run(_finalize_bi_list(response, exporter, result))
    assert json.loads(response.content) == original
    assert "<sup>13</sup>" in response.content and "α" in response.content
    exporter.ainvoke.assert_not_awaited()


def test_uses_ordered_projection_and_ignores_unrequested_deduplication():
    intent = _bi_list_intent("List paper titles ordered by year.")
    calls = [
        tool_call("get_Paper_Titles", ["Unsorted"], data_label="initial"),
        tool_call("sort_data_ascending", {"handle": "sorted", "num_records": 3}, data_label="initial"),
        tool_call("get_Paper_Titles", {"list_handle": "titles", "num_records": 3}, data_label="sorted"),
        tool_call("select_unique_values", ["Changed"], unique_array="titles"),
    ]
    assert _bi_list_result(intent, calls[:1]) is None
    assert _bi_list_result(intent, calls) == {"list_handle": "titles", "num_records": 3}


def test_complete_list_retries_and_rejects_preview_only():
    response = AgentResponse(content="A few examples", tool_calls=[
        tool_call("select_data_equal_to", {"handle": "filtered", "num_records": 90}),
    ])
    agent = SimpleNamespace(
        _tools=[SimpleNamespace(name="get_Paper_Titles"), SimpleNamespace(name="export_list")],
        _initial_data_peek={},
        run=AsyncMock(return_value=response),
    )
    with pytest.raises(RuntimeError, match="no complete BI result"):
        asyncio.run(_run_authors_agent(agent, "State the titles of papers in the archive.", lambda _: None))
    assert agent.run.await_count == 2


def test_count_checks_reject_wrong_getter_and_incomplete_export():
    intent = _bi_list_intent("List paper titles.")
    calls = [
        tool_call("select_data_equal_to", {"handle": "filtered", "num_records": 2}),
        tool_call("get_Paper_Titles", ["One"], data_label="filtered"),
    ]
    with pytest.raises(RuntimeError, match="source row count"):
        _bi_list_result(intent, calls)
    response = AgentResponse(content="Preview")
    exporter = SimpleNamespace(name="export_list", ainvoke=AsyncMock(
        return_value=SimpleNamespace(artifact=["One"], content="Exported 1 values"),
    ))
    with pytest.raises(RuntimeError, match="expected 2"):
        asyncio.run(_finalize_bi_list(response, exporter, {"list_handle": "list_1", "num_records": 2}))
    assert response.content == "Preview"


@pytest.mark.parametrize("truncated", [False, True])
def test_paginated_export(truncated):
    expected = ["α", None, "α", "<sup>13</sup>C"]
    pages = [
        {"list_handle": "list_1", "offset": 0, "num_records": 4, "values": expected[:2]},
        {"list_handle": "list_1", "offset": 2, "num_records": 4, "values": [] if truncated else expected[2:]},
    ]
    session = SimpleNamespace(call_tool=AsyncMock(side_effect=[
        SimpleNamespace(isError=False, content=[SimpleNamespace(text=json.dumps(page))])
        for page in pages
    ]))
    summary, artifact = asyncio.run(MCPToolWrapper(session)._export_list("list_1"))
    assert artifact == (None if truncated else expected)
    assert ("failed" if truncated else "Exported 4") in summary
    assert [call.args[1]["offset"] for call in session.call_tool.await_args_list] == [0, 2]


@pytest.mark.skipif(os.getenv("VAKRA_DOCKER_BI_REPLAY") != "1", reason="requires local Docker BI service")
def test_docker_replays_large_development_lists(monkeypatch):
    split = Path("data/capability1_local_split/development")
    monkeypatch.setenv("MCP_TOOL_UNIVERSE_MAPPING", str(split / "mcp_tool_universes.json"))
    records = json.loads((split / "output" / "authors.json").read_text())
    cases = {
        111954: ([("like", "Conference_HomePage", "http://www.informatik.uni-trier.de/~ley/db/conf/%")],
                 ["Paper_Id"], False),
        1618: ([("equal_to", "Paper_Year", 2008)], ["Conference_FullName"], True),
    }

    async def replay():
        config = load_mcp_config("benchmark/mcp_connection_config.yaml")[1]
        async with create_client_and_connect(config, "authors") as session:
            wrapper = MCPToolWrapper(session, cache_tools=False)
            for length, (filters, fields, distinct) in cases.items():
                record = next(item for item in records if isinstance(item["output"][0]["answer"], list)
                              and len(item["output"][0]["answer"]) == length)
                expected = record["output"][0]["answer"]
                get_data = next(tool for tool in await wrapper.get_tools() if tool.name == "get_data")
                table = json.loads(await get_data.ainvoke({"tool_universe_id": record["uuid"]}))
                tools = await wrapper.get_tools()
                result = await _execute_bi_selection((filters, fields, distinct, None, False), table, tools)
                assert json.loads(result.content) == expected
                assert result.tool_calls[-1]["tool_name"] == "export_list"
                assert result.tool_calls[-1]["result"].startswith(f"Exported {length} ")

    asyncio.run(replay())

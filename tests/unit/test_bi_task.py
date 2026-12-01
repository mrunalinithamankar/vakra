import asyncio
import json
import os
import re
import sqlite3

import pytest
from mcp.shared.memory import create_connected_server_and_client_session

from agents.bi_task import BITaskContract, infer_task_contract
from agents.mcp_tool_wrapper import MCPToolWrapper
from benchmark_runner import _run_verified_bi_task
from environment.m3.python_tools.mcp.config import MCPServerConfig
from environment.m3.python_tools.mcp.mcp_server import create_server


def test_roles_and_full_predicate_coverage():
    fields = ["eventId", "OriginCity", "DestinationCity", "ScheduledDelay", "ActualDelay"]
    task = infer_task_contract(
        'List event ID where destination city is "A and B" and actual delay < 0', fields
    )
    assert task.output_fields == ("eventId",)
    assert [(p.field, p.value) for p in task.predicates] == [
        ("DestinationCity", "A and B"), ("ActualDelay", "0"),
    ]
    assert infer_task_contract('List event ID where city is "A"', fields) is None
    assert infer_task_contract('List event ID where delay < 0', fields) is None
    assert infer_task_contract('List event ID where actual delay < "2015-01-01"', fields) is None
    assert infer_task_contract('List event ID where actual delay < 0 or actual delay > 8', fields) is None
    assert infer_task_contract('How many late events have a code starting with C', ["Code"]) is None
    assert infer_task_contract('Which route has the highest actual delay? Please give its event ID', fields) is None
    rank = infer_task_contract(
        "Which area has the highest average value? Please give its unit ID",
        ["district_avg_value", "district_unit_id", "other_unit_id"], verified_rank_scope=True,
    )
    assert rank.output_fields == ("district_unit_id",)
    with pytest.raises(ValueError):
        BITaskContract.model_validate(task.model_dump() | {"extra": "invalid"})


@pytest.mark.parametrize("mode", ["selection", "slot_filling"])
def test_verified_tasks_use_real_mcp_protocol(mode, tmp_path, monkeypatch):
    database = tmp_path / "fixture.sqlite"
    with sqlite3.connect(database) as db:
        db.executescript("""
            CREATE TABLE signal (tag_code TEXT, reading INTEGER, description TEXT, name TEXT);
            INSERT INTO signal VALUES ('A9', 2, '<i>α</i> ', 'UnitOne'), ('B9', 7, '', 'UnitTwo'),
                 ('A9', 4, NULL, 'UnitThree'), ('AX', 8, 'unmatched', 'UnitThree');
        """)
    mapping = tmp_path / "mapping.json"
    mapping.write_text(json.dumps({"fixture": {
        "domain": "fixture", "server_type": mode,
        "init_args": {"alias_to_table_dict": {"": {
            "original_table_name": "signal", "modified_table_name": "signal",
        }}, "condition_sequence": []},
    }}))
    monkeypatch.setenv("MCP_TOOL_UNIVERSE_MAPPING", str(mapping))
    router = create_server(MCPServerConfig(database_path=str(database), domain="fixture", server_type="router"))

    async def run():
        async with create_connected_server_and_client_session(router.server) as session:
            tools = await MCPToolWrapper(session).get_tools()
            get = next(tool for tool in tools if tool.name == "get_data")
            source = json.loads(await get.ainvoke({"tool_universe_id": "fixture"}))
            exporter = next((tool for tool in tools if tool.name == "export_list"), None)
            for query, expected in (
                ('List description where tag code ends with "9"', ["<i>α</i> ", "", None]),
                ('List the description of the signals that have tag code that ends with number 9',
                 ["<i>α</i> ", "", None]),
                ('How many signals have a tag code starting with the letter A', 2),
                ('List distinct tag code where reading >= 4', ["B9", "A9", "AX"]),
                ('List top 2 tag code by reading', ["AX", "B9"]),
                ('List top 1 tag code by count', ["A9"]),
                ('List reading and description where tag code ends with "9"', [[2, "<i>α</i> "], [7, ""], [4, None]]),
                ('List reading where description starts with "unmatched"', [8]),
                ('Count tag code where reading > 100', 0),
                ('List description where reading > 100', []),
            ):
                response = await _run_verified_bi_task(query, source, tools, exporter, lambda event: None)
                assert response is not None, query
                assert json.loads(response.content) == expected
                assert response.tool_calls[0]["arguments"]["data_label"] == source["handle"]
            one = await _run_verified_bi_task("What is the description of UnitOne?", source, tools, exporter, lambda _: None)
            assert one.content == "<i>α</i> "
            typo = await _run_verified_bi_task("What's the descripition of UnitOne?", source, tools, exporter, lambda _: None)
            assert typo.content == one.content
            assert await _run_verified_bi_task("What is the description of UnitThree?", source, tools, exporter,
                                               lambda _: None) is None

    asyncio.run(run())


@pytest.mark.parametrize("name", ["filter_data", "select_data_equal_to"])
def test_semantic_progress_across_equivalent_filter_paths(name):
    from agents.mcp_tool_wrapper import BIOperationProgress, BIPlanningStalled

    progress = BIOperationProgress()

    def apply(handle, field, child):
        args = {"data_label": handle, "key_name": field, "value": "A"}
        if name == "filter_data":
            args["condition"] = "equal_to"
        progress.finish(progress.start(name, args), json.dumps({"handle": child}))

    apply("root", "first", "left")
    apply("left", "second", "path_one")
    apply("root", "second", "right")
    apply("right", "first", "path_two")
    with pytest.raises(BIPlanningStalled):
        apply("right", "first", "path_three")


def test_export_pages_stress_and_interruption():
    from types import SimpleNamespace

    class ExportSession:
        def __init__(self, count, interrupt=False):
            self.count = count
            self.interrupt = interrupt
            self.offsets = []

        async def call_tool(self, name, arguments):
            assert name == "export_list"
            start = arguments["offset"]
            self.offsets.append(start)
            if self.interrupt and start:
                raise asyncio.CancelledError
            values = list(range(start, min(start + 1000, self.count)))
            return SimpleNamespace(isError=False, content=[SimpleNamespace(text=json.dumps({
                "list_handle": "test", "num_records": self.count, "offset": start, "values": values,
            }))])

    async def run():
        session = ExportSession(100_003, interrupt=True)
        wrapper = MCPToolWrapper(session)
        with pytest.raises(asyncio.CancelledError):
            await wrapper._export_list("test")
        session.interrupt = False
        _, values = await wrapper._export_list("test")
        assert values == list(range(100_003))
        assert session.offsets[:4] == [0, 1000, 0, 1000]
        valid = ExportSession(258_124)
        _, values = await MCPToolWrapper(valid)._export_list("test")
        assert len(values) == 258_124 and values[-1] == 258_123
        oversized = ExportSession(12_732_996)
        status, values = await MCPToolWrapper(oversized)._export_list("test")
        assert "limit" in status and values is None and oversized.offsets == [0]

    asyncio.run(run())


def test_targeted_plan_and_offline_comparison():
    from collections import Counter
    from scripts.run_capability1_candidate import compare, create_selection

    plan = create_selection()
    assert len({item["uuid"] for item in plan["questions"]}) == 40
    assert Counter(item["cohort"] for item in plan["questions"]) == {
        "feedback": 16, "control": 12, "transfer": 12,
    }
    assert plan == create_selection()
    assert compare('["α",null,false]', ["α", None, False]) == (False, "agreement")
    assert compare("2.00", 2) == (False, "agreement")
    assert compare("[2, 1]", [1, 2]) == (False, "review")
    assert compare("area code 3", 3) == (False, "review")


@pytest.mark.skipif(os.getenv("VAKRA_DOCKER_BI_REPLAY") != "1", reason="requires local Docker BI service")
def test_docker_verified_affix_replays(monkeypatch):
    from benchmark.mcp_client import create_client_and_connect, load_mcp_config
    from scripts.run_capability1_candidate import baseline_rows, references

    monkeypatch.setenv("MCP_TOOL_UNIVERSE_MAPPING", "data/capability1_local_split/development/mcp_tool_universes.json")
    config = load_mcp_config("benchmark/mcp_connection_config.yaml")[1]
    cases = baseline_rows()
    expected = references("airline")

    async def run():
        async with create_client_and_connect(config, "airline") as session:
            wrapper = MCPToolWrapper(session, cache_tools=False)
            for position in (69, 70):
                case = cases[position]
                tools = {tool.name: tool for tool in await wrapper.get_tools()}
                arguments = {"tool_universe_id": case["uuid"]}
                source = json.loads(await tools["get_data"].ainvoke(arguments))
                tools = await wrapper.get_tools()
                response = await _run_verified_bi_task(case["question"], source, tools, None, lambda event: None)
                assert json.loads(response.content) == expected[case["uuid"]]["answer"]
                # Replay official tool names and arguments against a newly resolved root handle.
                replay_root = json.loads(await next(t for t in tools if t.name == "get_data").ainvoke(arguments))["handle"]
                handles = {source["handle"]: replay_root}
                for call in response.tool_calls:
                    tool = next(t for t in tools if t.name == call["tool_name"])
                    args = call["arguments"]
                    replayed = json.loads(await tool.ainvoke(args | {"data_label": handles[args["data_label"]]}))
                    original = json.loads(call["result"])
                    if isinstance(original, dict) and "handle" in original:
                        handles[original["handle"]] = replayed["handle"]
                        assert replayed.get("values") == original.get("values")
                        assert replayed["num_records"] == original["num_records"]
                    else:
                        assert replayed == original

    asyncio.run(run())


@pytest.mark.skipif(os.getenv("VAKRA_DOCKER_BI_REPLAY") != "1", reason="requires local Docker BI service")
def test_docker_ranked_entity_replays(monkeypatch):
    from benchmark.mcp_client import create_client_and_connect, load_mcp_config
    from benchmark_runner import _ground_address_county
    from scripts.run_capability1_candidate import baseline_rows

    monkeypatch.setenv("MCP_TOOL_UNIVERSE_MAPPING", "data/capability1_local_split/development/mcp_tool_universes.json")
    config = load_mcp_config("benchmark/mcp_connection_config.yaml")[1]
    cases = baseline_rows()

    async def run():
        async with create_client_and_connect(config, "address") as session:
            wrapper = MCPToolWrapper(session, cache_tools=False)
            for position in (1, 4):
                case = cases[position]
                get_data = next(t for t in await wrapper.get_tools() if t.name == "get_data")
                source = json.loads(await get_data.ainvoke({"tool_universe_id": case["uuid"]}))
                tools = await wrapper.get_tools()
                calls = []
                scoped, county = await _ground_address_county(case["question"], source, tools, calls)
                question = re.sub(rf"\s+in\s+{re.escape(county)}\s+county\b", "", case["question"], flags=re.I)
                response = await _run_verified_bi_task(question, scoped, tools, None, lambda event: None, verified_rank_scope=True)
                assert response is not None
                assert response.content == str(json.loads(case["expected_answer_json"]))
                assert response.tool_calls[0]["arguments"]["data_label"] == json.loads(calls[-1]["result"])["handle"]

    asyncio.run(run())

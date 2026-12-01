import asyncio
import json
import sqlite3
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from mcp.shared.memory import create_connected_server_and_client_session

from agents.agent_interface import ModelTimingCallback
from agents.mcp_tool_wrapper import MCPToolWrapper
from benchmark_runner import (
    _bi_rank_request, _bi_station_timestamp_plan, _bi_station_timestamp_request,
    _bi_year_id_plan, _execute_native_bi_plan, _related_award_plan,
)
from environment.m3.python_tools.mcp.bi_plan import BIPlan, BIPlanExecutor
from environment.m3.python_tools.mcp.config import MCPServerConfig
from environment.m3.python_tools.mcp.mcp_server import create_server
from environment.m3.python_tools.tools.slot_filling_tools import transform_data_to_datetime_part


@pytest.fixture
def executor(tmp_path):
    database = tmp_path / "fixture.sqlite"
    with sqlite3.connect(database) as db:
        db.executescript("""
            CREATE TABLE Category (id INTEGER PRIMARY KEY, label TEXT);
            INSERT INTO Category VALUES (3,'Rejected'), (8,'Approved');
            CREATE TABLE Population (id INTEGER PRIMARY KEY);
            INSERT INTO Population VALUES (1), (2), (3);
            CREATE TABLE Event (entity_id INTEGER, category_id INTEGER REFERENCES Category(id),
                                population_id INTEGER REFERENCES Population(id), birth TEXT,
                                seen TEXT, weight INTEGER);
        """)
    return BIPlanExecutor(database, {"": {"original_table_name": "Event", "modified_table_name": "Event"}})


@pytest.fixture
def source():
    return {
        "entity_id": [11, 12, 13, 11, 14, 15, 16],
        "category_id": [8, 3, 8, 8, 8, 8, 8],
        "population_id": [1, 1, 2, 1, 2, 1, 1],
        "birth": ["1992-09-01", "1992-10-01", "1992-08-20", "1992-09-01", None, "0000-01-01", "2020-02-31"],
        "seen": ["2020-07-01", "2020-04-01", "2020-01-10", "2020-06-01", None, None, None],
        "weight": [12, 9, 12, 6, 5, 4, 1],
    }


def test_lookup_and_chained_filters(executor, source):
    request = BIPlan.model_validate({
        "data_label": "initial",
        "filters": [{"column": "category_id", "operator": "category", "value": "APPROVED"},
                    {"column": "weight", "operator": "gt", "value": 8}],
        "project": ["entity_id"],
    })
    result = executor.execute(request, source)
    assert result["values"] == [11, 13]
    assert result["filters"][0]["lookup"]["code"] == 8
    assert [p["remaining_rows"] for p in result["filters"]] == [6, 2]
    request.filters[0].value = "Imaginary category"
    with pytest.raises(ValueError, match="does not resolve uniquely"):
        executor.execute(request, source)


def test_calendar_bounds_on_separate_columns_share_one_source(executor):
    data = {
        "entity_id": [11, 12, 13, 14, 15, 16],
        "start_date": ["1/1/2013", "10/12/2013", "2013-06-01", "12/31/2012", "1/1/2014", None],
        "end_date": ["2013-02-04", "1/1/2014", "6/2/2013", "1/1/2013", "1/2/2014", "1/1/2013"],
    }
    request = BIPlan.model_validate({
        "data_label": "initial",
        "filters": [
            {"column": "start_date", "operator": "gte", "value": "1/1/2013"},
            {"column": "start_date", "operator": "lt", "value": "2014-01-01"},
            {"column": "end_date", "operator": "lt", "value": "1/1/2014"},
        ],
        "project": ["entity_id"],
    })
    result = executor.execute(request, data)
    assert result["source_handle"] == "initial"
    assert result["values"] == [11, 13]
    assert [proof["remaining_rows"] for proof in result["filters"]] == [4, 3, 2]
    assert [proof["comparison"] for proof in result["filters"]] == ["calendar"] * 3
    assert result["filters"][0]["value"] == "1/1/2013"
    assert data["start_date"][0] == "1/1/2013"


@pytest.mark.parametrize("value", ["2/29/2013", "01/02/13", "2/1/2013 12:00"])
def test_calendar_predicates_reject_invalid_bounds(executor, value):
    request = BIPlan.model_validate({
        "data_label": "initial",
        "filters": [{"column": "event_date", "operator": "gte", "value": value}],
        "project": ["entity_id"],
    })
    with pytest.raises(ValueError, match="valid date literal for event_date"):
        executor.execute(request, {"entity_id": [11], "event_date": ["1/1/2013"]})


@pytest.mark.parametrize(("column", "cells", "bound"), [
    ("version", ["1/1/2013", "9/1/2012"], "2/1/2013"),
    ("release_date", ["alpha", "zulu"], "beta"),
])
def test_ordered_text_keeps_lexical_comparison(executor, column, cells, bound):
    request = BIPlan.model_validate({
        "data_label": "initial",
        "filters": [{"column": column, "operator": "lt", "value": bound}],
        "project": ["entity_id"],
    })
    result = executor.execute(request, {"entity_id": [11, 12], column: cells})
    assert result["values"] == [11]
    assert "comparison" not in result["filters"][0]


def test_year_id_plan_binds_one_event_date_and_preserves_ambiguity():
    query = "Please list devices id were used in sessions which stations were installed in 2013."
    data = {"key_details": [
        {"name": "session_device_id"},
        {"name": "session_start_date", "first_3_values": ["2013-05-10"]},
        {"name": "station_installation_date", "first_3_values": ["5/10/2013"]},
    ]}
    columns = {field["name"] for field in data["key_details"]}
    plan = _bi_year_id_plan(query, data, columns)
    assert plan["project"] == ["session_device_id"]
    assert [(f["column"], f["operator"], f["value"], f["chronological"])
            for f in plan["filters"]] == [
        ("station_installation_date", "gte", "2013-01-01", True),
        ("station_installation_date", "lt", "2014-01-01", True),
    ]
    assert _bi_year_id_plan(
        "List device ids where the station installation date was in 2013.", data, columns,
    ) is None
    assert _bi_year_id_plan(query.replace("sessions", "each session"), data, columns) is None
    data["key_details"].append({"name": "site_installation_date", "first_3_values": ["2013-03-01"]})
    assert _bi_year_id_plan(query, data, columns | {"site_installation_date"}) is None


@pytest.mark.parametrize("exported", [[11, 13], [11]])
def test_native_distinct_list_requires_complete_export(exported):
    payload = {"source_handle": "root", "project": ["entity_id"], "num_records": 3, "list_handle": "raw"}
    plan_tool = SimpleNamespace(name="execute_bi_plan", ainvoke=AsyncMock(return_value=json.dumps(payload)))
    unique_tool = SimpleNamespace(name="select_unique_values", ainvoke=AsyncMock(
        return_value=json.dumps({"list_handle": "unique", "num_records": 2}),
    ))
    export_tool = SimpleNamespace(name="export_list", ainvoke=AsyncMock(
        return_value=SimpleNamespace(artifact=exported, content="BI export"),
    ))
    arguments = (plan_tool, export_tool, "root", {"project": ["entity_id"]})
    if len(exported) == 1:
        with pytest.raises(RuntimeError, match="Incomplete BI list export"):
            asyncio.run(_execute_native_bi_plan(*arguments, unique_tool=unique_tool))
    else:
        result = asyncio.run(_execute_native_bi_plan(*arguments, unique_tool=unique_tool))
        assert json.loads(result.content) == exported
    unique_tool.ainvoke.assert_awaited_once_with({"unique_array": "raw"})


def test_deferred_mcp_join_preserves_exact_timestamp_and_duplicate_observations(tmp_path, monkeypatch):
    path = tmp_path / "status.sqlite"
    with sqlite3.connect(path) as db:
        db.executescript("""
            CREATE TABLE station (id INTEGER PRIMARY KEY, name TEXT);
            CREATE TABLE status (station_id INTEGER, time TEXT, bikes_available INTEGER);
            INSERT INTO station VALUES (1, 'Central Station'), (2, 'Other Station');
            INSERT INTO status VALUES (1, '2013/08/29 12:06:01', 2),
                (1, '2013-08-29T12:06:01', 2), (1, '2013/08/29 12:06:02', 3),
                (1, NULL, 4), (2, '2013/08/29 12:06:01', 5);
        """)
    station = {"original_table_name": "station", "modified_table_name": "station"}
    status = {"original_table_name": "status", "modified_table_name": "status"}
    mapping = tmp_path / "mapping.json"
    mapping.write_text(json.dumps({
        "initial": {"domain": "fixture", "server_type": "selection", "init_args": {
            "alias_to_table_dict": {"": station}, "condition_sequence": [],
        }},
        "join": {"domain": "fixture", "server_type": "selection", "init_args": {
            "alias_to_table_dict": {"S": station, "T": status},
            "condition_sequence": [["S.id", "T.station_id", "INNER"]],
        }},
    }))
    monkeypatch.setenv("MCP_TOOL_UNIVERSE_MAPPING", str(mapping))
    router = create_server(MCPServerConfig(database_path=str(path), domain="fixture", server_type="router"))
    request = _bi_station_timestamp_request(
        "How many bikes can be borrowed in Central Station at 12:06:01 on 2013/8/29?",
    )

    async def run():
        async with create_connected_server_and_client_session(router.server) as session:
            async def call(name, args):
                result = await session.call_tool(name, args)
                assert not result.isError
                return json.loads(result.content[0].text)

            source = await call("get_data", {"tool_universe_id": "join", "defer_join": True})
            assert source["deferred"] and source["num_records"] is None
            assert router.tool_universe_id == "initial"
            columns = [field["name"] for field in source["key_details"]]
            assert _bi_station_timestamp_plan(request, [*columns, "alternate_timestamp"]) is None
            plan = _bi_station_timestamp_plan(request, columns)
            result = await call("execute_bi_plan", {"data_label": source["handle"], **plan})
            assert result["source_handle"] == source["handle"]
            assert result["project"] == ["status_bikes_available"]
            assert result["values"] == [2, 2]
            assert result["filters"][1]["operator"] == "timestamp_eq"
            plan["filters"][0]["value"] = "central Station"
            result = await call("execute_bi_plan", {"data_label": source["handle"], **plan})
            assert result["values"] == []
            await call("get_data", {"tool_universe_id": "join"})
            assert source["handle"] not in router._handle_store

    asyncio.run(run())


def test_award_lookup_uses_requested_entity_key_not_joined_preview(tmp_path):
    path = tmp_path / "awards.sqlite"
    with sqlite3.connect(path) as db:
        db.executescript("""
            CREATE TABLE Athlete (id INTEGER PRIMARY KEY, birth_date TEXT, name TEXT);
            CREATE TABLE Season (Season_Year INTEGER, Judges_Award INTEGER REFERENCES Athlete(id),
                                 Players_Award INTEGER REFERENCES Athlete(id));
            INSERT INTO Athlete VALUES (11, '1989-02-03', 'First'), (46, '1991-04-05', 'Second');
        """)
    columns = ["Season_Season_Year", "Season_Judges_Award", "Season_Players_Award", "Athlete_Birth_Date"]
    data = {"key_details": [{"name": col} for col in columns],
            "related_lookups": {col: {"columns": ["id", "birth_date", "name"], "key": "id"}
                                for col in columns[1:3]}}
    rows = dict(zip(columns, [[2025], [11], [46], ["1989-02-03"]], strict=True))
    plan = _related_award_plan("Give the birth date of the 2025 Players Award winner.", data)
    assert plan["related"]["column"] == "Season_Players_Award"
    config = {"T1": {"original_table_name": "Season", "modified_table_name": "Season"}}
    executor = BIPlanExecutor(path, config)
    request = BIPlan.model_validate({"data_label": "root", **plan})
    result = executor.execute(request, rows)
    assert result["values"] == ["1991-04-05"]
    assert result["related"]["entity_ids_preview"] == [46]
    rows["Season_Players_Award"] = [999]
    with pytest.raises(ValueError, match="Could not resolve"):
        executor.execute(request, rows)


def test_award_planner_rejects_unverified_relationship():
    data = {"key_details": [{"name": key} for key in ("Season_Season_Year", "Season_Community_Award")]}
    with pytest.raises(RuntimeError, match="no verified entity relationship"):
        _related_award_plan("Who won the Community Award in 2025?", data)


def test_full_date_rank_preserves_identity_for_earliest_related_record(executor, source):
    request = BIPlan.model_validate({
        "data_label": "initial",
        "filters": [{"column": "category_id", "operator": "category", "value": "Approved"}],
        "rank": {"column": "birth", "direction": "desc", "limit": 3, "chronological": True,
                 "entity_key": "entity_id", "related_date": "seen"},
        "project": ["entity_id", "seen"],
    })
    result = executor.execute(request, source)
    assert result["values"] == [[11, "2020-06-01"], [13, "2020-01-10"]]
    assert result["ranking_eligible_count"] == 2
    assert source["birth"][0] == "1992-09-01"


def test_full_date_ties_and_missing_related_record(executor, source):
    source["birth"][2] = source["birth"][0]
    source["seen"][2] = None
    request = BIPlan.model_validate({
        "data_label": "initial",
        "rank": {"column": "birth", "direction": "asc", "limit": 1, "chronological": True,
                 "entity_key": "entity_id", "include_ties": True},
        "project": ["entity_id"],
    })
    assert executor.execute(request, source)["values"] == [11, 13]
    request.rank.related_date = "seen"
    assert executor.execute(request, source)["values"] == [11]


def test_grouped_comparison_includes_zero_count_population(executor, source):
    request = BIPlan.model_validate({
        "data_label": "initial",
        "group": {"by": "population_id", "include_zero": True, "reduce": "difference",
                  "compare_column": "category_id", "compare_labels": ["Approved", "Rejected"]},
    })
    result = executor.execute(request, source)
    assert result["groups"] == 3 and result["population_scope"] == "foreign_key"
    assert result["averages"] == [2, 1 / 3]
    assert result["value"] == pytest.approx(5 / 3)


def test_ranked_result_has_no_padding_and_verified_projection(executor, source):
    plan = _bi_rank_request("List the product IDs of the top nine products by weight.", {"Product_Id", "Weight"})
    assert plan == {"project": ["Product_Id"], "rank": {"column": "Weight", "limit": 9, "direction": "desc"}}
    payload = {"source_handle": "initial", "project": ["Product_Id"], "rank": plan["rank"],
               "eligible_count": 2, "ranking_eligible_count": 2, "num_records": 2, "values": [13, 11]}
    tool = SimpleNamespace(name="execute_bi_plan", ainvoke=AsyncMock(return_value=json.dumps(payload)))
    response = asyncio.run(_execute_native_bi_plan(tool, None, "initial", plan))
    assert json.loads(response.content) == [13, 11]
    payload["values"] = [13, 11, 0]
    tool.ainvoke.return_value = json.dumps(payload)
    with pytest.raises(RuntimeError, match="incomplete inline"):
        asyncio.run(_execute_native_bi_plan(tool, None, "initial", plan))


def test_datetime_transform_leaves_source_handle_unchanged():
    table = {"DOB": ["2000-01-02"], "_dtypes": {"DOB": "object"}}
    result = transform_data_to_datetime_part(table, "DOB", "%Y")
    assert result["DOB"] == [2000]
    assert result["_dtypes"]["DOB"] == "int64"
    assert table == {"DOB": ["2000-01-02"], "_dtypes": {"DOB": "object"}}


def test_diagnostics_record_mcp_cancellation_and_model_interruption():
    events = []

    async def cancel_tool():
        session = SimpleNamespace(call_tool=AsyncMock(side_effect=asyncio.CancelledError))
        wrapper = MCPToolWrapper(session)
        wrapper.diagnostic_callback = events.append
        with pytest.raises(asyncio.CancelledError):
            await wrapper._call_mcp("filter_data", {"data_label": "root"})

    asyncio.run(cancel_tool())
    callback = ModelTimingCallback(events.append)
    callback.on_chat_model_start({}, [], run_id=uuid4())
    callback.finish_pending()
    assert [(e["channel"], e["phase"]) for e in events] == [
        ("mcp", "start"), ("mcp", "finish"), ("model", "start"), ("model", "finish"),
    ]
    assert events[1]["status"] == "cancelled"
    assert events[3]["status"] == "interrupted"
    assert events[1]["duration_s"] >= 0


def test_calendar_equality_handles_year_first_slash_and_leaves_timestamp_exact(executor):
    source = {"flight_date": ["2018/8/15", "2018-08-15", "2018-08-16", None],
              "event_timestamp": ["2018/08/15 12:00:00", "2018-08-15T12:00:00", None, None],
              "label": [0, 1, 2, 3]}
    date_filter = BIPlan.model_validate({
        "data_label": "source", "project": ["label"],
        "filters": [{"column": "flight_date", "operator": "eq", "value": "2018-08-15"}],
    })
    assert executor.execute(date_filter, source)["values"] == [0, 1]
    timestamp_filter = BIPlan.model_validate({
        "data_label": "source", "project": ["label"],
        "filters": [{"column": "event_timestamp", "operator": "eq", "value": "2018-08-15T12:00:00"}],
    })
    assert executor.execute(timestamp_filter, source)["values"] == [1]

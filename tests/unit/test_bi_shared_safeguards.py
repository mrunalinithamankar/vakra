import asyncio
import json
import sqlite3
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from agents.agent_interface import AgentResponse
from benchmark_runner import _run_bi_selection_agent
from environment.m3.python_tools.mcp.bi_plan import BIPlan, BIPlanExecutor


def fake_tool(name, *, result=None, handler=None):
    return SimpleNamespace(name=name, ainvoke=AsyncMock(
        return_value=json.dumps(result), side_effect=handler,
    ))


def run_query(query, columns, tools, *, metadata=None, fallback=None):
    agent = SimpleNamespace(
        _tools=tools,
        _initial_data_scope=None,
        _initial_data_peek={"handle": "root", "key_details": columns, **(metadata or {})},
        run=AsyncMock(
            return_value=fallback, side_effect=None if fallback else AssertionError("Unexpected model fallback"),
        ),
    )
    return asyncio.run(_run_bi_selection_agent(agent, query, None, lambda _: None))


def details(*names):
    return [{"name": name} for name in names]


def filter_call(source, output, key, value, count):
    return {"tool_name": "select_data_equal_to", "arguments": {
        "data_label": source, "key_name": key, "value": value,
    }, "result": json.dumps({"handle": output, "num_records": count})}


def plan_tool(tmp_path, sql, table, rows):
    path = tmp_path / "synthetic.sqlite"
    with sqlite3.connect(path) as connection:
        connection.executescript(sql)
    executor = BIPlanExecutor(path, {"": {"original_table_name": table, "modified_table_name": table}})

    def invoke(arguments):
        result = executor.execute(BIPlan.model_validate(arguments), rows)
        if "values" in result:
            result["num_records"] = len(result["values"])
        return json.dumps(result)

    return executor, fake_tool("execute_bi_plan", handler=invoke)


def test_foreign_key_label_controls_the_entire_projected_list(tmp_path):
    rows = {"Entry_Id": [15, 16, 17, 17], "Outcome": [3, 9, 9, 9]}
    executor, tool = plan_tool(tmp_path, """
        CREATE TABLE Outcome (id INTEGER PRIMARY KEY, name TEXT);
        INSERT INTO Outcome VALUES (3, 'Reviewed'), (9, 'Nominated');
        CREATE TABLE Entry (Entry_Id INTEGER, Outcome INTEGER REFERENCES Outcome(id));
    """, "Entry", rows)
    response = run_query("List entry IDs which were marked as nominated.", details(*rows), [tool],
                         metadata={"category_lookups": executor.category_metadata(rows)})
    assert json.loads(response.content) == [16, 17, 17]
    result = json.loads(response.tool_calls[0]["result"])
    assert result["filters"][0]["lookup"]["code"] == 9


def test_qualified_id_list_completes_preview_from_filtered_handle():
    calls = [filter_call("root", "selected", "Review_Winner_Name", "A. Smith", 4)]
    getter = fake_tool("get_Review_Ids", result=[1, 5, 4, 5])
    response = run_query("List down the review ID of reviews that were won by A. Smith.",
                         details("Review_Id", "Review_Winner_Name"), [getter],
                         fallback=AgentResponse(content="[1, 5, 4]", tool_calls=calls))
    assert json.loads(response.content) == [1, 5, 4, 5]
    getter.ainvoke.assert_awaited_once_with({"data_label": "selected"})


def test_fallback_cannot_accept_a_guessed_category_code():
    calls = [filter_call("root", "selected", "Outcome", 3, 1)]
    native = fake_tool("execute_bi_plan")
    getter = fake_tool("get_Entry_Ids", result=[1])
    with pytest.raises(RuntimeError, match="unresolved category"):
        run_query("List entry IDs where the outcome was nominated.",
                  details("Entry_Id", "Outcome"), [native, getter],
                  metadata={"category_lookups": {"Outcome": {"labels": ["Nominated"]}}},
                  fallback=AgentResponse(content="[1]", tool_calls=calls))
    getter.ainvoke.assert_not_awaited()


def test_projection_cannot_finalize_from_one_of_two_competing_leaves():
    calls = [filter_call("root", "one", "Status", "Open", 1),
             filter_call("root", "two", "Date", "2023-07-01", 1), {
                 "tool_name": "get_Entry_Ids", "arguments": {"data_label": "one"}, "result": "[1]",
             }]
    getter = fake_tool("get_Entry_Ids", result=[1])
    with pytest.raises(RuntimeError, match="competing filter branches"):
        run_query("List the entry IDs where the status and date match.", details("Entry_Id"), [getter],
                  fallback=AgentResponse(content="[1]", tool_calls=calls))


def test_calendar_range_and_metric_form_one_filter_chain():
    columns = details("Visit_Id", "Duration")
    columns.append({"name": "Visit_Date", "first_3_values": ["2023-05-01"]})
    lower = fake_tool("select_data_greater_than_equal_to", result={"handle": "lower", "num_records": 7})
    upper = fake_tool("select_data_less_than")
    upper.ainvoke.side_effect = [
        json.dumps({"handle": "year", "num_records": 3}), json.dumps({"handle": "final", "num_records": 2}),
    ]
    count = fake_tool("compute_data_count", result=2)
    response = run_query("How many visits in 2023 had durations of less than 12?", columns, [lower, upper, count])
    assert response.content == "2"
    assert [call["arguments"]["data_label"] for call in response.tool_calls] == ["root", "lower", "year", "final"]
    assert [call["arguments"].get("value") for call in response.tool_calls][:3] == ["2023-01-01", "2024-01-01", 12]


def test_seniority_uses_full_dates_and_rejects_invalid_dates(tmp_path):
    rows = {"Worker_Birth_Date": ["1982-11-01", "1982-03-01", "0000-01-01", None],
            "Worker_Country_Name": ["First", "Second", "Invalid", "Missing"]}
    _, tool = plan_tool(tmp_path, "CREATE TABLE Worker (id INTEGER);", "Worker", rows)
    columns = details("Worker_Birth_Date")
    columns += [{"name": "Worker_Country_Name", "first_3_values": rows["Worker_Country_Name"][:3]}]
    response = run_query("Which country is the oldest employee from?", columns, [tool])
    assert response.content == "Second"
    assert response.tool_calls[0]["arguments"]["rank"]["chronological"] is True


def test_related_lookup_follows_verified_id_before_nationality(tmp_path):
    rows = {"Award": [22], "Country_Name": ["Unrelated"]}
    _, tool = plan_tool(tmp_path, """
        CREATE TABLE Country (id INTEGER PRIMARY KEY, Country_Name TEXT);
        INSERT INTO Country VALUES (1, 'Unrelated'), (2, 'Correct');
        CREATE TABLE Recipient (id INTEGER PRIMARY KEY, Country_Id INTEGER REFERENCES Country(id));
        INSERT INTO Recipient VALUES (11, 1), (22, 2);
        CREATE TABLE Season (Award INTEGER REFERENCES Recipient(id));
    """, "Season", rows)
    result = json.loads(asyncio.run(tool.ainvoke({
        "data_label": "root", "related": {"column": "Award", "follow": "Country_Id", "project": ["Country_Name"]},
    })))
    assert result["values"] == ["Correct"]
    assert result["related"]["entity_ids_preview"] == [22]


def test_group_comparison_reduces_scalar_over_population(tmp_path):
    rows = {"Project_Id": [1, 1, 2], "Outcome": [5, 5, 8]}
    executor, tool = plan_tool(tmp_path, """
        CREATE TABLE Project (id INTEGER PRIMARY KEY);
        INSERT INTO Project VALUES (1), (2), (3);
        CREATE TABLE Outcome (id INTEGER PRIMARY KEY, name TEXT);
        INSERT INTO Outcome VALUES (5, 'Members'), (8, 'Guests');
        CREATE TABLE Decision (Project_Id INTEGER REFERENCES Project(id), Outcome INTEGER REFERENCES Outcome(id));
    """, "Decision", rows)
    response = run_query("What is the difference in the average number of submissions by members and guests in projects?",
                         details(*rows), [tool], metadata={"category_lookups": executor.category_metadata(rows)})
    assert json.loads(response.content) == pytest.approx(1 / 3)
    assert json.loads(response.tool_calls[0]["result"])["groups"] == 3


def test_exact_group_count_requires_measure_coverage_and_scalar_result(tmp_path):
    rows = {"Project_Id": [1, 1, 1, 2], "Phase": [1, 1, 2, 1]}
    _, tool = plan_tool(tmp_path, "CREATE TABLE Project (id INTEGER);", "Project", rows)
    query = "Count the projects with exactly two phases."
    with pytest.raises(RuntimeError, match="verified coverage"):
        run_query(query, details(*rows), [tool])
    assert tool.ainvoke.await_count == 0
    response = run_query(query, details(*rows), [tool], metadata={"complete_group_measures": ["Phase"]})
    assert response.content == "1"
    incomplete = fake_tool("execute_bi_plan", result={"source_handle": "root", "values": [[1, 2]]})
    with pytest.raises(RuntimeError, match="did not verify"):
        run_query(query, details(*rows), [incomplete], metadata={"complete_group_measures": ["Phase"]})

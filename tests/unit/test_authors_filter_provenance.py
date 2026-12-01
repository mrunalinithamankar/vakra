import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from agents.agent_interface import AgentResponse
from benchmark_runner import (
    _authors_affiliation_requirements,
    _authors_selection,
    _execute_bi_selection,
    _run_authors_agent,
    _verify_bi_filter_chain,
)
from environment.m3.python_tools.tools.slot_filling_tools import aggregate_data, filter_data


COLUMNS = {"Paper_Title", "Paper_Year", "PaperAuthor_Affiliation", "PaperAuthor_AuthorId", "PaperAuthor_Name"}
QUESTION = 'Among the authors of the paper "A <sup>2</sup> Study", how many are affiliated with Example Lab?'


def step(tool_name, result, **arguments):
    return {"tool_name": tool_name, "arguments": arguments, "result": json.dumps(result)}


def count_chain(*, reverse=False, rows=1, value=None, count_handle="both", include_count=True):
    predicates, key = _authors_affiliation_requirements(QUESTION, COLUMNS)
    clauses = list(predicates.items())[:: -1 if reverse else 1]
    calls = []
    for index, ((operation, column), literal) in enumerate(clauses):
        result = {"handle": ("one", "both")[index], "num_records": (2, rows)[index]}
        calls.append(step(f"select_data_{operation}", result, key_name=column,
                          value=literal if value is None else value,
                          data_label=("root", "one")[index]))
    if include_count:
        calls.append(step("compute_data_count", rows, key_name=key, data_label=count_handle))
    return calls


@pytest.mark.parametrize(("kwargs", "count", "reason"), [
    ({"rows": 0}, 0, None),
    ({"reverse": True}, 1, None),
    ({"reverse": True, "rows": 0}, 0, None),
    ({"value": "Wrong literal"}, None, "rejected predicates"),
    ({"include_count": False}, None, "missing final count operation"),
    ({"count_handle": "one"}, None, "count did not use the final filtered handle"),
])
def test_filter_chain(kwargs, count, reason):
    actual, error = _verify_bi_filter_chain(
        count_chain(**kwargs), "root", *_authors_affiliation_requirements(QUESTION, COLUMNS)
    )
    assert actual == count
    assert (error is None) if reason is None else reason in error


def test_filter_chain_rejects_partial_operator_and_count_mismatch():
    requirements = _authors_affiliation_requirements(QUESTION, COLUMNS)
    chain = count_chain()
    chain[0]["tool_name"] = "select_data_contains"
    assert "rejected predicates" in _verify_bi_filter_chain(chain, "root", *requirements)[1]
    chain = count_chain(rows=0)
    chain[-1]["result"] = "1"
    assert "does not match" in _verify_bi_filter_chain(chain, "root", *requirements)[1]


def test_empty_tool_result_can_be_filtered_and_counted():
    table = {"Title": ["Example"], "Affiliation": ["Another lab"], "AuthorId": [1]}
    empty = filter_data(table, "Affiliation", "Missing lab", "equal_to")
    narrowed = filter_data(empty, "Title", "Example", "equal_to")
    assert narrowed["Title"] == []
    assert aggregate_data(narrowed, "count", "AuthorId") == 0


def test_runner_preserves_rejected_trace_and_uses_verified_zero():
    messages = []
    bad_calls = count_chain(include_count=False)
    good_calls = count_chain(rows=0, reverse=True)
    agent = SimpleNamespace(
        _tools=[], _initial_data_handle="root",
        _initial_data_peek={"key_details": [{"name": column} for column in COLUMNS]},
        run=AsyncMock(side_effect=[
            AgentResponse(content="One", tool_calls=bad_calls),
            AgentResponse(content="An ungrounded answer", tool_calls=good_calls),
        ]),
    )
    response = asyncio.run(_run_authors_agent(agent, QUESTION, messages.append))
    assert response.content == "0"
    rejected = next(message for message in messages if "Rejected Authors attempt" in message)
    assert json.loads(rejected.split("attempt ", 1)[1]) == {
        "attempt": 1, "reason": "missing final count operation", "tool_calls": bad_calls,
    }


def test_named_author_and_named_title_use_exact_filters():
    a = _authors_selection("Please list the titles of papers whose authors include Chris Lee.", COLUMNS)
    b = _authors_selection('List the names of the authors of the paper "A <sup>2</sup> Study".', COLUMNS)
    assert a[0] == [("equal_to", "PaperAuthor_Name", "Chris Lee")]
    assert b[0] == [("equal_to", "Paper_Title", "A <sup>2</sup> Study")]


@pytest.mark.parametrize(("query", "terminal", "year"), [
    ("What is the oldest published book?", "compute_data_min", 1995),
    ("What is the title and journal homepage of the latest published paper?", "compute_data_max", 2020),
])
def test_publication_extrema_use_only_positive_year_handles(query, terminal, year):
    selection = _authors_selection(query, COLUMNS | {"Journal_HomePage"})
    assert selection[0][0] == ("greater_than", "Paper_Year", 0)
    filters = AsyncMock(side_effect=[
        json.dumps({"handle": "known_years", "num_records": 2}),
    ])
    exact = AsyncMock(return_value=json.dumps({"handle": "extremum", "num_records": 1}))
    extremum = AsyncMock(return_value=str(year))
    tools = [
        SimpleNamespace(name="select_data_greater_than", ainvoke=filters),
        SimpleNamespace(name="select_data_equal_to", ainvoke=exact),
        SimpleNamespace(name=terminal, ainvoke=extremum),
        SimpleNamespace(name="get_Paper_Titles", ainvoke=AsyncMock(return_value='["Paper"]')),
        SimpleNamespace(name="get_Journal_HomePages", ainvoke=AsyncMock(return_value='["https://example.org"]')),
        SimpleNamespace(name="truncate", ainvoke=AsyncMock(side_effect=['["Paper"]', '["https://example.org"]'])),
    ]
    assert asyncio.run(_execute_bi_selection(selection, {"handle": "root"}, tools)).content
    extremum.assert_awaited_once_with({"data_label": "known_years", "key_name": "Paper_Year"})
    exact.assert_awaited_once_with({"data_label": "known_years", "key_name": "Paper_Year", "value": year})

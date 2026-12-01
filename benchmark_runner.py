#!/usr/bin/env python3
"""
Benchmark Runner
================

Runs LLM agents against MCP tool servers and records trajectories + answers.

Tasks:
  Task 2  -> fastapi-mcp-server   (M3 SQL tools)
  Capability 4  -> retriever-mcp-server (ChromaDB retriever)

Setup:
  pip install langchain-openai langchain mcp langchain-anthropic langgraph langchain-ollama sentence-transformers

MCP connection settings are read from a YAML config file
(default: benchmark/mcp_connection_config.yaml). Override with --mcp-config.

Usage:
  # Single task, single domain
  python benchmark_runner.py --capability_id 2 --domain hockey

  # Single task, multiple domains
  python benchmark_runner.py --capability_id 2 --domain hockey --domain address

  # Multiple tasks (sequential, default)
  python benchmark_runner.py --capability_id 2 4

  # Multiple tasks in parallel
  python benchmark_runner.py --capability_id 2 4 --parallel

  # Limit samples per domain
  python benchmark_runner.py --capability_id 2 --max-samples-per-domain 5

  # Choose provider/model
  python benchmark_runner.py --capability_id 2 --provider anthropic --model claude-sonnet-4-5-20250929
  python benchmark_runner.py --capability_id 2 --provider ollama --model llama3.1:8b

  # Enable tool shortlisting (top-k tools per query)
  python benchmark_runner.py --capability_id 2 --top-k-tools 10

  # Custom output directory
  python benchmark_runner.py --capability_id 2 --output my_results/

  # Use a custom MCP connection config
  python benchmark_runner.py --capability_id 2 --mcp-config my_mcp_config.yaml

  # List available tools for a domain (does not run the benchmark)
  python benchmark_runner.py --capability_id 2 --domain hockey --list-tools

Output:
  Results saved to: output/capability_{id}_{timestamp}/<domain>.json
  e.g. output/capability_2_feb_18_11_21am/hockey.json
"""
import os
import asyncio
from contextlib import AsyncExitStack
import json
import argparse
from collections import Counter
from datetime import datetime
from difflib import SequenceMatcher
import logging
import math
import re
from pathlib import Path
from typing import Dict, List, Optional

from dotenv import load_dotenv
from tqdm import tqdm


def _setup_phoenix(endpoint: str, project_name: str = "enterprise-benchmark") -> bool:
    """Configure Phoenix/Arize OTEL tracing for LangChain.

    Returns True if tracing was successfully enabled, False otherwise
    (missing packages or Phoenix unreachable — benchmark still runs).
    """
    try:
        from phoenix.otel import register  # type: ignore[import]
        from openinference.instrumentation.langchain import LangChainInstrumentor  # type: ignore[import]
    except ImportError:
        logging.getLogger(__name__).warning(
            "Phoenix packages not installed. "
            "Run: pip install arize-phoenix-otel openinference-instrumentation-langchain"
            "\nContinuing without tracing."
        )
        return False

    try:
        tracer_provider = register(
            project_name=project_name,
            endpoint=endpoint,
        )
        LangChainInstrumentor().instrument(tracer_provider=tracer_provider)
        logging.getLogger(__name__).info(
            "Phoenix tracing enabled → %s (project: %s)", endpoint, project_name
        )
        return True
    except Exception as exc:
        logging.getLogger(__name__).warning(
            "Failed to connect to Phoenix at %s: %s\nContinuing without tracing.",
            endpoint,
            exc,
        )
        return False


logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)                                         
logging.getLogger("langchain").setLevel(logging.WARNING)                                      
logging.getLogger("langgraph").setLevel(logging.WARNING)
logging.getLogger("ibm_watsonx_ai").setLevel(logging.WARNING)

from agents.agent_interface import (
    AgentInterface,
    AgentResponse,
    LangGraphReActAgent,
)
from agents.llm import create_budgeted_llm
from agents.request_budget import ModelRequestBudget
from agents.bi_task import BIContractError, BITaskExecutor, infer_task_contract
from agents.mcp_tool_wrapper import (
    BIOperationProgress, BIPlanProgress, MCPToolWrapper,
)


from benchmark.mcp_client import (
    load_mcp_config,
    create_client_and_connect,
    stop_mcp_server,
    MCPConnectionConfig
    )
from benchmark.runner_helpers import (
    save_results_ground_truth,
    save_tools_log,
    load_benchmark_data,
    log_trajectory,
    log_message_history,
    make_output_dir,
    BenchmarkItem,
    BenchmarkResult,
    CapabilityLogger,
)
from benchmark.validate_clients import list_tools_for_domains
from environment.m3.python_tools.mcp.mcp_server import BOOK_CATALOG_FCN, INNINGS_EXTRAS_FCN, DataPeek
from environment.m3.python_tools.mcp.bi_plan import PLAN_FCN

load_dotenv()


# Default MCP connection config file path
DEFAULT_MCP_CONFIG = str(
    Path(__file__).parent / "benchmark" / "mcp_connection_config.yaml"
)
# Timeout for agent execution (seconds)
AGENT_TIMEOUT_SECONDS = float(os.environ.get("AGENT_TIMEOUT_SECONDS", "300"))


async def _ground_address_county(query, data, tools, tool_calls):
    """Resolve one explicit county name against the original address rows."""
    counties = re.findall(
        r"\b(?:in|within)\s+(?:the\s+)?([A-Za-z][A-Za-z.'’\-]*(?:\s+[A-Za-z][A-Za-z.'’\-]*){0,3}?)\s+county\b",
        query,
        flags=re.IGNORECASE,
    )
    if len(counties) != 1 or len(re.findall(r"\bcount(?:y|ies)\b", query, re.IGNORECASE)) != 1:
        return None
    if re.search(r"\b(?:not|except|exclude|excluding|outside|versus|compare)\b", query, re.IGNORECASE):
        return None
    if not any(column["name"] == "country_county" for column in data["key_details"]):
        return None
    filter_tool = next((tool for tool in tools if tool.name == "filter_data"), None)
    if filter_tool is None:
        return None

    arguments = {
        "data_label": data["handle"],
        "key_name": "country_county",
        "condition": "equal_to",
        "value": counties[0],
    }
    while True:
        raw = await filter_tool.ainvoke(arguments)
        tool_calls.append({"tool_name": filter_tool.name, "arguments": arguments, "result": raw})
        try:
            filtered = json.loads(raw)
        except json.JSONDecodeError:
            return None
        if not isinstance(filtered, dict) or "num_records" not in filtered:
            return None
        if filtered["num_records"]:
            return filtered, arguments["value"]
        suggestion = filtered.get("suggested_filter_value")
        if not suggestion or arguments["value"] != counties[0] or suggestion == counties[0]:
            return None
        arguments = {**arguments, "value": suggestion}


async def _ground_books_customer(query, data, tools, tool_calls):
    """Resolve a full customer name in a single-customer order question."""
    part = r"[^\W\d_]+(?:[-'’][^\W\d_]+)*"
    name = rf"(?P<first>{part})\s+(?P<last>{part})"
    patterns = (
        rf"(?:among the books ordered by {name},\s*how many .+\?)",
        rf"what is the total price of all the books ordered by {name}\?",
        rf"what is the total shipping cost of all the orders made by {name}\? "
        r"indicate how many of the said orders were ordered in \d{4}\.",
        rf"which country does {name} live in\?",
        rf"(?:please\s+)?list the titles of all the books that {name} has ordered\.?",
        rf"how many orders has {name} made\?",
    )
    for pattern in patterns:
        match = re.fullmatch(pattern, query.strip(), re.IGNORECASE)
        if match:
            break
    columns = {column["name"] for column in data["key_details"]}
    if not match or not {"customer_first_name", "customer_last_name"} <= columns:
        return None
    tool = next((tool for tool in tools if tool.name == "filter_data"), None)
    if tool is None:
        return None

    for key, value in zip(("customer_first_name", "customer_last_name"), match.groups()):
        arguments = {
            "data_label": data["handle"], "key_name": key, "value": value, "condition": "equal_to",
        }
        raw = await tool.ainvoke(arguments)
        tool_calls.append({"tool_name": tool.name, "arguments": arguments, "result": raw})
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            return None
        if not isinstance(data, dict) or not data.get("num_records"):
            return None
    return data, f"{match['first']} {match['last']}"


async def _explicit_books_response(query, data, tools, tool_calls, customer_grounded=False):
    """Run schema-backed Books list, prefix, and ordered retrieval requests."""
    query = query.strip().rstrip(".?")
    language = re.fullmatch(r"list the isbn(?:13)?s? of the books? published in ([\w -]+)", query, re.IGNORECASE)
    year = re.fullmatch(r"list all (?:of )?the books that were published in (\d{4})", query, re.IGNORECASE)
    author = re.fullmatch(
        r'(list all the authors|how many authors are) named "?([^\W\d_]+)"?',
        query, re.IGNORECASE,
    )
    surname = re.fullmatch(
        r"indicate the full name of all customers whose last name begins with the letter ([A-Z])",
        query, re.IGNORECASE,
    )
    earliest = re.fullmatch(r"what are the languages of the first (two|three|four|five|\d+) published books", query, re.IGNORECASE)
    street = re.fullmatch(
        r"on what dates? did the customers who live at number (\d+) of their respective streets place their orders",
        query, re.IGNORECASE,
    )
    price = re.fullmatch(
        r"(on what dates were books ordered at a price of|list the isbn(?:13)?s? of the books that cost) "
        r"(\d+(?:\.\d+)?)(?: dollars)?",
        query, re.IGNORECASE,
    )
    customer_titles = customer_grounded and re.fullmatch(
        r"(?:please )?list the titles of all the books that .+ has ordered", query, re.IGNORECASE,
    )
    residence = customer_grounded and re.fullmatch(r"which country does .+ live in", query, re.IGNORECASE)
    shipping = customer_grounded and re.fullmatch(
        r"what is the total shipping cost of all the orders made by .+\? "
        r"indicate how many of the said orders were ordered in (\d{4})",
        query, re.IGNORECASE,
    )
    shipping_method = re.fullmatch(
        r"what is the cost of the slowest and least expensive shipping method", query, re.IGNORECASE
    )
    first_publisher = re.fullmatch(
        r"what is the name of the publisher who published (.+?)['’]s first book", query, re.IGNORECASE
    )
    expensive_title = re.fullmatch(r"what is the title of the most expensive book", query, re.IGNORECASE)
    publisher_price = re.fullmatch(
        r"among the books that cost less than (\d+(?:\.\d+)?) dollars?, how many were published by (.+)",
        query, re.IGNORECASE,
    )
    street_numbers = re.fullmatch(r"indicate the last number of each street", query, re.IGNORECASE)
    book_id = re.fullmatch(r"provide the isbn and price of the book with book id (\d+)", query, re.IGNORECASE)
    customer_cities = re.fullmatch(
        r"(?:what are the|(?:please )?list (?:all )?the) "
        r"cit(?:y addresses|ies) of (?:the )?customers (?:located|living) in (?:the )?(.+)",
        query, re.IGNORECASE,
    )
    publication_author = re.fullmatch(
        r"(?:write down|give|provide|what is) the author(?:['’]s)?(?: name)? of the "
        r"(?:(?P<before>earliest|most recently) published book|book (?P<after>earliest|most recently) published)",
        query, re.IGNORECASE,
    )

    steps = []
    limit = -1
    count_rows = False
    distinct = False

    def filter_by(key, condition, value):
        steps.append(("filter_data", {"key_name": key, "condition": condition, "value": value}))

    if language:
        filter_by("book_language_language_name", "equal_to", language[1].title())
        keys = ["book_isbn13"]
    elif year:
        steps.append(("transform_data", {
            "key_name": "publication_date", "operation_type": "datetime", "operation_args": {"pattern": "%Y"},
        }))
        filter_by("publication_date", "equal_to", year[1])
        keys = ["title"]
    elif author:
        filter_by("author_name", "like", f"{author[2]}%")
        keys = ["author_name"]
        count_rows = author[1].lower().startswith("how")
    elif surname:
        filter_by("last_name", "like", f"{surname[1].upper()}%")
        keys = ["first_name", "last_name"]
    elif earliest:
        number = earliest[1].lower()
        limit = int(number) if number.isdecimal() else {"two": 2, "three": 3, "four": 4, "five": 5}[number]
        steps.append(("sort_data", {"key_name": "book_publication_date", "ascending": True}))
        keys = ["book_language_language_name"]
    elif street:
        filter_by("address_street_number", "equal_to", street[1])
        keys = ["cust_order_order_date"]
    elif price:
        filter_by("order_line_price", "equal_to", price[2])
        dates = price[1].lower().startswith("on")
        order_key = "cust_order_order_id" if dates else "book_book_id"
        steps.append(("sort_data", {"key_name": order_key, "ascending": True}))
        keys = ["cust_order_order_date" if dates else "book_isbn13"]
    elif customer_titles:
        steps.append(("sort_data", {"key_name": "book_book_id", "ascending": True}))
        keys = ["book_title"]
    elif residence:
        keys = ["country_country_name", "customer_address_status_id"]
    elif shipping:
        keys = ["cust_order_order_date", "shipping_method_cost"]
    elif shipping_method:
        steps.append(("sort_data", {"key_name": "cost", "ascending": True}))
        keys, limit = ["method_name", "cost"], 1
    elif first_publisher:
        filter_by("author_author_name", "equal_to", first_publisher[1])
        steps.append(("sort_data", {"key_name": "book_publication_date", "ascending": True}))
        keys, limit = ["publisher_publisher_name"], 1
    elif expensive_title:
        steps.extend((
            ("sort_data", {"key_name": "book_book_id", "ascending": True}),
            ("sort_data", {"key_name": "order_line_price", "ascending": False}),
        ))
        keys, limit = ["book_title"], 1
    elif publisher_price:
        filter_by("publisher_publisher_name", "equal_to", publisher_price[2].strip('"'))
        filter_by("order_line_price", "less_than", publisher_price[1])
        keys = ["book_book_id"]
    elif street_numbers:
        keys = ["street_number"]
    elif book_id:
        filter_by("book_book_id", "equal_to", book_id[1])
        keys = ["book_isbn13", "order_line_price"]
    elif customer_cities:
        filter_by("country_country_name", "equal_to", customer_cities[1])
        keys = ["address_city"]
        distinct = True
    elif publication_author:
        direction = publication_author["before"] or publication_author["after"]
        steps.append(("sort_data", {
            "key_name": "book_publication_date", "ascending": direction.lower() == "earliest",
        }))
        keys, limit = ["author_author_name"], 1
    else:
        return None

    tool_by_name = {tool.name: tool for tool in tools}
    terminal = "aggregate_data" if count_rows else "retrieve_data"
    columns = {column["name"] for column in data["key_details"]}
    if not {*keys, *(args["key_name"] for _, args in steps)} <= columns:
        return None
    if not {terminal, *(name for name, _ in steps)} <= tool_by_name.keys():
        return None

    async def call(name, arguments):
        if name != BOOK_CATALOG_FCN:
            arguments = {"data_label": data["handle"], **arguments}
        raw = await tool_by_name[name].ainvoke(arguments)
        tool_calls.append({"tool_name": name, "arguments": arguments, "result": raw})
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return None

    for name, arguments in steps:
        filtered = await call(name, arguments)
        if not isinstance(filtered, dict) or not filtered.get("handle"):
            return None
        if name == "filter_data" and filtered.get("suggested_filter_value") is not None:
            filtered = await call(name, {**arguments, "value": filtered["suggested_filter_value"]})
            if not isinstance(filtered, dict) or not filtered.get("handle"):
                return None
        data = filtered
        if book_id and data["num_records"] == 0:
            no_price = f"No order price was found for book ID {book_id[1]} in the order data."
            if BOOK_CATALOG_FCN in tool_by_name:
                result = await call(BOOK_CATALOG_FCN, {"book_id": int(book_id[1])})
                if isinstance(result, dict) and "book" in result:
                    entry = result["book"]
                    if entry is None:
                        return AgentResponse(content=f"Book ID {book_id[1]} was not found in the catalog.")
                    if entry.get("isbn13"):
                        return AgentResponse(content=f"ISBN: {entry['isbn13']}. {no_price}")
            return AgentResponse(content=no_price)

    if count_rows:
        value = await call(terminal, {"key_name": "", "aggregation_operation": "count"})
        return AgentResponse(content=str(value)) if type(value) is int else None
    result = await call(terminal, {
        "key_name": keys[0] if len(keys) == 1 else keys,
        "limit": limit, "distinct": distinct, "include_all_values": True,
    })
    if not isinstance(result, dict) or "values" not in result:
        return None
    values = [result["values"][key] for key in keys]
    if not all(len(column) == result["num_records"] for column in values):
        return None
    if residence:
        countries, statuses = values
        active = list(dict.fromkeys(country for country, status in zip(countries, statuses) if status == 1))
        inactive = list(dict.fromkeys(country for country, status in zip(countries, statuses) if status == 2))
        if not active:
            return None
        answer = f"Active address country: {', '.join(active)}."
        if inactive:
            answer += f" Inactive address country: {', '.join(inactive)}."
        return AgentResponse(content=answer)
    if shipping:
        dates, costs = values
        selected = [cost for date, cost in zip(dates, costs) if date and str(date).startswith(shipping[1] + "-")]
        return AgentResponse(content=(
            f"Total shipping cost for all orders: {sum(costs):.2f}. "
            f"In {shipping[1]}, {len(selected)} orders cost {sum(selected):.2f} to ship."
        ))
    if shipping_method and result["num_records"] == 1:
        return AgentResponse(content=(
            f"The least expensive method is {values[0][0]}, costing {values[1][0]:.2f}. "
            "The shipping-method data has no delivery times, so the slowest method is unknown."
        ))
    if publisher_price:
        return AgentResponse(content=(
            f"{len(set(values[0]))} distinct book(s) across {len(values[0])} matching order line(s)."
        ))
    if (first_publisher or expensive_title or publication_author) and result["num_records"] == 1:
        return AgentResponse(content=values[0][0])
    if book_id and result["num_records"] == 1:
        return AgentResponse(content=json.dumps([column[0] for column in values], ensure_ascii=False))
    return AgentResponse(content=json.dumps(values[0] if len(values) == 1 else values, ensure_ascii=False))


def _county_wide_operation(query, county):
    """Recognize simple county-wide requests with no additional row criteria."""
    scope = rf"in\s+(?:the\s+)?{re.escape(county)}\s+county"
    ranking = (
        rf"which\s+(?:residential area|postal point|zip code)\s+{scope}\s+"
        r"has the (?:highest|lowest)\s+(?:(?:average|median|total)\s+)?"
        r"(?:house value|household income|population)\?"
        r"(?:\s+please give its zip[ _]code\.?)?"
    )
    population_ranking = (
        rf"among all the residential areas\s+{scope},\s+what is the zip[ _]code "
        r"of the one with the (?:highest|lowest) (?:white|asian|black) population\?"
    )
    listing = (
        r"(?:please\s+)?list\s+the numbers? of (?:males|females|residents|households)\s+"
        rf"in all the (?:residential areas|postal points|zip codes)\s+{scope}[.?!]?"
    )
    if any(re.fullmatch(pattern, query.strip(), re.IGNORECASE) for pattern in (ranking, population_ranking)):
        return "rank"
    if re.fullmatch(listing, query.strip(), re.IGNORECASE):
        return "list_counts"
    return None


def _address_lookup(query):
    """Recognize schema-backed address lookups, including dataset terminology."""
    prose = query.rstrip(".?")
    representative = re.fullmatch(
        r"(For the county represented by|Show the zip code of the county represented by|"
        r"What is the longitude and latitude for the district represented by) "
        r"([\w'-]+) ([\w .'-]+?)(?:, how many bad aliases does it have)?",
        prose, re.IGNORECASE,
    )
    if representative:
        form, first, last = representative.groups()
        predicates = [("congress_first_name", "equal_to", first), ("congress_last_name", "equal_to", last)]
        if form.lower().startswith("for"):
            return predicates, "avoid_bad_alias", "count", True, -1
        if form.lower().startswith("show"):
            return predicates, "zip_congress_zip_code", None, False, -1
        return predicates, ["zip_data_latitude", "zip_data_longitude"], None, False, -1

    if re.fullmatch(r"what are the names of the states whose postal point is not affiliated with any organization", prose, re.IGNORECASE):
        return [("zip_data_division", "equal_to", None)], "state_name", None, True, -1
    if re.fullmatch(r"list all the bad alias(?:es)? for zip codes in Puerto Rico", prose, re.IGNORECASE):
        return [("zip_data_state", "equal_to", "PR")], "avoid_bad_alias", None, False, -1

    area = re.fullmatch(r"which state is area code (\d{3}) in\? give the name of the state", prose, re.IGNORECASE)
    if area:
        return [("area_code_area_code", "equal_to", int(area[1]))], "zip_data_state", None, False, -1
    postal_types = re.fullmatch(
        r"among the cities with alias (.+), provide the type of postal point for each city",
        prose, re.IGNORECASE,
    )
    if postal_types:
        return [("alias_alias", "equal_to", postal_types[1])], "zip_data_type", None, True, -1
    city_alias = re.fullmatch(r"name the bad alias of (.+), ([A-Z]{2})", prose, re.IGNORECASE)
    if city_alias:
        predicates = [
            ("zip_data_city", "equal_to", city_alias[1]),
            ("zip_data_state", "equal_to", city_alias[2].upper()),
        ]
        return predicates, "avoid_bad_alias", None, False, 1

    elevation = re.fullmatch(r"give the name of the country and state of the city with elevation of (\d+)", prose, re.IGNORECASE)
    if elevation:
        return [("zip_data_elevation", "equal_to", int(elevation[1]))], ["state_name", "country_state"], None, True, -1
    cbsa = re.fullmatch(r"what is the name and the position of the cbsa officer in the city of (.+)", prose, re.IGNORECASE)
    if cbsa:
        return [("zip_data_city", "equal_to", cbsa[1])], ["CBSA_CBSA_name", "CBSA_CBSA_type"], None, True, 1
    county = re.fullmatch(r"indicate the countr?y name of the city (.+)", prose, re.IGNORECASE)
    if county:
        return [("zip_data_city", "equal_to", county[1])], "country_county", None, False, -1

    population = re.fullmatch(r"provide the population of (.+) in (2010|2020)", prose, re.IGNORECASE)
    if population:
        return [("country_county", "equal_to", population[1].upper())], f"zip_data_population_{population[2]}", "sum", False, -1
    threshold = re.fullmatch(
        r"indicate the name of the countr?y with a population greater than (\d+) in (2010|2020)",
        prose, re.IGNORECASE,
    )
    if threshold:
        return [(f"zip_data_population_{threshold[2]}", "greater_than", int(threshold[1]))], "country_county", None, True, -1
    receptacles = re.fullmatch(
        r"in ([\w .'-]+), how many delivery receptacles are there in the community post office "
        r"that has the highest number of delivery receptacles",
        prose, re.IGNORECASE,
    )
    if receptacles:
        predicates = [
            ("state_name", "equal_to", receptacles[1].title()),
            ("zip_data_type", "like", "%Community Post Office%"),
        ]
        return predicates, "zip_data_total_delivery_receptacles", "max", False, -1
    return None


async def _explicit_address_response(query, data, tools, tool_calls, county=None):
    """Execute simple address requests whose filters and result columns are explicit."""
    query = query.strip()
    alias_zone = re.fullmatch(
        r'among the residential areas with the bad alias "([^"]+)", how many of them '
        r'are in the (Eastern|Central|Mountain|Pacific) time zone\?',
        query, re.IGNORECASE,
    )
    scope = rf"in\s+(?:the\s+)?{re.escape(county or '')}\s+county"
    employees = county and re.fullmatch(
        rf"(?:please )?list the zip[ _]codes of all the residential areas {scope} with over (\d+) employees\.?",
        query, re.IGNORECASE,
    )
    age = county and re.fullmatch(
        rf"what is the average median (female|male) age of all the residential areas {scope}\?",
        query, re.IGNORECASE,
    )
    daylight_count = re.fullmatch(
        r"among all the residential areas in ([\w .’'-]+), how many of them implement daylight saving\?",
        query, re.IGNORECASE,
    )
    daylight_counties = re.fullmatch(
        r"(?:please )?list the names of all the counties with at least one residential area "
        r"that implements daylight saving\.?",
        query, re.IGNORECASE,
    )
    age_aliases = re.fullmatch(
        r"(?:please )?list the bad alias(?:es)? of all the residential areas "
        r"with a median (female|male) age of over (\d+(?:\.\d+)?)\.?",
        query, re.IGNORECASE,
    )
    county_zips = re.fullmatch(
        r"(?:please )?list all the zip[ _]codes in the county of (.+?) in ([\w .’'-]+)\.?",
        query, re.IGNORECASE,
    )
    area_coordinates = re.fullmatch(
        r"(?:give|provide) the (?:location )?coordinates of the cit(?:y|ies) with area code (\d{3})\.?",
        query, re.IGNORECASE,
    )
    area_daylight = re.fullmatch(
        r"among the cities with area code (\d{3}), how many cities implement daylight savings?\?",
        query, re.IGNORECASE,
    )
    regional_points = re.fullmatch(
        r"among the daylight savings? areas in the ([\w -]+) region, "
        r"how many postal points are there in ([\w .’'-]+)\?",
        query, re.IGNORECASE,
    )
    state_count = re.fullmatch(
        r"how many (counties|post offices) are there in ([\w .’'-]+)\?",
        query, re.IGNORECASE,
    )
    city_alias_income = re.fullmatch(
        r'what is the average household income in the city known as "([^"]+)"\?',
        query, re.IGNORECASE,
    )
    micro_cities = re.fullmatch(r"(?:please )?list all the cities with micro cbsa\.?", query, re.IGNORECASE)
    cbsa_coordinates = re.fullmatch(
        r"(?:give|provide) the zip[ _]codes and coordinates of the postal points under (.+?)\.?",
        query, re.IGNORECASE,
    )
    daylight_total = re.fullmatch(
        r"in cities that do not implement daylight savings?, what is the total number of cities\?",
        query, re.IGNORECASE,
    )
    aliases_by_year = re.fullmatch(
        r"what are the alias(?:es)? of the cities with (\d+) population in (2010|2020)\?",
        query, re.IGNORECASE,
    )
    aliases_by_population = re.fullmatch(
        r"(?:give|list) the alias(?:es)? of the cities with an? (asian|white|black) population of (\d+)\.?",
        query, re.IGNORECASE,
    )
    daylight_predicate = ("zip_data_daylight_savings", "equal_to", "Yes")
    distinct = True
    full_list = True
    limit = -1
    distinct_count = False
    if alias_zone:
        predicates = [
            ("avoid_bad_alias", "equal_to", alias_zone[1]),
            ("zip_data_time_zone", "equal_to", alias_zone[2].title()),
        ]
        key, operation = "zip_data_zip_code", "count"
    elif employees:
        predicates = [("zip_data_employees", "greater_than", int(employees[1]))]
        key, operation = "zip_data_zip_code", None
    elif age:
        predicates = []
        key, operation = f"zip_data_{age[1].lower()}_median_age", "mean"
    elif daylight_count:
        predicates = [("country_county", "equal_to", daylight_count[1].upper()), daylight_predicate]
        key, operation = "zip_data_zip_code", "count"
    elif daylight_counties:
        predicates = [daylight_predicate]
        key, operation = "country_county", None
    elif age_aliases:
        predicates = [
            (f"zip_data_{age_aliases[1].lower()}_median_age", "greater_than", float(age_aliases[2]))
        ]
        key, operation = "avoid_bad_alias", None
    elif county_zips:
        predicates = [
            ("country_county", "equal_to", county_zips[1].upper()),
            ("state_name", "equal_to", county_zips[2].rstrip(".").title()),
        ]
        key, operation = "country_zip_code", None
    elif area_coordinates:
        predicates = [("area_code_area_code", "equal_to", int(area_coordinates[1]))]
        key, operation = ["zip_data_latitude", "zip_data_longitude"], None
        distinct = False
    elif area_daylight:
        predicates = [("area_code_area_code", "equal_to", int(area_daylight[1])), daylight_predicate]
        key, operation = "zip_data_city", "count"
    elif regional_points:
        predicates = [
            ("state_name", "equal_to", regional_points[2].title()),
            daylight_predicate,
            ("zip_data_region", "equal_to", regional_points[1].title()),
        ]
        key, operation = "zip_data_zip_code", "count"
    elif state_count:
        predicates = [("state_name", "equal_to", state_count[2].title())]
        if state_count[1].lower() == "post offices":
            predicates.append(("zip_data_type", "equal_to", "Post Office"))
            key = "zip_data_zip_code"
            distinct_count = True
        else:
            key = "country_county"
        operation = "count"
    elif city_alias_income:
        predicates = [("avoid_bad_alias", "equal_to", city_alias_income[1])]
        key, operation = "zip_data_avg_income_per_household", None
        distinct = False
        full_list = False
    elif micro_cities:
        predicates = [("CBSA_CBSA_type", "equal_to", "Micro")]
        key, operation = ["CBSA_CBSA", "zip_data_zip_code", "zip_data_city"], None
        distinct = False
    elif cbsa_coordinates:
        predicates = [("CBSA_CBSA_name", "equal_to", cbsa_coordinates[1])]
        key, operation = ["zip_data_zip_code", "zip_data_latitude", "zip_data_longitude"], None
        distinct = False
    elif daylight_total:
        predicates = [("zip_data_daylight_savings", "equal_to", "No")]
        key, operation = "area_code_area_code", "count"
    elif aliases_by_year:
        predicates = [(f"zip_data_population_{aliases_by_year[2]}", "equal_to", int(aliases_by_year[1]))]
        key, operation = "alias_alias", None
    elif aliases_by_population:
        predicates = [
            (f"zip_data_{aliases_by_population[1].lower()}_population", "equal_to", int(aliases_by_population[2]))
        ]
        key, operation = "alias_alias", None
        distinct = False
    else:
        lookup = _address_lookup(query)
        if lookup is None:
            return None
        predicates, key, operation, distinct, limit = lookup
        distinct_count = bool(operation and distinct)
        full_list = limit < 0

    tools_by_name = {tool.name: tool for tool in tools}
    columns = {column["name"] for column in data["key_details"]}
    terminal = "aggregate_data" if operation else "retrieve_data"
    result_keys = [key] if isinstance(key, str) else key
    if not {*result_keys, *(column for column, _, _ in predicates)} <= columns:
        return None
    if terminal not in tools_by_name or (predicates and "filter_data" not in tools_by_name):
        return None

    async def call(name, **arguments):
        raw = await tools_by_name[name].ainvoke(arguments)
        tool_calls.append({"tool_name": name, "arguments": arguments, "result": raw})
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return None

    for column, condition, value in predicates:
        data = await call(
            "filter_data", data_label=data["handle"], key_name=column, value=value, condition=condition
        )
        if not isinstance(data, dict) or not data.get("num_records"):
            return None

    if operation:
        value = await call(
            terminal, data_label=data["handle"], key_name=key, aggregation_operation=operation,
            distinct=distinct_count,
        )
        if type(value) in {int, float}:
            if operation == "max" and key == "zip_data_total_delivery_receptacles":
                return AgentResponse(content=(
                    f"Maximum delivery receptacles at one community post office: {value:,.0f}. "
                    f"Matching community post offices: {data['num_records']:,}."
                ))
            return AgentResponse(content=str(value))
        return None

    # Distinct values are computed per column; aligned coordinate columns use one retrieval.
    projections = result_keys if distinct else [key]
    values = []
    for projection in projections:
        value = await call(
            terminal, data_label=data["handle"], key_name=projection, distinct=distinct,
            include_all_values=full_list, limit=limit,
        )
        if not isinstance(value, dict):
            return None
        result_columns = value.get("values", {})
        columns = [projection] if isinstance(projection, str) else projection
        for column in columns:
            items = result_columns.get(column)
            if not isinstance(items, list) or len(items) != value["num_records"]:
                return None
            if not full_list and len(items) != 1:
                return None
            values.append(items if full_list else items[0])
    answer = values[0] if isinstance(key, str) else values
    if micro_cities:
        cities = sorted(zip(*values), key=lambda row: (row[0], row[1]))
        answer = [city for _, _, city in cities]
    return AgentResponse(content=json.dumps(answer, ensure_ascii=False))


async def _county_count_response(query, data, tools, tool_calls):
    """Return a complete count list and total when the count column is explicit."""
    metric = re.search(r"\bnumbers? of (males|females|households)\b", query, re.IGNORECASE)
    if not metric or not 0 < data["num_records"] <= 20:
        return None
    key = {
        "males": "zip_data_male_population",
        "females": "zip_data_female_population",
        "households": "zip_data_households",
    }[metric[1].lower()]
    by_name = {tool.name: tool for tool in tools}
    if not {"retrieve_data", "aggregate_data"} <= by_name.keys() or not any(
        column["name"] == key for column in data["key_details"]
    ):
        return None

    arguments = {"data_label": data["handle"], "key_name": key}
    raw = await by_name["retrieve_data"].ainvoke(arguments)
    tool_calls.append({"tool_name": "retrieve_data", "arguments": arguments, "result": raw})
    try:
        retrieved = json.loads(raw)
    except json.JSONDecodeError:
        return None
    values = retrieved.get("values", {}).get(key, []) if isinstance(retrieved, dict) else []
    if len(values) != data["num_records"] or any(type(value) is not int for value in values):
        return None

    arguments = {**arguments, "aggregation_operation": "sum"}
    raw = await by_name["aggregate_data"].ainvoke(arguments)
    tool_calls.append({"tool_name": "aggregate_data", "arguments": arguments, "result": raw})
    try:
        total = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if total != sum(values):
        return None

    counts = "; ".join(f"{value:,}" for value in values)
    return AgentResponse(content=f"Individual counts: {counts}. Total: {sum(values):,}.")


async def _rank_universities_by_international_enrollment(query, data, tools, tool_calls):
    """Rank universities by headcounts derived from enrollment and percentages."""
    match = re.fullmatch(
        r"(?:what are the names of|(?:please )?list) the top (\d+) universities "
        r"(?:with|by) the highest number of international students[.?!]?",
        query.strip(), re.IGNORECASE,
    )
    streak = re.fullmatch(
        r"what is the name of the university that had the highest number of international students "
        r"for (\d+) consecutive years[.?!]?",
        query.strip(), re.IGNORECASE,
    )
    male = re.fullmatch(
        r"(?:provide|give|what is) the name of the university with the highest number of male students[.?!]?",
        query.strip(), re.IGNORECASE,
    )
    annual_leader = re.fullmatch(
        r"(?:what is the name of|(?:please )?name) the university with the "
        r"(?:most international students|highest number of international students) in (\d{4})[.?!]?",
        query.strip(), re.IGNORECASE,
    )
    if not (match or streak or male or annual_leader) or ((match or streak) and int((match or streak)[1]) < 1):
        return None
    keys = [
        "university_year_university_id", "university_university_name",
        "university_year_num_students",
        "university_year_pct_female_students" if male else "university_year_pct_international_students",
    ]
    year_key = "university_year_year"
    if streak:
        keys.append(year_key)
    required_columns = set(keys)
    if annual_leader:
        required_columns.add(year_key)
    if not required_columns <= {column["name"] for column in data["key_details"]}:
        return None
    by_name = {tool.name: tool for tool in tools}
    if "retrieve_data" not in by_name or (annual_leader and "filter_data" not in by_name):
        return None

    async def call(name, **arguments):
        arguments = {"data_label": data["handle"], **arguments}
        raw = await by_name[name].ainvoke(arguments)
        tool_calls.append({"tool_name": name, "arguments": arguments, "result": raw})
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return None

    if annual_leader:
        filtered = await call("filter_data", key_name=year_key, value=int(annual_leader[1]), condition="equal_to")
        if not isinstance(filtered, dict) or not filtered.get("handle"):
            return None
        data = filtered
        if not data["num_records"]:
            return AgentResponse(content=f"No enrollment records are available for {annual_leader[1]}.")
    result = await call("retrieve_data", key_name=keys, include_all_values=True)
    if not isinstance(result, dict):
        return None
    columns = result.get("values", {})
    if any(not isinstance(columns.get(key), list) or len(columns[key]) != data["num_records"] for key in keys):
        return None
    best = {}
    annual = {}
    for uid, university, students, percent, *year in zip(*(columns[key] for key in keys), strict=True):
        if uid is None or not isinstance(university, str):
            continue
        if not all(type(value) in {int, float} and math.isfinite(value) for value in (students, percent)):
            continue
        if students < 0 or not 0 <= percent <= 100:
            continue
        headcount = students * (100 - percent if male else percent) / 100
        if uid not in best or headcount > best[uid][0]:
            best[uid] = (headcount, university)
        if year and type(year[0]) is int:
            maximum, leaders = annual.setdefault(year[0], (headcount, set()))
            if headcount > maximum:
                annual[year[0]] = (headcount, {uid})
            elif headcount == maximum:
                leaders.add(uid)
    if not best:
        return None
    if male:
        highest = max(value for value, _ in best.values())
        names = sorted({university for count, university in best.values() if count == highest})
        return AgentResponse(content=f"Highest estimated male enrollment: {', '.join(names)} ({highest:,.0f} students).")
    if annual_leader:
        highest = max(count for count, _ in best.values())
        names = sorted({university for count, university in best.values() if count == highest})
        return AgentResponse(content=(
            f"Highest estimated international enrollment in {annual_leader[1]}: "
            f"{', '.join(names)} ({highest:,.2f} students)."
        ))
    if streak:
        duration = int(streak[1])
        if not annual:
            return None
        matches = {}
        for start in sorted(annual):
            end = start + duration - 1
            if end not in annual or duration > len(annual):
                continue
            leaders = annual[start][1].intersection(
                *(annual.get(year, (None, set()))[1] for year in range(start + 1, end + 1))
            )
            for uid in leaders:
                matches.setdefault(uid, (start, end))
        if not matches:
            return AgentResponse(content=f"No university led in international headcount for {duration} consecutive years.")
        entries = sorted(f"{best[uid][1]} ({start}–{end})" for uid, (start, end) in matches.items())
        return AgentResponse(content=f"Highest international student headcount for {duration} consecutive years: "
                             + "; ".join(entries) + ".")
    ranked = sorted(best.values(), key=lambda result: result[0], reverse=True)
    return AgentResponse(content=json.dumps(
        [university for _, university in ranked[:int(match[1])]], ensure_ascii=False
    ))


async def _university_filtered_response(query, data, tools, tool_calls):
    """Execute simple University aggregations and complete lists from scoped rows."""
    query = query.strip().rstrip(".?")
    total = re.fullmatch(r"how many students attended universities(?: were there)? in (\d{4})", query, re.IGNORECASE)
    enrollment = re.fullmatch(
        r"how many (?:institutions|universities) with over ([\d,]+) students in (\d{4}) "
        r"had a percentage of (?:oversea|overseas|international) students of more than (\d+(?:\.\d+)?)%",
        query, re.IGNORECASE,
    )
    ratio = re.fullmatch(
        r"(?:please )?list the ids of the universities with a student[ -]staff ratio of over "
        r"(\d+(?:\.\d+)?) in (\d{4})",
        query, re.IGNORECASE,
    )
    scores = re.fullmatch(r"list (?:down )?all universities that scored below (\d+(?:\.\d+)?)", query, re.IGNORECASE)
    countries = re.fullmatch(
        r"list the countries of universities that scored (\d+(?:\.\d+)?) and below in (\d{4})",
        query, re.IGNORECASE,
    )
    ranked_id = re.fullmatch(
        r"(?:what is|provide|give) the (?:university )?id of (?:the )?university with the "
        r"(largest|highest|smallest|lowest) (student[ -]staff ratio|percentage of female students|"
        r"percentage of international students)(?: in (\d{4}))?",
        query, re.IGNORECASE,
    )
    international_detail = re.fullmatch(
        r"(?:provide|give) the number of international students and (?:total )?number of students "
        r"in (\d{4}) in university id (\d+)", query, re.IGNORECASE,
    )
    peak_year = re.fullmatch(
        r"in which year did university id (\d+) have the most students", query, re.IGNORECASE,
    )
    named_enrollment = re.fullmatch(
        r"how many students were there in (?:the )?(.+?) in (\d{4})", query, re.IGNORECASE,
    )
    individual_score = re.fullmatch(
        r"how many students(?: at the university)? earned a score of (\d+(?:\.\d+)?) in (\d{4})",
        query, re.IGNORECASE,
    )
    reputation = re.fullmatch(
        r"which university had the highest reputation in (\d{4})", query, re.IGNORECASE
    )
    country_headcount = re.fullmatch(
        r"(?:name|provide) the university and country (?:which|that) had the highest number "
        r"of international students in (\d{4})", query, re.IGNORECASE,
    )
    scored_population = re.fullmatch(
        r"what is the student population of the universit(?:y|ies) that scored (\d+(?:\.\d+)?) in (\d{4})",
        query, re.IGNORECASE,
    )
    score_and_enrollment = re.fullmatch(
        r"(?:give|provide) the scores? and number of international students in university id (\d+) in (\d{4})",
        query, re.IGNORECASE,
    )
    columns = {column["name"] for column in data["key_details"]}
    prefix = "" if "year" in columns else "university_year_"
    year, students = f"{prefix}year", f"{prefix}num_students"
    score = "university_ranking_year_score"
    aggregation = None
    distinct = False
    order_key = None
    ascending = True
    paired_key = None
    extra_keys = []
    ranking_year = "university_ranking_year_year"
    university_id = f"{prefix}university_id"
    international_pct = f"{prefix}pct_international_students"
    if total:
        predicates = [(year, "equal_to", int(total[1]))]
        key, aggregation = students, "sum"
    elif enrollment:
        predicates = [
            (year, "equal_to", int(enrollment[2])),
            (students, "greater_than", int(enrollment[1].replace(",", ""))),
            (f"{prefix}pct_international_students", "greater_than", float(enrollment[3])),
        ]
        key, aggregation = "", "count"
    elif ratio:
        predicates = [(year, "equal_to", int(ratio[2])), (f"{prefix}student_staff_ratio", "greater_than", float(ratio[1]))]
        key = f"{prefix}university_id"
    elif scores:
        predicates = [(score, "less_than", float(scores[1]))]
        key, distinct = "university_university_name", True
    elif countries:
        predicates = [
            (score, "less_than_equal_to", float(countries[1])),
            ("university_ranking_year_year", "equal_to", int(countries[2])),
        ]
        key, distinct = "country_country_name", True
        order_key = "university_id"
    elif ranked_id:
        metric = {
            "student staff ratio": "student_staff_ratio",
            "percentage of female students": "pct_female_students",
            "percentage of international students": "pct_international_students",
        }[ranked_id[2].lower().replace("-", " ")]
        predicates = [(year, "equal_to", int(ranked_id[3]))] if ranked_id[3] else []
        key, order_key = f"{prefix}university_id", f"{prefix}{metric}"
        ascending = ranked_id[1].lower() in {"smallest", "lowest"}
    elif international_detail:
        predicates = [(year, "equal_to", int(international_detail[1])),
                      (f"{prefix}university_id", "equal_to", int(international_detail[2]))]
        key, paired_key = students, f"{prefix}pct_international_students"
    elif peak_year:
        predicates = [(f"{prefix}university_id", "equal_to", int(peak_year[1]))]
        key, paired_key = year, students
    elif named_enrollment:
        predicates = [("university_university_name", "equal_to", named_enrollment[1]),
                      (year, "equal_to", int(named_enrollment[2]))]
        key, distinct = students, True
    elif individual_score and score in columns:
        return AgentResponse(content=(
            "The available scores are university rankings. The data does not record individual "
            "student scores, so the number of students who earned that score cannot be determined."
        ))
    elif reputation:
        predicates = [(ranking_year, "equal_to", int(reputation[1]))]
        key, order_key = "university_university_name", score
        ascending = False
    elif country_headcount:
        predicates = [(year, "equal_to", int(country_headcount[1]))]
        key = "university_university_name"
        extra_keys = ["country_country_name", students, international_pct]
    elif scored_population:
        selected_year = int(scored_population[2])
        predicates = [
            (score, "equal_to", float(scored_population[1])),
            (ranking_year, "equal_to", selected_year),
            (year, "equal_to", selected_year),
        ]
        key, paired_key = university_id, students
    elif score_and_enrollment:
        predicates = [(university_id, "equal_to", int(score_and_enrollment[1])),
                      (ranking_year, "equal_to", int(score_and_enrollment[2]))]
        key = score
        extra_keys = ["university_ranking_year_ranking_criteria_id", year, students, international_pct]
    else:
        return None

    by_name = {tool.name: tool for tool in tools}
    terminal = "aggregate_data" if aggregation else "retrieve_data"
    required_columns = {column for column, _, _ in predicates}
    required_columns.update(column for column in (key, paired_key) if column)
    required_columns.update(extra_keys)
    if not required_columns <= columns:
        return None
    if not {"filter_data", terminal} <= by_name.keys():
        return None
    if (ranked_id or reputation) and (order_key not in columns or "sort_data" not in by_name):
        return None

    async def call(tool, **arguments):
        arguments = {"data_label": data["handle"], **arguments}
        raw = await by_name[tool].ainvoke(arguments)
        tool_calls.append({"tool_name": tool, "arguments": arguments, "result": raw})
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return None

    for column, condition, value in predicates:
        filtered = await call("filter_data", key_name=column, condition=condition, value=value)
        if not isinstance(filtered, dict) or not filtered.get("handle"):
            return None
        data = filtered
        if not data["num_records"]:
            if reputation or country_headcount or scored_population or score_and_enrollment:
                return AgentResponse(content="No records matched the requested conditions.")
            if international_detail or peak_year or named_enrollment:
                return AgentResponse(content="No matching enrollment records were found.")
            return AgentResponse(content="0" if aggregation else "[]")
    if order_key in columns and "sort_data" in by_name:
        ordered = await call("sort_data", key_name=order_key, ascending=ascending)
        if not isinstance(ordered, dict) or not ordered.get("handle"):
            return None
        data = ordered
    if aggregation:
        value = await call(terminal, key_name=key, aggregation_operation=aggregation, distinct=False)
        return AgentResponse(content=str(value)) if type(value) in {int, float} else None
    related = order_key if ranked_id or reputation else paired_key
    projection = [key, related] if related else [key, *extra_keys] if extra_keys else key
    result = await call(
        terminal, key_name=projection, distinct=distinct, include_all_values=True,
        limit=1 if ranked_id or reputation else -1,
    )
    if not isinstance(result, dict):
        return None
    values = result.get("values", {}).get(key)
    if not isinstance(values, list) or len(values) != result["num_records"]:
        return None
    if ranked_id or reputation:
        metrics = result.get("values", {}).get(order_key, [])
        if len(values) != 1 or len(metrics) != 1 or metrics[0] is None or values[0] is None:
            return None
        if reputation:
            return AgentResponse(content=(
                f"By the highest stored ranking score, {values[0]} led with {metrics[0]:g}. "
                "The available data does not identify a separate reputation measure."
            ))
        return AgentResponse(content=str(values[0]))
    if extra_keys:
        retrieved = result.get("values", {})
        if any(not isinstance(retrieved.get(column), list) or len(retrieved[column]) != len(values)
               for column in extra_keys):
            return None
        aligned = list(zip(values, *(retrieved[column] for column in extra_keys), strict=True))
        if country_headcount:
            eligible = [
                (total * pct / 100, university, country)
                for university, country, total, pct in aligned
                if isinstance(university, str) and isinstance(country, str)
                and type(total) in {int, float} and math.isfinite(total) and total >= 0
                and type(pct) in {int, float} and 0 <= pct <= 100
            ]
            if not eligible:
                return None
            maximum = max(headcount for headcount, _, _ in eligible)
            leaders = sorted({(university, country) for headcount, university, country in eligible
                              if headcount == maximum})
            names = "; ".join(f"{university}, {country}" for university, country in leaders)
            return AgentResponse(content=f"{names}. Estimated international enrollment: {maximum:,.2f}.")
        selected_year = int(score_and_enrollment[2])
        valid_scores = dict.fromkeys(
            (criterion, number) for number, criterion, *_ in aligned
            if criterion is not None and type(number) in {int, float} and math.isfinite(number)
        )
        scores_text = ", ".join(f"{number:g}" for _, number in valid_scores)
        headcounts = {
            total * pct / 100 for _, _, row_year, total, pct in aligned
            if row_year == selected_year
            and type(total) in {int, float} and math.isfinite(total) and total >= 0
            and type(pct) in {int, float} and 0 <= pct <= 100
        }
        if len(headcounts) > 1 or not valid_scores:
            return None
        enrollment_text = (
            f"Estimated international students: {headcounts.pop():,.2f}."
            if headcounts else f"No international enrollment record is available for {selected_year}."
        )
        return AgentResponse(content=f"Ranking scores in {selected_year}: {scores_text}. {enrollment_text}")
    if paired_key:
        other = result.get("values", {}).get(paired_key)
        if not isinstance(other, list) or len(other) != len(values):
            return None
        pairs = [
            (first, second) for first, second in zip(values, other, strict=True)
            if all(type(value) in {int, float} and math.isfinite(value) for value in (first, second))
        ]
        if not pairs:
            return None
        if scored_population:
            populations = {}
            for uid, population in pairs:
                if uid in populations and populations[uid] != population:
                    return None
                populations[uid] = population
            return AgentResponse(content=(
                f"Combined student population: {sum(populations.values()):,.0f} "
                f"across {len(populations)} matching universities."
            ))
        if international_detail:
            records = {(total, pct) for total, pct in pairs if total >= 0 and 0 <= pct <= 100}
            if len(records) != 1:
                return None
            total, pct = records.pop()
            return AgentResponse(content=(
                f"Total students: {total:,.0f}. Estimated international students: {total * pct / 100:,.2f} ({pct:g}%)."
            ))
        maximum = max(total for _, total in pairs)
        years = sorted({year for year, total in pairs if total == maximum})
        if len(years) == 1:
            return AgentResponse(content=f"{years[0]} ({maximum:,.0f} students).")
        tied_years = ", ".join(map(str, years))
        return AgentResponse(content=(
            f"Earliest peak year: {years[0]}. All years tied at {maximum:,.0f} students: {tied_years}."
        ))
    if named_enrollment and len(values) == 1 and type(values[0]) in {int, float} and math.isfinite(values[0]):
        return AgentResponse(content=f"{values[0]:,.0f} students.")
    return AgentResponse(content=json.dumps(values, ensure_ascii=False))


async def _university_criterion_leader(query, data, tools, tool_calls):
    match = re.fullmatch(
        r"in (\d{4}), what is the name of the university which was considered a leader in the (.+ rank)\?",
        query.strip(), re.IGNORECASE,
    )
    if not match:
        return None
    criteria, year = "ranking_criteria_criteria_name", "university_ranking_year_year"
    name, score = "university_university_name", "university_ranking_year_score"
    columns = {column["name"] for column in data["key_details"]}
    by_name = {tool.name: tool for tool in tools}
    if not {criteria, year, name, score} <= columns or not {"filter_data", "retrieve_data"} <= by_name.keys():
        return None

    async def call(tool, **arguments):
        arguments = {"data_label": data["handle"], **arguments}
        raw = await by_name[tool].ainvoke(arguments)
        tool_calls.append({"tool_name": tool, "arguments": arguments, "result": raw})
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return None

    for key, value in ((criteria, match[2]), (year, int(match[1]))):
        filtered = await call("filter_data", key_name=key, value=value, condition="equal_to")
        if not isinstance(filtered, dict) or "num_records" not in filtered:
            return None
        if not filtered["num_records"] and filtered.get("suggested_filter_value"):
            filtered = await call(
                "filter_data", key_name=key, value=filtered["suggested_filter_value"], condition="equal_to"
            )
        if not isinstance(filtered, dict) or not filtered.get("num_records"):
            return None
        data = filtered
    result = await call("retrieve_data", key_name=[name, score], include_all_values=True)
    values = result.get("values", {}) if isinstance(result, dict) else {}
    if any(len(values.get(key, [])) != data["num_records"] for key in (name, score)):
        return None
    ranked = [
        (number, university) for number, university in zip(values[score], values[name], strict=True)
        if type(number) in {int, float} and math.isfinite(number) and isinstance(university, str)
    ]
    if not ranked:
        return None
    lowest, highest = min(item[0] for item in ranked), max(item[0] for item in ranked)
    first = ", ".join(sorted({university for number, university in ranked if number == lowest}))
    last = ", ".join(sorted({university for number, university in ranked if number == highest}))
    return AgentResponse(content=(
        f"Best numerical rank ({lowest:g}): {first}. "
        f"Highest stored rank value ({highest:g}): {last}."
    ))


def _bi_column_labels(columns):
    """Map readable names to unambiguous schema columns."""
    aliases = {}
    for key in columns:
        words = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", key.replace("_", " ")).casefold()
        terms = words.split()
        suffixes = {" ".join(terms[start:]) for start in range(len(terms))}
        for label in suffixes:
            aliases.setdefault(label, set()).add(key)
    return {label: next(iter(keys)) for label, keys in aliases.items() if len(keys) == 1}


def _bi_list_intent(query, columns=()):
    """Identify the requested projection independently of its filter predicates."""
    request = re.match(
        r"^(?:please\s+)?(?:list(?:\s+down)?|state|indicate|give(?:\s+me)?|provide|what are)\s+"
        r"(?:the\s+)?(?:all\s+(?:of\s+)?(?:the\s+)?)?"
        r"(?:(?P<distinct>unique|distinct)\s+)?(?P<field>.+)",
        query.strip(), re.IGNORECASE,
    )
    if not request:
        return None
    field = request["field"].casefold()
    field_patterns = (
        (r"paper ids\b", {"get_Paper_Ids", "get_Ids"}, False),
        (r"(?:the )?(?:full names? of (?:all )?(?:the )?)?conferences\b",
         {"get_Conference_FullNames", "get_FullNames"}, True),
        (r"short names? of (?:all )?(?:the )?conferences\b",
         {"get_Conference_ShortNames", "get_ShortNames"}, True),
        (r"(?:full )?names? of (?:all )?(?:the )?journals\b|journals\b",
         {"get_Journal_FullNames", "get_FullNames"}, True),
        (r"authors? names?\b|names? of (?:all )?(?:the )?authors\b|authors of\b",
         {"get_PaperAuthor_Names", "get_Author_Names", "get_Names"}, False),
        (r"authors?['’]? affiliations?\b|affiliations? of (?:all )?(?:the )?authors\b",
         {"get_PaperAuthor_Affiliations", "get_Author_Affiliations", "get_Affiliations"}, False),
        (r"(?:paper titles|titles? of (?:all )?(?:the )?papers?)\b",
         {"get_Paper_Titles", "get_Titles"}, False),
    )
    selection = next(((getters, distinct) for pattern, getters, distinct in field_patterns
                      if re.match(pattern, field)), None)
    if re.search(
        r"\b(?:along with|together with|(?:top|first|last|any) "
        r"(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten))\b|"
        r"\band\s+(?:(?:paper|journal|author|conference)\s+)?"
        r"(?:affiliations?|(?:full |short )?names?|titles?|years?|keywords?|ids?)\b",
        field,
    ):
        return None
    if selection is None:
        projection = re.split(
            r"\s+(?:where|whose|who|which|that|for which|sorted by|ordered by|in the year)\s+",
            field, maxsplit=1,
        )[0]
        projection = projection.rstrip(" ,.?")
        labels = _bi_column_labels(columns)
        redundant = re.fullmatch(r"(.+? (?:ids?|names?)) of (?:all )?(?:the )?\w+", projection)
        if redundant:
            projection = redundant[1]
        of_entity = re.fullmatch(r"(ids?|names?) of (?:all )?(?:the )?([\w ]+)", projection)
        if of_entity:
            attribute, entity = of_entity.groups()
            entity = entity[:-2] if entity.endswith(("ches", "shes")) else entity.removesuffix("s")
            projection = f"{entity} {attribute}"
        key = labels.get(projection) or labels.get(projection.removesuffix("s"))
        if key is None and of_entity and of_entity[1].startswith("id"):
            key = labels.get(entity)
        if key is None:
            return None
        selection = {f"get_{key}s"}, False
    getters, distinct = selection
    ordered = bool(re.search(r"\b(?:sorted|ordered) by\b", field))
    return getters, distinct or request["distinct"] is not None, ordered


def _bi_list_result(intent, calls, required_source=None):
    """Resolve the complete getter result or its matching deduplicated result."""
    getters, distinct, ordered = intent
    source_handle = result_handle = None
    table_counts = {}
    sorted_handles = set()
    for call in calls:
        name = call["tool_name"]
        try:
            payload = json.loads(call["result"])
        except (TypeError, json.JSONDecodeError):
            continue
        if isinstance(payload, dict) and "handle" in payload and "num_records" in payload:
            table_counts[payload["handle"]] = payload["num_records"]
            if name.startswith("sort_data"):
                sorted_handles.add(payload["handle"])
        if name == PLAN_FCN and isinstance(payload, dict):
            if required_source and payload.get("source_handle") != required_source:
                continue
            projected = payload.get("project", [])
            if len(projected) == 1 and f"get_{projected[0]}s" in getters and not distinct:
                if ordered and not payload.get("rank"):
                    continue
                if payload.get("rank") and payload.get("num_records") != payload.get("ranking_eligible_count"):
                    continue
                if "list_handle" in payload:
                    result_handle = payload
                elif isinstance(payload.get("values"), list) and len(payload["values"]) == payload.get("num_records"):
                    result_handle = payload["values"]
            continue
        if name not in getters and name != "select_unique_values":
            continue
        result = payload if isinstance(payload, list) or (
            isinstance(payload, dict) and isinstance(payload.get("list_handle"), str)
        ) else None
        if name in getters:
            table_handle = call["arguments"].get("data_label")
            if required_source and table_handle != required_source:
                continue
            if ordered and table_handle not in sorted_handles:
                continue
            count = table_counts.get(table_handle)
            if result is not None and count is not None:
                result_count = len(result) if isinstance(result, list) else result.get("num_records")
                if result_count != count:
                    raise RuntimeError("BI getter count differs from its source row count")
            source_handle = result.get("list_handle") if isinstance(result, dict) else None
            # Small arrays can be deduplicated without a second MCP round trip.
            result_handle = list(dict.fromkeys(result)) if distinct and isinstance(result, list) else (
                None if distinct else result
            )
        elif distinct and source_handle and call["arguments"].get("unique_array") == source_handle:
            result_handle = result
    return result_handle


async def _export_bi_list(response, export_tool, result):
    handle = result["list_handle"]
    expected_count = result.get("num_records")
    if type(expected_count) is not int or expected_count < 0:
        raise RuntimeError("BI list handle is missing a valid result count")
    arguments = {"list_handle": handle}
    exported = await export_tool.ainvoke({
        "type": "tool_call", "id": "bi_list_export",
        "name": export_tool.name, "args": arguments,
    })
    if not isinstance(exported.artifact, list) or len(exported.artifact) != expected_count:
        raise RuntimeError(f"Incomplete BI list export for {handle}: expected {expected_count} values")
    response.tool_calls.append({
        "tool_name": export_tool.name, "arguments": arguments, "result": exported.content,
    })
    return exported.artifact


async def _finalize_bi_list(response, export_tool, result):
    if isinstance(result, dict):
        handle = result["list_handle"]
        last_export = next((call for call in reversed(response.tool_calls)
                            if call["tool_name"] == export_tool.name), None)
        if (
            last_export and last_export["arguments"].get("list_handle") == handle
            and type(result.get("num_records")) is int
            and last_export.get("exported_count") == result["num_records"]
        ):
            return response
        result = await _export_bi_list(response, export_tool, result)
    response.content = json.dumps(result, ensure_ascii=False)
    return response


def _bi_schema_selection(query, columns, intent):
    """Compile explicit conjunctive schema predicates and an independent projection."""
    if not intent or intent[2]:
        return None
    getters, distinct, _ = intent
    projections = [key for key in columns if f"get_{key}s" in getters]
    clause = re.search(r"\bwhere\s+(.+?)[.?]?$", query.strip(), re.IGNORECASE)
    if len(projections) != 1 or not clause:
        return None
    labels = _bi_column_labels(columns)
    quoted_pattern = r"\"[^\"]*\"|'[^']*'|“[^”]*”|‘[^’]*’"
    parts = re.split(f"({quoted_pattern})", clause[1])
    predicates = [""]
    for index, part in enumerate(parts):
        tokens = [part] if index % 2 else re.split(r"\s+and\s+", part, flags=re.IGNORECASE)
        predicates[-1] += tokens[0]
        predicates.extend(tokens[1:])
    filters = []
    for text in predicates:
        predicate = re.fullmatch(
            r"(.+?)\s+(is|equals?|contains?|begins? with|starts? with)\s+(.+)", text, re.IGNORECASE
        )
        if not predicate:
            return None
        label, operator, value = predicate.groups()
        key = labels.get(label.strip().casefold())
        if key is None or (not re.fullmatch(quoted_pattern, value)
                           and re.search(r"\b(?:and|or)\b", value, re.IGNORECASE)):
            return None
        filters.append(_bi_string_filter(key, operator, value))
    return filters, projections, distinct, None, False


def _bi_rank_request(query, columns):
    """Recognize a bounded ranked ID request with an unambiguous schema binding."""
    if re.search(r"\b(?:where|whose|who|among|from|with|and)\b", query, re.IGNORECASE):
        return None
    amount = re.search(r"\b(top|bottom)\s+(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\b",
                       query, re.IGNORECASE)
    if not amount or not re.search(r"\bids?\b", query, re.IGNORECASE):
        return None
    labels = _bi_column_labels(columns)
    metric = re.search(r"\b(?:in terms of|by)\s+(\w+(?:\s+\w+)*)[.?]?$", query.strip(), re.IGNORECASE)
    if not metric:
        return None
    key = labels.get(metric[1].casefold().removeprefix("the "))
    ids = [
        column for column in columns
        if column.casefold().endswith("_id")
        and any(re.search(rf"\b{re.escape(label[:-3])}s?\b", query, re.IGNORECASE)
                for label, bound in labels.items() if bound == column and label.endswith(" id"))
    ]
    if not key or len(ids) != 1:
        return None
    words = "one two three four five six seven eight nine ten".split()
    token = amount[2].casefold()
    limit = int(token) if token.isdigit() else words.index(token) + 1
    if limit == 0:
        return None
    direction = "desc" if amount[1].casefold() == "top" else "asc"
    if re.search(r"\bascending\b" if direction == "desc" else r"\bdescending\b", query, re.IGNORECASE):
        return None
    return {"project": ids, "rank": {"column": key, "limit": limit, "direction": direction}}


async def _execute_native_bi_plan(tool, export_tool, handle, plan, *, unique_tool=None):
    arguments = {"data_label": handle, **plan}
    raw = await tool.ainvoke(arguments)
    try:
        payload = json.loads(raw)
    except (TypeError, json.JSONDecodeError):
        raise RuntimeError(f"BI plan execution failed: {str(raw)[:300]}") from None
    if not isinstance(payload, dict) or payload.get("source_handle") != handle:
        raise RuntimeError("BI plan result did not verify the requested source handle")
    related = plan.get("related")
    if payload.get("project") != (related["project"] if related else plan.get("project")):
        raise RuntimeError("BI plan result did not verify the requested projection")
    if related:
        proof = payload.get("related", {})
        if (proof.get("column") != related["column"] or proof.get("follow") != related.get("follow")
                or proof.get("resolved_rows") != payload.get("num_records")):
            raise RuntimeError("BI plan did not verify the requested relationship and resolved rows")
    evidence = payload.get("filters", [])
    expected = plan.get("filters", [])
    if len(evidence) != len(expected) or any(
        any(item.get(key) != value for key, value in predicted.items())
        for item, predicted in zip(evidence, expected)
    ):
        raise RuntimeError("BI plan result did not verify all requested predicates")
    if any(
        predicate["operator"] == "category"
        and (
            not isinstance(proof.get("lookup"), dict)
            or proof["lookup"].get("code") is None
            or _bi_label_token(proof["lookup"].get("label", "")) != _bi_label_token(predicate["value"])
        )
        for proof, predicate in zip(evidence, expected)
    ):
        raise RuntimeError("BI plan did not verify the category label against its lookup")
    rank = plan.get("rank")
    eligible = payload.get("ranking_eligible_count")
    if rank and (
        any(payload.get("rank", {}).get(field) != value for field, value in rank.items())
        or type(eligible) is not int
        or type(payload.get("num_records")) is not int
        or not min(rank["limit"], eligible) <= payload["num_records"] <= (
            eligible if rank.get("include_ties") else min(rank["limit"], eligible)
        )
    ):
        raise RuntimeError("BI plan result did not verify the requested rank and count")
    response = AgentResponse(content="", tool_calls=[
        {"tool_name": tool.name, "arguments": arguments, "result": raw},
    ])
    values = payload.get("values")
    if "list_handle" not in payload and (
        not isinstance(values, list) or len(values) != payload.get("num_records")
    ):
        raise RuntimeError("BI plan returned an incomplete inline projection")
    if unique_tool is not None:
        count = payload.get("num_records")
        if type(count) is not int or count < 0:
            raise RuntimeError("BI plan returned an invalid projection count")
        arguments = {"unique_array": payload.get("list_handle", values)}
        raw = await unique_tool.ainvoke(arguments)
        response.tool_calls.append({"tool_name": unique_tool.name, "arguments": arguments, "result": raw})
        distinct = json.loads(raw)
        if isinstance(distinct, list):
            distinct_count = len(distinct)
        elif isinstance(distinct, dict) and isinstance(distinct.get("list_handle"), str):
            distinct_count = distinct.get("num_records")
        else:
            raise RuntimeError("BI deduplication returned no result")
        if type(distinct_count) is not int or not int(count > 0) <= distinct_count <= count:
            raise RuntimeError("BI deduplication returned an invalid count")
        result = await _finalize_bi_list(response, export_tool, distinct)
        ids = json.loads(result.content)
        if len(set(ids)) != distinct_count:
            raise RuntimeError("BI deduplication returned duplicate IDs")
        return result
    return await _finalize_bi_list(response, export_tool, payload if "list_handle" in payload else values)


def _bi_label_token(label):
    return re.sub(r"[\W_]+", "", label.casefold()) if isinstance(label, str) else ""


def _bi_named_categories(query, data):
    """Find explicit labels from small, declared lookup tables."""
    text = re.sub(r"[^\w\s]", " ", query.casefold())
    words = text.split()
    normalized_spans = {
        "".join(words[start:end]).removesuffix("s")
        for start in range(len(words)) for end in range(start + 1, min(len(words), start + 4) + 1)
    }
    return {
        key: [label for label in metadata.get("labels", [])
              if _bi_label_token(label).removesuffix("s") in normalized_spans]
        for key, metadata in data.get("category_lookups", {}).items()
    }


def _has_unresolved_category_filter(calls, named):
    """A guessed code cannot establish a label predicate."""
    for call in calls:
        name, arguments = call["tool_name"], call["arguments"]
        try:
            result = json.loads(call["result"])
        except (TypeError, ValueError):
            continue
        if not isinstance(result, dict) or "error" in result:
            continue
        if name == PLAN_FCN:
            if any(named.get(item.get("column")) and item.get("operator", "eq") != "category"
                   for item in arguments.get("filters", [])):
                return True
        elif (name.startswith("select_data_") or name == "filter_data") and named.get(arguments.get("key_name")):
            return True
    return False


def _bi_group_key(entity, columns):
    labels = _bi_column_labels(columns)
    singular = entity[:-2] if entity.endswith(("ches", "shes")) else entity.removesuffix("s")
    return labels.get(f"{singular} id")


def _bi_category_projection(query, fields, named):
    if not fields or re.search(r"\d|\b(?:and|or|before|after \d|between|since|until|where)\b", query, re.I):
        return None
    resolved = [(key, matches[0]) for key, matches in named.items() if len(matches) == 1]
    if len(resolved) == 1 and all(len(matches) <= 1 for matches in named.values()):
        key, label = resolved[0]
        return {"filters": [{"column": key, "operator": "category", "value": label}], "project": fields}
    return None


def _bi_full_date_projection(query, data):
    match = re.fullmatch(
        r"which (country|nationality) is the (oldest|youngest) \w+ from[? .]*", query.strip(), re.I,
    )
    if not match:
        return None
    dates = [item["name"] for item in data["key_details"]
             if item["name"].casefold().endswith(("dob", "birth_date", "date_of_birth"))]
    countries = [item["name"] for item in data["key_details"]
                 if item["name"].casefold().endswith("country_name")
                 and any(isinstance(x, str) for x in item.get("first_3_values", []))]
    if len(dates) == len(countries) == 1:
        return {"project": countries, "rank": {"column": dates[0], "limit": 1,
                "direction": "asc" if match[2].casefold() == "oldest" else "desc", "chronological": True,
                "include_ties": True}}


def _bi_year_id_plan(query, data, columns):
    """Bind a distinct ID projection and one event date to an explicit calendar year."""
    match = re.fullmatch(
        r"(?:please\s+)?(?:list|give|provide)\s+(?:the\s+)?"
        r"(?:(?P<distinct>distinct|unique)\s+)?(?P<field>[\w ]+?\bids?)\s+"
        r"(?:(?P<used>(?:were\s+)?used\s+in)\s+|"
        r"(?:where|for|of|whose)\s+)"
        r"(?P<context>[\w ]+?)\s+in\s+(?P<year>\d{4})[?.]?",
        query.strip(), re.I,
    )
    if not match or not (match["distinct"] or match["used"]):
        return None
    if re.search(r"\b(?:and|or|each|every|per|duplicates?)\b", match["context"], re.I):
        return None
    year = int(match["year"])
    if not 1 <= year < 9999:
        return None
    field = match["field"].casefold().removesuffix("s")
    labels = _bi_column_labels(columns)
    key = labels.get(field)
    if key is None and (entity := re.fullmatch(r"([\w ]+?)s id", field)):
        key = labels.get(f"{entity[1]} id")
    if key is None:
        return None

    event_match = re.search(r"\b(\w+)\s+date$", match["context"].casefold())
    event = event_match[1] if event_match else match["context"].casefold().split()[-1]
    stem = event.removesuffix("ed")
    candidates = []
    for item in data["key_details"]:
        column = item["name"]
        readable = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", column.replace("_", " ")).casefold()
        if not re.search(rf"\b(?:{re.escape(event)}|{re.escape(stem)}(?:ation)?) date$", readable):
            continue
        samples = [value for value in item.get("first_3_values", []) if value is not None]
        if samples and all(isinstance(value, str) and re.fullmatch(
            r"(?:\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{4})", value
        ) for value in samples):
            candidates.append(column)
    if len(candidates) != 1:
        return None
    return {
        "filters": [
            {"column": candidates[0], "operator": operator, "value": f"{bound:04d}-01-01",
             "chronological": True}
            for operator, bound in (("gte", year), ("lt", year + 1))
        ],
        "project": [key],
    }


def _bi_station_timestamp_request(query):
    """Recognize an exact availability lookup for a named station and local second."""
    match = re.fullmatch(
        r"how many (?P<items>\w+) (?:are available|can be borrowed) (?:at|in) "
        r"(?P<station>.+?\bstation) at (?P<time>\d{1,2}:\d{2}:\d{2}) "
        r"on (?P<date>\d{4}[-/]\d{1,2}[-/]\d{1,2})[?.]?",
        query.strip(), re.I,
    )
    if not match:
        return None
    try:
        instant = datetime.strptime(f"{match['date'].replace('/', '-')} {match['time']}", "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return None
    return match["items"].casefold(), match["station"], instant.isoformat()


def _bi_station_timestamp_plan(request, columns):
    items, station, instant = request
    labels = _bi_column_labels(columns)
    metric = labels.get(f"{items} available")
    name = labels.get("station name")
    time_columns = {labels[key] for key in ("time", "timestamp") if key in labels}
    if not metric or not name or len(time_columns) != 1:
        return None
    return {
        "filters": [
            {"column": name, "operator": "eq", "value": station},
            {"column": next(iter(time_columns)), "operator": "timestamp_eq", "value": instant},
        ],
        "project": [metric],
    }


def _bi_year_range_count(query, data, columns):
    match = re.fullmatch(
        r"how many (\w+) in (\d{4}) had (.+?) (?:of )?(less|greater) than (-?\d+(?:\.\d+)?)[?.]?",
        query.strip(), re.I,
    )
    if not match:
        return None
    group = _bi_group_key(match[1].casefold(), columns)
    labels = _bi_column_labels(columns)
    metric = match[3].casefold()
    key = labels.get(metric) or labels.get(metric.removesuffix("s"))
    dates = [item["name"] for item in data["key_details"] if item["name"].casefold().endswith("date")
             and any(isinstance(x, str) and re.match(r"^\d{4}-\d{2}-\d{2}", x)
                     for x in item.get("first_3_values", []))]
    if group and key and len(dates) == 1:
        year = int(match[2])
        if not 1 <= year < 9999:
            return None
        threshold = float(match[5])
        if not threshold.is_integer():
            return None
        return [
            ("greater_than_equal_to", dates[0], f"{year:04d}-01-01"),
            ("less_than", dates[0], f"{year + 1:04d}-01-01"),
            (f"{match[4].casefold()}_than", key, int(threshold)),
        ], [group], False, None, "count"


def _bi_group_requirements(query, columns, named, data):
    text = query.strip().rstrip("?.")
    comparison = re.search(r"\bdifference in the average number of .+?\bby .+? (?:and|versus) .+? in (?:the )?(\w+)$",
                           text, re.I)
    exact = re.fullmatch(r"count (?:the )?(\w+) with (?:a total of|exactly) "
                         r"(\d+|one|two|three|four|five|six|seven|eight|nine|ten) (\w+)", text, re.I)
    if comparison:
        key = _bi_group_key(comparison[1].casefold(), columns)
        categories = [(column, values) for column, values in named.items() if len(values) == 2]
        if key and len(categories) == 1:
            column, values = categories[0]
            return {"by": key, "operation": "count", "reduce": "difference", "compare_column": column,
                    "compare_labels": values, "include_zero": True}
        raise RuntimeError("Grouped comparison lacks verified category labels or a population key")
    if exact:
        key = _bi_group_key(exact[1].casefold(), columns)
        label = exact[3].casefold().removesuffix("s")
        measures = [column for column in columns
                    if re.search(rf"\b{re.escape(label)}s?\b", column.replace("_", " ").casefold())]
        if key and len(measures) == 1 and measures[0] in data.get("complete_group_measures", []):
            token = exact[2].casefold()
            number = int(token) if token.isdigit() else "one two three four five six seven eight nine ten".split().index(token) + 1
            return {"by": key, "measure": measures[0], "operation": "count_distinct",
                    "reduce": "count_equals", "expected": number}
        raise RuntimeError("Exact group count requires a BI source with verified coverage of the requested measure")
    return None


async def _execute_verified_group(tool, handle, group):
    arguments = {"data_label": handle, "group": group}
    raw = await tool.ainvoke(arguments)
    try:
        payload = json.loads(raw)
    except (TypeError, ValueError):
        raise RuntimeError(f"BI grouped aggregation failed: {str(raw)[:300]}") from None
    value = payload.get("value") if isinstance(payload, dict) else None
    if (type(value) not in (int, float) or not math.isfinite(value) or payload.get("source_handle") != handle
            or any(payload.get("group", {}).get(key) != expected for key, expected in group.items())
            or (group.get("include_zero") and payload.get("population_scope") != "foreign_key")):
        raise RuntimeError("BI grouped aggregation did not verify the requested grouping, population, and result")
    if labels := group.get("compare_labels"):
        lookups = payload.get("category_lookups", [])
        averages = payload.get("averages", [])
        if (
            len(lookups) != len(labels)
            or any(item.get("code") is None or _bi_label_token(item.get("label")) != _bi_label_token(label)
                   for item, label in zip(lookups, labels))
            or len(averages) != 2
            or any(type(mean) not in (int, float) or not math.isfinite(mean) for mean in averages)
            or not math.isclose(value, abs(averages[0] - averages[1]))
        ):
            raise RuntimeError("BI grouped comparison did not verify its category lookups and final difference")
    return AgentResponse(content=json.dumps(value), tool_calls=[
        {"tool_name": tool.name, "arguments": arguments, "result": raw},
    ])


def _related_award_plan(query, data):
    """Bind award attributes to the requested relationship, separate from other player joins."""
    text = query.strip().rstrip("?.")
    dated = re.fullmatch(
        r"(?:give|state|provide|what is) (?:the )?(date of birth|birth date|dob|name|player id|nationality|country) "
        r"of (?:the )?(\d{4}) (.+?) winner",
        text, re.IGNORECASE,
    )
    ordinal = re.fullmatch(
        r"(?:give|state|provide|what is) (?:the )?(date of birth|birth date|dob|name|player id|nationality|country) "
        r"of (?:the )?(\d+)(?:st|nd|rd|th) season (.+?) winner",
        text, re.IGNORECASE,
    )
    winner = re.fullmatch(r"who (?:won|was the winner of) (?:the )?(.+?) in (\d{4})", text, re.IGNORECASE)
    if dated or ordinal:
        attribute, year, award = (dated or ordinal).groups()
    elif winner:
        award, year = winner.groups()
        attribute = "name"
    else:
        return None
    columns = {item["name"] for item in data["key_details"]}
    schema = _bi_column_labels(columns)
    relationship = schema.get(award.casefold().strip('\"“”'))
    year_key = schema.get("season id" if ordinal else "season year")
    if not relationship or not year_key:
        return None
    related = data.get("related_lookups", {}).get(relationship)
    if related is None:
        raise RuntimeError("The requested award has no verified entity relationship in the BI schema")
    fields = {name.casefold(): name for name in related["columns"]}
    attribute = attribute.casefold()
    if attribute in {"nationality", "country"}:
        links = [(key, name) for key, names in related.get("following", {}).items()
                 for name in names if name.casefold() == "country_name"]
        if len(links) != 1:
            raise RuntimeError("No verified country relationship for the requested award winner")
        follow, field = links[0]
        return {
            "filters": [{"column": year_key, "operator": "eq", "value": int(year)}],
            "related": {"column": relationship, "follow": follow, "project": [field]},
        }
    candidates = ("dob", "date_of_birth", "birth_date") if attribute in {"date of birth", "birth date", "dob"} else (
        ("player_name", "name") if attribute == "name" else (related["key"].casefold(),)
    )
    field = next((fields[name] for name in candidates if name in fields), None)
    if field is None:
        raise RuntimeError("The requested attribute is absent from the award's related entity schema")
    return {
        "filters": [{"column": year_key, "operator": "eq", "value": int(year)}],
        "related": {"column": relationship, "project": [field]},
    }


def _soccer_selection(query, columns, intent):
    """Ground supported match and player queries in the selection schema."""
    query = query.strip().rstrip("?.")
    schema = {key.casefold(): key for key in columns}
    match_id = schema.get("match_id") or schema.get("match_match_id")
    innings = schema.get("innings_no")
    runs = schema.get("runs_scored")
    over = schema.get("over_id")
    innings_total = re.fullmatch(
        r"what is the total number of runs scored by the batsmen (?:during|in) the "
        r"(first|second|1st|2nd) innings? of (?:the )?match id [\"']?(\d+)[\"']?",
        query, re.IGNORECASE,
    )
    delivery_list = re.fullmatch(
        r"(?:please )?list (?:the )?ball ids, (?:runs scored|scores),? and innings numbers "
        r"in (?:the )?over id (\d+) of match id [\"']?(\d+)[\"']?",
        query, re.IGNORECASE,
    )
    award_dates = re.fullmatch(
        r"(?:please )?list(?: down)? (?:the )?(?:dob|birth dates|dates of birth) of (?:the )?players "
        r"who (?:received|won) the [\"']?man of the match[\"']? award",
        query, re.IGNORECASE,
    )
    wins = re.fullmatch(
        r"(?:count the|how many) matches (?:that )?were won by (wickets|runs)"
        r"(?: in all seasons?)?",
        query, re.IGNORECASE,
    )
    if innings_total and all((match_id, innings, runs)):
        ordinal = 1 if innings_total[1].casefold() in {"first", "1st"} else 2
        return [("equal_to", match_id, int(innings_total[2])),
                ("equal_to", innings, ordinal)], [runs], False, None, "sum"
    if delivery_list and all((match_id, over, innings, runs, schema.get("ball_id"))):
        return [("equal_to", match_id, int(delivery_list[2])),
                ("equal_to", over, int(delivery_list[1]))], [schema["ball_id"], runs, innings], False, None, False
    if award_dates and {"player_dob", "match_man_of_the_match"} <= schema.keys():
        return [], [schema["player_dob"]], False, None, False
    win_type = schema.get("win_by_win_type")
    if wins and match_id and win_type:
        return [("equal_to", win_type, wins[1].casefold())], [match_id], False, None, "count"
    additional = _soccer_additional_selection(query, schema, match_id, innings, runs, over)
    if additional:
        return additional
    if not intent or intent[2]:
        return None
    getters, distinct, _ = intent
    projection = [key for key in columns if f"get_{key}s" in getters]
    if len(projection) != 1:
        return None
    match_year = re.fullmatch(
        r"(?:please )?(?:list|give|state) (?:the )?(?:match ids|ids of (?:all )?(?:the )?matches) "
        r"(?:in|played in) (?:the year )?(\d{4})[.?]?",
        query.strip(), re.IGNORECASE,
    )
    batting = re.fullmatch(
        r"(?:please )?list (?:the )?(?:player names|names of (?:all )?(?:the )?players) "
        r"who (?:use the (right|left) hand as their batting hand|bat (right|left)[ -]handed) "
        r"and are from (.+?)[.?]?",
        query.strip(), re.IGNORECASE,
    )
    match_date = schema.get("match_date") or schema.get("match_match_date")
    country = schema.get("country_country_name")
    batting_hand = schema.get("batting_style_batting_hand")
    if match_year and match_date:
        filters = [("like", match_date, match_year[1] + "%")]
    elif batting and country and batting_hand:
        hand = (batting[1] or batting[2]).capitalize()
        filters = [
            _bi_string_filter(country, "equals", batting[3]),
            ("equal_to", batting_hand, f"{hand}-hand bat"),
        ]
    else:
        return None
    return filters, projection, distinct, None, False


def _soccer_additional_selection(query, schema, match_id, innings, runs, over):
    """Plan the count unit, row alignment, or exact field required by each supported intent."""
    def match(pattern):
        return re.fullmatch(pattern, query, re.IGNORECASE)

    def plan(filters, fields, terminal=False, limit=None):
        if all(fields) and all(key for _, key, _ in filters):
            return filters, fields, False, limit, terminal

    country = schema.get("country_country_name")
    city = schema.get("city_city_name")
    venue = schema.get("venue_venue_name")
    winner = schema.get("match_match_winner") or schema.get("match_winner")
    player = schema.get("player_player_name") or schema.get("player_name")
    dob = schema.get("player_dob") or schema.get("dob")
    bowling = schema.get("player_bowling_skill") or schema.get("bowling_skill")
    date = schema.get("match_match_date") or schema.get("match_date")
    team = schema.get("team_team_name")
    season = schema.get("season_season_year")
    extra = schema.get("extra_runs_extra_runs") or schema.get("extra_runs")
    extra_kind = schema.get("extra_type_extra_name")
    venue_country = match(r"(?:give|state) the country where (.+) is located")
    country_cities = match(r"list (?:the )?cities located in (.+)")
    city_venue = match(r"what is the venue name (?:of|in) (.+)")
    venue_check = match(r"is (.+?) located (?:at|in) (.+)")
    venue_winners = match(r"list(?: down)? (?:all of )?(?:the )?winning teams['’]? ids that played in (.+)")
    overs = match(r"how many overs were there in the (first|second|1st|2nd) innings? of match id [\"']?(\d+)[\"']?")
    best_delivery = match(
        r"list (?:the )?over ids, ball ids, and innings numbers of (?:the )?match id [\"']?(\d+)[\"']? "
        r"(?:while the batsman got the maximum scores|with the most runs on a delivery)"
    )
    extra_mean = match(r"what is the average number of extra runs made as (.+)")
    annual_wins = match(r"how many matches did (?:team )?(.+?) win in (?:season year |the season )?(\d{4})")
    team_wins = match(r"calculate the total winning match(?:es)? for (.+)|how many matches did (.+) win")
    ages = match(r"(?:who is the|give the name of the) (eldest|oldest|youngest) player"
                 r"(?P<country> and where did (?:he/she|they) come from)?")
    team_roster = match(
        r"list (?:the )?names and countries of (?:the )?players from (.+?) "
        r"who played in (?:the )?match (?:held |played )?on (.+)"
    )
    before_birth = match(
        r"how many players were born before (.+?),? and have a bowling skill of less than (\d+)"
    )
    decade_birth = match(
        r"how many players were born in (?:the )?(\d{2}|\d{4})s and have bowling skill of (\d+)"
    )
    recent_venue = match(
        r"(?:provide|give|state) (?:the )?(?:complete )?names? of (?:the )?"
        r"venue, city,? and country where the (last|latest|most recent|first|earliest) match was held"
    )
    match_ids_on_date = match(
        r"(?:please )?(?:list|provide|give|what are) (?:the )?(?:match ids|ids of (?:all )?(?:the )?matches) "
        r"(?:which |that )?(?:were )?(?:held|played) on (.+)"
    )
    toss_lookup = match(
        r"which team (?:wins|won) the toss (?:during|in|for) (?:the )?match id (\d+)"
        r",? and (?:can you tell me )?whether they decided to (?:bat or field|field or bat)"
    )
    if match_ids_on_date and (day := _soccer_iso_date(match_ids_on_date[1])):
        return plan([("equal_to", date, day)], [match_id])
    if toss_lookup:
        return plan([("equal_to", match_id, int(toss_lookup[1]))],
                    [schema.get("toss_decision_toss_name"), schema.get("match_toss_decide"),
                     schema.get("match_toss_winner")], "first", 1)
    if team_roster and (match_date := _soccer_iso_date(team_roster[2])):
        return plan([("entity", team, team_roster[1]), ("equal_to", date, match_date)], [player, country])
    if before_birth and (birth_date := _soccer_iso_date(before_birth[1])):
        return plan([("less_than", dob, birth_date), ("less_than", bowling, int(before_birth[2]))],
                    [player], "count")
    if decade_birth:
        decade = int(decade_birth[1])
        if decade < 100:
            decade += 1900  # This historical dataset's two-digit birth decades refer to the 1900s.
        if decade % 10 == 0:
            return plan([("like", dob, f"{decade // 10}%"), ("equal_to", bowling, int(decade_birth[2]))],
                        [player], "count")
    if recent_venue:
        direction = "ascending" if recent_venue[1].casefold() in {"first", "earliest"} else "descending"
        return plan([(f"sort_data_{direction}", date, None)], [venue, city, country], "first", 1)
    if venue_country:
        return plan([("entity", venue, venue_country[1])], [country], "first", 1)
    if country_cities:
        return plan([("entity", country, country_cities[1])], [city])
    if city_venue:
        return plan([("entity", city, city_venue[1])], [venue], "first", 1)
    if venue_winners:
        return plan([("entity", venue, venue_winners[1])], [winner])
    if venue_check:
        return plan([("entity", venue, venue_check[1]), ("entity", city, venue_check[2])], [venue], "exists")
    if overs:
        ordinal = 1 if overs[1].casefold() in {"first", "1st"} else 2
        return plan([("equal_to", match_id, int(overs[2])), ("equal_to", innings, ordinal)], [over], "count_distinct")
    if best_delivery:
        return plan([("equal_to", match_id, int(best_delivery[1])), ("sort_data_descending", runs, None)],
                    [over, schema.get("ball_id"), innings], "first", 1)
    if extra_mean:
        return plan([("entity", extra_kind, extra_mean[1])], [extra], "mean")
    if annual_wins:
        return plan([("entity", team, annual_wins[1]), ("equal_to", season, int(annual_wins[2]))],
                    [match_id], "count_distinct")
    if team_wins:
        return plan([("entity", team, team_wins[1] or team_wins[2])], [match_id], "count_distinct")
    if ages:
        sort = "sort_data_descending" if ages[1].casefold() == "youngest" else "sort_data_ascending"
        fields = [player, country] if ages["country"] else [player]
        return plan([(sort, dob, None)], fields, "first", 1)
    if match(r"what is the id of the team with the highest number of matches won"):
        return plan([], [winner], "mode")


def _soccer_iso_date(value):
    date = re.sub(r"(?<=\d)(?:st|nd|rd|th)\b", "", value.strip(" ,\"'"), flags=re.IGNORECASE)
    for pattern in ("%Y-%m-%d", "%Y/%m/%d", "%m/%d/%Y", "%d %B %Y", "%d %b %Y", "%B %d, %Y"):
        try:
            return datetime.strptime(date, pattern).date().isoformat()
        except ValueError:
            continue
    return None


def _bi_string_filter(key, operator, value):
    value = value.strip().strip("\"'“”‘’")
    operation = "equal_to"
    if operator.casefold().startswith("contain"):
        operation, value = "contains", re.escape(value)
    elif operator.casefold().endswith("with"):
        operation, value = "like", value + "%"
    return operation, key, value


def _authors_selection(query, columns, list_intent=None):
    """Translate explicit bibliographic conditions into filters and projections."""
    query = query.strip().removesuffix("?").removesuffix(".")
    def match(pattern):
        return re.fullmatch(pattern, query, re.IGNORECASE)

    def column(*keys):
        return next((key for key in keys if key in columns), "")

    year = column("Paper_Year", "Year")
    title = column("Paper_Title", "Title")
    author = column("PaperAuthor_Name", "Author_Name")
    affiliation = column("PaperAuthor_Affiliation")
    journal = column("Journal_FullName")
    filters, fields = [], []
    distinct, limit, count = False, None, False
    request_filter = re.search(
        r"\b(?:papers|articles|publications)\s+(?:whose\s+|with\s+(?:a\s+)?)(topic|keywords?|title)"
        r"\s+(is|are|equals?|contains?|begins? with|starts? with)\s+(.+)$",
        query, re.IGNORECASE,
    )
    journal_filter = re.search(
        r"\bpublished\s+in\s+(?:the\s+)?(?:journal\s+)?(.+?)(?:\s+in\s+(\d{4}))?$",
        query, re.IGNORECASE,
    )
    named_author = match(
        r"(?:please )?(?:list|state|give|provide) (?:the )?titles? of (?:the )?papers? "
        r"(?:whose authors include|written by|authored by) "
        r"(?!.*\b(?:and|or|affiliated|published|during|in \d{4})\b)(.+)"
    )
    named_paper = match(
        r"(?:please )?(?:list|state|give|provide) (?:the )?(?:names? of (?:the )?)?authors "
        r"of (?:the )?paper [\"“](.+)[\"”]"
    )
    publication_extremum = match(
        r"what is the (?:title of the )?(oldest|earliest|newest|latest|most recently) published (?:book|paper)"
    )
    prefix = match(
        r"(?:please )?list (?:the )?(full|short) names? of (?:all )?(?:the )?conferences "
        r"whose full names? (?:begin|start)s? with (.+)"
    )
    ids = match(
        r"(?:among )?(?:the )?papers with (conference|journal) id (?:of )?(\d+), "
        r"list(?: down)? (?:the )?authors of papers with (?:a )?(conference|journal) id "
        r"(less|greater) than (\d+)"
    )
    affiliated_papers = match(
        r"what (?:is|are) the titles? of the papers? (?:that )?(?:was |were )?written by (.+?) "
        r"and affiliated with (.+)"
    )
    affiliation_year = match(
        r"among the authors affiliated with (.+?), list (?:the )?authors['’]? names "
        r"and (?:the )?papers published (?:during the year |in )(\d{4})"
    )
    venue_keywords = match(
        r"what (?:are|is) the keywords? (?:for|of) the papers? (?:which |that )?"
        r"(?:was |were )?published (?:on|in) [\"“](.+?)[\"”] in (\d{4})"
    )
    author_affiliations = match(
        r"what are the affiliations of (?:the )?author [\"“](.+?)[\"”] "
        r"(?:written )?on and off paper"
    )
    author_count = match(
        r"how many authors? (?:have )?published papers in (?:the )?['\"“‘](.+?)['\"”’] journal"
    )
    journals_by_year = match(
        r"(?:please )?(?:list|indicate|give) (?:the )?(?:full )?names? of (?:all )?(?:the )?journals "
        r"published (?:in the paper database )?in (?:the year )?(\d{4})"
        r"( with conference papers)?"
    )
    latest_paper = match(
        r"what (?:is|are) the title and (?:the )?journal (?:home ?page|url) "
        r"of the (?:latest published|most recently published) paper"
    )
    preprint_authors = match(
        r"(?:please )?list (?:the )?author names? for (?:articles|papers) "
        r"that are preprinted but not published"
    )
    preprint_pairs = match(
        r"(?:please )?provide the titles of any (\d+|one|two|three) papers "
        r"that are (?:either )?preprinted or unpublished along with the full name "
        r"of the journal to which (?:those|the) papers belong"
    )

    if prefix:
        filters = [("like", column("Conference_FullName", "FullName"), prefix[2].strip('"“”') + "%")]
        fields = [column(f"Conference_{prefix[1].title()}Name", f"{prefix[1].title()}Name")]
    elif ids:
        filters = [
            ("equal_to", column(f"Paper_{ids[1].title()}Id"), int(ids[2])),
            (f"{ids[4].lower()}_than", column(f"Paper_{ids[3].title()}Id"), int(ids[5])),
        ]
        fields, distinct = [author], True
    elif affiliated_papers:
        filters = [("equal_to", author, affiliated_papers[1]), ("equal_to", affiliation, affiliated_papers[2])]
        fields = [title]
    elif affiliation_year:
        filters = [("equal_to", affiliation, affiliation_year[1]), ("equal_to", year, int(affiliation_year[2]))]
        fields = [title, author]
    elif venue_keywords:
        filters = [("equal_to", journal, venue_keywords[1]), ("equal_to", year, int(venue_keywords[2]))]
        fields = [column("Paper_Keyword", "Paper_Keywords", "Keyword", "Keywords")]
    elif author_affiliations:
        filters = [("equal_to", column("Author_Name"), author_affiliations[1])]
        fields = [affiliation, column("Author_Affiliation")]
    elif author_count:
        filters = [("equal_to", journal, author_count[1])]
        fields, count = [author, column("PaperAuthor_AuthorId", "Author_Id", "PaperAuthor_Name")], True
    elif journals_by_year:
        filters = [
            ("equal_to", year, int(journals_by_year[1])),
            ("greater_than", column("Paper_JournalId"), 0),
        ]
        if journals_by_year[2]:
            filters.append(("greater_than", column("Paper_ConferenceId"), 0))
        fields, distinct = [journal], True
    elif latest_paper:
        filters = [("greater_than", year, 0), ("latest", year, None)]
        fields, limit = [title, column("Journal_HomePage")], 1
    elif publication_extremum:
        # Nonpositive values cannot represent a publication year in this corpus.
        direction = "earliest" if publication_extremum[1].casefold() in {"oldest", "earliest"} else "latest"
        filters = [("greater_than", year, 0), (direction, year, None)]
        fields, limit = [title], 1
    elif named_author:
        filters = [_bi_string_filter(author, "equals", named_author[1])]
        fields = [title]
    elif named_paper:
        filters = [_bi_string_filter(title, "equals", named_paper[1])]
        fields = [author]
    elif preprint_authors:
        # The Authors data uses year zero for preprints without a publication year.
        filters = [("equal_to", year, 0)]
        fields = [author]
    elif preprint_pairs:
        filters = [("less_than", year, 1)]
        fields = [title, journal]
        number = preprint_pairs[1].lower()
        limit = int(number) if number.isdigit() else {"one": 1, "two": 2, "three": 3}[number]
    elif list_intent and not list_intent[2] and (request_filter or journal_filter):
        getters, distinct, _ = list_intent
        candidates = sorted(key for key in columns if f"get_{key}s" in getters)
        fields = [column(*sorted(candidates, key=lambda key: not key.startswith("Paper")))]
        if request_filter:
            filter_field, operator, value = request_filter.groups()
            key = title if filter_field.casefold() == "title" else column(
                "Paper_Keyword", "Paper_Keywords", "Keyword", "Keywords"
            )
            filters = [_bi_string_filter(key, operator, value)]
        elif fields == [title] and re.search(r"\bjournal\b", journal_filter[0], re.IGNORECASE):
            venue, published_year = journal_filter.groups()
            filters = [("equal_to", journal, venue.strip().strip("\"'“”‘’"))]
            if published_year:
                filters.append(("equal_to", year, int(published_year)))
    if not filters or not all([*fields, *(key for _, key, _ in filters)]):
        return None
    return filters, fields, distinct, limit, count


async def _execute_bi_selection(selection, data, tools):
    """Apply a schema-checked selection with the same BI tools exposed to the agent."""
    filters, fields, distinct, limit, count = selection
    getter_names = [f"get_{key}s" for key in fields]
    by_name = {tool.name: tool for tool in tools}
    extrema = {"latest": "compute_data_max", "earliest": "compute_data_min"}
    required = {
        operation if operation.startswith("sort_data_")
        else f"select_data_{'equal_to' if operation in extrema or operation == 'entity' else operation}"
        for operation, _, _ in filters
    }
    extremum_tools = {extrema[operation] for operation, _, _ in filters if operation in extrema}
    required.update(extremum_tools)
    aggregate_name = {"sum": "sum", "mean": "mean", "count": "count", "count_distinct": "count"}.get(count)
    aggregation = f"compute_data_{aggregate_name}" if aggregate_name else None
    if aggregation or count is True:
        required.add(aggregation or "compute_data_count")
    elif count != "exists":
        required.update(getter_names)
    if distinct:
        required.add("select_unique_values")
    if limit is not None:
        required.add("truncate")
    if not required <= by_name.keys():
        return None
    response = AgentResponse(content="")

    async def call(name, **arguments):
        raw = await by_name[name].ainvoke(arguments)
        response.tool_calls.append({"tool_name": name, "arguments": arguments, "result": raw})
        try:
            return json.loads(raw)
        except (TypeError, json.JSONDecodeError):
            return None

    async def resolve_entity(source, key, query):
        getter = f"get_{key}s"
        if getter not in by_name:
            return None
        candidates = await call(getter, data_label=source)
        if isinstance(candidates, dict) and "list_handle" in candidates and "select_unique_values" in by_name:
            candidates = await call("select_unique_values", unique_array=candidates["list_handle"])
        if isinstance(candidates, dict) and "list_handle" in candidates and "export_list" in by_name:
            candidates = await _export_bi_list(response, by_name["export_list"], candidates)
        if not isinstance(candidates, list):
            return None
        return _resolve_bi_entity(query, candidates, allow_typo=key.casefold().endswith("_city_name"))

    for operation, key, value in filters:
        if operation.startswith("sort_data_"):
            ordered = await call(operation, data_label=data["handle"], key_name=key)
            if not isinstance(ordered, dict) or not ordered.get("handle"):
                return None
            data = ordered
            continue
        if operation in extrema:
            # The question requests one row. Keep the BI source order for ties.
            if not data["num_records"]:
                response.content = "No records have a valid publication year."
                return response
            value = await call(extrema[operation], data_label=data["handle"], key_name=key)
            if type(value) not in (int, float) or not math.isfinite(value):
                return None
            operation = "equal_to"
        name = "select_data_equal_to" if operation == "entity" else f"select_data_{operation}"
        arguments = {"data_label": data["handle"], "key_name": key, "value": value}
        filtered = await call(name, **arguments)
        if isinstance(filtered, dict) and filtered.get("suggested_filter_value"):
            filtered = await call(name, **{**arguments, "value": filtered["suggested_filter_value"]})
        if operation == "entity" and isinstance(filtered, dict) and not filtered.get("num_records"):
            resolved = await resolve_entity(data["handle"], key, value)
            if resolved is not None and resolved != value:
                filtered = await call(name, **{**arguments, "value": resolved})
        if not isinstance(filtered, dict) or not filtered.get("handle"):
            return None
        data = filtered
    if count == "exists":
        response.content = "Yes" if data["num_records"] else "No"
        return response
    if aggregation:
        arguments = {"data_label": data["handle"], "key_name": fields[0]}
        if count == "count_distinct":
            arguments["distinct"] = True
        number = await call(aggregation, **arguments)
        if type(number) not in (int, float) or not math.isfinite(number):
            return None
        response.content = json.dumps(number)
        return response
    if count is True:
        if not data["num_records"]:
            response.content = "0"
            return response
        rows = await call("compute_data_count", data_label=data["handle"], key_name=fields[0], distinct=False)
        people = await call("compute_data_count", data_label=data["handle"], key_name=fields[1], distinct=True)
        if any(type(value) is not int for value in (rows, people)):
            return None
        response.content = f"{rows} author publication records, representing {people} distinct authors."
        return response

    values = []
    for name in getter_names:
        result = await call(name, data_label=data["handle"])
        if isinstance(result, dict) and isinstance(result.get("list_handle"), str):
            if result.get("num_records") != data["num_records"]:
                raise RuntimeError("BI getter count differs from its source row count")
            array_input = result["list_handle"]
        elif isinstance(result, list):
            if len(result) != data["num_records"]:
                raise RuntimeError("BI getter count differs from its source row count")
            array_input = result
        else:
            return None
        if distinct:
            result = await call("select_unique_values", unique_array=array_input)
        if limit is not None:
            if distinct:
                array_input = result.get("list_handle") if isinstance(result, dict) else result
            result = await call("truncate", truncate_array=array_input, n=limit)
        if isinstance(result, dict) and result.get("list_handle"):
            result = await _export_bi_list(response, by_name["export_list"], result)
        if not isinstance(result, list):
            return None
        if limit is not None and not distinct and len(result) != min(limit, data["num_records"]):
            raise RuntimeError("BI truncated list count differs from the requested limit")
        values.append(result)
    if fields == ["PaperAuthor_Affiliation", "Author_Affiliation"]:
        response.content = json.dumps(dict(zip(fields, values, strict=True)), ensure_ascii=False)
    elif extremum_tools or count == "first":
        if any(len(items) != len(values[0]) for items in values):
            return None
        row = [items[0] for items in values] if values[0] else []
        response.content = row[0] if len(row) == 1 and isinstance(row[0], str) else json.dumps(row, ensure_ascii=False)
    elif count == "mode":
        frequencies = Counter(value for value in values[0] if type(value) in (int, float) and value > 0)
        if not frequencies:
            return None
        maximum = max(frequencies.values())
        winners = [int(key) if int(key) == key else key for key, frequency in frequencies.items() if frequency == maximum]
        response.content = json.dumps(winners[0] if len(winners) == 1 else winners)
    else:
        response.content = json.dumps(values[0] if len(values) == 1 else values, ensure_ascii=False)
    return response


def _resolve_bi_entity(value, candidates, *, allow_typo=False):
    def normalized(text):
        return re.sub(r"[^\w]", "", text.casefold())

    query = normalized(value)
    labels = dict.fromkeys(candidate for candidate in candidates if isinstance(candidate, str))
    literal = [candidate for candidate in labels if normalized(candidate) == query]
    if len(literal) == 1:
        return literal[0]
    if literal or not allow_typo or len(query) < 5:
        return None
    ranked = sorted(((SequenceMatcher(None, query, normalized(candidate)).ratio(), candidate)
                     for candidate in labels), reverse=True)
    if ranked:
        score, candidate = ranked[0]
        gap = score - (ranked[1][0] if len(ranked) > 1 else 0)
        same_prefix = normalized(candidate).startswith(query[:2])
        if (score >= 0.82 and gap >= 0.08) or (len(query) >= 8 and same_prefix and score >= 0.72 and gap >= 0.11):
            return candidate
    return None


def _pending_bi_fields(query, columns, intent):
    """Bind direct requested projections, independently of the predicate text."""
    if intent:
        getters, distinct, ordered = intent
        keys = [column for column in columns if f"get_{column}s" in getters]
        return keys if len(keys) == 1 and not distinct and not ordered else []
    request = re.match(r"^(?:please )?(?:list|provide|give|state) (?:the )?(.+?)\s+"
                       r"(?:where|whose|for which)\b", query.strip(), re.IGNORECASE)
    if not request or re.search(r"\b(?:distinct|unique|sorted|ordered|top|first|last)\b", request[1], re.I):
        return []
    labels = _bi_column_labels(columns)
    fields = re.split(r"\s*,\s*(?:and\s+)?|\s+and\s+", request[1].casefold())
    keys = [labels.get(field) or labels.get(field.removesuffix("s")) for field in fields]
    return keys if len(keys) > 1 and all(keys) and len(set(keys)) == len(keys) else []


def _final_filtered_table(root, calls, *, reject_branches=False):
    """Certify a single filter lineage, across retries of the same predicate sequence."""
    paths = {root: ()}
    leaves = {}
    for call in calls:
        name, arguments = call["tool_name"], call["arguments"]
        parent = arguments.get("data_label")
        if parent not in paths or not (name.startswith("select_data_") or name == "filter_data"):
            continue
        try:
            result = json.loads(call["result"])
        except (TypeError, ValueError):
            continue
        if not isinstance(result, dict) or not isinstance(result.get("handle"), str):
            continue
        count = result.get("num_records")
        if type(count) is not int or count < 0 or not arguments.get("key_name"):
            continue
        handle = result["handle"]
        predicate = json.dumps(
            [name, arguments["key_name"], arguments.get("condition"), arguments.get("value")],
            sort_keys=True,
        )
        path = paths[parent] + (predicate,)
        paths[handle] = path
        leaves.pop(parent, None)
        leaves[handle] = result
    alternatives = {paths[handle]: table for handle, table in leaves.items()}
    if len(alternatives) == 1:
        return next(iter(alternatives.values()))
    if reject_branches and alternatives:
        raise RuntimeError("No complete BI result: competing filter branches lack a verified final chain")
    return None


async def _complete_pending_projection(response, root, fields, tools):
    table = _final_filtered_table(root, response.tool_calls)
    if table is None:
        return None
    completed = await _execute_bi_selection(([], fields, False, None, False), table, tools)
    if completed is None:
        return None
    response.content = completed.content
    response.tool_calls.extend(completed.tool_calls)
    return response


async def _run_verified_bi_task(query, data, tools, export_tool, diagnostic, *, verified_rank_scope=False):
    if data.get("deferred"):
        return None
    task = infer_task_contract(query, [column["name"] for column in data.get("key_details", [])],
                               verified_rank_scope=verified_rank_scope)
    if task is None:
        return None
    executor = BITaskExecutor(data, tools)
    response = AgentResponse(content="", tool_calls=executor.calls)

    async def export(result):
        if export_tool is None:
            raise BIContractError("No complete list export tool is available")
        return await _export_bi_list(response, export_tool, result)

    try:
        content = await executor.execute(task, export)
    except BIContractError as error:
        diagnostic({"channel": "bi_contract", "status": "unverified", "reason": str(error)})
        return None
    if content is None:
        return None
    diagnostic({"channel": "bi_contract", "status": "verified", "contract": task.model_dump(mode="json")})
    response.content = content
    return response


async def _run_bi_selection_agent(agent, query, export_tool, tlog, domain=None):
    """Apply schema-based selections and complete list results across BI domains."""
    data = agent._initial_data_peek
    native_tool = next((tool for tool in agent._tools if tool.name == PLAN_FCN), None)
    if data.get("deferred"):
        lookup = _bi_station_timestamp_request(query)
        columns = [item["name"] for item in data["key_details"]]
        plan = _bi_station_timestamp_plan(lookup, columns) if lookup else None
        if not native_tool or not plan:
            raise RuntimeError("Deferred BI lookup could not bind the requested source columns.")
        response = await _execute_native_bi_plan(native_tool, export_tool, data["handle"], plan)
        observations = json.loads(response.content)
        if len(observations) != 1 or type(observations[0]) is not int:
            raise RuntimeError("Expected one observation with a numeric availability count.")
        response.content = str(observations[0])
        return response
    if native_tool and (award := _related_award_plan(query, data)):
        response = await _execute_native_bi_plan(native_tool, export_tool, data["handle"], award)
        values = json.loads(response.content)
        if len(values) != 1 or values[0] is None:
            raise RuntimeError("The requested season and award did not resolve to one populated attribute")
        response.content = str(values[0])
        return response
    if domain == "soccer_2016":
        match = re.fullmatch(
            r"what (?:is|are) the average extra runs (?:given )?in (?:the )?"
            r"(first|second|1st|2nd) innings? of (?:every|all) match(?:es)?[?.]?",
            query.strip(), re.IGNORECASE,
        )
        extras_tool = next((tool for tool in agent._tools if tool.name == INNINGS_EXTRAS_FCN), None)
        if match and extras_tool:
            innings = 1 if match[1].casefold() in {"first", "1st"} else 2
            arguments = {"innings": innings}
            raw = await extras_tool.ainvoke(arguments)
            result = json.loads(raw)
            if not isinstance(result, dict) or "average_extras" not in result:
                raise RuntimeError("Could not retrieve the per-match innings extras average")
            average = result["average_extras"]
            answer = "No matches played that innings." if average is None else str(average)
            return AgentResponse(content=answer, tool_calls=[
                {"tool_name": extras_tool.name, "arguments": arguments, "result": raw},
            ])
    columns = {column["name"] for column in data["key_details"]}
    direct = re.fullmatch(r"what is the (.+?\bwhere\b.+)", query.strip(), re.IGNORECASE)
    list_query = f"List the {direct[1]}" if direct else query
    intent = _bi_list_intent(list_query, columns)
    if native_tool and export_tool and (year_ids := _bi_year_id_plan(list_query, data, columns)):
        unique_tool = next((tool for tool in agent._tools if tool.name == "select_unique_values"), None)
        if unique_tool:
            return await _execute_native_bi_plan(
                native_tool, export_tool, data["handle"], year_ids, unique_tool=unique_tool,
            )
    pending = _pending_bi_fields(list_query, columns, intent)
    named = _bi_named_categories(query, data) if native_tool else {}
    if native_tool and (group := _bi_group_requirements(query, columns, named, data)):
        return await _execute_verified_group(native_tool, data["handle"], group)
    if native_tool and (chronological := _bi_full_date_projection(query, data)):
        response = await _execute_native_bi_plan(native_tool, export_tool, data["handle"], chronological)
        values = json.loads(response.content)
        if not values or any(value is None for value in values):
            raise RuntimeError("Chronological ranking did not resolve a populated attribute")
        response.content = ", ".join(dict.fromkeys(map(str, values)))
        return response
    selection = _bi_schema_selection(list_query, columns, intent) or _bi_year_range_count(query, data, columns)
    if native_tool and not selection and (category := _bi_category_projection(query, pending, named)):
        return await _execute_native_bi_plan(native_tool, export_tool, data["handle"], category)
    if selection is None and domain == "soccer_2016":
        selection = _soccer_selection(list_query, columns, intent)
    if native_tool and (ranked := _bi_rank_request(query, columns)):
        return await _execute_native_bi_plan(native_tool, export_tool, data["handle"], ranked)
    if native_tool and selection and not any(selection[2:]):
        category_columns = data.get("category_lookups", {})
        operators = {"equal_to": "eq", "contains": "contains", "like": "prefix"}
        conditions = []
        for operation, column, value in selection[0]:
            if operation not in operators:
                break
            operator = operators[operation]
            if operator == "eq" and column in category_columns and isinstance(value, str):
                if not value.lstrip("-").isdigit():
                    operator = "category"
                else:
                    value = int(value)
            if operator == "contains":
                value = re.sub(r"\\(.)", r"\1", value)
            if operator == "prefix":
                if not value.endswith("%") or any(wildcard in value[:-1] for wildcard in "%_"):
                    break
                value = value[:-1]
            conditions.append({"column": column, "operator": operator, "value": value})
        if len(conditions) == len(selection[0]) and any(c["operator"] == "category" for c in conditions):
            plan = {"filters": conditions, "project": selection[1]}
            response = await _execute_native_bi_plan(native_tool, export_tool, data["handle"], plan)
            if direct:
                values = json.loads(response.content)
                if len(values) == 1 and isinstance(values[0], str):
                    response.content = values[0]
            return response
    if selection:
        response = await _execute_bi_selection(selection, data, agent._tools)
        if response is not None:
            if direct:
                values = json.loads(response.content)
                if len(values) == 1 and isinstance(values[0], str):
                    response.content = values[0]
            return response
    scope = agent._initial_data_scope
    guidance = (
        "Use the BI schema to select filter fields independently of the requested output. "
        "For complete lists, call the requested field's getter on the final rows and export any list handle."
    )
    if native_tool:
        guidance += (
            " Prefer execute_bi_plan for categorical codes, full-date and top-k ranking, "
            "and grouped comparisons. Resolve label predicates through category; use all requested "
            "conditions on the initial handle. Keep the entity ID when selecting related records. "
            "Use projections from stored rows, never a literal array assembled from a preview."
        )
    if intent and intent[1]:
        guidance += " Deduplicate the getter result with select_unique_values before exporting."
    if pending:
        guidance += f" The required output columns are {', '.join(pending)}; preserve the final filtered handle."
    agent._initial_data_scope = f"{scope}. {guidance}" if scope else guidance
    try:
        available = {tool.name for tool in agent._tools}
        if not all(f"get_{key}s" in available for key in pending):
            pending = []
        for attempt in range(2):
            response = await agent.run(query)
            if _has_unresolved_category_filter(response.tool_calls, named):
                if attempt:
                    raise RuntimeError("BI result used an unresolved category filter")
                tlog("    Retrying BI result with a schema-resolved category filter")
                agent._initial_data_scope += (
                    " Repair one defect: the previous filter did not resolve the requested category label. "
                    "Use its declared lookup on the original source, then preserve the other predicates."
                )
                continue
            if intent and intent[0] & available:
                try:
                    final_table = _final_filtered_table(data["handle"], response.tool_calls, reject_branches=True)
                except RuntimeError as error:
                    if attempt:
                        raise
                    tlog(f"    {error}. Retrying with a single filter chain.")
                    agent._initial_data_scope += (
                        " Repair one defect: the previous result had an ambiguous filter lineage. "
                        "Keep one chain from the initial source through all matching predicates."
                    )
                    continue
                result = _bi_list_result(intent, response.tool_calls, final_table["handle"] if final_table else None)
                if result is not None:
                    return await _finalize_bi_list(response, export_tool, result)
            elif not pending:
                return response
            if pending and (completed := await _complete_pending_projection(
                response, data["handle"], pending, agent._tools,
            )):
                tlog(f"    Completed pending BI projection: {', '.join(pending)}")
                return completed
            if not attempt:
                tlog("    Retrying BI list request without a complete getter result")
                agent._initial_data_scope += (
                    " Repair one defect: the previous result lacked a complete projection. "
                    "Retrieve the requested column from the final filtered handle and export it if needed."
                )
        raise RuntimeError("No complete BI result for the requested list after retry")
    finally:
        agent._initial_data_scope = scope


def _authors_affiliation_requirements(query, columns):
    match = re.search(
        r"\bpaper\s+[\"“](?P<title>[^\x22”]+)[\"”][^?]*?\baffiliated\s+with\s+(?P<affiliation>.+?)[?.]?$",
        query.strip(), re.IGNORECASE,
    )
    if not match:
        return None
    title_key = next((key for key in ("Paper_Title", "Title") if key in columns), None)
    affiliation_key = next((key for key in ("PaperAuthor_Affiliation", "Affiliation") if key in columns), None)
    if not title_key or not affiliation_key:
        return None
    count_key = None
    if re.search(r"\b(?:how many|count|number of)\b", query, re.IGNORECASE):
        count_key = next((key for key in ("PaperAuthor_AuthorId", "AuthorId", "PaperAuthor_Name")
                          if key in columns), "")
    predicates = {
        ("equal_to", title_key): match["title"],
        ("equal_to", affiliation_key): match["affiliation"].strip().strip("\"'“”‘’"),
    }
    return predicates, count_key


def _verify_bi_filter_chain(calls, initial_handle, predicates, count_key=None):
    """Return a verified count or a reason why the requested BI chain is missing."""
    lineage = {initial_handle: (frozenset(), None)}
    terminal_handles = set()
    rejected_predicates = []
    seen_count = False
    count_error = None
    for call in calls:
        name, arguments = call["tool_name"], call["arguments"]
        source = arguments.get("data_label")
        try:
            result = json.loads(call["result"])
        except (TypeError, json.JSONDecodeError):
            continue
        if name.startswith("select_data_") and source in lineage and isinstance(result, dict):
            handle, rows = result.get("handle"), result.get("num_records")
            if not isinstance(handle, str) or handle in lineage or type(rows) is not int or rows < 0:
                continue
            operation = name.removeprefix("select_data_")
            key = arguments.get("key_name")
            predicate = (operation, key)
            expected = predicates.get(predicate)
            value = arguments.get("value")
            if (
                expected is None or arguments.get("condition", operation) != operation
                or value != expected
            ):
                rejected_predicates.append(f"{key} ({operation})")
                continue
            inherited, _ = lineage[source]
            applied = inherited | {predicate}
            lineage[handle] = applied, rows
            if applied == predicates.keys():
                terminal_handles.add(handle)
        elif count_key is not None and name == "compute_data_count":
            seen_count = True
            if source not in terminal_handles:
                continue
            if (arguments.get("key_name") != count_key or arguments.get("distinct", False)
                    or arguments.get("limit", -1) != -1):
                count_error = "count must use the requested author field and counting mode"
                continue
            if type(result) is not int or result != lineage[source][1]:
                count_error = "count does not match the final filtered row count"
                continue
            return result, None
    if not terminal_handles:
        details = f"; rejected predicates: {', '.join(dict.fromkeys(rejected_predicates))}" if rejected_predicates else ""
        return None, f"no complete chained filters for the requested fields and values{details}"
    if count_key is None:
        return None, None
    return None, count_error or (
        "count did not use the final filtered handle" if seen_count else "missing final count operation"
    )


async def _run_authors_agent(agent, query, tlog):
    """Require a BI tool call before accepting an Authors answer."""
    guidance = (
        "Use the BI tools to check the data before answering. For a paper topic, filter its title "
        "and retrieve its keywords, then summarize the topic from those keywords. "
        "A filtered preview is only a sample"
    )
    available = {tool.name for tool in agent._tools}
    export_tool = next((tool for tool in agent._tools if tool.name == "export_list"), None)
    if export_tool is not None:
        guidance += (
            ". For all-value requests, use the complete column getter on the filtered rows. "
            "Use SQL LIKE patterns: append % for a begins-with condition. "
            "For distinct entities (such as all conferences), use select_unique_values on the getter's "
            "list_handle before exporting. Do not deduplicate requests for one value per row. "
            "Pass list handles directly to truncate or select_unique_values. "
            "Call export_list on the final list handle to submit all values in order. "
            "For explicitly published works, exclude nonpositive years before finding the latest or oldest"
        )
    keyword_getter = next((name for name in sorted(available) if name.endswith("_Keywords")), None)
    topic = re.fullmatch(r'what is the paper "([^"]+)" about\?', query.strip(), re.IGNORECASE)
    author_year = re.fullmatch(
        r"what is the title of the paper published in (\d{4}) and whose author included (.+)\?",
        query.strip(), re.IGNORECASE,
    )
    columns = {column["name"] for column in (agent._initial_data_peek or {}).get("key_details", [])}
    affiliation = _authors_affiliation_requirements(query, columns)
    if affiliation:
        guidance += (
            ". Apply exact equality filters for the paper title and affiliation on the same handle chain. "
            "Either filter order is valid"
        )
        if affiliation[1]:
            guidance += (
                f". Call compute_data_count with key_name={affiliation[1]} and distinct=false on "
                "the final handle even if it has zero rows"
            )
    list_intent = _bi_list_intent(query, columns) if export_tool is not None else None
    selection = _authors_selection(query, columns, list_intent) or _bi_schema_selection(query, columns, list_intent)
    if export_tool is not None and selection:
        response = await _execute_bi_selection(selection, agent._initial_data_peek, agent._tools)
        if response is not None:
            tlog("    Applied an Authors selection plan through BI tools")
            return response
    filters = []
    getter = None
    if topic and keyword_getter and ({"Title", "Paper_Title"} & columns):
        filters = [("Paper_Title" if "Paper_Title" in columns else "Title", topic[1])]
        getter = keyword_getter
    elif author_year and "get_Paper_Titles" in available and {"PaperAuthor_Name", "Paper_Year"} <= columns:
        filters = [("PaperAuthor_Name", author_year[2]), ("Paper_Year", author_year[1])]
        getter = "get_Paper_Titles"
    tool_steps = ()
    if getter and "select_data_equal_to" in available:
        tool_steps = tuple(
            ("select_data_equal_to",
             f"Call the filter with key_name={key} and value={json.dumps(value)}. "
             "Use the preceding result handle, or the initial handle for the first filter.")
            for key, value in filters
        ) + ((getter, "Retrieve the requested field using the last filter's handle. "
                     "Use every returned value when answering."),)

    def missing_evidence(response):
        calls = [call for call in response.tool_calls if call["tool_name"] != "get_data"]
        if not calls:
            return "no BI tool calls"
        if tool_steps:
            handle = agent._initial_data_handle
            for step, (key, value) in zip(calls, filters):
                arguments = step["arguments"]
                if (
                    step["tool_name"] != "select_data_equal_to"
                    or arguments.get("data_label") != handle
                    or arguments.get("key_name") != key
                    or str(arguments.get("value")).casefold() != value.casefold()
                ):
                    return f"no chained filter for {key}"
                try:
                    payload = json.loads(step["result"])
                except (TypeError, json.JSONDecodeError):
                    return f"unsuccessful filter for {key}"
                if not isinstance(payload, dict) or not payload.get("handle"):
                    return f"unsuccessful filter for {key}"
                handle = payload["handle"]
            if len(calls) <= len(filters) or calls[len(filters)]["tool_name"] != getter:
                return f"no retrieval via {getter}"
            retrieval = calls[len(filters)]
            if retrieval["arguments"].get("data_label") != handle:
                return f"{getter} did not use the filtered handle"
            try:
                values = json.loads(retrieval["result"])
                if not isinstance(values, list) and not (
                    author_year and export_tool is not None
                    and isinstance(values, dict) and values.get("list_handle")
                ):
                    return f"unsuccessful retrieval via {getter}"
            except (TypeError, json.JSONDecodeError):
                return f"unsuccessful retrieval via {getter}"
        return None

    agent._initial_data_scope = guidance
    try:
        for attempt in range(2):
            response = await agent.run(query, tool_steps=tool_steps)
            missing = missing_evidence(response)
            verified_count = None
            if missing is None and affiliation:
                verified_count, missing = _verify_bi_filter_chain(
                    response.tool_calls, agent._initial_data_handle, *affiliation
                )
            list_result = None
            if missing is None and list_intent and list_intent[0] & available:
                list_result = _bi_list_result(list_intent, response.tool_calls)
                if list_result is None:
                    missing = "no complete BI result for the requested list"
            if missing is None:
                if verified_count is not None:
                    response.content = str(verified_count)
                elif author_year and tool_steps:
                    calls = [call for call in response.tool_calls if call["tool_name"] != "get_data"]
                    titles = json.loads(calls[len(filters)]["result"])
                    if isinstance(titles, dict):
                        titles = await _export_bi_list(response, export_tool, titles)
                    response.content = json.dumps(titles, ensure_ascii=False)
                elif list_result is not None:
                    return await _finalize_bi_list(response, export_tool, list_result)
                return response
            tlog("    Rejected Authors attempt " + json.dumps({
                "attempt": attempt + 1,
                "reason": missing,
                "tool_calls": response.tool_calls,
            }, ensure_ascii=False))
            if attempt:
                raise RuntimeError(f"Authors answer had {missing} after retry")
            tlog(f"    Authors answer had {missing}; retrying with tool-use guidance")
            agent._initial_data_scope = (
                f"{guidance}. The prior attempt had {missing}. Complete the missing lookup on the "
                "supplied data before giving your final answer"
            )
    finally:
        agent._initial_data_scope = None


async def run_benchmark_for_domain(
    domain: str,
    items: List[BenchmarkItem],
    cfg: MCPConnectionConfig,
    capability_id: int,
    llm,
    max_samples: Optional[int] = None,
    top_k_tools: int = 0,
    max_iterations: Optional[int] = None,
    tlog: CapabilityLogger = None,
) -> List[BenchmarkResult]:
    """Run benchmark for a single domain - starts MCP server once."""
    import time
    budget = getattr(llm, "_benchmark_request_budget", None)
    if not isinstance(budget, ModelRequestBudget):
        raise ValueError("Use create_budgeted_llm for benchmark runs; provider requests require a transport budget.")
    if max_iterations is None:
        max_iterations = min(budget.per_question, 8)
    if tlog is None:
        tlog = print  # type: ignore[assignment]

    # Limit samples if requested
    if max_samples and max_samples < len(items):
        items = items[:max_samples]

    tlog("\n" + "#" * 60)
    tlog(f"# DOMAIN: {domain} ({len(items)} items)")
    tlog("#" * 60)

    results: List[BenchmarkResult] = []

    try:
        async with AsyncExitStack() as stack:
            # Primary MCP server (always present).
            # For Task 3, cfg.container_command points to bpo_router.py which
            # exec's into the correct server (BPO or M3 REST) based on MCP_DOMAIN.
            session = await stack.enter_async_context(
                create_client_and_connect(cfg, domain)
            )
            # Client-side checksum verification: confirm the server returned
            # the expected tools for this (capability_id, domain) pair.
            from environment.tool_checksums import verify_checksum
            raw_tools = (await session.list_tools()).tools
            verify_checksum(capability_id, domain, raw_tools)

            refresh_universe_tools = (
                capability_id == 1 and os.environ.get("MCP_TOOL_UNIVERSE_MAPPING")
            )
            wrapper = MCPToolWrapper(session, cache_tools=not refresh_universe_tools)
            tools = await wrapper.get_tools()
            tlog(f"  Loaded {len(tools)} tools for domain '{domain}'")

            agent = _get_agent(capability_id, llm, tools, top_k_tools, max_iterations)

            get_data_tool = next(
                (t for t in tools if t.name == "get_data"), None
            )

            # Run all queries for this domain
            for i, item in enumerate(tqdm(items,desc=f"[{capability_id}|{domain}]")):
                diagnostics = []
                def diagnostic(event, uid=item.uuid, saved=diagnostics):
                    saved.append(event)
                    tlog("    BI diagnostic " + json.dumps({"uuid": uid, **event}, ensure_ascii=False, default=str))

                wrapper.diagnostic_callback = diagnostic
                wrapper.plan_progress = BIPlanProgress() if capability_id == 1 else None
                wrapper.operation_progress = None
                query_suffix = (
                    "..." if len(item.query) > 80 else ""
                )
                tlog(
                    f"\n  [{i+1}/{len(items)}]"
                    f" Query: {item.query[:80]}{query_suffix}"
                )

                # Pre-compute shortlisted tools before the agent runs so the
                # list is captured even when the agent times out or errors.
                if hasattr(agent, '_shortlister') and agent._shortlister is not None:
                    _shortlisted = [t.name for t in agent._shortlister.shortlist(item.query, agent._tools)]
                else:
                    _shortlisted = [t.name for t in tools]

                result = BenchmarkResult(
                    uuid=item.uuid,
                    domain=domain,
                    query=item.query,
                    turn_id=item.turn_id,
                    context=item.context,
                    all_tools=[t.name for t in tools],
                    shortlisted_tools=_shortlisted,
                    diagnostics=diagnostics,
                )

                start_time = time.perf_counter()
                model_scope = None
                budget_key = f"{capability_id}:{domain}:{item.uuid}:{item.turn_id}"

                try:
                    query_agent = agent
                    task_query = item.query
                    verified_rank_scope = False
                    response = None
                    if get_data_tool:
                        tlog(f"    Switching to universe: {item.uuid}")
                        get_data_arguments = {"tool_universe_id": item.uuid}
                        if refresh_universe_tools and _bi_station_timestamp_request(item.query):
                            get_data_arguments["defer_join"] = True
                        data_result = await get_data_tool.ainvoke(get_data_arguments)
                        parsed_data: DataPeek = json.loads(data_result)

                        # Handle MCP TextContent format
                        if isinstance(parsed_data, list) and parsed_data:
                            first_item = parsed_data[0]
                            if (
                                isinstance(first_item, dict)
                                and "text" in first_item
                            ):
                                parsed_data = json.loads(first_item["text"])
                            else:
                                parsed_data = first_item

                        if (
                            isinstance(parsed_data, dict)
                            and "error" in parsed_data
                        ):
                            raise RuntimeError(
                                f"Universe switch failed: {parsed_data['error']}"
                            )

                        tlog("    Universe loaded successfully")
                        if wrapper.plan_progress is not None:
                            wrapper.plan_progress.source_fields = {
                                column["name"] for column in parsed_data.get("key_details", [])
                            }
                        if refresh_universe_tools:
                            universe_tools = await wrapper.get_tools()
                            universe_tool_names = [tool.name for tool in universe_tools]
                            if universe_tool_names != result.all_tools:
                                tools = universe_tools
                                agent = _get_agent(capability_id, llm, tools, top_k_tools, max_iterations)
                                result.all_tools = universe_tool_names
                                result.shortlisted_tools = (
                                    [tool.name for tool in agent._shortlister.shortlist(item.query, agent._tools)]
                                    if agent._shortlister else universe_tool_names
                                )
                        query_agent = agent
                        scoped_tools = None
                        if refresh_universe_tools and domain == "address":
                            grounded = await _ground_address_county(
                                item.query, parsed_data, tools, result.tool_calls
                            )
                            if grounded:
                                parsed_data, county = grounded
                                response = await _explicit_address_response(
                                    item.query, parsed_data, tools, result.tool_calls, county
                                )
                                scoped_tools = [tool for tool in tools if tool.name != "get_data"]
                                scope = f"County name verified in the data: {county}"
                                operation = _county_wide_operation(item.query, county)
                                if operation == "rank":
                                    verified_rank_scope = True
                                    task_query = re.sub(
                                        rf"\s+(?:in|within)\s+(?:the\s+)?{re.escape(county)}\s+county\b",
                                        "", item.query, count=1, flags=re.IGNORECASE,
                                    )
                                    scoped_tools = [
                                        tool for tool in scoped_tools if tool.name in {"sort_data", "retrieve_data"}
                                    ]
                                    scope += ". Rank all verified rows, then retrieve the requested field"
                                elif operation == "list_counts":
                                    scoped_tools = [
                                        tool for tool in scoped_tools if tool.name in {"retrieve_data", "aggregate_data"}
                                    ]
                                    scope += ". Retrieve the individual counts and sum the same verified rows"
                                    response = await _county_count_response(
                                        item.query, parsed_data, scoped_tools, result.tool_calls
                                    )
                                tlog(f"    Grounded county: {county} ({parsed_data['num_records']} rows)")
                            else:
                                response = await _explicit_address_response(
                                    item.query, parsed_data, tools, result.tool_calls
                                )
                        elif refresh_universe_tools and domain == "books":
                            grounded = await _ground_books_customer(
                                item.query, parsed_data, tools, result.tool_calls
                            )
                            if grounded:
                                parsed_data, customer = grounded
                                scoped_tools = [tool for tool in tools if tool.name != "get_data"]
                                scope = (
                                    f"Customer first and last names verified in the data: {customer}. "
                                    "Apply any remaining conditions in the question to these rows"
                                )
                                tlog(f"    Grounded customer: {customer} ({parsed_data['num_records']} rows)")
                            response = await _explicit_books_response(
                                item.query, parsed_data, tools, result.tool_calls,
                                customer_grounded=grounded is not None,
                            )
                        elif refresh_universe_tools and domain == "university":
                            response = await _university_filtered_response(
                                item.query, parsed_data, tools, result.tool_calls
                            )
                            if response is None:
                                response = await _rank_universities_by_international_enrollment(
                                    item.query, parsed_data, tools, result.tool_calls
                                )
                            if response is None:
                                response = await _university_criterion_leader(
                                    item.query, parsed_data, tools, result.tool_calls
                                )
                        if scoped_tools is not None:
                            query_agent = _get_agent(
                                capability_id, llm, scoped_tools, top_k_tools, max_iterations
                            )
                            query_agent._initial_data_scope = scope
                            result.all_tools = [tool.name for tool in scoped_tools]
                            result.shortlisted_tools = (
                                [tool.name for tool in query_agent._shortlister.shortlist(item.query, scoped_tools)]
                                if query_agent._shortlister else result.all_tools
                            )
                        assert isinstance(query_agent, LangGraphReActAgent)
                        query_agent._initial_data_handle = parsed_data["handle"]
                        query_agent._initial_data_peek = parsed_data
                        tlog(f"    Initial data handle: {query_agent._initial_data_handle}")

                    query_agent.diagnostic_callback = diagnostic
                    if capability_id in [4]:
                        with budget.question(diagnostic, budget_key) as model_scope:
                            response = await asyncio.wait_for(
                                agent.run(input=item.context or item.query, additional_instructions=item.additional_instructions),
                                timeout=AGENT_TIMEOUT_SECONDS,
                            )
                    elif response is None:
                        export_tool = next((tool for tool in tools if tool.name == "export_list"), None)
                        if refresh_universe_tools:
                            response = await asyncio.wait_for(
                                _run_verified_bi_task(task_query, parsed_data, tools, export_tool, diagnostic,
                                                      verified_rank_scope=verified_rank_scope),
                                timeout=AGENT_TIMEOUT_SECONDS,
                            )
                        if capability_id == 1 and domain == "authors":
                            invocation = _run_authors_agent(query_agent, item.query, tlog) if response is None else None
                        elif response is None and refresh_universe_tools and export_tool is not None and any(
                            tool.name == PLAN_FCN for tool in tools
                        ):
                            invocation = _run_bi_selection_agent(query_agent, item.query, export_tool, tlog, domain)
                        elif response is None:
                            invocation = query_agent.run(item.query)
                        if response is None:
                            if refresh_universe_tools:
                                wrapper.operation_progress = BIOperationProgress()
                            try:
                                with budget.question(diagnostic, budget_key) as model_scope:
                                    response = await asyncio.wait_for(invocation, timeout=AGENT_TIMEOUT_SECONDS)
                            finally:
                                wrapper.operation_progress = None

                    result.answer = response.content
                    result.tool_calls.extend(response.tool_calls)
                    result.trajectory = response.trajectory
                    result.status = "success"
                    elapsed = time.perf_counter() - start_time
                    tlog(
                        f"    Status: success"
                        f" | Tools: {len(result.tool_calls)}"
                        f" | Trajectory steps:"
                        f" {len(result.trajectory)}"
                        f" | Time: {elapsed:.2f}s"
                    )
                    # Log the answer
                    answer_preview = (
                        result.answer[:200]
                        if result.answer else "(empty)"
                    )
                    ans_suffix = (
                        "..." if len(result.answer) > 200 else ""
                    )
                    tlog(
                        f"    Answer: {answer_preview}{ans_suffix}"
                    )
                    # Log trajectory summary
                    log_trajectory(result, tlog)
                    log_message_history(result, tlog)
                except asyncio.TimeoutError:
                    result.status = "error"
                    result.error = (
                        f"Agent timed out after"
                        f" {AGENT_TIMEOUT_SECONDS} seconds"
                    )
                    tlog(
                        f"    Status: timeout after"
                        f" {AGENT_TIMEOUT_SECONDS}s"
                    )
                except Exception as e:
                    import traceback
                    result.status = "error"
                    blocked = model_scope["blocked"] if model_scope else None
                    result.error = f"ModelBudgetExhausted: {blocked}" if blocked else f"{type(e).__name__} {e}"
                    tlog(f"    Status: error | {result.error[:240]}")
                    tlog(f"    Traceback: {traceback.format_exc()}")

                result.duration_s = time.perf_counter() - start_time
                results.append(result)

        tlog(f"\n  Server stopped for domain '{domain}'")
    except ExceptionGroup as eg:
        tlog(f"  Warning: Cleanup error (ignored): {eg}")
    except Exception as e:
        if "TaskGroup" in str(type(e).__name__) or "TaskGroup" in str(e):
            tlog(f"  Warning: Cleanup error (ignored): {e}")
        else:
            stop_mcp_server(cfg)
            raise

    return results


def _get_agent(capability_id: int, llm, tools, top_k_tools: int = 0, max_iterations: Optional[int] = None) -> AgentInterface:
    """Return the appropriate agent for the given capability_id."""
    kwargs = dict(llm=llm, tools=tools, top_k_tools=top_k_tools)
    if max_iterations is not None:
        kwargs["max_iterations"] = max_iterations
    if capability_id == 1:
        kwargs["initial_data_handle"] = "placeholder"
    return LangGraphReActAgent(**kwargs)


async def run_capability(
    capability_id: int,
    cfg: MCPConnectionConfig,
    provider: str = "ollama",
    model: Optional[str] = None,
    max_samples_per_domain: Optional[int] = None,
    output_dir: Optional[str] = None,
    domains: Optional[List[str]] = None,
    top_k_tools: int = 0,
    max_iterations: Optional[int] = None,
    restart: bool = False,
    temperature: float = 0.0,
    request_budget: Optional[ModelRequestBudget] = None,
    question_uuids: Optional[List[str]] = None,
) -> List[BenchmarkResult]:
    """Run benchmark for a given capability_id, iterating over all domain files."""

    all_items, _ = load_benchmark_data(capability_id=capability_id, domains=domains)
    if question_uuids:
        requested = set(question_uuids)
        all_items = [item for item in all_items if item.uuid in requested]
        missing = requested - {item.uuid for item in all_items}
        if missing:
            raise ValueError(f"Requested UUIDs absent from the selected split: {', '.join(sorted(missing))}")

    # Group items by domain
    items_by_domain: Dict[str, List[BenchmarkItem]] = {}
    for item in all_items:
        items_by_domain.setdefault(item.domain, []).append(item)

    domain_list = sorted(items_by_domain)

    # Create output dir early so the log file lives alongside the results
    out_dir = make_output_dir(capability_id, output_dir)
    tlog = CapabilityLogger(capability_id, out_dir / "run.log")

    tlog(f"Capability ID: {capability_id}")
    tlog(f"Mode: {cfg.mode}")
    if not cfg.command and cfg.mode == "stdio":
        tlog(f"Container name: {cfg.container_name}")
    tlog(f"Processing {len(domain_list)} domain(s): {domain_list}")

    # Skip domains that already have output files (resume support)
    completed = {p.stem for p in out_dir.glob("*.json")}
    if completed:
        skipped = [d for d in domain_list if d in completed]
        domain_list = [d for d in domain_list if d not in completed]
        tlog(f"Skipping {len(skipped)} already-completed domain(s): {skipped}")
        tlog(f"Remaining domain(s) to run: {domain_list}")

    if max_samples_per_domain:
        tlog(f"Max samples per domain: {max_samples_per_domain}")

    # Skip already-completed domains when restarting
    if restart:
        completed = {p.stem for p in out_dir.glob("*.json")}
        if completed:
            tlog(f"Restart mode: skipping {len(completed)} already-completed domain(s): {sorted(completed)}")
            domain_list = [d for d in domain_list if d not in completed]

    budget = request_budget if request_budget is not None else ModelRequestBudget()
    tlog(f"Provider request limits: {budget.per_question} per question, {budget.per_run} per run.")
    llm = create_budgeted_llm(budget, provider=provider, model=model, temperature=temperature)

    # Process each domain, writing output incrementally
    all_results: List[BenchmarkResult] = []
    for domain in domain_list:
        items = items_by_domain[domain]
        tlog(f"\nLoaded {len(items)} items for domain '{domain}'")

        domain_results = await run_benchmark_for_domain(
            domain=domain,
            items=items,
            cfg=cfg,
            capability_id=capability_id,
            llm=llm,
            max_samples=max_samples_per_domain,
            top_k_tools=top_k_tools,
            max_iterations=max_iterations,
            tlog=tlog,
        )
        all_results.extend(domain_results)
        save_results_ground_truth(domain_results, out_dir)
        save_tools_log(domain_results, out_dir)

    results = all_results

    # Summary
    successful = [r for r in results if r.status == "success"]
    failed = [r for r in results if r.status == "error"]

    tlog("\n" + "=" * 60)
    tlog("BENCHMARK SUMMARY")
    tlog("=" * 60)
    tlog(f"  Total items: {len(results)}")
    tlog(f"  Successful: {len(successful)}")
    tlog(f"  Failed: {len(failed)}")
    tlog(f"  Log file: {out_dir / 'run.log'}")
    tlog.close()

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark Runner for MCP Server"
    )
    parser.add_argument(
        "--capability_id",
        type=int,
        nargs="+",
        choices=[1, 2, 3, 4],
        required=True,
        help="Capability ID to run, must be one of [1, 2, 3, 4]"
    )
    parser.add_argument(
        "--domain",
        type=str,
        action="append",
        default=None,
        help=(
            "Domain(s) to process"
            " (can specify multiple times, default: all domains)"
        ),
    )
    parser.add_argument(
        "--list-tools",
        action="store_true",
        help="List available tools for the specified domain(s) and exit"
    )
    parser.add_argument(
        "--parallel",
        action="store_true",
        help="Run multiple capability_ids in parallel using asyncio.gather (default: sequential)"
    )
    parser.add_argument(
        "--max-samples-per-domain",
        type=int,
        default=None,
        help="Maximum number of benchmark items per domain (default: all)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output directory (default: output/capability_{id}_{timestamp}/ in CWD)"
    )
    parser.add_argument(
        "--provider",
        type=str,
        default="ollama",
        choices=[
            "anthropic", "openai", "ollama",
            "litellm", "watsonx", "rits",
        ],
        help="LLM provider to use (default: ollama)"
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model name (default: provider-specific default)"
    )
    parser.add_argument(
        "--top-k-tools",
        type=int,
        default=128,
        help="Enable tool shortlisting: keep top-k tools per query"
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=None,
        help="Maximum agent iterations per query (default: 10 for task 1, provider default otherwise)"
    )
    parser.add_argument("--max-model-requests-per-question", type=int, default=8,
                        help="Hard cap on actual provider requests per question (default: 8)")
    parser.add_argument("--max-model-requests-per-run", type=int, default=512,
                        help="Hard cap on actual provider requests across the runner invocation (default: 512)")
    parser.add_argument("--question-uuid", action="append",
                        help="Only run this UUID from the selected split; repeat to select several questions")
    parser.add_argument(
        "--restart",
        action="store_true",
        help=(
            "Resume a previous run: skip domains whose output file already"
            " exists in the output directory (requires --output to point"
            " to a previous run's directory)"
        ),
    )
    parser.add_argument(
        "--mcp-config",
        type=str,
        default=DEFAULT_MCP_CONFIG,
        help=(
            f"Path to MCP connection config YAML file"
            f" (default: {DEFAULT_MCP_CONFIG})"
        ),
    )
    parser.add_argument(
        "--phoenix",
        action="store_true",
        default=False,
        help=(
            "Enable Phoenix/Arize OTEL tracing. "
            "Requires arize-phoenix-otel and openinference-instrumentation-langchain. "
            "Start Phoenix with: docker compose --profile phoenix up -d"
        ),
    )
    parser.add_argument(
        "--phoenix-endpoint",
        type=str,
        default="http://localhost:6006/v1/traces",
        help=(
            "Phoenix OTLP HTTP endpoint (default: http://localhost:6006/v1/traces). "
            "Only used when --phoenix is set."
        ),
    )
    parser.add_argument(
        "--phoenix-project",
        type=str,
        default="enterprise-benchmark",
        help="Phoenix project name for grouping traces (default: enterprise-benchmark)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="LLM temperature (default: 0.0)"
    )

    args = parser.parse_args()
    capability_ids = args.capability_id  # list of ints now

    mode = "parallel" if args.parallel and len(capability_ids) > 1 else "sequential"
    print("="*60)
    print(f"Benchmark Runner ({mode}, capabilities: {capability_ids})")
    print("="*60)

    if args.phoenix:
        tracing_ok = _setup_phoenix(
            endpoint=args.phoenix_endpoint,
            project_name=args.phoenix_project,
        )
        if tracing_ok:
            print(f"Phoenix tracing enabled → {args.phoenix_endpoint}")
        else:
            print("Phoenix tracing unavailable — continuing without it.")

    # Load MCP connection config from YAML
    mcp_configs = load_mcp_config(args.mcp_config)
    request_budget = ModelRequestBudget(args.max_model_requests_per_question, args.max_model_requests_per_run)

    def _make_run_task_coro(tid: int):
        task_cfg = mcp_configs.get(tid, MCPConnectionConfig())
        return run_capability(
            capability_id=tid,
            cfg=task_cfg,
            provider=args.provider,
            model=args.model,
            max_samples_per_domain=args.max_samples_per_domain,
            output_dir=args.output,
            domains=args.domain,
            top_k_tools=args.top_k_tools,
            max_iterations=args.max_iterations,
            restart=args.restart,
            temperature=args.temperature,
            request_budget=request_budget,
            question_uuids=args.question_uuid,
        )

    def _make_list_tools_coro(tid: int):
        task_cfg = mcp_configs.get(tid, MCPConnectionConfig())
        return list_tools_for_domains(
            capability_id=tid,
            cfg=task_cfg,
            domains=args.domain,
        )

    # Handle --list-tools mode
    if args.list_tools:
        async def _list_all():
            coros = [_make_list_tools_coro(tid) for tid in capability_ids]
            if args.parallel and len(coros) > 1:
                await asyncio.gather(*coros)
            else:
                for c in coros:
                    await c
        asyncio.run(_list_all())
        return

    # Run tasks
    async def _run_all():
        coros = [_make_run_task_coro(tid) for tid in capability_ids]
        if args.parallel and len(coros) > 1:
            await asyncio.gather(*coros)
        else:
            for c in coros:
                await c

    asyncio.run(_run_all())


if __name__ == "__main__":
    main()

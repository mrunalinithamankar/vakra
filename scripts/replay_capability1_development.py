"""Replay a small development-only regression set through MCP without an LLM.

Run from the repository root with
    .venv/bin/python -m scripts.replay_capability1_development
"""

import asyncio
import json
import math
import os
from pathlib import Path

from mcp.shared.memory import create_connected_server_and_client_session

from environment.m3.python_tools.mcp.config import MCPServerConfig
from environment.m3.python_tools.mcp.mcp_server import create_server

DEVELOPMENT = Path("data/capability1_local_split/development")
CASES = {
    "address": {
        "d80c9bf910f1-7e734e4e33c1": "County and daylight-saving filters feed a non-distinct ZIP count.",
        "d80c9bf910f1-d6b40af95b03": "State and post-office filters feed a distinct ZIP count.",
        "d80c9bf910f1-bd2b64c9acbb": "Female-age sum and ZIP count both derive from the same county rows.",
    },
    "books": {
        "6e317bcd6839-c63ebdd3a9de": "Both customer names and the page threshold feed the row count.",
        "6e317bcd6839-8773888ecf6b": "Filter publisher, sort publication date ascending, and retrieve one title.",
        "6e317bcd6839-53d723df543b": "Both page bounds feed a complete ISBN list in source order.",
    },
}


async def call(session, name, arguments):
    response = await session.call_tool(name, arguments)
    if response.isError or not response.content:
        raise ValueError(f"{name} failed: {response.content}")
    raw = response.content[0].text
    try:
        result = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{name} returned a non-JSON result: {raw}") from exc
    if isinstance(result, dict) and "error" in result:
        raise ValueError(f"{name} failed: {result['error']}")
    return result


async def replay(session, record):
    reference = record["output"][0]
    initialization, *steps = reference["sequence"]["tool_call"]
    if initialization["name"] != "initialize_active_data":
        raise ValueError("Expected an initialization tool call")
    initial = await call(session, "get_data", {"tool_universe_id": record["uuid"]})
    saved = {initialization["label"]: initial["handle"]}

    for step in steps:
        name = step["name"]
        arguments = {}
        for key, value in step["arguments"].items():
            if key == "data":
                key = "data_label"
            if isinstance(value, str) and value.startswith("$") and value.endswith("$"):
                value = saved[value[1:-1]]
            arguments[key] = value
        if name == "retrieve_data":
            arguments["include_all_values"] = True
        result = await call(session, name, arguments)
        saved[step["label"]] = result["handle"] if isinstance(result, dict) and "handle" in result else result

    expected = reference["answer"]
    if steps[-1]["name"] == "retrieve_data":
        key = arguments["key_name"]
        actual = result["values"][key]
        if not isinstance(expected, list):
            if len(actual) != 1:
                raise ValueError(f"Expected one row, received {len(actual)}")
            actual = actual[0]
    else:
        actual = result
    match = actual == expected
    if isinstance(actual, (int, float)) and isinstance(expected, (int, float)):
        match = math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-9)
    if not match:
        raise ValueError(f"Expected {expected!r}, received {actual!r}")


async def main():
    os.environ["MCP_TOOL_UNIVERSE_MAPPING"] = str(DEVELOPMENT / "mcp_tool_universes.json")
    failures = 0
    for domain, cases in CASES.items():
        source = DEVELOPMENT / "output" / f"{domain}.json"
        records = {record["uuid"]: record for record in json.loads(source.read_text())}
        config = MCPServerConfig(
            database_path=f"data/databases/{domain}/{domain}.sqlite",
            domain=domain,
            server_type="router",
        )
        router = create_server(config)
        async with create_connected_server_and_client_session(router.server) as session:
            for uid, check in cases.items():
                try:
                    await replay(session, records[uid])
                    print(f"PASS {domain}/{uid}: {check}", flush=True)
                except (ValueError, KeyError) as exc:
                    failures += 1
                    print(f"FAIL {domain}/{uid}: {check} {exc}", flush=True)
    total = sum(map(len, CASES.values()))
    print(f"{total - failures}/{total} development traces passed")
    return bool(failures)


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))

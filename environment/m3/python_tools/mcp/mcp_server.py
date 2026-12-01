"""Live MCP Server implementations with base class for slot-filling and selection tools."""

import asyncio
import json
import logging
import os
import sqlite3
import yaml
from abc import ABC, abstractmethod
from contextlib import closing
from typing import Any, Dict, NotRequired, Optional, TypedDict
from uuid import uuid4
import pathlib

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import TextContent, Tool

from pydantic import BaseModel, Field

from ..tools.pydantic_wrapper import PeekInput
from ..tools.pydantic_models import GetterInput
from ..tools.dtype_utils import DTYPE_METADATA_KEY
from ..tools.sql_tools import JoinedColumn
from ..tools.tool_registry import (
    INITIALIZE_ACTIVE_DATA,
    PEEK_FCN,
    SLOT_FILLING_TOOLS,
    SELECTION_TOOLS,
    SlotFillingTools,
    SelectionTools,
)

from .config import MCPServerConfig
from .bi_plan import BIPlan, BIPlanExecutor, DeferredSelectionJoin, PLAN_FCN

logger = logging.getLogger(__name__)

GET_DATA_FCN = "get_data"
BOOK_CATALOG_FCN = "get_book_catalog_entry"
INNINGS_EXTRAS_FCN = "compute_average_innings_extras"
INNINGS_EXTRAS_SQL = """
WITH played AS (
    SELECT DISTINCT Match_Id FROM Ball_by_Ball WHERE Innings_No = ?
), totals AS (
    SELECT Match_Id, SUM(Extra_Runs) AS runs
    FROM Extra_Runs WHERE Innings_No = ? GROUP BY Match_Id
)
SELECT COUNT(*), COUNT(totals.Match_Id), SUM(COALESCE(runs, 0)), AVG(COALESCE(runs, 0))
FROM played LEFT JOIN totals USING (Match_Id)
"""
EXPORT_LIST_FCN = "export_list"
LIST_ARGUMENTS = {"select_unique_values": "unique_array", "truncate": "truncate_array"}

_DATA_FIELD_RENAMES = {"data": "data_label", "data_1": "data_label_1", "data_2": "data_label_2"}
_DATA_LABEL_RENAMES = {"data_label": "data", "data_label_1": "data_1", "data_label_2": "data_2"}


class KeyDetail(TypedDict):
    name: str
    dtype: str
    first_3_values: list


class DataPeek(TypedDict):
    handle: str  # Use this string to reference the stored data in subsequent tool calls
    num_records: int | None
    key_details: list[KeyDetail]
    suggested_filter_value: NotRequired[str]
    values: NotRequired[dict[str, list[Any]]]
    category_lookups: NotRequired[dict[str, dict]]
    related_lookups: NotRequired[dict[str, dict]]
    deferred: NotRequired[bool]


class GetDataInput(BaseModel):
    """Input model for get_data tool."""
    tool_universe_id: Optional[str] = Field(
        None,
        description="Optional tool universe ID to switch to before retrieving data. "
        "If provided and different from current universe, the server will reload "
        "active_data for the specified universe before returning it."
    )
    defer_join: bool = Field(False, description="Request a schema-only source for an exact native BI lookup.")


class BookCatalogInput(BaseModel):
    book_id: int = Field(ge=1, le=2**63 - 1)


class ExportListInput(BaseModel):
    list_handle: str = Field(description="Handle returned by a list-producing tool.")
    offset: int = Field(default=0, ge=0)


class InningsExtrasInput(BaseModel):
    innings: int = Field(ge=1, le=2**63 - 1, description="Innings number to aggregate across matches.")


class LiveMCPServer(ABC):
    """
    Abstract base class for MCP Servers with live data manipulation tools.

    This base class provides common functionality for universe management,
    tool metadata building, and MCP protocol handlers. Subclasses implement
    specific toolbox types (slot-filling or selection).
    """

    def __init__(self, config: MCPServerConfig, shutdown_event: Optional[asyncio.Event] = None):
        self.config = config
        self.server = Server(name=config.server_name)
        self.shutdown_event = shutdown_event

        # Log the database being used
        logger.info(f"Initializing MCP Server with database: {config.database_path}")

        project_root = pathlib.Path(__file__).parent.parent.parent.parent.parent
        default_mapping = project_root / "environment" / "configs" / "mcp_tool_universe_id_mapping.yaml"
        self.universe_configuration_file = os.environ.get("MCP_TOOL_UNIVERSE_MAPPING", str(default_mapping))
        self._local_books_catalog = config.domain == "books" and bool(os.environ.get("MCP_TOOL_UNIVERSE_MAPPING"))
        self._local_split = bool(os.environ.get("MCP_TOOL_UNIVERSE_MAPPING"))

        # Load ALL tool configs at startup
        with open(self.universe_configuration_file) as f:
            self.all_tool_configs = yaml.safe_load(f)

        # Filter universe IDs to those belonging to the configured domain
        if config.domain:
            self.domain_universe_ids = [
                uid for uid, entry in self.all_tool_configs.items()
                if entry.get("domain") == config.domain
            ]
        else:
            self.domain_universe_ids = list(self.all_tool_configs.keys())

        if not self.domain_universe_ids:
            raise ValueError(
                f"No tool universes found for domain '{config.domain}' "
                f"in {self.universe_configuration_file}"
            )

        # Current universe state (mutable) - default to first in domain list
        self.tool_universe_id = self.domain_universe_ids[0]
        self._universe_lock = asyncio.Lock()  # Thread safety
        self.active_data: Optional[dict] = None  # Will be set by _load_tool_universe

        # Server-side handle store: avoids passing large data over MCP
        self._handle_store: dict[str, Any] = {}
        self._handle_counter: dict[str, int] = {}
        self._handle_provenance: dict[str, dict] = {}

        # Initialize toolbox (subclass-specific)
        self._initialize_toolbox()

        # Build tool metadata
        self._build_tool_metadata()

        # Load initial universe so dynamic tools can register their metadata.
        self._load_tool_universe(self.tool_universe_id)

        # Register handlers
        self._register_handlers()

    @abstractmethod
    def _initialize_toolbox(self) -> None:
        """Initialize the specific toolbox (SlotFillingTools or SelectionTools)."""
        pass

    @abstractmethod
    def _reload_active_data_for_universe(self, universe_id: str) -> None:
        """
        Load active_data for a specific tool universe.

        Args:
            universe_id: The universe ID to load data for
        """
        pass

    @abstractmethod
    def _get_available_tools(self) -> Dict[str, Any]:
        """
        Get the current available tools dictionary.

        Returns:
            Dictionary mapping tool names to tool functions
        """
        pass

    @abstractmethod
    def _get_tool_specs(self) -> list:
        """
        Get tool specifications for metadata building.

        Returns:
            List of tool specification dicts with name, input_model, output_model, docstring
        """
        pass

    @abstractmethod
    def _on_universe_switch(self, universe_id: str) -> None:
        """
        Hook called after switching universes.

        Subclasses can use this to update dynamic tools (e.g., regenerate getters).

        Args:
            universe_id: The universe ID that was just loaded
        """
        pass

    # ------------------------------------------------------------------
    # Server-side handle management
    # ------------------------------------------------------------------

    _HANDLE_OP_MAP: dict[str, str] = {
        GET_DATA_FCN: "initial",
        "filter_data": "filtered",
        "sort_data": "sorted",
        "retrieve_data": "retrieved",
        "transform_data": "transformed",
        "transform_data_to_substring": "transformed",
        "transform_data_to_absolute_value": "transformed",
        "transform_data_to_datetime_part": "transformed",
        "aggregate_data": "aggregated",
        "concatenate_data": "concatenated",
        "select_unique_values": "unique",
        "truncate": "truncated",
        "group_data_by": "grouped",
    }

    def _generate_handle(self, op_name: str, data: Any) -> str:
        """Generate a short, descriptive handle string."""
        if op_name.startswith("select_data_"):
            prefix = "filtered"
        elif op_name.startswith("compute_data_"):
            prefix = "aggregated"
        elif op_name.startswith("sort_data_"):
            prefix = "sorted"
        elif op_name.startswith("get_"):
            prefix = "retrieved"
        else:
            prefix = self._HANDLE_OP_MAP.get(op_name, "result")

        self._handle_counter[prefix] = self._handle_counter.get(prefix, 0) + 1

        suffix = "data"
        if isinstance(data, dict):
            keys = [k for k in data.keys() if k != DTYPE_METADATA_KEY]
            if keys and "_" in keys[0]:
                suffix = keys[0].split("_")[0]

        return f"{prefix}_{suffix}_{self._handle_counter[prefix]}"

    def _store_handle(self, op_name: str, data: Any) -> str:
        """Store data in the handle store and return the handle string."""
        handle = self._generate_handle(op_name, data)
        self._handle_store[handle] = data
        return handle

    def _make_data_peek(self, handle: str, data: dict) -> DataPeek:
        """Build a compact peek dict for a data-table result."""
        dtypes = data.get(DTYPE_METADATA_KEY, {})
        data_keys = [k for k in data.keys() if k != DTYPE_METADATA_KEY]
        num_records = len(data[data_keys[0]]) if data_keys else 0

        key_details = []
        for key in data_keys:
            vals = data[key]
            first_3 = list(vals[:3]) if vals else []
            dtype = dtypes.get(key, type(first_3[0]).__name__ if first_3 else "unknown")
            key_details.append({"name": key, "dtype": str(dtype), "first_3_values": first_3})

        return {"handle": handle, "num_records": num_records, "key_details": key_details}

    _HANDLE_FIELD_SCHEMA = {
        "type": "string",
        "description": "Handle string referencing a stored data table (e.g. 'retrieved_data_1'). Pass the handle returned by a previous tool call.",
    }

    def _rename_schema_fields(self, schema: dict) -> dict:
        """Return a copy of schema with data/data_1/data_2 renamed to data_label variants.

        The renamed fields also have their type changed to 'string' so the LLM
        knows to pass a handle string, not a data object.
        """
        schema = dict(schema)
        props = schema.get("properties", {})
        new_props = {}
        renamed = False
        for k, v in props.items():
            new_key = _DATA_FIELD_RENAMES.get(k, k)
            if new_key != k:
                new_props[new_key] = self._HANDLE_FIELD_SCHEMA
                renamed = True
            else:
                new_props[k] = v
        if renamed:
            schema["properties"] = new_props
            required = schema.get("required", [])
            schema["required"] = [_DATA_FIELD_RENAMES.get(r, r) for r in required]
        return schema

    def _resolve_handles(self, arguments: dict) -> dict:
        """Replace handle strings in tool arguments with the stored data dicts."""
        resolved = dict(arguments)
        for key in ("data", "data_1", "data_2", "data_label", "data_label_1", "data_label_2"):
            if key in resolved and isinstance(resolved[key], str):
                if resolved[key] in self._handle_store:
                    resolved[key] = self._handle_store[resolved[key]]
        return resolved

    def _clear_handles(self) -> None:
        """Clear handle store on universe switch so stale handles can't be used."""
        self._handle_store.clear()
        self._handle_counter.clear()
        self._handle_provenance.clear()

    # ------------------------------------------------------------------

    def _load_tool_universe(self, universe_id: str) -> None:
        """Load a specific tool universe's active_data."""
        if universe_id not in self.all_tool_configs:
            raise ValueError(f"Unknown universe ID: {universe_id}")

        # Invalidate all handles from the previous universe
        self._clear_handles()
        self.active_data = None

        self.tool_universe_id = universe_id
        self.tool_config = self.all_tool_configs[universe_id]["init_args"]
        self.tool_config["database_path"] = self.config.database_path

        logger.info(f"Loading tool universe: {universe_id}")
        logger.info(f"Init args: {self.tool_config}")

        # Reload active_data for this universe (subclass-specific)
        self._reload_active_data_for_universe(universe_id)

        # Call hook for subclass-specific post-switch actions
        self._on_universe_switch(universe_id)

        # Validate active_data structure
        if self.active_data is None:
            raise ValueError(f"active_data is None for universe '{universe_id}'")

        # Filter out _dtypes metadata key to get actual data columns
        valid_keys = [k for k in self.active_data.keys() if k != DTYPE_METADATA_KEY]
        nkeys = len(valid_keys)

        # Get number of entries from first data column (with type checking)
        if nkeys > 0:
            first_value = self.active_data[valid_keys[0]]
            nentries = len(first_value) if isinstance(first_value, (list, tuple, JoinedColumn)) else 0
        else:
            nentries = 0

        logger.info(f"Loaded universe '{universe_id}' with {nkeys} keys and {nentries} entries")

    def _build_tool_metadata(self) -> None:
        """Build input model and docstring mappings."""
        # Get tool specs from subclass
        tool_specs = self._get_tool_specs()

        self.tool_input_models = {
            spec["name"]: spec["input_model"]
            for spec in tool_specs
            if spec["name"] != INITIALIZE_ACTIVE_DATA
        }
        self.tool_input_models[PEEK_FCN] = PeekInput
        self.tool_input_models[GET_DATA_FCN] = GetDataInput

        self.tool_docstrings = {
            spec["name"]: spec.get("docstring", "")
            for spec in tool_specs
            if spec["name"] != INITIALIZE_ACTIVE_DATA
        }
        self.tool_docstrings[PEEK_FCN] = (
            "Peek at the data to see its structure and content."
        )
        self.tool_docstrings[GET_DATA_FCN] = (
            "Get the data from the server. Optionally switch to a different tool universe "
            "by providing tool_universe_id parameter. If the universe is switched, "
            "the active data for the new universe will be returned."
        )

    def _register_handlers(self) -> None:
        """Register MCP protocol handlers."""

        def supports_list_export():
            universe = self.all_tool_configs[self.tool_universe_id]
            return self._local_split and universe.get("server_type") == "selection"

        def supports_innings_extras():
            return (
                self.config.domain == "soccer_2016"
                and supports_list_export()
                and {"Match_Id", "Innings_No", "Extra_Runs"} <= (self.active_data or {}).keys()
            )

        @self.server.list_tools()
        async def list_tools() -> list[Tool]:
            tools = []
            available_tools = self._get_available_tools()

            for name in available_tools:
                if name == INITIALIZE_ACTIVE_DATA:
                    continue

                # Try to get input model from registry, or use function signature
                input_model = self.tool_input_models.get(name)

                # Get docstring from registry or function
                if name in self.tool_docstrings:
                    description = self.tool_docstrings[name]
                elif hasattr(available_tools[name], '__doc__') and available_tools[name].__doc__:
                    description = available_tools[name].__doc__.strip()
                else:
                    description = f"Tool: {name}"

                if input_model:
                    # Get the input schema
                    input_schema = self._rename_schema_fields(input_model.model_json_schema())
                    if supports_list_export() and name in LIST_ARGUMENTS:
                        field = LIST_ARGUMENTS[name]
                        input_schema["properties"][field] = {
                            "anyOf": [
                                input_schema["properties"][field],
                                {"type": "string"},
                            ],
                            "description": "Pass the list handle from a prior tool result or a literal list.",
                        }
                    if name == "retrieve_data":
                        input_schema["properties"]["include_all_values"] = {
                            "type": "boolean",
                            "default": False,
                            "description": "Include the complete result when it fits the MCP response size limit.",
                        }

                    # DEBUG LOGGING: Capture schema for retrieve_data
                    if name == "retrieve_data":
                        logger.debug(
                            "list_tools() - retrieve_data schema: %s\nProperties: %s",
                            json.dumps(input_schema, indent=2),
                            list(input_schema.get('properties', {}).keys()),
                        )

                    # Note: key_name validation happens at runtime in call_tool()
                    # We don't inject allowed values into the schema to avoid client-side caching issues

                    tools.append(
                        Tool(
                            name=name,
                            description=description,
                            inputSchema=input_schema
                        )
                    )

            # Keep the published schema unchanged outside local split runs.
            get_data_schema = GetDataInput.model_json_schema()
            if not self._local_split:
                get_data_schema["properties"].pop("defer_join")
            tools.append(
                Tool(
                    name=GET_DATA_FCN,
                    description=self.tool_docstrings[GET_DATA_FCN],
                    inputSchema=get_data_schema,
                )
            )
            if self._local_books_catalog:
                tools.append(Tool(
                    name=BOOK_CATALOG_FCN,
                    description="Look up a catalog book by exact ID, including books with no orders.",
                    inputSchema=BookCatalogInput.model_json_schema(),
                ))
            if supports_list_export():
                tools.append(Tool(
                    name=EXPORT_LIST_FCN,
                    description="Return a complete list as the final answer, preserving the stored order.",
                    inputSchema=ExportListInput.model_json_schema(),
                ))
            if self._local_split:
                if not supports_list_export():
                    tools.append(Tool(name=EXPORT_LIST_FCN, description="Export a complete BI plan list by handle.",
                                      inputSchema=ExportListInput.model_json_schema()))
                tools.append(Tool(
                    name=PLAN_FCN,
                    description=(
                        "Execute a verified BI plan from the initial table handle. Supply all predicates together. "
                        "On a foreign-key column use category with the requested label instead of guessing a code. "
                        "Rank full ISO dates with chronological=true. Set entity_key and related_date to retain "
                        "the same entity when choosing its earliest related record. For top-k use rank.limit and project "
                        "actual output fields. Use related to project attributes through the selected relationship ID. "
                        "For grouped comparisons use group.reduce=difference with two labels "
                        "and include_zero when all population groups must count. Large results use a list handle."
                    ),
                    inputSchema=BIPlan.model_json_schema(),
                ))
            if supports_innings_extras():
                tools.append(Tool(
                    name=INNINGS_EXTRAS_FCN,
                    description="Average total extras per match for an innings, including played matches with zero extras.",
                    inputSchema=InningsExtrasInput.model_json_schema(),
                ))

            return tools

        @self.server.call_tool()
        async def call_tool(name: str, arguments: dict[str, Any]):
            logger.info("call_tool: %s", name)
            if name == PLAN_FCN and self._local_split:
                request = BIPlan(**arguments)
                table = self._handle_store.get(request.data_label)
                if isinstance(table, DeferredSelectionJoin):
                    result = table.execute(request)
                elif isinstance(table, dict):
                    executor = BIPlanExecutor(
                        self.config.database_path, self.tool_config["alias_to_table_dict"], self.config.domain,
                    )
                    result = executor.execute(request, table)
                else:
                    raise ValueError("A BI plan requires a current table handle.")
                result["ancestry"] = []
                current = request.data_label
                while current in self._handle_provenance:
                    source = self._handle_provenance[current]
                    result["ancestry"].append(source)
                    current = source["parent"]
                result["ancestry"].reverse()
                if "values" in result:
                    values = result["values"]
                    result["num_records"] = len(values)
                    if len(values) > 50 or len(json.dumps(values)) > 8192:
                        result.pop("values")
                        result["list_handle"] = self._store_handle(name, values)
                        if len(json.dumps(values[:3])) <= 1024:
                            result["preview"] = values[:3]
                return [TextContent(type="text", text=json.dumps(result, ensure_ascii=False))]
            if name == INNINGS_EXTRAS_FCN and supports_innings_extras():
                innings = InningsExtrasInput(**arguments).innings
                database_uri = pathlib.Path(self.config.database_path).resolve().as_uri() + "?mode=ro"
                with closing(sqlite3.connect(database_uri, uri=True)) as connection:
                    matches, with_extras, total, average = connection.execute(
                        INNINGS_EXTRAS_SQL, (innings, innings)
                    ).fetchone()
                payload = {"matches": matches, "matches_with_extras": with_extras,
                           "total_extras": total, "average_extras": average}
                return [TextContent(type="text", text=json.dumps(payload))]
            if name == EXPORT_LIST_FCN and self._local_split:
                request = ExportListInput(**arguments)
                values = self._handle_store.get(request.list_handle)
                if not isinstance(values, list):
                    raise ValueError("Pass a valid list handle from the current universe.")
                if request.offset > len(values):
                    raise ValueError("List export offset is past the end of the result.")
                page = []
                size = 0
                for value in values[request.offset:request.offset + 5000]:
                    size += len(json.dumps(value, ensure_ascii=False).encode("utf-8")) + 2
                    if page and size > 256 * 1024:
                        break
                    page.append(value)
                return [TextContent(type="text", text=json.dumps({
                    "list_handle": request.list_handle,
                    "offset": request.offset,
                    "num_records": len(values),
                    "values": page,
                }, ensure_ascii=False))]
            if name == BOOK_CATALOG_FCN and self._local_books_catalog:
                book = BookCatalogInput(**arguments)
                database_uri = pathlib.Path(self.config.database_path).resolve().as_uri() + "?mode=ro"
                with closing(sqlite3.connect(database_uri, uri=True)) as connection:
                    row = connection.execute(
                        "SELECT isbn13 FROM book WHERE book_id = ?", (book.book_id,)
                    ).fetchone()
                entry = {"book_id": book.book_id, "isbn13": row[0]} if row else None
                return [TextContent(type="text", text=json.dumps({"book": entry}))]
            # Handle get_data tool with optional universe switching
            if name == GET_DATA_FCN:
                # Parse input with optional tool_universe_id
                input_data = GetDataInput(**arguments)
                if input_data.defer_join and self._local_split:
                    uid = input_data.tool_universe_id or self.tool_universe_id
                    if uid not in self.domain_universe_ids:
                        raise ValueError("Deferred BI lookup requires a universe in the current domain.")
                    universe = self.all_tool_configs[uid]
                    if universe.get("server_type") == "selection":
                        config = universe["init_args"]
                        try:
                            source = DeferredSelectionJoin(
                                self.config.database_path,
                                config["alias_to_table_dict"],
                                config["condition_sequence"],
                            )
                        except ValueError as error:
                            logger.info("Using regular BI loading for %s: %s", uid, error)
                        else:
                            handle = f"deferred_{uuid4().hex}"
                            self._handle_store[handle] = source
                            return [TextContent(type="text", text=json.dumps({
                                "handle": handle, "num_records": None, "key_details": source.schema, "deferred": True,
                            }))]

                # If tool_universe_id is provided, switch to that universe first
                if input_data.tool_universe_id is not None:
                    async with self._universe_lock:
                        try:
                            universe_id = input_data.tool_universe_id

                            # Validate universe ID exists
                            if universe_id not in self.all_tool_configs:
                                available = list(self.all_tool_configs.keys())[:10]
                                error_msg = (
                                    f"Error: Unknown universe ID '{universe_id}'. "
                                    f"Available IDs (first 10): {available}..."
                                )
                                logger.error(error_msg)
                                return [TextContent(type="text", text=json.dumps({"error": error_msg}))]

                            # Only switch if different from current
                            if universe_id != self.tool_universe_id or self.active_data is None:
                                logger.info(f"Switching from '{self.tool_universe_id}' to '{universe_id}'")
                                self._load_tool_universe(universe_id)
                            else:
                                logger.info(f"Already in universe '{universe_id}', no switch needed")

                        except Exception as e:
                            logger.error(f"Error switching universe: {e}")
                            error_msg = f"Error switching to universe: {str(e)}"
                            return [TextContent(type="text", text=json.dumps({"error": error_msg}))]

                # Store active_data server-side; return compact peek over MCP
                handle = self._store_handle(GET_DATA_FCN, self.active_data)
                peek = self._make_data_peek(handle, self.active_data)
                if self._local_split:
                    executor = BIPlanExecutor(self.config.database_path, self.tool_config["alias_to_table_dict"], self.config.domain)
                    lookups = executor.category_metadata(self.active_data.keys())
                    if lookups:
                        peek["category_lookups"] = lookups
                    related = executor.related_metadata(self.active_data.keys())
                    if related:
                        peek["related_lookups"] = related
                return [TextContent(type="text", text=json.dumps(peek))]

            # Handle standard tools
            available_tools = self._get_available_tools()
            if name not in available_tools:
                raise ValueError(f"Unknown tool: {name}")

            # Resolve any handle references in arguments to actual data dicts
            resolved_arguments = self._resolve_handles(arguments)
            if any(isinstance(value, DeferredSelectionJoin) for value in resolved_arguments.values()):
                raise ValueError("Use execute_bi_plan for a deferred BI source.")
            if supports_list_export() and name in LIST_ARGUMENTS:
                field = LIST_ARGUMENTS[name]
                handle = resolved_arguments.get(field)
                if isinstance(handle, str):
                    values = self._handle_store.get(handle)
                    if not isinstance(values, list):
                        raise ValueError("Pass a valid list handle from the current universe.")
                    resolved_arguments[field] = values

            # Remap data_label* → data* for underlying tool functions
            resolved_arguments = {
                _DATA_LABEL_RENAMES.get(k, k): v
                for k, v in resolved_arguments.items()
            }
            include_all_values = name == "retrieve_data" and resolved_arguments.pop("include_all_values", False)

            # Check that required data argument is present (LLM may omit data_label)
            input_model = self.tool_input_models.get(name)
            if (
                input_model
                and "data" in input_model.model_fields
                and "data" not in resolved_arguments
                and "data_1" not in resolved_arguments
            ):
                available_handles = list(self._handle_store.keys())
                error_msg = (
                    f"Missing required argument 'data_label'. "
                    f"Pass the handle string returned by a previous tool call as data_label=<handle>. "
                    f"Available handles: {available_handles}"
                )
                return [TextContent(type="text", text=json.dumps({"error": error_msg}))]

            # Validate key_name against the resolved source data (not always active_data)
            count_rows = (
                name == "aggregate_data"
                and resolved_arguments.get("aggregation_operation") == "count"
                and resolved_arguments.get("key_name") == ""
            )
            if "key_name" in resolved_arguments and not count_rows:
                key_name = resolved_arguments["key_name"]
                source_data = (
                    resolved_arguments.get("data")
                    or resolved_arguments.get("data_1")
                    or self.active_data
                )
                if isinstance(source_data, dict):
                    valid_keys = [k for k in source_data.keys() if k != DTYPE_METADATA_KEY]
                    invalid = (
                        [key_name] if isinstance(key_name, str) and key_name not in valid_keys
                        else [k for k in key_name if k not in valid_keys] if isinstance(key_name, list)
                        else []
                    )
                    if invalid:
                        error_msg = (
                            f"Invalid key_name {invalid}. "
                            f"Valid keys in current universe ('{self.tool_universe_id}'): {valid_keys}"
                        )
                        logger.error(error_msg)
                        return [TextContent(type="text", text=json.dumps({"error": error_msg}))]

            tool_func = available_tools[name]

            if name == PEEK_FCN:
                input_model = self.tool_input_models[name]
                inputs = input_model(**resolved_arguments)
                result = tool_func(inputs)
            else:
                # Call tool (Pydantic wrapper will handle _dtypes stripping if present)
                try:
                    result = tool_func(**resolved_arguments)
                except Exception as e:
                    # Catch validation errors and return as JSON error
                    error_msg = f"Input validation error: {str(e)}"
                    logger.error(f"{name} failed: {error_msg}", exc_info=True)
                    return [TextContent(type="text", text=error_msg)]

            # Check for None result
            if result is None:
                error_msg = f"Tool {name} returned None"
                logger.error(error_msg)
                return [TextContent(type="text", text=json.dumps({"error": error_msg}))]

            # Data-table results: store server-side and return compact peek over MCP
            if isinstance(result, dict):
                handle = self._store_handle(name, result)
                parent = arguments.get("data_label")
                if self._local_split and isinstance(parent, str) and parent in self._handle_store:
                    provenance = {"parent": parent, "handle": handle, "operation": name}
                    for field in ("key_name", "condition", "value"):
                        if field in arguments:
                            provenance[field] = arguments[field]
                    self._handle_provenance[handle] = provenance
                peek = self._make_data_peek(handle, result)
                if name == "retrieve_data" and (include_all_values or peek["num_records"] <= 50):
                    values = {column["name"]: result[column["name"]] for column in peek["key_details"]}
                    response_limit = 512 * 1024 if include_all_values else 8192
                    if len(json.dumps(values)) <= response_limit:
                        peek["values"] = values
                is_equality_filter = name == "select_data_equal_to" or (
                    name == "filter_data" and resolved_arguments.get("condition") == "equal_to"
                )
                value = resolved_arguments.get("value")
                source = resolved_arguments.get("data")
                if (
                    is_equality_filter and peek["num_records"] == 0
                    and isinstance(value, str) and isinstance(source, dict)
                ):
                    key = resolved_arguments.get("key_name")
                    folded_value = value.casefold()
                    matches = {
                        entry for entry in source.get(key, [])
                        if isinstance(entry, str) and entry.casefold() == folded_value
                    }
                    if len(matches) == 1:
                        peek["suggested_filter_value"] = matches.pop()
                return [TextContent(type="text", text=json.dumps(peek))]

            if supports_list_export() and isinstance(result, list):
                # Cap array payloads while preserving the full ordered result for further tools.
                if len(result) > 50 or len(json.dumps(result)) > 8192:
                    handle = self._store_handle(name, result)
                    preview = json.dumps(result[:3], ensure_ascii=False)
                    summary = {
                        "list_handle": handle,
                        "num_records": len(result),
                        "preview": result[:3] if len(preview) <= 1024 else [],
                    }
                    return [TextContent(type="text", text=json.dumps(summary))]

            # Small arrays and scalar results pass through directly.
            if hasattr(result, "model_dump_json"):
                result_text = result.model_dump_json()
            elif isinstance(result, (list,)):
                result_text = json.dumps(result)
            else:
                result_text = str(result)

            return [TextContent(type="text", text=result_text)]

    async def run(self) -> None:
        """Run the MCP server with graceful shutdown support."""
        import signal

        loop = asyncio.get_running_loop()

        def handle_shutdown_signal():
            logger.info(
                "Shutdown signal received, stopping server gracefully..."
            )
            if self.shutdown_event:
                self.shutdown_event.set()

        # Register signal handlers
        if self.shutdown_event:
            loop.add_signal_handler(signal.SIGINT, handle_shutdown_signal)
            loop.add_signal_handler(signal.SIGTERM, handle_shutdown_signal)

        try:
            logger.info(
                f"MCP server: {self.config.server_name} is ready; "
                "waiting for initialize()"
            )

            async with stdio_server() as (read_stream, write_stream):
                # Create server task
                server_task = asyncio.create_task(
                    self.server.run(
                        read_stream,
                        write_stream,
                        self.server.create_initialization_options(),
                    )
                )

                # Wait for either server completion or shutdown signal
                if self.shutdown_event:
                    shutdown_task = asyncio.create_task(
                        self.shutdown_event.wait()
                    )
                    done, pending = await asyncio.wait(
                        [server_task, shutdown_task],
                        return_when=asyncio.FIRST_COMPLETED
                    )

                    # Check if shutdown was signaled
                    if shutdown_task in done:
                        logger.info("Shutting down server...")
                        # Cancel server task
                        server_task.cancel()
                        # Give cancellation a moment to propagate, but don't
                        # block on I/O completion
                        await asyncio.sleep(0)
                        # Suppress the cancelled task exception and exit
                        raise KeyboardInterrupt()

                    # Server completed naturally, clean up shutdown watcher
                    shutdown_task.cancel()
                    try:
                        await shutdown_task
                    except asyncio.CancelledError:
                        pass
                else:
                    # No shutdown event, just wait for server
                    await server_task

        finally:
            # Cleanup signal handlers
            if self.shutdown_event:
                loop.remove_signal_handler(signal.SIGINT)
                loop.remove_signal_handler(signal.SIGTERM)
            logger.info("Server stopped")


class SlotFillingMCPServer(LiveMCPServer):
    """
    MCP Server exposing slot-filling data manipulation tools.

    The server auto-loads database tables on startup and provides
    tools for filtering, sorting, aggregating, and transforming data.
    """

    def _initialize_toolbox(self) -> None:
        """Initialize slot filling tools."""
        self.slot_filling_tools = SlotFillingTools(
            io_cache=self.config.cache_dir,
            use_io_wrappers=self.config.use_io_wrappers,
            use_pydantic_signatures=self.config.use_pydantic_signatures,
        )

    def _reload_active_data_for_universe(self, universe_id: str) -> None:
        """Reload active_data using slot-filling initialize_active_data tool."""
        _ = universe_id  # Unused but required by abstract method signature
        self.active_data = self.slot_filling_tools.tools[INITIALIZE_ACTIVE_DATA](**self.tool_config)

    def _get_available_tools(self) -> Dict[str, Any]:
        """Return slot-filling tools dictionary."""
        return self.slot_filling_tools.tools

    def _get_tool_specs(self) -> list:
        """Return slot-filling tool specifications."""
        return SLOT_FILLING_TOOLS

    def _on_universe_switch(self, universe_id: str) -> None:
        """No-op for slot filling (no dynamic tools to update)."""
        _ = universe_id  # Unused but required by abstract method signature


class SelectionMCPServer(LiveMCPServer):
    """
    MCP Server exposing selection-based data manipulation tools.

    The server auto-loads database tables on startup and provides:
    - Specialized filter/sort/aggregate tools
    - Dynamically generated getter functions based on the current data schema
    """

    def _initialize_toolbox(self) -> None:
        """Initialize selection tools."""
        self.selection_tools = SelectionTools(
            io_cache=self.config.cache_dir,
            use_io_wrappers=self.config.use_io_wrappers,
            use_pydantic_signatures=self.config.use_pydantic_signatures,
        )
        # Store base tools before getters are added
        self.base_tools = self.selection_tools.base_tools

    def _reload_active_data_for_universe(self, universe_id: str) -> None:
        """
        Reload active_data and regenerate getter functions for new universe.

        This extracts the schema from the loaded data and creates getter
        functions for each column.
        """
        _ = universe_id  # Unused but required by abstract method signature
        # Initialize active data using base tools
        self.active_data = self.base_tools[INITIALIZE_ACTIVE_DATA](**self.tool_config)

        # Extract schema and generate getters
        self._regenerate_getters()

    def _get_available_tools(self) -> Dict[str, Any]:
        """Return selection tools dictionary (includes dynamically generated getters)."""
        # Type assertion: get_toolbox_with_schema always returns a dict
        tools: Dict[str, Any] = self.selection_tools.tools or {}
        return tools

    def _get_tool_specs(self) -> list:
        """Return selection tool specifications."""
        return SELECTION_TOOLS

    def _on_universe_switch(self, universe_id: str) -> None:
        """Regenerate getter functions when universe switches."""
        _ = universe_id  # Unused but required by abstract method signature
        self._regenerate_getters()

    def _extract_schema_from_active_data(self, active_data: dict) -> list[dict]:
        """
        Extract key_names_and_descriptions from active_data.

        Args:
            active_data: The active data dictionary with optional dtype metadata

        Returns:
            List of dicts with 'key_name', 'description', and 'dtype' fields
        """
        key_names_and_descriptions = []
        dtypes = active_data.get(DTYPE_METADATA_KEY, {})

        for key in active_data.keys():
            if key == DTYPE_METADATA_KEY:
                continue

            key_names_and_descriptions.append({
                'key_name': key,
                'description': f"Column {key}",  # Simple description since we don't have table metadata
                'dtype': dtypes.get(key, 'object')
            })

        return key_names_and_descriptions

    def _regenerate_getters(self) -> None:
        """Regenerate getter functions based on current active_data schema."""
        if self.active_data is None:
            raise ValueError("Cannot regenerate getters: active_data is None")

        # Extract schema from active data
        key_names_and_descriptions = self._extract_schema_from_active_data(self.active_data)

        # Use SelectionTools' get_toolbox_with_schema to create/update tools with getters
        self.selection_tools.tools = self.selection_tools.get_toolbox_with_schema(
            key_names_and_descriptions
        )

        logger.info(f"Regenerated {len(key_names_and_descriptions)} getter functions")


class RouterMCPServer(LiveMCPServer):
    """
    MCP Server that routes tool calls to SlotFillingMCPServer or
    SelectionMCPServer on a per-query basis.

    Both tool sets are initialized at startup. When get_data() is called with
    a tool_universe_id, the router reads the 'server_type' field from the
    universe YAML entry (defaulting to 'slot_filling' if absent) and switches
    the active server accordingly. list_tools and call_tool are then routed to
    the newly active server's tool set.
    """

    def _initialize_toolbox(self) -> None:
        """Initialize both slot-filling and selection toolboxes."""
        self.slot_filling_tools = SlotFillingTools(
            io_cache=self.config.cache_dir,
            use_io_wrappers=self.config.use_io_wrappers,
            use_pydantic_signatures=self.config.use_pydantic_signatures,
        )
        self.selection_tools = SelectionTools(
            io_cache=self.config.cache_dir,
            use_io_wrappers=self.config.use_io_wrappers,
            use_pydantic_signatures=self.config.use_pydantic_signatures,
        )
        self._active_server_type = "slot_filling"

    def _reload_active_data_for_universe(self, universe_id: str) -> None:
        """Read server_type from the universe YAML and load active_data."""
        universe_config = self.all_tool_configs.get(universe_id, {})
        self._active_server_type = universe_config.get("server_type", "slot_filling")
        # Data loading is identical for both server types
        self.active_data = self.slot_filling_tools.tools[INITIALIZE_ACTIVE_DATA](
            **self.tool_config
        )

    def _get_available_tools(self) -> Dict[str, Any]:
        """Return the active server's tool set."""
        if self._active_server_type == "selection":
            return self.selection_tools.tools or {}
        return self.slot_filling_tools.tools

    def _get_tool_specs(self) -> list:
        """Return the union of both servers' specs for tool_input_models pre-population."""
        return SLOT_FILLING_TOOLS + SELECTION_TOOLS

    def _on_universe_switch(self, universe_id: str) -> None:
        """Switch the active tool set and update tool_input_models accordingly."""
        _ = universe_id  # Unused but required by abstract method signature
        if self._active_server_type == "selection":
            self._regenerate_getters()
            for name in self.selection_tools.tools:
                self.tool_input_models.setdefault(name, GetterInput)
        else:
            # Remove any dynamic getter entries from a prior selection switch.
            getter_names = [
                name for name, model in self.tool_input_models.items() if model is GetterInput
            ]
            for name in getter_names:
                del self.tool_input_models[name]

    def _extract_schema_from_active_data(self, active_data: dict) -> list[dict]:
        """Extract key_names_and_descriptions from active_data."""
        key_names_and_descriptions = []
        dtypes = active_data.get(DTYPE_METADATA_KEY, {})
        for key in active_data.keys():
            if key == DTYPE_METADATA_KEY:
                continue
            key_names_and_descriptions.append({
                "key_name": key,
                "description": f"Column {key}",
                "dtype": dtypes.get(key, "object"),
            })
        return key_names_and_descriptions

    def _regenerate_getters(self) -> None:
        """Regenerate getter functions based on current active_data schema."""
        if self.active_data is None:
            raise ValueError("Cannot regenerate getters: active_data is None")
        key_names_and_descriptions = self._extract_schema_from_active_data(
            self.active_data
        )
        self.selection_tools.tools = self.selection_tools.get_toolbox_with_schema(
            key_names_and_descriptions
        )
        logger.info(f"Regenerated {len(key_names_and_descriptions)} getter functions")


def create_server(config: MCPServerConfig, shutdown_event: Optional[asyncio.Event] = None) -> LiveMCPServer:
    """
    Factory function to create a configured server instance.

    Args:
        config: Server configuration
        shutdown_event: Optional asyncio.Event for graceful shutdown

    Returns:
        SlotFillingMCPServer, SelectionMCPServer, or RouterMCPServer based on config.server_type
    """
    # Determine server type from config or server name
    server_type = getattr(config, 'server_type', None)

    if server_type is None:
        # Infer from server name if not explicitly set
        if 'selection' in config.server_name.lower():
            server_type = 'selection'
        else:
            server_type = 'router'

    if server_type == 'selection':
        return SelectionMCPServer(config, shutdown_event)
    elif server_type == 'slot_filling':
        return SlotFillingMCPServer(config, shutdown_event)
    elif server_type == 'router':
        return RouterMCPServer(config, shutdown_event)
    else:
        raise ValueError(
            f"Unknown server_type: {server_type}. Must be 'slot_filling', 'selection', or 'router'"
        )

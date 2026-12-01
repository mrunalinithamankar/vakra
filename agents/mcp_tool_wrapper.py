"""Unified MCPToolWrapper for converting MCP tools to LangChain StructuredTool.

This module provides a unified implementation that replaces multiple scattered
MCPToolWrapper implementations across the codebase. It properly preserves MCP
tool schemas by converting JSON Schema to Pydantic models, ensuring LLMs can
see complete tool parameter definitions.
"""

import asyncio
import json
import re
import struct
import sys
import time
from typing import Any, Callable, Dict, List, Optional

from langchain_core.tools import StructuredTool
from mcp import ClientSession
from pydantic import BaseModel, Field, create_model
from environment.m3.python_tools.mcp.bi_plan import BIPlan, PLAN_FCN


MAX_EXPORT_ARTIFACT_BYTES = 96 * 1024 * 1024
LIST_POINTER_BYTES = struct.calcsize("P")
MAX_IN_MEMORY_EXPORT_PAGE_BYTES = 64 * 1024 * 1024


def _artifact_size(value):
    size = sys.getsizeof(value)
    if isinstance(value, list):
        return size + sum(map(_artifact_size, value))
    if isinstance(value, dict):
        return size + sum(_artifact_size(key) + _artifact_size(item) for key, item in value.items())
    return size


class BIPlanningStalled(RuntimeError):
    pass


class BIPlanProgress:
    def __init__(self, limit=6):
        self.limit = limit
        self.plans = set()
        self.outcomes = set()
        self.stagnant = 0
        self.source_fields = None

    def start(self, arguments):
        try:
            request = BIPlan.model_validate(arguments, extra="forbid")
        except ValueError as error:
            raise BIPlanningStalled(f"Invalid typed BI plan ({error.error_count()} schema violations).") from None
        if self.source_fields is not None:
            named = {*request.project, *(predicate.column for predicate in request.filters)}
            if request.rank:
                named.update(filter(None, (request.rank.column, request.rank.entity_key, request.rank.related_date)))
            if request.group:
                named.update(filter(None, (request.group.by, request.group.measure, request.group.compare_column)))
            if request.related:
                named.add(request.related.column)
            if named - self.source_fields:
                raise BIPlanningStalled("Typed BI plan references fields outside the active MCP schema.")
        plan = request.model_dump()
        plan["filters"] = sorted(plan["filters"], key=lambda clause: json.dumps(clause, sort_keys=True))
        signature = json.dumps(plan, sort_keys=True)
        if signature in self.plans:
            raise BIPlanningStalled("Repeated BI plan on the same source and predicates.")
        if len(self.plans) >= self.limit:
            raise BIPlanningStalled(f"BI planning attempt limit reached ({self.limit}).")
        self.plans.add(signature)

    def finish(self, raw):
        try:
            payload = json.loads(raw)
        except (TypeError, ValueError):
            payload = raw
        if isinstance(payload, dict):
            evidence = {key: payload[key] for key in ("project", "values", "preview", "num_records", "value", "error")
                        if key in payload}
            if "list_handle" in payload:
                # Two large lists with the same preview are not necessarily equivalent.
                return
        else:
            evidence = payload
        signature = json.dumps(evidence, sort_keys=True)
        self.stagnant = self.stagnant + 1 if signature in self.outcomes else 0
        self.outcomes.add(signature)
        if self.stagnant >= 2:
            raise BIPlanningStalled("Repeated BI plan outcomes without new execution evidence.")


class BIOperationProgress:
    """Detect equivalent model tool actions, including repeated filter paths."""

    def __init__(self):
        self.paths = {}
        self.exhausted = set()
        self.repeats = set()

    def signature(self, name, arguments):
        handle = arguments.get("data_label")
        if not isinstance(handle, str):
            return None
        semantic = {key: value for key, value in arguments.items() if key != "data_label"}
        root, predicates = self.paths.get(handle, (handle, frozenset()))
        if name == "filter_data" or name.startswith("select_data_"):
            condition = semantic.pop("condition", name.removeprefix("select_data_"))
            semantic["condition"] = condition
            signature = json.dumps(semantic, sort_keys=True)
            return root, predicates | {signature}, "filter"
        return root, predicates, name, json.dumps(semantic, sort_keys=True)

    def start(self, name, arguments):
        signature = self.signature(name, arguments)
        if signature is not None and signature in self.exhausted:
            if signature in self.repeats:
                raise BIPlanningStalled(f"Repeated equivalent {name} operation on the same BI source.")
            # A single retry can legitimately repair an incomplete result.
            self.repeats.add(signature)
        return signature

    def finish(self, signature, raw):
        if signature is None:
            return
        try:
            payload = json.loads(raw)
        except (TypeError, ValueError):
            return
        if isinstance(payload, dict) and "error" in payload:
            return
        self.exhausted.add(signature)
        if len(signature) == 3 and isinstance(payload, dict) and isinstance(payload.get("handle"), str):
            self.paths[payload["handle"]] = signature[:2]


class MCPToolWrapper:
    """Wrapper to convert MCP tools to LangChain StructuredTool objects.

    This class fetches tools from an MCP ClientSession and converts them to
    LangChain StructuredTool instances with proper schema preservation. It
    supports OpenAI name restrictions, profiling/instrumentation, and caching.

    Key Features:
        - Schema Preservation: Converts MCP JSON Schema to Pydantic
          BaseModel
        - OpenAI Compatibility: Optional name sanitization (64 chars,
          alphanumeric)
        - Profiling Support: Optional timing instrumentation with
          callbacks
        - Caching: Cache tool list for performance
        - Async/Sync Support: Both execution modes

    Example:
        >>> wrapper = MCPToolWrapper(session=mcp_session)
        >>> tools = await wrapper.get_tools()
        >>> # Use tools with LangChain agent
        >>> agent = create_react_agent(llm, tools)

        >>> # With OpenAI restrictions
        >>> wrapper = MCPToolWrapper(
        ...     session=mcp_session,
        ...     use_openai_restrictions=True
        ... )

        >>> # With profiling
        >>> def profile_callback(data):
        ...     print(f"Tool {data['tool_name']} took {data['duration_s']:.3f}s")
        >>> wrapper = MCPToolWrapper(
        ...     session=mcp_session,
        ...     enable_profiling=True,
        ...     profile_callback=profile_callback
        ... )
    """

    def __init__(
        self,
        session: ClientSession,
        use_openai_restrictions: bool = False,
        enable_profiling: bool = False,
        profile_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
        current_query_index: Optional[int] = None,
        cache_tools: bool = True,
        capability_id: Optional[int] = None,
        domain: Optional[str] = None,
    ):
        """Initialize MCPToolWrapper.

        Args:
            session: MCP ClientSession for calling tools
            use_openai_restrictions: Apply OpenAI name restrictions
                (64 chars, alphanumeric)
            enable_profiling: Enable timing instrumentation
            profile_callback: Callback function for profiling data with
                signature:
                f(data: Dict[str, Any]) where data contains:
                    - tool_name: str
                    - duration_s: float
                    - query_index: Optional[int]
            current_query_index: Query index for profiling context
            cache_tools: Cache tool list to avoid repeated fetches
            capability_id: Unused; kept for backwards compatibility.
            domain: Unused; kept for backwards compatibility.
        """
        self.session = session
        self.use_openai_restrictions = use_openai_restrictions
        self.enable_profiling = enable_profiling
        self.profile_callback = profile_callback
        self.current_query_index = current_query_index
        self.cache_tools = cache_tools
        self.capability_id = capability_id
        self.domain = domain
        self._tools_cache: Optional[List[StructuredTool]] = None
        self.diagnostic_callback = None
        self.plan_progress = None
        self.operation_progress = None

    async def get_tools(self) -> List[StructuredTool]:
        """Fetch tools from MCP server and convert to LangChain tools.

        Returns:
            List of StructuredTool instances with proper args_schema set
        """
        if self.cache_tools and self._tools_cache is not None:
            return self._tools_cache

        response = await self.session.list_tools()
        tools = [self._create_langchain_tool(t) for t in response.tools]

        if self.cache_tools:
            self._tools_cache = tools

        return tools

    def _create_langchain_tool(self, mcp_tool) -> StructuredTool:
        """Convert single MCP tool to LangChain StructuredTool.

        Args:
            mcp_tool: MCP Tool object with name, description, inputSchema

        Returns:
            StructuredTool with proper args_schema for LLM visibility
        """
        # 1. Convert schema (CRITICAL: This ensures LLM can see parameters)
        args_schema = None
        if hasattr(mcp_tool, 'inputSchema') and mcp_tool.inputSchema:
            input_schema = mcp_tool.inputSchema
            if mcp_tool.name == "export_list":
                # Pagination is managed by the client; the model submits one export call.
                input_schema = {
                    **input_schema,
                    "properties": {"list_handle": input_schema["properties"]["list_handle"]},
                }
            args_schema = input_schema if mcp_tool.name == "execute_bi_plan" else (
                self._convert_json_schema_to_pydantic(mcp_tool.name, input_schema)
            )

        # 2. Sanitize name if needed
        tool_name = mcp_tool.name
        if self.use_openai_restrictions:
            tool_name = self._sanitize_tool_name_for_openai(tool_name)

        # 3. Create tool functions
        async_func = self._create_tool_function_async(mcp_tool)
        sync_func = self._create_tool_function_sync(async_func)

        # 4. Create StructuredTool
        return StructuredTool(
            name=tool_name,
            description=mcp_tool.description or f"Tool: {mcp_tool.name}",
            func=sync_func,
            coroutine=async_func,
            args_schema=args_schema,  # CRITICAL: Preserves schema for LLM!
            response_format="content_and_artifact" if mcp_tool.name == "export_list" else "content",
        )

    def _convert_json_schema_to_pydantic(
        self,
        tool_name: str,
        input_schema: dict
    ) -> Optional[type[BaseModel]]:
        """Convert MCP tool's JSON Schema to Pydantic BaseModel.

        Handles:
        - Basic types: string, integer, number, boolean, array, object
        - Union types (anyOf)
        - Enum constraints
        - Required vs optional fields
        - Field descriptions
        - Default values

        Args:
            tool_name: Name of the tool (used for model class name)
            input_schema: JSON Schema dict from mcp_tool.inputSchema

        Returns:
            Dynamically created Pydantic BaseModel class or None if
            schema is empty
        """
        if not isinstance(input_schema, dict) or "properties" not in input_schema:
            return None

        properties = input_schema.get("properties", {})
        required = input_schema.get("required", [])
        fields = {}

        for prop_name, prop_info in properties.items():
            # Map JSON Schema type to Python type
            python_type = self._map_json_type_to_python(prop_info)

            # Extract metadata
            description = prop_info.get("description", "")
            default = prop_info.get("default", ...)

            # Add enum values to description if present
            enum_values = prop_info.get("enum")
            if enum_values:
                enum_str = ", ".join(map(str, enum_values))
                description = (
                    f"{description} Allowed values: {enum_str}".strip()
                )

            # Create field (required vs optional)
            if prop_name in required and default == ...:
                # Required field
                fields[prop_name] = (
                    python_type, Field(..., description=description)
                )
            else:
                # Optional field
                fields[prop_name] = (
                    Optional[python_type],
                    Field(default=default, description=description)
                )

        if not fields:
            return None

        # Create dynamic Pydantic model
        model_name = f"{tool_name}Input"
        return create_model(model_name, **fields)

    def _map_json_type_to_python(self, prop_info: dict) -> type:
        """Map JSON Schema type to Python type.

        Args:
            prop_info: Property info dict from JSON Schema

        Returns:
            Python type for Pydantic field
        """
        # Handle anyOf (union types)
        if "anyOf" in prop_info:
            return Any

        # Handle enum (string with constraints)
        if "enum" in prop_info:
            return str

        # Handle standard types
        if "type" in prop_info:
            json_type = prop_info["type"]

            # Handle multiple types (e.g., ["string", "null"])
            if isinstance(json_type, list):
                return Any

            # Standard type mapping
            type_map = {
                "string": str,
                "integer": int,
                "number": float,
                "boolean": bool,
                "array": list,
                "object": dict,
            }
            return type_map.get(json_type, Any)

        # Default to Any for unknown types
        return Any

    def _sanitize_tool_name_for_openai(self, name: str) -> str:
        """Sanitize tool name for OpenAI API restrictions.

        OpenAI requires:
        - Max 64 characters
        - Only alphanumeric, underscore, hyphen

        Strategy:
        1. Replace invalid chars with underscore
        2. If > 64 chars, try removing common prefixes/infixes
        3. If still > 64 chars, truncate

        Args:
            name: Original tool name

        Returns:
            Sanitized tool name compatible with OpenAI
        """
        # Replace invalid characters
        sanitized = re.sub(r'[^a-zA-Z0-9_-]', '_', name)

        # If too long, try shortening
        if len(sanitized) > 64:
            # Remove common patterns
            sanitized = (
                sanitized
                .replace("get_", "")
                .replace("_by_", "_")
                .replace("_with_", "_")
            )

        # Final truncation if still too long
        if len(sanitized) > 64:
            sanitized = sanitized[:64]

        return sanitized

    def _create_tool_function_async(self, mcp_tool) -> Callable:
        """Create async function that calls MCP tool with optional profiling.

        Args:
            mcp_tool: MCP Tool object

        Returns:
            Async callable that executes the tool
        """
        async def tool_func(**kwargs):
            # Start profiling timer if enabled
            if self.enable_profiling:
                t0 = time.perf_counter()

            # Call MCP tool
            if mcp_tool.name == "export_list":
                return await self._export_list(kwargs["list_handle"])
            result = await self._call_mcp(mcp_tool.name, kwargs)

            # Handle profiling
            if self.enable_profiling:
                duration = time.perf_counter() - t0

                # Call profiling callback if provided
                if self.profile_callback:
                    self.profile_callback({
                        "tool_name": mcp_tool.name,
                        "duration_s": duration,
                        "query_index": self.current_query_index,
                    })

                # Print profiling info
                print(f"  [tool] {mcp_tool.name} -> {duration:.3f}s")

            # Extract result text
            if result.content:
                return result.content[0].text
            return "No result"

        return tool_func

    async def _call_mcp(self, name, arguments):
        diagnostic = self.diagnostic_callback
        if diagnostic is None:
            if self.plan_progress is None and self.operation_progress is None:
                return await self.session.call_tool(name, arguments)
            def diagnostic(event):
                pass
        start = time.perf_counter()
        call_id = time.monotonic_ns()
        diagnostic({"phase": "start", "channel": "mcp", "call_id": call_id,
                    "tool": name, "arguments": arguments})
        status, preview = "cancelled", None
        try:
            progress = self.plan_progress if name == PLAN_FCN else None
            if progress is not None:
                progress.start(arguments)
            semantic = self.operation_progress
            signature = semantic.start(name, arguments) if semantic is not None else None
            result = await self.session.call_tool(name, arguments)
            status = "error" if getattr(result, "isError", False) else "completed"
            if result.content:
                preview = (getattr(result.content[0], "text", "") or "")[:1200]
                if preview.startswith(("Input validation error:", '{"error":')):
                    status = "rejected"
                if progress is not None:
                    progress.finish(result.content[0].text)
                if semantic is not None and status == "completed":
                    semantic.finish(signature, result.content[0].text)
            return result
        except BIPlanningStalled as error:
            status, preview = "blocked", str(error)
            raise
        except Exception as error:
            status, preview = "error", str(error)[:1200]
            raise
        finally:
            diagnostic({"phase": "finish", "channel": "mcp", "call_id": call_id,
                        "tool": name, "status": status, "result_preview": preview,
                        "duration_s": time.perf_counter() - start})

    async def _export_list(self, handle: str):
        values = []
        total = None
        encoded_bytes = 0
        artifact_bytes = 0
        while total is None or len(values) < total:
            offset = len(values)
            result = await self._call_mcp("export_list", {"list_handle": handle, "offset": offset})
            if result.isError or not result.content:
                return "List export failed while reading the stored result.", None
            try:
                raw = result.content[0].text
                encoded_bytes += len(raw.encode())
                if encoded_bytes > MAX_IN_MEMORY_EXPORT_PAGE_BYTES:
                    return "List export exceeds the in-memory byte limit.", None
                page = json.loads(raw)
            except (AttributeError, TypeError, json.JSONDecodeError):
                return "List export failed: invalid page.", None
            if isinstance(page, list) and offset == 0:
                # Compatibility with MCP servers that return a single array.
                if _artifact_size(page) > MAX_EXPORT_ARTIFACT_BYTES:
                    return "List export exceeds the artifact memory limit.", None
                return f"Exported {len(page)} values as the final answer.", page
            if not isinstance(page, dict):
                return "List export failed: invalid page.", None
            count, chunk = page.get("num_records"), page.get("values")
            if (
                page.get("list_handle") != handle or page.get("offset") != offset
                or type(count) is not int or count < 0
                or (total is not None and count != total)
                or not isinstance(chunk, list) or offset + len(chunk) > count
                or (not chunk and offset < count)
            ):
                return "List export failed: inconsistent result count or page offset.", None
            # Reject impossible totals before accumulating pages and account
            # for the actual Python representation as each page arrives.
            if count * LIST_POINTER_BYTES > MAX_EXPORT_ARTIFACT_BYTES:
                return "List export exceeds the artifact memory limit.", None
            artifact_bytes += _artifact_size(chunk)
            if artifact_bytes > MAX_EXPORT_ARTIFACT_BYTES:
                return "List export exceeds the artifact memory limit.", None
            total = count
            values.extend(chunk)
        return f"Exported {len(values)} values as the final answer.", values

    def _create_tool_function_sync(self, async_func: Callable) -> Callable:
        """Create sync wrapper for async tool function.

        Args:
            async_func: Async function to wrap

        Returns:
            Sync callable that uses asyncio.run()
        """
        def sync_wrapper(**kwargs):
            return asyncio.run(async_func(**kwargs))

        return sync_wrapper

"""Schema-bound task contracts executed using the active Capability 1 MCP tools."""

import json
import math
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError


class TaskPredicate(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    field: str
    operator: Literal["equal_to", "not_equal_to", "greater_than", "less_than",
                      "greater_than_equal_to", "less_than_equal_to", "prefix", "suffix"]
    value: str


class TaskOrder(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    field: str
    direction: Literal["asc", "desc"]
    limit: int = Field(ge=1, le=50)
    include_ties: bool = False


class BITaskContract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    entity: str | None = None
    metric: str | None = None
    grain: Literal["row", "entity", "group"] = "row"
    predicates: tuple[TaskPredicate, ...] = ()
    aggregation: Literal["count", "min", "max", "mean", "sum"] | None = None
    order: TaskOrder | None = None
    output_fields: tuple[str, ...] = Field(min_length=1, max_length=2)
    shape: Literal["scalar", "list", "rows"]
    distinct: bool = False
    complete: Literal[True] = True


class BIContractError(ValueError):
    """The observed evidence cannot satisfy the contract."""


def _field_token(text):
    return " ".join(re.findall(r"[a-z]+|[0-9]+", re.sub(r"([a-z])([A-Z])", r"\1 \2", text).lower()))


def _bind_field(phrase, columns):
    token = _field_token(phrase)
    matches = [name for name in columns if _field_token(name) == token]
    return matches[0] if len(matches) == 1 else None


def _bind_rank_field(phrase, columns):
    token = _field_token(phrase).replace("average ", "avg ")
    exact = _bind_field(phrase, columns)
    if exact:
        return exact
    matches = [column for column in columns
               if (" " + _field_token(column).replace("average ", "avg ")).endswith(" " + token)]
    return matches[0] if len(matches) == 1 else None


def _scalar_rank_task(question, columns):
    metric = r"(highest|largest|lowest|smallest) ([^?.]+)"
    patterns = (
        (rf"which [\w -]+? has the {metric}\? (?:please )?(?:give|provide|return) its ([\w _-]+)", (1, 2, 3)),
        (rf"(?:among all the [\w -]+?, )?what is the ([\w _-]+?) of the one with the {metric}", (2, 3, 1)),
    )
    for pattern, groups in patterns:
        match = re.fullmatch(pattern, question, re.I)
        if not match:
            continue
        direction, measure, output = (match[index] for index in groups)
        field = _bind_rank_field(measure, columns)
        key = _bind_rank_field(output, columns)
        if field and key is None:
            # A preverified row scope can contain multiple joined IDs with the
            # same label. Prefer the identifier in the ranked metric's role.
            suffix = _field_token(measure).replace("average ", "avg ")
            namespace = _field_token(field).replace("average ", "avg ").removesuffix(suffix).strip()
            if namespace:
                key = _bind_field(f"{namespace} {output}", columns)
        if key and field and key != field:
            return BITaskContract(
                entity=key, metric=field, output_fields=(key,), shape="scalar",
                order=TaskOrder(field=field, direction="asc" if direction.lower() in ("lowest", "smallest") else "desc",
                                limit=1),
            )
    return None


def _conjunctions(clause):
    quoted = re.split(r"""("[^"]*"|'[^']*')""", clause)
    parts = [""]
    for index, segment in enumerate(quoted):
        pieces = [segment] if index % 2 else re.split(r"\s+and\s+", segment, flags=re.I)
        parts[-1] += pieces[0]
        parts.extend(pieces[1:])
    return parts


def _affix_task(question, columns):
    """Recognize an explicit, single literal affix test and its output role."""
    predicate = r"(?:an? |the )?([\w ]+?) (?:that )?(starts? with|starting with|ends? with|ending with) "
    literal = r"(?:the )?(?:letter |number |digit )?([\w-]+)"
    count = re.fullmatch(r"how many ([\w-]+) (?:have|with) " + predicate + literal, question, re.I)
    projection = re.fullmatch(
        r"(?:list|show|return) (?:the )?([\w ]+?) of (?:the )?[\w-]+ (?:that have|with) "
        + predicate + literal, question, re.I,
    )
    match = count or projection
    if not match:
        return None
    field = _bind_field(match[2], columns)
    value = match[4]
    if field is None or "_" in value:
        return None
    if count:
        if _field_token(field).split()[-1:] not in (["code"], ["id"], ["identifier"]):
            return None
        output = field
    else:
        output = _bind_field(match[1], columns)
        if output is None:
            return None
    condition = TaskPredicate(field=field, value=value,
                              operator="prefix" if match[3].lower().startswith("start") else "suffix")
    return BITaskContract(entity=field, grain="entity" if count else "row", predicates=(condition,),
                          aggregation="count" if count else None, output_fields=(output,),
                          shape="scalar" if count else "list", distinct=bool(count))


def _named_attribute_task(question, columns):
    """Recognize an explicit attribute of a single named row."""
    match = re.fullmatch(r"""what(?: is|'s) the ([\w -]+?) of ("[^"]+"|'[^']+'|[\w-]+)""", question, re.I)
    if not match:
        return None
    name = _bind_field("name", columns)
    field = _bind_field(match[1], columns)
    token = _field_token(match[1])
    if field is None and len(token) >= 8 and " " not in token:
        # Only repair one extra character in an otherwise explicit label.
        # Two plausible storage fields leave the task unresolved.
        spellings = {token[:i] + token[i + 1:] for i in range(len(token))}
        matches = [column for column in columns if _field_token(column) in spellings]
        if len(matches) == 1:
            field = matches[0]
    if not name or not field or field == name:
        return None
    literal = match[2].strip("'\"")
    return BITaskContract(entity=name, predicates=(TaskPredicate(field=name, operator="equal_to", value=literal),),
                          output_fields=(field,), shape="scalar")


def infer_task_contract(question, columns, *, verified_rank_scope=False):
    """Bind fully explicit field names and decline partial or ambiguous interpretations."""
    question = question.strip().rstrip("?.")
    if verified_rank_scope and (scalar_rank := _scalar_rank_task(question, columns)):
        return scalar_rank
    if affix := _affix_task(question, columns):
        return affix
    if attribute := _named_attribute_task(question, columns):
        return attribute
    request, separator, clause = question.partition(" where ")
    if not separator:
        pieces = re.split(r"\s+where\s+", request, maxsplit=1, flags=re.I)
        request, clause = (pieces[0], pieces[1]) if len(pieces) == 2 else (request, "")
    predicates = []
    for part in _conjunctions(clause) if clause else ():
        match = re.fullmatch(
            r"""(.+?)\s+(starts with|ends with|is not|is|equals|>=|<=|>|<|=)\s+("[^"]*"|'[^']*'|[-+]?[0-9]+(?:\.[0-9]+)?)""",
            part, re.I,
        )
        if not match or not (field := _bind_field(match[1], columns)):
            return None
        operators = {"starts with": "prefix", "ends with": "suffix", "is not": "not_equal_to",
                     "is": "equal_to", "equals": "equal_to", "=": "equal_to",
                     ">=": "greater_than_equal_to", "<=": "less_than_equal_to",
                     ">": "greater_than", "<": "less_than"}
        operator = operators[match[2].lower()]
        literal = match[3]
        value = literal[1:-1] if literal[0] in "'\"" else literal
        if operator in ("prefix", "suffix") and (not value or re.search(r"[^\w -]|_", value)):
            return None
        if operator in ("greater_than", "less_than", "greater_than_equal_to", "less_than_equal_to"):
            if not re.fullmatch(r"[-+]?[0-9]+(?:\.[0-9]+)?", value):
                return None  # Calendar comparisons remain with the date-aware execution path.
        predicates.append(TaskPredicate(field=field, operator=operator, value=value))

    grouped = re.fullmatch(r"(?:list|show|return) top ([1-9][0-9]*) (.+?) by (?:row )?count", request, re.I)
    count = re.fullmatch(r"(?:count (?:the )?|how many )(distinct |unique )?(.+?)(?: are there)?", request, re.I)
    aggregate = re.fullmatch(r"(?:what is the )?(minimum|maximum|average|mean|sum)(?: of)? (.+)", request, re.I)
    order = re.fullmatch(r"(?:list|show|return) top ([1-9][0-9]*) (.+?) by (.+)", request, re.I)
    listing = re.fullmatch(r"(?:list|show|return|give me) (?:all )?(distinct |unique )?(.+)", request, re.I)
    try:
        if grouped and (field := _bind_field(grouped[2], columns)):
            return BITaskContract(entity=field, grain="group", predicates=tuple(predicates), aggregation="count",
                                  output_fields=(field,), shape="list",
                                  order=TaskOrder(field=field, direction="desc", limit=int(grouped[1])))
        if count and (field := _bind_field(count[2], columns)):
            return BITaskContract(entity=field, grain="entity" if count[1] else "row", predicates=tuple(predicates),
                                  aggregation="count", output_fields=(field,), shape="scalar", distinct=bool(count[1]))
        if aggregate and (field := _bind_field(aggregate[2], columns)):
            aggregation = {"minimum": "min", "maximum": "max", "average": "mean"}.get(
                aggregate[1].lower(), aggregate[1].lower()
            )
            return BITaskContract(metric=field, predicates=tuple(predicates), aggregation=aggregation,
                                  output_fields=(field,), shape="scalar")
        if order and (field := _bind_field(order[2], columns)) and (metric := _bind_field(order[3], columns)):
            return BITaskContract(entity=field, metric=metric, predicates=tuple(predicates), output_fields=(field,),
                                  shape="list", order=TaskOrder(field=metric, direction="desc", limit=int(order[1])))
        if listing and re.search(r"\s+and\s+", listing[2], re.I) and not listing[1]:
            pieces = re.split(r"\s+and\s+", listing[2], flags=re.I)
            bound = tuple(_bind_field(piece, columns) for piece in pieces)
            if len(bound) == 2 and all(bound) and len(set(bound)) == 2:
                return BITaskContract(predicates=tuple(predicates), output_fields=bound, shape="rows")
        if listing and (field := _bind_field(listing[2], columns)):
            return BITaskContract(entity=field, predicates=tuple(predicates), output_fields=(field,),
                                  shape="list", distinct=bool(listing[1]), grain="entity" if listing[1] else "row")
    except ValidationError:
        return None
    return None


class BITaskExecutor:
    def __init__(self, data, tools):
        self.data = data
        self.tools = {tool.name: tool for tool in tools}
        self.slot = "filter_data" in self.tools
        self.calls = []

    async def call(self, name, **args):
        tool = self.tools[name]
        raw = await tool.ainvoke(args)
        self.calls.append({"tool_name": name, "arguments": args, "result": raw})
        try:
            value = json.loads(raw)
        except (TypeError, ValueError):
            raise BIContractError(f"{name} returned an invalid result") from None
        if isinstance(value, dict) and "error" in value:
            raise BIContractError(f"{name} rejected the operation")
        return value

    @staticmethod
    def row_count(payload, parent=None, exact=None):
        if not isinstance(payload, dict) or not isinstance(payload.get("handle"), str):
            raise BIContractError("Missing BI table handle")
        count = payload.get("num_records")
        if type(count) is not int or count < 0 or (parent is not None and count > parent):
            raise BIContractError("Invalid BI result cardinality")
        if exact is not None and count != exact:
            raise BIContractError("BI result did not preserve row cardinality")
        return count

    async def get_values(self, result, count, export):
        if isinstance(result, dict) and "list_handle" in result:
            if result.get("num_records") != count:
                raise BIContractError("Projection returned an incorrect result count")
            result = await export(result)
        if not isinstance(result, list) or len(result) != count:
            raise BIContractError("Projection is incomplete")
        return result

    async def execute(self, task, export):
        # The joined universe is established by get_data. Every subsequent tool
        # takes that handle or a descendant produced in this execution.
        fields = {column["name"]: column for column in self.data.get("key_details", [])}
        required_fields = set(task.output_fields) | {p.field for p in task.predicates}
        required_fields.update(filter(None, (task.entity, task.metric, task.order.field if task.order else None)))
        grouped_count = task.grain == "group"
        scalar_rank = task.shape == "scalar" and task.order is not None
        paired = task.shape == "rows" and len(task.output_fields) == 2
        scalar_attribute = task.shape == "scalar" and not task.order and not task.aggregation
        if (not required_fields <= fields.keys() or (len(task.output_fields) != 1 and not paired)
                or (paired and (task.order or task.aggregation or task.distinct))
                or (scalar_attribute and not task.predicates)
                or (grouped_count and (task.aggregation != "count" or not task.order or task.shape != "list"))
                or (task.order and not grouped_count and (task.order.include_ties or task.distinct or task.aggregation))
                or (task.distinct and task.aggregation not in (None, "count"))
                or (scalar_rank and (not self.slot or task.order.limit != 1))
                or (task.aggregation and not grouped_count and task.shape != "scalar")):
            return None
        key = task.output_fields[0]
        operations = []
        for predicate in task.predicates:
            condition, value = predicate.operator, predicate.value
            if condition in ("prefix", "suffix"):
                if fields[predicate.field].get("dtype") not in ("object", "str", "string"):
                    return None
                if not value or re.search(r"[^\w -]|_", value):
                    return None
                value = value + "%" if condition == "prefix" else "%" + value
                condition = "like"
            name = "filter_data" if self.slot else f"select_data_{condition}"
            kwargs = {"condition": condition} if self.slot else {}
            operations.append((name, {"key_name": predicate.field, "value": value, **kwargs}))

        count = self.row_count(self.data)
        order = None if grouped_count else task.order
        aggregate = None if grouped_count else task.aggregation
        if order:
            dtype = fields[order.field].get("dtype", "").casefold()
            if not dtype.startswith(("int", "uint", "float", "double")):
                return None
            name = "sort_data" if self.slot else f"sort_data_{'ascending' if order.direction == 'asc' else 'descending'}"
            kwargs = {"ascending": order.direction == "asc"} if self.slot else {}
            operations.append((name, {"key_name": order.field, **kwargs}))
        action = ("aggregate_data" if self.slot else f"compute_data_{aggregate}") if aggregate else (
            "retrieve_data" if self.slot else f"get_{key}s"
        )
        required = {name for name, _ in operations} | {action}
        if not self.slot and not aggregate:
            if order:
                required.add("truncate")
            if task.distinct:
                required.add("select_unique_values")
        if paired and not self.slot:
            required.update(f"get_{field}s" for field in task.output_fields)
        if not required <= self.tools.keys():
            return None
        handle = self.data["handle"]
        for name, arguments in operations:
            filtered = await self.call(name, data_label=handle, **arguments)
            count = self.row_count(filtered, parent=count, exact=count if name.startswith("sort_data") else None)
            if filtered["handle"] == handle:
                raise BIContractError("Operation did not produce an independent descendant handle")
            handle = filtered["handle"]

        if grouped_count and count > 10_000:
            return None  # Client-side grouping is bounded to a complete, small projection.
        if aggregate:
            kwargs = {"aggregation_operation": task.aggregation} if self.slot else {}
            value = await self.call(action, data_label=handle, key_name=key, distinct=task.distinct, **kwargs)
            if type(value) not in (int, float) or not math.isfinite(value):
                raise BIContractError("Expected a finite numeric result")
            if task.aggregation == "count" and (type(value) is not int or not 0 <= value <= count
                                                 or (not task.distinct and value != count)):
                raise BIContractError("Count disagrees with the established row cardinality")
            return json.dumps(value)

        if scalar_rank:
            metric = order.field
            projected = await self.call(action, data_label=handle, key_name=[key, metric],
                                        distinct=False, limit=2, include_all_values=True)
            expected = min(count, 2)
            self.row_count(projected, exact=expected)
            columns = projected.get("values", {})
            if (not isinstance(columns, dict) or set(columns) != {key, metric}
                    or any(not isinstance(column, list) or len(column) != expected for column in columns.values())):
                raise BIContractError("Ranked projection did not preserve both requested fields")
            if not expected or columns[metric][0] is None:
                raise BIContractError("No populated row for this ranking")
            if expected == 2 and columns[metric][0] == columns[metric][1]:
                raise BIContractError("Ranked entity is ambiguous at the cutoff")
            value = columns[key][0]
            return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, allow_nan=False)

        if scalar_attribute and count != 1:
            raise BIContractError("Named attribute did not resolve to one row")
        if paired and count > 10_000:
            return None
        if paired:
            return await self.project_pairs(task.output_fields, handle, count, export)
        expected = min(count, order.limit) if order else count
        if self.slot:
            projected = await self.call(action, data_label=handle, key_name=[key] if not task.distinct else key,
                                        distinct=task.distinct, limit=order.limit if order else -1, include_all_values=True)
            result_count = self.row_count(projected, parent=expected, exact=None if task.distinct else expected)
            columns = projected.get("values", {key: []} if result_count == 0 else {})
            if not isinstance(columns, dict) or set(columns) != {key}:
                raise BIContractError("Slot Filling did not return a complete projection")
            values = await self.get_values(columns[key], result_count, export)
        else:
            projected = await self.call(action, data_label=handle)
            size = projected.get("num_records") if isinstance(projected, dict) else (
                len(projected) if isinstance(projected, list) else None
            )
            if size != count:
                raise BIContractError("Getter cardinality disagrees with the source handle")
            if order or task.distinct:
                argument = projected["list_handle"] if isinstance(projected, dict) else projected
                projected = await (self.call("truncate", truncate_array=argument, n=order.limit) if order
                                   else self.call("select_unique_values", unique_array=argument))
            if task.distinct:
                expected = projected.get("num_records") if isinstance(projected, dict) else (
                    len(projected) if isinstance(projected, list) else None
                )
                if type(expected) is not int or not int(count > 0) <= expected <= count:
                    raise BIContractError("Distinct cardinality is inconsistent")
            values = await self.get_values(projected, expected, export)
        if task.distinct and len({json.dumps(value, ensure_ascii=False, sort_keys=True) for value in values}) != len(values):
            raise BIContractError("Distinct projection contains duplicates")
        if grouped_count:
            groups = {}
            for value in values:
                if value is not None:
                    identity = json.dumps(value, ensure_ascii=False, sort_keys=True)
                    original, frequency = groups.get(identity, (value, 0))
                    groups[identity] = original, frequency + 1
            descending = task.order.direction == "desc"
            ranked = sorted(groups.values(), key=lambda item: item[1], reverse=descending)
            selected = ranked[:task.order.limit]
            if task.order.include_ties and selected:
                selected.extend(item for item in ranked[task.order.limit:] if item[1] == selected[-1][1])
            elif selected and ranked[task.order.limit:task.order.limit + 1]:
                if ranked[task.order.limit][1] == selected[-1][1]:
                    raise BIContractError("Grouped ranking is ambiguous at the cutoff")
            values = [value for value, _ in selected]
        if scalar_attribute:
            value = values[0]
            return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, allow_nan=False)
        return json.dumps(values, ensure_ascii=False, allow_nan=False)

    async def project_pairs(self, fields, handle, count, export):
        if self.slot:
            projected = await self.call("retrieve_data", data_label=handle, key_name=list(fields), include_all_values=True)
            self.row_count(projected, exact=count)
            columns = projected.get("values", dict.fromkeys(fields, []) if count == 0 else {})
            if not isinstance(columns, dict) or set(columns) != set(fields):
                raise BIContractError("Paired projection did not preserve requested fields")
            values = [await self.get_values(columns[field], count, export) for field in fields]
        else:
            values = [await self.get_values(await self.call(f"get_{field}s", data_label=handle), count, export)
                      for field in fields]
        return json.dumps(list(zip(*values, strict=True)), ensure_ascii=False, allow_nan=False)

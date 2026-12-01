"""Schema-checked BI operations over one source handle."""

from collections import Counter, defaultdict
from contextlib import closing
from datetime import date, datetime
import math
from pathlib import Path
import re
import sqlite3
from typing import Literal

from pydantic import BaseModel, Field

from ..tools.sql_query_components import make_safe
from ..tools.sql_tools import JoinedColumn


PLAN_FCN = "execute_bi_plan"
ORDERED_PREDICATES = {"lt", "lte", "gt", "gte"}

# Relationships documented by the local BI schema but absent from SQLite's FK declarations.
DECLARED_RELATIONSHIPS = {
    "soccer_2016": {
        ("Season", "Man_of_the_Series"): ("Player", "Player_Id"),
        ("Season", "Orange_Cap"): ("Player", "Player_Id"),
        ("Season", "Purple_Cap"): ("Player", "Player_Id"),
    },
}


class Predicate(BaseModel):
    column: str = Field(description="Exact source column name.")
    operator: Literal["eq", "ne", "lt", "lte", "gt", "gte", "contains", "prefix", "category", "timestamp_eq"] = "eq"
    value: str | int | float | bool | None
    label_column: str | None = Field(default=None, description="Lookup label column if multiple are available.")
    chronological: bool = False


class Ranking(BaseModel):
    column: str
    direction: Literal["asc", "desc"]
    limit: int = Field(ge=1)
    chronological: bool = False
    include_ties: bool = False
    entity_key: str | None = Field(default=None, description="Unique entity ID for entity ranking.")
    related_date: str | None = Field(default=None, description="Choose the earliest dated related row for each selected ID.")


class Grouping(BaseModel):
    by: str
    operation: Literal["count", "count_distinct", "sum", "mean"] = "count"
    measure: str | None = None
    reduce: Literal["rows", "mean", "count_equals", "difference"] = "rows"
    expected: int | float | None = None
    include_zero: bool = Field(
        default=False, description="Use the declared foreign-key population, or all groups in the source, including zeros."
    )
    compare_column: str | None = None
    compare_labels: list[str] = Field(default_factory=list, max_length=2)
    absolute_difference: bool = True


class RelatedEntity(BaseModel):
    column: str = Field(description="Source relationship column containing the requested entity ID.")
    project: list[str] = Field(min_length=1, max_length=20, description="Physical target columns to retrieve.")
    follow: str | None = Field(default=None, description="Optional declared foreign key on the related table.")


class BIPlan(BaseModel):
    data_label: str
    filters: list[Predicate] = Field(default_factory=list, max_length=20)
    project: list[str] = Field(default_factory=list, max_length=20)
    rank: Ranking | None = None
    group: Grouping | None = None
    related: RelatedEntity | None = None


def _identifier(name):
    return '"' + name.replace('"', '""') + '"'


def _timestamp_literals(value):
    """Represent one local wall-clock second in supported storage formats."""
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}", value):
        raise ValueError("Exact timestamps require YYYY-MM-DDTHH:MM:SS.")
    stamp = datetime.fromisoformat(value)
    time = stamp.time().isoformat()
    year, month, day = stamp.year, stamp.month, stamp.day
    dates = (
        f"{year:04d}-{month:02d}-{day:02d}",
        f"{year:04d}/{month:02d}/{day:02d}",
        f"{month:02d}/{day:02d}/{year:04d}",
        f"{month}/{day}/{year:04d}",
    )
    return tuple(dict.fromkeys([f"{day_text} {time}" for day_text in dates] + [value]))


class DeferredSelectionJoin:
    """A schema-bound two-table inner join for bounded exact BI lookups."""

    max_rows = 10000

    def __init__(self, database_path, aliases, conditions):
        if len(aliases) != 2 or len(conditions) != 1:
            raise ValueError("Deferred BI selection requires one two-table inner join.")
        left, right, kind = conditions[0]
        left_alias, left_key = left.split(".", 1)
        right_alias, right_key = right.split(".", 1)
        if kind.upper() not in {"", "INNER"} or {left_alias, right_alias} != aliases.keys():
            raise ValueError("Deferred BI selection requires one two-table inner join.")
        self.database_uri = Path(database_path).resolve().as_uri() + "?mode=ro"
        self.columns = {}
        self.schema = []
        raw_columns = {}
        with closing(sqlite3.connect(self.database_uri, uri=True)) as db:
            for alias, config in aliases.items():
                table = config["original_table_name"]
                prefix = config["modified_table_name"]
                for raw, dtype in db.execute("SELECT name, type FROM pragma_table_info(?)", (table,)):
                    key = f"{prefix}_{make_safe(raw)}"
                    qualified = f"{_identifier(alias)}.{_identifier(raw)}"
                    if key in self.columns:
                        raise ValueError(f"Ambiguous deferred BI column {key}.")
                    self.columns[key] = qualified
                    raw_columns[alias, raw.casefold()] = qualified
                    self.schema.append({"name": key, "dtype": dtype, "first_3_values": []})
        left_column = raw_columns.get((left_alias, left_key.casefold()))
        right_column = raw_columns.get((right_alias, right_key.casefold()))
        if left_column is None or right_column is None:
            raise ValueError("Deferred BI join keys are absent from the source schema.")
        tables = [f'{_identifier(config["original_table_name"])} AS {_identifier(alias)}'
                  for alias, config in aliases.items()]
        self.source = f"{tables[0]} INNER JOIN {tables[1]} ON {left_column} = {right_column}"

    def execute(self, request):
        if (request.rank or request.group or request.related or not request.project or not request.filters
                or not set(request.project) <= self.columns.keys()):
            raise ValueError("Deferred BI selection requires a filtered projection on the source schema.")
        where, parameters = [], []
        for predicate in request.filters:
            column = self.columns.get(predicate.column)
            if column is None or predicate.chronological or predicate.label_column is not None:
                raise ValueError("Unsupported deferred BI predicate.")
            if predicate.operator == "timestamp_eq":
                values = _timestamp_literals(predicate.value)
                where.append(f"{column} COLLATE BINARY IN ({', '.join('?' for _ in values)})")
                parameters.extend(values)
            elif predicate.operator == "eq":
                where.append(f"{column} COLLATE BINARY IS ?")
                parameters.append(predicate.value)
            else:
                raise ValueError("Deferred BI selection supports exact predicates only.")
        projection = ", ".join(self.columns[key] for key in request.project)
        sql = f"SELECT {projection} FROM {self.source} WHERE {' AND '.join(where)} LIMIT ?"
        with closing(sqlite3.connect(self.database_uri, uri=True)) as db:
            rows = db.execute(sql, [*parameters, self.max_rows + 1]).fetchall()
        if len(rows) > self.max_rows:
            raise ValueError("Deferred BI result exceeds the bounded lookup limit.")
        values = [row[0] for row in rows] if len(request.project) == 1 else [list(row) for row in rows]
        return {
            "source_handle": request.data_label,
            "filters": [predicate.model_dump() for predicate in request.filters],
            "project": request.project,
            "values": values,
            "eligible_count": len(rows),
        }


def _normalized_label(value):
    return re.sub(r"[\W_]+", "", value.casefold())


def _calendar_date(value):
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        return None
    try:
        return date.fromisoformat(value)
    except ValueError:
        return None


def _predicate_date(value):
    if isinstance(value, str) and (parts := re.fullmatch(r"(\d{1,2})/(\d{1,2})/(\d{4})", value)):
        month, day, year = map(int, parts.groups())
        try:
            return date(year, month, day)
        except ValueError:
            return None
    if isinstance(value, str) and (parts := re.fullmatch(r"(\d{4})/(\d{1,2})/(\d{1,2})", value)):
        try:
            return date(*map(int, parts.groups()))
        except ValueError:
            return None
    return _calendar_date(value)


def _uses_calendar_order(predicate, samples):
    if predicate.chronological:
        return True
    if predicate.operator not in ORDERED_PREDICATES | {"eq"} or not re.search(
        r"(?:^|_)date$", predicate.column, re.IGNORECASE
    ):
        return False
    if predicate.operator == "eq" and _predicate_date(predicate.value) is None:
        return False
    observed = [item for item in samples if item is not None]
    return bool(observed) and all(_predicate_date(item) is not None for item in observed)


def _numeric(value):
    return type(value) in (int, float) and math.isfinite(value)


class BIPlanExecutor:
    def __init__(self, database_path, aliases, domain=None):
        self.database_uri = Path(database_path).resolve().as_uri() + "?mode=ro"
        self.aliases = aliases
        self.relationships = DECLARED_RELATIONSHIPS.get(domain, {})

    def category_metadata(self, keys):
        columns = {}
        with closing(sqlite3.connect(self.database_uri, uri=True)) as db:
            for alias, config in self.aliases.items():
                table = config["original_table_name"]
                prefix = config["modified_table_name"] + "_" if alias else ""
                declared = list(db.execute("SELECT * FROM pragma_foreign_key_list(?)", (table,)))
                arity = Counter(relation[0] for relation in declared)
                for fk_id, _, target, source_key, target_key, *_ in declared:
                    key = prefix + make_safe(source_key)
                    if key not in keys or arity[fk_id] != 1 or not target_key:
                        continue
                    labels = self._label_columns(db, target, target_key)
                    if labels:
                        metadata = {"table": target, "label_columns": labels}
                        if len(labels) == 1:
                            sample = db.execute(
                                f"SELECT {_identifier(labels[0])} FROM {_identifier(target)} LIMIT 33"
                            ).fetchall()
                            if len(sample) <= 32:
                                metadata["labels"] = [value for value, in sample if isinstance(value, str)]
                        columns.setdefault(key, []).append(metadata)
        return {key: metadata[0] for key, metadata in columns.items() if len(metadata) == 1}

    def related_metadata(self, keys):
        if not self.relationships:
            return {}
        result = {}
        with closing(sqlite3.connect(self.database_uri, uri=True)) as db:
            for alias, config in self.aliases.items():
                prefix = config["modified_table_name"] + "_" if alias else ""
                for (source, column), (target, key) in self.relationships.items():
                    name = prefix + make_safe(column)
                    if config["original_table_name"] == source and name in keys:
                        fields = [field for field, in db.execute("SELECT name FROM pragma_table_info(?)", (target,))]
                        if key in fields:
                            following = {}
                            foreign_keys = list(db.execute("SELECT * FROM pragma_foreign_key_list(?)", (target,)))
                            arity = Counter(fk[0] for fk in foreign_keys)
                            for fk_id, _, end, start_key, end_key, *_ in foreign_keys:
                                if arity[fk_id] == 1 and end_key:
                                    following[start_key] = self._label_columns(db, end, end_key)
                            result[name] = {"table": target, "key": key, "columns": fields, "following": following}
        return result

    def _source_column(self, db, key):
        bindings = set()
        for alias, config in self.aliases.items():
            table = config["original_table_name"]
            prefix = config["modified_table_name"] + "_" if alias else ""
            for raw, in db.execute("SELECT name FROM pragma_table_info(?)", (table,)):
                if key == prefix + make_safe(raw):
                    bindings.add((table, raw))
        if len(bindings) != 1:
            raise ValueError(f"Column {key} has no unambiguous physical schema binding.")
        return next(iter(bindings))

    def _foreign_key(self, db, key):
        table, column = self._source_column(db, key)
        return self._physical_foreign_key(db, table, column)

    def _physical_foreign_key(self, db, table, column):
        declared = list(db.execute("SELECT * FROM pragma_foreign_key_list(?)", (table,)))
        arity = Counter(relation[0] for relation in declared)
        relations = {(target, target_key) for fk_id, _, target, source_key, target_key, *_ in declared
                     if arity[fk_id] == 1 and source_key.casefold() == column.casefold() and target_key}
        if not relations and (table, column) in self.relationships:
            relations.add(self.relationships[table, column])
        if len(relations) != 1:
            raise ValueError(f"Column {table}.{column} has no unambiguous declared foreign-key lookup.")
        return next(iter(relations))

    def _project_related(self, db, related, ids):
        table, primary_key = self._foreign_key(db, related.column)
        target, key = table, primary_key
        join = ""
        if related.follow:
            target, key = self._physical_foreign_key(db, table, related.follow)
            join = f" JOIN {_identifier(target)} AS r ON r.{_identifier(key)} = p.{_identifier(related.follow)}"
        fields = {name for name, in db.execute("SELECT name FROM pragma_table_info(?)", (target,))}
        if not set(related.project) <= fields:
            raise ValueError("Requested fields do not belong to the related table.")
        distinct_ids = list(dict.fromkeys(value for value in ids if value is not None))
        alias = "r" if related.follow else "p"
        columns = ", ".join([f"p.{_identifier(primary_key)}", *(f"{alias}.{_identifier(field)}" for field in related.project)])
        retrieved = {}
        for start in range(0, len(distinct_ids), 500):
            chunk = distinct_ids[start:start + 500]
            markers = ",".join("?" for _ in chunk)
            sql = f"SELECT {columns} FROM {_identifier(table)} AS p{join} WHERE p.{_identifier(primary_key)} IN ({markers})"
            for key, *values in db.execute(sql, chunk):
                if key in retrieved:
                    raise ValueError("Related entity key did not resolve to a unique target row.")
                retrieved[key] = values[0] if len(values) == 1 else values
        missing = sum(value not in retrieved for value in ids)
        if missing:
            raise ValueError(f"Could not resolve {missing} related entity rows from the selected IDs.")
        proof = {"column": related.column, "table": table, "key": primary_key,
                 "resolved_rows": len(ids), "entity_ids_preview": ids[:3]}
        if related.follow:
            proof["follow"] = related.follow
            proof["target_table"] = target
        return [retrieved[value] for value in ids], proof

    @staticmethod
    def _label_columns(db, table, target_key):
        return [name for name, dtype in db.execute("SELECT name,type FROM pragma_table_info(?)", (table,))
                if name != target_key and any(tag in dtype.upper() for tag in ("TEXT", "CHAR", "CLOB"))]

    def _category(self, db, key, value, label_column=None):
        table, target_key = self._foreign_key(db, key)
        labels = self._label_columns(db, table, target_key)
        if label_column is not None:
            labels = [name for name in labels if name == label_column]
        if len(labels) != 1 or not isinstance(value, str) or not _normalized_label(value):
            raise ValueError(f"Provide a text label and an unambiguous lookup label column for {key}.")
        rows = db.execute(f"SELECT {_identifier(target_key)}, {_identifier(labels[0])} FROM {_identifier(table)}")
        matches = {(code, label) for code, label in rows
                   if isinstance(label, str) and _normalized_label(label) == _normalized_label(value)}
        if len(matches) != 1:
            raise ValueError(f"Category {value!r} does not resolve uniquely through {table}.{labels[0]}.")
        code, label = next(iter(matches))
        return code, {"table": table, "label_column": labels[0], "label": label, "code": code}

    def execute(self, request, data):
        if request.rank and request.group:
            raise ValueError("Use ranked projection or grouped aggregation in one plan.")
        if request.related and (request.group or request.project):
            raise ValueError("Use a related projection by itself.")
        columns = {key: values for key, values in data.items() if isinstance(values, (list, JoinedColumn))}
        used = {*request.project, *(p.column for p in request.filters)}
        if request.related:
            used.add(request.related.column)
        if request.rank:
            used.update(filter(None, (request.rank.column, request.rank.entity_key, request.rank.related_date)))
        if request.group:
            used.update(filter(None, (request.group.by, request.group.measure, request.group.compare_column)))
        if not used or not used <= columns.keys() or not (request.project or request.group or request.related):
            raise ValueError(f"Use valid source schema columns. Unknown columns: {sorted(used - columns.keys())}.")
        rows = range(len(columns[next(iter(used))]))
        predicates = []
        with closing(sqlite3.connect(self.database_uri, uri=True)) as db:
            for predicate in request.filters:
                value = predicate.value
                provenance = predicate.model_dump()
                cells = columns[predicate.column]
                if predicate.operator == "category":
                    value, lookup = self._category(db, predicate.column, value, predicate.label_column)
                    provenance["lookup"] = lookup
                elif predicate.operator == "timestamp_eq":
                    if predicate.chronological or predicate.label_column is not None:
                        raise ValueError("Exact timestamps do not accept calendar or category options.")
                    value = _timestamp_literals(value)
                elif isinstance(value, str) and any(_numeric(item) for item in cells[:32]):
                    raise ValueError(f"Use a numeric literal or a category lookup for {predicate.column}.")
                chronological = _uses_calendar_order(predicate, cells[:32])
                if chronological:
                    value = _predicate_date(value)
                    if value is None:
                        raise ValueError(f"Chronological predicates require a valid date literal for {predicate.column}.")
                    provenance["comparison"] = "calendar"
                rows = [i for i in rows if _matches(cells[i], predicate, value, chronological)]
                predicates.append(provenance | {"remaining_rows": len(rows)})
            result = {"source_handle": request.data_label, "filters": predicates, "eligible_count": len(rows)}
            if request.group:
                result.update(self._group(db, request.group, columns, rows))
            else:
                if request.rank:
                    rows, rank_count = _rank(columns, rows, request.rank)
                    result["rank"] = request.rank.model_dump()
                    result["ranking_eligible_count"] = rank_count
                if request.related:
                    related = request.related
                    values, proof = self._project_related(db, related, [columns[related.column][i] for i in rows])
                    return result | {"project": related.project, "values": values, "related": proof}
                result["project"] = request.project
                def cell(key, index):
                    value = columns[key][index]
                    return None if isinstance(value, float) and not math.isfinite(value) else value

                result["values"] = [
                    cell(request.project[0], i) if len(request.project) == 1
                    else [cell(key, i) for key in request.project] for i in rows
                ]
            return result

    def _group(self, db, group, columns, rows):
        keys = columns[group.by]
        population = dict.fromkeys(keys[i] for i in rows if keys[i] is not None)
        if group.include_zero:
            population = dict.fromkeys(value for value in keys if value is not None)
            try:
                table, key = self._foreign_key(db, group.by)
            except ValueError:
                population_scope = "source"
            else:
                population = dict.fromkeys(
                    value for value, in db.execute(f"SELECT {_identifier(key)} FROM {_identifier(table)}")
                    if value is not None
                )
                population_scope = "foreign_key"
        else:
            population_scope = "filtered_source"
        result = {"group": group.model_dump(), "groups": len(population), "population_scope": population_scope}
        if group.reduce == "difference":
            if not group.compare_column or len(group.compare_labels) != 2 or group.operation != "count":
                raise ValueError("A category difference needs two labels and count aggregation.")
            if not population:
                raise ValueError("Cannot compute a difference over an empty group population.")
            compare = columns[group.compare_column]
            if all(value is None or isinstance(value, str) for value in compare):
                values = [_normalized_label(label) for label in group.compare_labels]
                counts = Counter(_normalized_label(compare[i]) for i in rows
                                 if keys[i] in population and isinstance(compare[i], str))
            else:
                resolved = [self._category(db, group.compare_column, label) for label in group.compare_labels]
                values = [code for code, _ in resolved]
                result["category_lookups"] = [lookup for _, lookup in resolved]
                counts = Counter(compare[i] for i in rows if keys[i] in population)
            if values[0] == values[1]:
                raise ValueError("Compare two distinct categories.")
            averages = [counts[value] / len(population) for value in values]
            signed = averages[0] - averages[1]
            return result | {"averages": averages, "value": abs(signed) if group.absolute_difference else signed}
        if group.operation != "count" and not group.measure:
            raise ValueError("Specify a measure for this aggregation.")
        values = defaultdict(list)
        for i in rows:
            if keys[i] is not None:
                value = columns[group.measure][i] if group.measure else 1
                if value is not None:
                    values[keys[i]].append(value)
        aggregates = {key: _aggregate(values[key], group.operation) for key in population}
        if group.reduce == "count_equals":
            if group.expected is None:
                raise ValueError("Supply the expected group measure for count_equals.")
            return result | {"value": sum(value == group.expected for value in aggregates.values())}
        if group.reduce == "mean":
            available = [value for value in aggregates.values() if value is not None]
            return result | {"value": sum(available) / len(available) if available else None}
        return result | {"values": [[key, value] for key, value in aggregates.items()]}


def _aggregate(values, operation):
    if operation == "count":
        return len(values)
    if operation == "count_distinct":
        return len(set(values))
    if not all(_numeric(value) for value in values):
        raise ValueError("Numeric aggregation requires finite numbers.")
    return sum(values) if operation == "sum" else (sum(values) / len(values) if values else None)


def _matches(cell, predicate, value, chronological):
    operation = predicate.operator
    if operation == "timestamp_eq":
        return cell in value
    if chronological:
        cell = _predicate_date(cell)
        if cell is None:
            return False
    if operation in ("eq", "category"):
        return cell == value
    if operation == "ne":
        return cell != value
    if operation in ("contains", "prefix"):
        if not isinstance(cell, str) or not isinstance(value, str):
            return False
        return cell.casefold().startswith(value.casefold()) if operation == "prefix" else value.casefold() in cell.casefold()
    if cell is None or value is None:
        return False
    if operation == "lt":
        return cell < value
    if operation == "lte":
        return cell <= value
    if operation == "gt":
        return cell > value
    return cell >= value


def _rank(columns, indices, rank):
    column = columns[rank.column]
    ranked = []
    for i in indices:
        value = _calendar_date(column[i]) if rank.chronological else column[i]
        if value is not None and (not isinstance(value, float) or math.isfinite(value)):
            ranked.append((i, value))
    ranked.sort(key=lambda item: item[1], reverse=rank.direction == "desc")
    if rank.related_date and not rank.entity_key:
        raise ValueError("A related-record ranking requires an entity ID.")
    entity_rows = {}
    if rank.entity_key:
        ids = columns[rank.entity_key]
        for i, _ in ranked:
            if ids[i] is not None:
                entity_rows.setdefault(ids[i], []).append(i)
        ranked = [(i, value) for i, value in ranked if ids[i] is not None and entity_rows[ids[i]][0] == i]
    selected = ranked[:rank.limit]
    if rank.include_ties and selected:
        selected.extend(item for item in ranked[rank.limit:] if item[1] == selected[-1][1])
    if not rank.related_date:
        return [i for i, _ in selected], len(ranked)
    related = columns[rank.related_date]
    result = []
    for i, _ in selected:
        dates = [(when, row) for row in entity_rows[ids[i]] if (when := _calendar_date(related[row])) is not None]
        if dates:
            result.append(min(dates)[1])
    return result, len(ranked)

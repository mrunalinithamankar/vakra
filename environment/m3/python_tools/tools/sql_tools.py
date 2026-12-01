
from array import array
from collections import defaultdict
from collections.abc import Sequence
import sqlite3
from time import monotonic
import logging
import math
import os
from typing import Callable, Literal, Union

logger = logging.getLogger(__name__)

import pandas as pd

from .sql_query_components import (
    safe_name_columns,
    make_safe,
    database_get_connection,
    database_get_table,
    database_close_connection,
)
from .dtype_utils import preserve_dtypes_in_dict, DTYPE_METADATA_KEY



open_api_conversion_dict = {
    "str": "string",
    "float": "number",
    "int": "integer",
    "bool": "boolean", 
    "list": "array",
    "dict": "object"
}

def translate_data_type(data_type: str):
    enum = None
    data_type = data_type.replace("<class", "").replace(">", "").strip()
    data_type = data_type.replace("'", "").replace('"', '')
    if data_type.startswith("Union"):
        data_type = data_type.replace("Union", "").replace("[", "").replace("]", "")
        subtypes = data_type.split(', ')
        data_type = [{"type": open_api_conversion_dict.get(s, 'object')} for s in subtypes]
    elif data_type.startswith("typing.Literal"):
        enum = data_type.replace("typing.Literal[", "").replace(']', '').split(', ')
        data_type = 'string'
    else:
        data_type = open_api_conversion_dict.get(data_type, 'object')
    return data_type, enum


def clean_for_json(obj):
    if isinstance(obj, dict):
        return {str(k): clean_for_json(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [clean_for_json(v) for v in obj]
    elif isinstance(obj, set):
        return [clean_for_json(v) for v in obj]
    elif isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    elif isinstance(obj, (int, str, bool)) or obj is None:
        return obj
    else:
        # fallback: convert unknown types to string
        return str(obj)

def get_best_key(keys: list[str], key_name: str) -> Union[str, None]:
    if key_name in keys:
        return key_name
    else:
        try:
            index = [k.lower() for k in keys].index(key_name.lower())
            key_name = keys[index]
            return key_name
        except ValueError:
            raise KeyError(f"Key: {key_name} not found in table. Choose from available keys: {keys}")



def rewrite_table_alias_column(identifier: str, alias_to_name_dict: dict) -> str:
    rewritten = identifier.split('.')
    table_alias = rewritten[0]
    rewritten = alias_to_name_dict[table_alias]['modified_table_name'] + "_" + make_safe(rewritten[1])
    return table_alias, rewritten
 

JOIN_TYPES = Literal['inner', 'outer', 'left', 'right']
def data_join(data_a: pd.DataFrame, data_b: pd.DataFrame, left_column_name: str, right_column_name: str, join_type: JOIN_TYPES = 'inner') -> pd.DataFrame:
    """
    Joins two Pandas DataFrames on a specified column.

        Args:
            data_a: First DataFrame.
            data_b: Second DataFrame.
            left_column_name: The column name to join on from the first data. None indicates to use the data index. 
            right_column_name: The column name to join on from the second data. None indicates to use the data index. 
            join_type: Type of join: 'inner', 'outer', 'left', or 'right'. Default is 'inner'.

        Returns:
            A new DataFrame resulting from the join.
    """
    if left_column_name is not None and right_column_name is not None:
        left_key = data_a[left_column_name]
        right_key = data_b[right_column_name]
        if left_key.dtype != right_key.dtype:
            try:
                data_b = data_b.assign(**{right_column_name: right_key.astype(left_key.dtype)})
            except (ValueError, TypeError):
                data_a = data_a.assign(**{left_column_name: left_key.astype(str)})
                data_b = data_b.assign(**{right_column_name: right_key.astype(str)})
        joined_df = pd.merge(data_a, data_b, left_on=left_column_name, right_on=right_column_name, how=join_type)
    elif left_column_name is None and right_column_name is not None:
        joined_df = pd.merge(data_a, data_b, left_index=True, right_on=right_column_name, how=join_type)
    elif left_column_name is not None and right_column_name is None:
        joined_df = pd.merge(data_a, data_b, left_on=left_column_name, right_index=True, how=join_type)
    else:
        joined_df = pd.merge(data_a, data_b, left_index=True, right_index=True, how=join_type)
    return joined_df


def _read_join_columns(cursor, query):
    """Read bounded batches without overlapping a full row buffer and DataFrame."""
    cursor.execute(query)
    names = [column[0] for column in cursor.description]
    columns = [[] for _ in names]
    kinds = [set() for _ in names]
    text_pool = [{} for _ in names]
    while rows := cursor.fetchmany(8192):
        for values, detected, pool, batch in zip(columns, kinds, text_pool, zip(*rows), strict=True):
            detected.update(map(type, batch))
            if str in detected:
                for value in batch:
                    if isinstance(value, str):
                        existing = pool.get(value)
                        if existing is not None:
                            value = existing
                        elif len(pool) < 4096 and len(value) <= 4096:
                            pool[value] = value
                    values.append(value)
            else:
                values.extend(batch)
    return _typed_columns(names, columns, kinds)


def _read_packed_join(cursor, query):
    """Represent repeated cells with 32-bit codes, preserving the original join scan."""
    cursor.execute(query)
    names = [column[0] for column in cursor.description]
    values = [[] for _ in names]
    codes = [array("I") for _ in names]
    indexes = [defaultdict(dict) for _ in names]
    started = monotonic()
    while rows := cursor.fetchmany(8192):
        for pool, positions, index, batch in zip(values, codes, indexes, zip(*rows), strict=True):
            for value in batch:
                by_type = index[type(value)]
                code = by_type.get(value)
                if code is None:
                    code = len(pool)
                    by_type[value] = code
                    pool.append(value)
                positions.append(code)
    kinds = [set(index) for index in indexes]
    indexes.clear()
    result = _typed_columns(names, values, kinds)
    packed = {name: JoinedColumn(result[name], positions)
              for name, positions in zip(names, codes, strict=True)}
    result.update(packed)
    logger.info("Packed join prepared %d rows in %.2fs", len(codes[0]), monotonic() - started)
    return result


def _typed_columns(names, columns, kinds):
    dtypes = {}
    result = {}
    for name, values, detected in zip(names, columns, kinds, strict=True):
        numeric = detected - {type(None)}
        if numeric == {int} and type(None) not in detected:
            dtype = "int64"
        elif numeric == {float} and type(None) not in detected:
            dtype = "float64"
        elif numeric and numeric <= {int, float}:
            # Match pandas' full-column promotion for numeric SQL NULLs and
            # mixed integers/floats, including values in earlier batches.
            for i, value in enumerate(values):
                if type(value) is not float:
                    values[i] = float("nan") if value is None else float(value)
            dtype = "float64"
        else:
            dtype = "object"
        result[name] = values
        dtypes[name] = dtype
    result[DTYPE_METADATA_KEY] = dtypes
    return result


PACKED_JOIN_MIN_ROWS = 8_000_000
INDEXED_JOIN_MIN_ROWS = 500_000
INDEXED_JOIN_MAX_SOURCE_ROWS = 250_000


class JoinedColumn(Sequence):
    """A column whose repeated join cells refer to shared source values."""

    def __init__(self, values, positions):
        self.values = values
        self.positions = positions

    def __len__(self):
        return len(self.positions)

    def _cell(self, position):
        value = self.values[position]
        # The eager loader gives each promoted SQL NULL its own NaN object.
        # Preserve the existing distinct behavior, including these NaN values.
        return float("nan") if type(value) is float and math.isnan(value) else value

    def __iter__(self):
        return map(self._cell, self.positions)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self._cell(position) for position in self.positions[index]]
        return self._cell(self.positions[index])


def take_joined_rows(data, indices):
    positions = {}
    result = {}
    for name, column in data.items():
        if isinstance(column, JoinedColumn):
            key = id(column.positions)
            if key not in positions:
                positions[key] = array("I", (column.positions[i] for i in indices))
            result[name] = JoinedColumn(column.values, positions[key])
        elif name == DTYPE_METADATA_KEY:
            result[name] = column.copy()
        else:
            result[name] = [column[i] for i in indices]
    return result


def _read_indexed_join(cursor, source, tables, table_columns, full_query):
    """Index wide many-to-many joins while retaining the normal scan order."""
    widths = [len(columns) for columns in table_columns.values()]
    if len(tables) != 2 or sum(widths) < 48 or max(widths) > 100:
        return None
    aliases = list(tables)
    identity = []
    references = []
    for alias in aliases:
        declared = {name.casefold() for name in table_columns[alias]}
        rowid = next((key for key in ("rowid", "_rowid_", "oid") if key not in declared), None)
        if rowid is None:
            return None
        identity.append(f'"{alias}".{rowid}')
        # Keep the eager query's covering-index payload and scan order. SQLite
        # records these column references when planning but never evaluates ELSE.
        qualified = ", ".join(f'"{alias}"."{name}"' for name in table_columns[alias])
        references.append(f"CASE WHEN 1 THEN {identity[-1]} ELSE coalesce({qualified}, NULL) END")
    query = f'SELECT {", ".join(references)} FROM {source}'
    try:
        full_plan = cursor.execute("EXPLAIN QUERY PLAN " + full_query).fetchall()
        index_plan = cursor.execute("EXPLAIN QUERY PLAN " + query).fetchall()
        if [row[3] for row in full_plan] != [row[3] for row in index_plan]:
            return None
    except sqlite3.OperationalError:
        return None
    if cursor.execute(f"SELECT count(*) FROM ({query} LIMIT ?)", (INDEXED_JOIN_MIN_ROWS + 1,)).fetchone()[0] <= INDEXED_JOIN_MIN_ROWS:
        return None

    started = monotonic()
    sources = []
    remaining = INDEXED_JOIN_MAX_SOURCE_ROWS
    for alias, key in zip(aliases, identity, strict=True):
        table = tables[alias]
        columns_sql = ", ".join(f'"{alias}"."{name}"' for name in table_columns[alias])
        rows = {}
        cursor.execute(f'SELECT {key}, {columns_sql} FROM "{table["original_table_name"]}" AS "{alias}"')
        for row_id, *values in cursor:
            remaining -= 1
            if row_id is None or remaining < 0:
                return None
            rows[row_id] = values
        sources.append(rows)
    logger.info("Wide join source rows loaded: %s in %.2fs", [len(rows) for rows in sources], monotonic() - started)

    offsets = [{}, {}]
    positions = [array("I"), array("I")]
    for pair in cursor.execute(query):
        for ids, target, row_id in zip(offsets, positions, pair, strict=True):
            target.append(ids.setdefault(row_id, len(ids)))
    logger.info("Wide join row positions indexed: %d in %.2fs", len(positions[0]), monotonic() - started)

    result = {}
    metadata = {}
    for alias, rows, ids, target in zip(aliases, sources, offsets, positions, strict=True):
        prefix = tables[alias]["modified_table_name"]
        names = [f"{prefix}_{make_safe(name)}" for name in table_columns[alias]]
        columns = [[] for _ in names]
        for row_id in ids:
            for column, value in zip(columns, rows[row_id], strict=True):
                column.append(value)
        typed = _typed_columns(names, columns, [set(map(type, column)) for column in columns])
        metadata.update(typed.pop(DTYPE_METADATA_KEY))
        result.update({name: JoinedColumn(column, target) for name, column in typed.items()})
    result[DTYPE_METADATA_KEY] = metadata
    logger.info("Wide join column types prepared in %.2fs", monotonic() - started)
    return result


def initialize_active_data(condition_sequence: list, alias_to_table_dict: dict, database_path: str) -> dict:
    """
    Initializes active data based on the provided condition sequence, alias-to-table mapping, and database path.

    This function checks the validity of the database file at the specified path and raises an exception if the file is not found.
    After validating the database path, the function processes the condition sequence and alias-to-table dictionary
    to return a dictionary of active data.

    Args:
        condition_sequence (list): A list of conditions (joins) to be processed for initializing the data.
        alias_to_table_dict (dict): A dictionary mapping aliases to their respective tables.
        database_path (str): The file path to the database that will be used for the initialization.

    Raises:
        Exception: If the database file cannot be found at the specified location.

    Returns:
        dict: A dictionary representing the initialized active data based on the conditions and table mappings.
    """
    
    if not os.path.isfile(database_path):
        raise Exception(f"failed, can't find database at location ({database_path})")

    connection = database_get_connection(database_path)

    if len(condition_sequence) == 0:
        # Single-table path: preserve original behavior
        for alias, table_data in alias_to_table_dict.items():
            table = database_get_table(connection, table_data['original_table_name'])
            table = safe_name_columns(table)
            modified_table = table.add_prefix(table_data['modified_table_name'] + "_")
        database_close_connection(connection)
        if alias == '':
            return preserve_dtypes_in_dict(table)
        else:
            return preserve_dtypes_in_dict(modified_table)

    # Multi-table: push joins into SQLite to avoid loading full tables into memory.
    # Use PRAGMA to fetch actual column names for case-insensitive resolution.
    cursor = connection.cursor()
    table_columns: dict[str, list[str]] = {}
    for alias, table_data in alias_to_table_dict.items():
        cursor.execute(f'PRAGMA table_info("{table_data["original_table_name"]}")')
        table_columns[alias] = [row[1] for row in cursor.fetchall()]

    # SELECT "alias"."col" AS "prefix_safe_col" for every column of every table
    select_parts = []
    for alias, table_data in alias_to_table_dict.items():
        prefix = table_data['modified_table_name']
        for col in table_columns[alias]:
            select_parts.append(f'"{alias}"."{col}" AS "{prefix}_{make_safe(col)}"')

    # FROM clause anchored on the first alias
    first_alias = list(alias_to_table_dict.keys())[0]
    first_orig = alias_to_table_dict[first_alias]['original_table_name']
    from_clause = f'"{first_orig}" AS "{first_alias}"'

    # Build INNER JOIN clauses from condition_sequence
    joined_aliases = {first_alias}
    join_clauses = []
    for j in condition_sequence:
        left_alias, left_col_raw = j[0].split('.', 1)
        right_alias, right_col_raw = j[1].split('.', 1)

        # Case-insensitive resolution of column names against actual schema
        left_col = next(
            (c for c in table_columns.get(left_alias, []) if c.lower() == left_col_raw.lower()),
            left_col_raw,
        )
        right_col = next(
            (c for c in table_columns.get(right_alias, []) if c.lower() == right_col_raw.lower()),
            right_col_raw,
        )

        if right_alias not in joined_aliases and right_alias in alias_to_table_dict:
            join_table = alias_to_table_dict[right_alias]['original_table_name']
            join_clauses.append(
                f'INNER JOIN "{join_table}" AS "{right_alias}"'
                f' ON "{left_alias}"."{left_col}" = "{right_alias}"."{right_col}"'
            )
            joined_aliases.add(right_alias)
        elif left_alias not in joined_aliases and left_alias in alias_to_table_dict:
            join_table = alias_to_table_dict[left_alias]['original_table_name']
            join_clauses.append(
                f'INNER JOIN "{join_table}" AS "{left_alias}"'
                f' ON "{right_alias}"."{right_col}" = "{left_alias}"."{left_col}"'
            )
            joined_aliases.add(left_alias)

    source = f'{from_clause} {" ".join(join_clauses)}'
    query = f'SELECT {", ".join(select_parts)} FROM {source}'
    try:
        compact = _read_indexed_join(cursor, source, alias_to_table_dict, table_columns, query)
        if compact is not None:
            return compact
        large = cursor.execute(f"SELECT count(*) FROM (SELECT 1 FROM {source} LIMIT ?)",
                               (PACKED_JOIN_MIN_ROWS + 1,)).fetchone()[0] > PACKED_JOIN_MIN_ROWS
        return _read_packed_join(cursor, query) if large else _read_join_columns(cursor, query)
    finally:
        database_close_connection(connection)


def set_query_specific_columns_and_descriptions(join_sequence: list, alias_dict: dict, database_path: str, table_descriptions: dict) -> list[dict]:
    
    current_table = initialize_active_data(join_sequence, alias_dict, database_path)
    current_table_keys = [k for k in current_table.keys() if k != DTYPE_METADATA_KEY]

    # Invert the alias and table names to search data loader
    table_to_alias_dict = defaultdict(list)
    for k in alias_dict.keys():
        table_to_alias_dict[alias_dict[k]['original_table_name']].append(k)

    # Construct the list of query-specific names and their descriptions
    query_specific_columns_and_descriptions = []
    for table in table_to_alias_dict.keys():
        # Fix for mislabeled tables
        temp_tablename = get_best_key(list(table_descriptions.keys()), table)
        metadata = table_descriptions[temp_tablename]
        aliases = table_to_alias_dict[table]
        if aliases is None:  # Can't iterate over None
            aliases = ['']
        for alias in aliases:
            for m in metadata:
                col_name = m['column_name']
                col_desc = m['column_description']
                col_dtype = m['column_dtype']
                col_dtype, _ = translate_data_type(str(col_dtype))
                modified_col_name = alias_dict[alias]['modified_table_name'] + "_" + col_name if alias != '' else col_name
                if modified_col_name in current_table_keys:
                    query_specific_columns_and_descriptions.append({'key_name': modified_col_name, 'description': col_desc, 'dtype': col_dtype})
    try:
        assert len(query_specific_columns_and_descriptions) == len(current_table_keys)
    except:
        logger.error("Failed to build name-description list. There were %d api calls and %d columns", len(query_specific_columns_and_descriptions), len(current_table_keys))
        raise Exception("Didn't create the right number of getters. ")
    
    query_specific_columns_and_descriptions = clean_for_json(query_specific_columns_and_descriptions)
    return query_specific_columns_and_descriptions
    

def get_column(data: dict, key_name: str) -> list:
        row = [None if isinstance(x, float) and math.isnan(x) else x for x in data[key_name]]
        return row

def create_getter(column: str, column_description: str, column_dtype: str | None = None) -> Callable[[dict], list]:

    def getter_func(data: dict) -> list:
        return get_column(data, key_name=column)
    getter_name = f"get_{column}s"
    if column_dtype is None:
        getter_return_type = list
    else:
        getter_return_type = list[column_dtype]
    getter_docstring = f"Lookup data {column}: {column_description}"
    getter_docstring = getter_docstring + '\n\n\tArgs:\n\t\t' + "data (dict): table containing the data to be retrieved"
    getter_docstring = getter_docstring + '\n\tReturns:\n\t\t' + f"{getter_return_type}" + f": list of {column}s"
    getter_func.__name__ = getter_name
    getter_func.__doc__ = getter_docstring
    return getter_func
 
def create_getters_from_table(table_metadata: list[dict]) -> dict[str, Callable]:
    # Initialize the list of API calls that will be translated to open API specs to build the dataset
    template_api_calls = {}

    for column in table_metadata:
        col_name = column['column_name']
        col_desc = column['column_description']
        getter = create_getter(col_name, col_desc)
        template_api_calls[col_name] = getter
    return template_api_calls

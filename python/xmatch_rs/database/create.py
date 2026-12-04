#!/usr/bin/env python
# -*- coding: utf-8 -*-
#
# @Author: José Sánchez-Gallego (gallegoj@uw.edu)
# @Date: 2026-06-06
# @Filename: create.py
# @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)

from __future__ import annotations

import pathlib

from typing import TYPE_CHECKING, Any, Mapping

import polars


if TYPE_CHECKING:
    from xmatch_rs import HATS


__all__ = ["create_table_sql", "DTYPE_TO_SQL", "polars_dtype_to_sql", "get_sql_columns"]


DTYPE_TO_SQL = {
    "UInt8": "SMALLINT",
    "UInt16": "INTEGER",
    "UInt32": "BIGINT",
    "UInt64": "BIGINT",
    "Int8": "SMALLINT",
    "Int16": "SMALLINT",
    "Int32": "INTEGER",
    "Int64": "BIGINT",
    "Float16": "REAL",
    "Float32": "REAL",
    "Float64": "DOUBLE PRECISION",
    "String": "TEXT",
    "Boolean": "BOOLEAN",
}


def create_table_sql(
    hats: HATS | None = None,
    frame: polars.DataFrame | polars.LazyFrame | str | pathlib.Path | None = None,
    table_name: str | None = None,
    schema: str | None = None,
) -> str:
    """Generates a SQL statement to create a table.

    Parameters
    ----------
    hats
        The HATS dataset for which to create the table.
    frame
        The Polars DataFrame or LazyFrame to use for generating the table schema.
        Can also be a path to a Parquet file.

    Returns
    -------
    str
        The SQL statement to create the table.

    """

    if hats is None and frame is None:
        raise ValueError("Either hats or frame must be provided.")

    if hats is not None:
        columns = hats.schema.get_polars_schema(use_database_name=True)
        schema = schema or hats.schema.model.database.schema_
        table_name = table_name or hats.schema.model.database.table_name
    else:
        if schema is None or table_name is None:
            raise ValueError("'schema' and 'table_name' must be provided with 'frame'.")

        if isinstance(frame, (str, pathlib.Path)):
            frame = polars.scan_parquet(frame)

        if isinstance(frame, polars.DataFrame):
            columns = dict(frame.schema)
        elif isinstance(frame, polars.LazyFrame):
            columns = dict(frame.collect_schema())
        else:
            raise ValueError("Unsupported frame type.")

    sql = f"CREATE TABLE {schema}.{table_name} (\n"

    for column_name, sql_type in get_sql_columns(columns).items():
        sql += f'  "{column_name}" {sql_type},\n'

    sql = sql.rstrip(",\n") + "\n);"

    return sql


def polars_dtype_to_sql(dtype: Any, column_name: str | None = None) -> str:
    """Returns the PostgreSQL type for a Polars data type.

    Parameters
    ----------
    dtype
        The Polars data type.
    column_name
        The name of the column. Only used for error messages.

    Returns
    -------
    str
        The PostgreSQL type, e.g., ``BIGINT`` or ``REAL[3]``.

    """

    col_msg = f" for column {column_name!r}" if column_name else ""

    if isinstance(dtype, (polars.Array, polars.List)):
        inner_sql = DTYPE_TO_SQL.get(str(dtype.inner))
        if inner_sql is None:
            raise ValueError(f"Unsupported array/list type {dtype}{col_msg}.")
        if isinstance(dtype, polars.Array):
            return f"{inner_sql}[{dtype.size}]"
        return f"{inner_sql}[]"

    if isinstance(dtype, polars.Datetime) or dtype == polars.Datetime:
        if getattr(dtype, "time_zone", None) is not None:
            return "TIMESTAMP WITH TIME ZONE"
        return "TIMESTAMP WITHOUT TIME ZONE"

    if dtype == polars.Date:
        return "DATE"

    if (sql_type := DTYPE_TO_SQL.get(str(dtype))) is None:
        raise ValueError(f"Unsupported data type {dtype}{col_msg}.")

    return sql_type


def get_sql_columns(columns: Mapping[str, Any]) -> dict[str, str]:
    """Maps a dictionary of column names and Polars data types to PostgreSQL types."""

    return {name: polars_dtype_to_sql(dtype, name) for name, dtype in columns.items()}

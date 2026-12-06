#!/usr/bin/env python
# -*- coding: utf-8 -*-
#
# @Author: José Sánchez-Gallego (gallegoj@uw.edu)
# @Date: 2026-11-29
# @Filename: xmatch.py
# @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)

from __future__ import annotations

import dataclasses
import datetime
import functools
import multiprocessing
import pathlib
import re

from typing import TYPE_CHECKING

import polars
import psycopg
from psycopg import sql
from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)

from sdsstools.utils import Timer

from xmatch_rs.database.create import create_table_sql, get_sql_columns
from xmatch_rs.database.tools import create_indices as create_indices_fn
from xmatch_rs.database.tools import create_primary_key as create_primary_key_fn
from xmatch_rs.database.tools import get_table_columns, table_exists


if TYPE_CHECKING:
    from xmatch_rs.xmatch.xmatch import XMatch


__all__ = ["write_xmatch_to_database"]


# Indices created on the catalog and catalog_to tables when they are first created.
# For catalog_to tables, the primary key of the catalogue is also indexed.
CATALOG_INDICES: list[str | list[str]] = ["healpix_29", "version_id", "added_by"]
CATALOG_TO_INDICES: list[str | list[str]] = ["catalogid", "version_id"]

# Columns that may exist in the database tables but are not loaded. The version
# column is being replaced by version_id and will be dropped from the tables.
LEGACY_COLUMNS: set[str] = {"version"}

# Column renames from the cross-match files to the database tables.
RENAME_COLUMNS: dict[str, str] = {"_healpix_29": "healpix_29"}


@dataclasses.dataclass
class XMatchTable:
    """Information about a cross-match table to load into the database."""

    table_name: str
    dataset_path: pathlib.Path
    file_schema: polars.Schema
    columns: dict[str, str]
    primary_key: str | None = None
    indices: list[str | list[str]] = dataclasses.field(default_factory=list)
    exists: bool = False

    @property
    def files(self) -> list[pathlib.Path]:
        """Returns the list of Parquet files in the dataset."""

        if not self.dataset_path.exists():
            return []

        return sorted(self.dataset_path.glob("**/*.parquet"))


def write_xmatch_to_database(
    xmatch: XMatch | str | pathlib.Path,
    database_uri: str,
    schema: str = "catalogdb",
    catalog_table: str = "catalog",
    version_table: str = "version",
    n_workers: int | None = None,
    chunk_size: int = 1_000_000,
    create_indices: bool = True,
    show_progress: bool = True,
    quiet: bool = False,
) -> None:
    """Loads a cross-match product into the database.

    Loads the ``catalog`` dataset and the ``catalog_to_<catalogue>`` dataset for each
    catalogue in the cross-match. The tables are created if they do not exist;
    otherwise the data is appended to the existing tables. The ``_healpix_29``
    column is renamed to ``healpix_29``.

    The cross-match version is recorded in the ``version`` table, with the
    cross-match version as ``plan`` and the ``xmatch-rs`` version as ``tag``. If
    a row with the same ``plan`` already exists, it is reused. The ``version``
    column in the files is replaced by a ``version_id`` column that references
    ``version.id``. A legacy ``version`` column in existing tables is ignored and
    left empty.

    Before any data is loaded, the function checks that all the catalogues in the
    cross-match are complete, that the columns and types of the existing tables
    match the cross-match datasets, and that the tables do not already contain
    rows for the version of the cross-match being loaded. If any of these checks
    fails, an error is raised and nothing is written to the database.

    Parameters
    ----------
    xmatch
        The `.XMatch` product to load, or the path to it.
    database_uri
        The URI of the database to load into.
    schema
        The database schema where the ``catalog`` and ``catalog_to`` tables live.
        Created if it does not exist.
    catalog_table
        The name of the ``catalog`` table. ``catalog_to`` tables are named
        ``<catalog_table>_to_<catalogue>``.
    version_table
        The name of the table, in ``schema``, where the cross-match versions are
        stored. Created if it does not exist.
    n_workers
        The number of worker processes to use to load the files. If `None`,
        uses a single process.
    chunk_size
        The maximum number of rows to write to the database at once.
    create_indices
        Whether to create the primary key, indices, and the foreign key to the
        version table on the tables that are created by this function. Indices
        are not created on existing tables.
    show_progress
        Whether to show a progress bar while loading the data.
    quiet
        Whether to suppress logging output.

    """

    from xmatch_rs.xmatch.xmatch import XMatch

    if not isinstance(xmatch, XMatch):
        xmatch = XMatch(xmatch, quiet=True, logfile=False)

    cl = Console(quiet=quiet)

    dt = datetime.datetime.now(tz=datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    cl.print(rf"[blue]\[i][/] Starting DB write process on {dt} UTC.")

    version = xmatch.version

    # All the catalogues must have been fully cross-matched.
    incomplete = [cat.name for cat in xmatch.model.catalogues if not cat.complete]
    if len(incomplete) > 0:
        raise RuntimeError(
            f"Cannot load cross-match {version!r}. Catalogues {incomplete!r} are "
            "not complete."
        )

    if len(xmatch.model.catalogues) == 0:
        raise RuntimeError(f"Cross-match {version!r} does not contain catalogues.")

    tables = _get_xmatch_tables(xmatch, catalog_table=catalog_table)

    # Run all the checks before writing anything to the database.
    try:
        version_id = _get_version_id(database_uri, schema, version_table, version)

        for table in tables:
            table.exists = table_exists(database_uri, table.table_name, schema)
            if not table.exists:
                continue

            _check_datamodel(database_uri, schema, table)
            if version_id is not None:
                _check_version(
                    database_uri,
                    schema,
                    table.table_name,
                    version,
                    version_id,
                )
    except psycopg.OperationalError as err:
        raise ConnectionError("Could not connect to the database.") from err

    cl.print(
        f"[green][✔][/] Checks passed for {len(tables)} tables in "
        f"schema [blue]{schema}[/]."
    )

    with psycopg.connect(database_uri) as conn:
        conn.execute(
            sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(sql.Identifier(schema))
        )

    if version_id is None:
        version_id = _add_version(database_uri, schema, version_table, version)
        cl.print(
            f"[green][✔][/] Added version [blue]{version}[/] to "
            f"[blue]{schema}.{version_table}[/] with id {version_id}."
        )
    else:
        cl.print(
            rf"[blue]\[i][/] Using existing version [blue]{version}[/] with "
            f"id {version_id}."
        )

    for table in tables:
        _write_table(
            table,
            database_uri,
            version_id=version_id,
            version_table=version_table,
            schema=schema,
            n_workers=n_workers or 1,
            chunk_size=chunk_size,
            create_indices=create_indices,
            show_progress=show_progress,
            console=cl,
        )

    cl.print(f"[green][✔][/] Loaded cross-match [blue]{version}[/] into the database.")


def _get_xmatch_tables(xmatch: XMatch, catalog_table: str) -> list[XMatchTable]:
    """Returns the list of tables to load for a cross-match product."""

    tables: list[XMatchTable] = []

    catalog_schema = xmatch.get_as_lazyframe(table_name=None).collect_schema()
    tables.append(
        XMatchTable(
            table_name=catalog_table,
            dataset_path=xmatch.path / "catalog" / "dataset",
            file_schema=catalog_schema,
            columns=get_sql_columns(_get_db_schema(catalog_schema)),
            primary_key="catalogid",
            indices=list(CATALOG_INDICES),
        )
    )

    for cat in xmatch.model.catalogues:
        cat_schema = xmatch.get_as_lazyframe(table_name=cat.name).collect_schema()
        tables.append(
            XMatchTable(
                table_name=f"{catalog_table}_to_{cat.name}",
                dataset_path=xmatch.path / f"catalog_to_{cat.name}" / "dataset",
                file_schema=cat_schema,
                columns=get_sql_columns(_get_db_schema(cat_schema)),
                indices=[*CATALOG_TO_INDICES, cat.primary_key],
            )
        )

    return tables


def _get_db_schema(file_schema: polars.Schema) -> polars.Schema:
    """Returns the schema of a database table from the schema of the files.

    Renames the columns in `RENAME_COLUMNS` and replaces the ``version`` column with
    an integer ``version_id`` column in the same position.

    """

    db_schema: dict[str, polars.DataType] = {}
    for col, dtype in file_schema.items():
        if col == "version":
            db_schema["version_id"] = polars.Int32()
        else:
            db_schema[RENAME_COLUMNS.get(col, col)] = dtype

    if "version_id" not in db_schema:
        raise ValueError("The cross-match files do not contain a 'version' column.")

    return polars.Schema(db_schema)


def _normalise_sql_type(sql_type: str) -> str:
    """Normalises a PostgreSQL type for comparison.

    Array dimensions are ignored since PostgreSQL does not enforce them.

    """

    return re.sub(r"\[\d*\]", "[]", sql_type.strip().lower())


def _check_datamodel(database_uri: str, schema: str, table: XMatchTable) -> None:
    """Checks that the columns of a database table match the expected datamodel."""

    db_columns = {
        name: _normalise_sql_type(dtype)
        for name, dtype, _ in get_table_columns(database_uri, table.table_name, schema)
    }
    expected = {
        name: _normalise_sql_type(dtype) for name, dtype in table.columns.items()
    }

    problems: list[str] = []

    if missing := [col for col in expected if col not in db_columns]:
        problems.append(f"columns missing in the database: {missing}")

    extra = [
        col for col in db_columns if col not in expected and col not in LEGACY_COLUMNS
    ]
    if extra:
        problems.append(f"columns not in the cross-match files: {extra}")

    for col, dtype in expected.items():
        if col in db_columns and db_columns[col] != dtype:
            problems.append(
                f"column {col!r} has type {db_columns[col]!r} in the database "
                f"but {dtype!r} is expected"
            )

    if len(problems) > 0:
        raise ValueError(
            f"The datamodel of table {schema}.{table.table_name} does not match "
            f"the cross-match files: {'; '.join(problems)}."
        )


def _get_version_id(
    database_uri: str,
    schema: str,
    version_table: str,
    version: str,
) -> int | None:
    """Returns the id of a cross-match version in the version table.

    Returns `None` if the version table does not exist or does not contain the
    version. Raises an error if the version appears more than once.

    """

    if not table_exists(database_uri, version_table, schema):
        return None

    with psycopg.connect(database_uri) as conn, conn.cursor() as cursor:
        cursor.execute(
            sql.SQL("SELECT id FROM {} WHERE plan = %s").format(
                sql.Identifier(schema, version_table)
            ),
            (version,),
        )
        rows = cursor.fetchall()

    if len(rows) == 0:
        return None

    if len(rows) > 1:
        raise ValueError(
            f"Version {version!r} appears more than once in table "
            f"{schema}.{version_table}."
        )

    return rows[0][0]


def _add_version(
    database_uri: str,
    schema: str,
    version_table: str,
    version: str,
) -> int:
    """Adds a cross-match version to the version table and returns its id.

    The version table is created if it does not exist.

    """

    from xmatch_rs import __version__

    table_id = sql.Identifier(schema, version_table)

    with psycopg.connect(database_uri) as conn, conn.cursor() as cursor:
        cursor.execute(
            sql.SQL(
                "CREATE TABLE IF NOT EXISTS {} "
                "(id SERIAL PRIMARY KEY, plan TEXT, tag TEXT)"
            ).format(table_id)
        )
        cursor.execute(
            sql.SQL("INSERT INTO {} (plan, tag) VALUES (%s, %s) RETURNING id").format(
                table_id
            ),
            (version, __version__),
        )
        result = cursor.fetchone()

    if result is None:
        raise RuntimeError(f"Failed to add version {version!r} to {version_table}.")

    return result[0]


def _is_column_unique(
    database_uri: str,
    table_name: str,
    column: str,
    schema: str,
) -> bool:
    """Checks whether a column has a primary key or unique constraint by itself."""

    with psycopg.connect(database_uri) as conn, conn.cursor() as cursor:
        cursor.execute(
            """
            SELECT EXISTS (
                SELECT 1
                FROM pg_index i
                JOIN pg_attribute a
                    ON a.attrelid = i.indrelid AND a.attnum = ANY(i.indkey)
                WHERE i.indrelid = %s::regclass
                    AND (i.indisprimary OR i.indisunique)
                    AND i.indnatts = 1
                    AND a.attname = %s
            )
            """,
            (f'"{schema}"."{table_name}"', column),
        )
        result = cursor.fetchone()

    return result is not None and result[0]


def _create_version_foreign_key(
    database_uri: str,
    table_name: str,
    version_table: str,
    schema: str,
    console: Console,
) -> None:
    """Creates a foreign key from ``version_id`` to the version table."""

    tbl_qual = f"{schema}.{table_name}"

    if not _is_column_unique(database_uri, version_table, "id", schema):
        console.print(
            f"[yellow][!][/] Column [blue]{schema}.{version_table}.id[/] is not a "
            "primary key or unique. Not creating the foreign key on "
            f"[blue]{tbl_qual}[/]."
        )
        return

    with psycopg.connect(database_uri) as conn:
        conn.execute(
            sql.SQL(
                "ALTER TABLE {} ADD FOREIGN KEY (version_id) REFERENCES {} (id)"
            ).format(
                sql.Identifier(schema, table_name),
                sql.Identifier(schema, version_table),
            )
        )

    console.print(f"[green][✔][/] Created foreign key on [blue]{tbl_qual}[/].")


def _check_version(
    database_uri: str,
    schema: str,
    table_name: str,
    version: str,
    version_id: int,
):
    """Checks that a table does not contain rows for a cross-match version."""

    with psycopg.connect(database_uri) as conn, conn.cursor() as cursor:
        cursor.execute(
            sql.SQL("SELECT EXISTS (SELECT 1 FROM {} WHERE version_id = %s)").format(
                sql.Identifier(schema, table_name)
            ),
            (version_id,),
        )
        result = cursor.fetchone()

    if result is not None and result[0]:
        raise ValueError(
            f"Table {schema}.{table_name} already contains entries for "
            f"cross-match version {version!r}."
        )


def _write_table(
    table: XMatchTable,
    database_uri: str,
    version_id: int,
    version_table: str,
    schema: str,
    n_workers: int,
    chunk_size: int,
    create_indices: bool,
    show_progress: bool,
    console: Console,
) -> None:
    """Creates a table, if needed, and loads the cross-match files into it."""

    tbl_qual = f"{schema}.{table.table_name}"

    if not table.exists:
        empty = polars.DataFrame(schema=_get_db_schema(table.file_schema))
        with psycopg.connect(database_uri) as conn:
            # This is SQL injection of the worst kind but we are generating it
            # and we trust the code so let's just do it.
            conn.execute(  # ty: ignore[no-matching-overload]
                create_table_sql(
                    frame=empty,
                    table_name=table.table_name,
                    schema=schema,
                )
            )

        console.print(f"[green][✔][/] Created table [blue]{tbl_qual}[/].")

    files = table.files

    if len(files) == 0:
        console.print(f"[yellow][!][/] No files to load into [blue]{tbl_qual}[/].")
    else:
        pbar = Progress(
            SpinnerColumn("bouncingBar", style="blue"),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            console=console if not console.quiet else Console(),
            transient=True,
            disable=not show_progress,
        )

        write_file_partial = functools.partial(
            _write_file_to_database,
            database_uri=database_uri,
            table_qualified=tbl_qual,
            file_schema=table.file_schema,
            columns=list(table.columns),
            version_id=version_id,
            chunk_size=chunk_size,
        )

        with Timer() as timer, pbar:
            task = pbar.add_task(f"Loading [blue]{tbl_qual}[/] ...", total=len(files))
            with multiprocessing.Pool(n_workers) as pool:
                for _ in pool.imap_unordered(write_file_partial, files):
                    pbar.update(task, advance=1)

        console.print(
            f"[green][✔][/] Loaded {len(files)} files into [blue]{tbl_qual}[/] "
            f"in {timer.elapsed:,.1f} seconds."
        )

    if not table.exists and create_indices:
        if table.primary_key is not None:
            create_primary_key_fn(
                database_uri,
                table.table_name,
                table.primary_key,
                schema=schema,
                console=console,
            )

        create_indices_fn(
            database_uri,
            table.table_name,
            table.indices,
            schema=schema,
            console=console,
        )

        _create_version_foreign_key(
            database_uri,
            table.table_name,
            version_table,
            schema=schema,
            console=console,
        )


def _write_file_to_database(
    path: pathlib.Path,
    database_uri: str,
    table_qualified: str,
    file_schema: polars.Schema,
    columns: list[str],
    version_id: int,
    chunk_size: int,
) -> None:
    """Writes a cross-match file to the database. Used for multiprocessing."""

    data = (
        polars.scan_parquet(path, schema=file_schema, hive_partitioning=False)
        .rename(RENAME_COLUMNS, strict=False)
        .with_columns(version_id=polars.lit(version_id, dtype=polars.Int32))
        .select(columns)
    )

    for df in data.collect_batches(chunk_size=chunk_size):
        df.write_database(
            table_name=table_qualified,
            connection=database_uri,
            if_table_exists="append",
            engine="adbc",
        )

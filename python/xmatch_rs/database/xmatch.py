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
CATALOG_INDICES: list[str | list[str]] = ["healpix_29", "version", "added_by"]
CATALOG_TO_INDICES: list[str | list[str]] = ["catalogid", "version"]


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
    n_workers
        The number of worker processes to use to load the files. If `None`,
        uses a single process.
    chunk_size
        The maximum number of rows to write to the database at once.
    create_indices
        Whether to create the primary key and indices on the tables that are
        created by this function. Indices are not created on existing tables.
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
        for table in tables:
            table.exists = table_exists(database_uri, table.table_name, schema)
            if not table.exists:
                continue

            _check_datamodel(database_uri, schema, table)
            _check_version(database_uri, schema, table.table_name, version)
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

    for table in tables:
        _write_table(
            table,
            database_uri,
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

    rename = {"_healpix_29": "healpix_29"}

    catalog_schema = xmatch.get_as_lazyframe(table_name=None).collect_schema()
    tables.append(
        XMatchTable(
            table_name=catalog_table,
            dataset_path=xmatch.path / "catalog" / "dataset",
            file_schema=catalog_schema,
            columns=get_sql_columns(_rename_schema(catalog_schema, rename)),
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
                columns=get_sql_columns(_rename_schema(cat_schema, rename)),
                indices=[*CATALOG_TO_INDICES, cat.primary_key],
            )
        )

    return tables


def _rename_schema(schema: polars.Schema, rename: dict[str, str]) -> polars.Schema:
    """Renames columns in a Polars schema."""

    return polars.Schema({rename.get(col, col): dtype for col, dtype in schema.items()})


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

    if extra := [col for col in db_columns if col not in expected]:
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


def _check_version(database_uri: str, schema: str, table_name: str, version: str):
    """Checks that a table does not contain rows for a cross-match version."""

    with psycopg.connect(database_uri) as conn, conn.cursor() as cursor:
        cursor.execute(
            sql.SQL("SELECT EXISTS (SELECT 1 FROM {} WHERE version = %s)").format(
                sql.Identifier(schema, table_name)
            ),
            (version,),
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
        empty = polars.DataFrame(
            schema=_rename_schema(table.file_schema, {"_healpix_29": "healpix_29"})
        )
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


def _write_file_to_database(
    path: pathlib.Path,
    database_uri: str,
    table_qualified: str,
    file_schema: polars.Schema,
    columns: list[str],
    chunk_size: int,
) -> None:
    """Writes a cross-match file to the database. Used for multiprocessing."""

    data = (
        polars.scan_parquet(path, schema=file_schema, hive_partitioning=False)
        .rename({"_healpix_29": "healpix_29"}, strict=False)
        .select(columns)
    )

    for df in data.collect_batches(chunk_size=chunk_size):
        df.write_database(
            table_name=table_qualified,
            connection=database_uri,
            if_table_exists="append",
            engine="adbc",
        )

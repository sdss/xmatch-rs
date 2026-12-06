#!/usr/bin/env python
# -*- coding: utf-8 -*-
#
# @Author: José Sánchez-Gallego (gallegoj@uw.edu)
# @Date: 2026-05-16
# @Filename: cli.py
# @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)

from __future__ import annotations

import pathlib

from typing import Literal

import click
import cloup


class NaturalOrderGroup(cloup.Group):
    """A group that lists commands in order of definition."""

    def list_commands(self, ctx):
        return self.commands.keys()


def version_callback(ctx: click.Context, _param: click.Parameter, value: bool):
    """Prints version and exits early."""

    if not value or ctx.resilient_parsing:
        return

    from xmatch_rs import __version__

    click.echo(f"xmatch-rs {__version__}")
    ctx.exit()


@cloup.group(
    cls=NaturalOrderGroup,
    context_settings={"obj": {}},
    no_args_is_help=True,
    help="CLI for xmatch-rs.",
)
@cloup.option(
    "--version",
    "-V",
    is_flag=True,
    is_eager=True,
    expose_value=False,
    callback=version_callback,
    help="Show the version and exit.",
)
def xmatch_rs_cli():
    """CLI for xmatch-rs."""

    pass


@xmatch_rs_cli.group(
    "hats",
    cls=NaturalOrderGroup,
    context_settings={"obj": {}},
    no_args_is_help=True,
    help="Routines to generate and handle HATS datasets.",
)
def hats_cli():
    """Routines to generate and handle HATS datasets."""

    pass


@hats_cli.command("convert")
@cloup.argument(
    "data_paths",
    nargs=-1,
    required=True,
)
@cloup.argument(
    "collection_path",
    type=cloup.Path(exists=False, path_type=pathlib.Path),
)
@cloup.option(
    "--schema",
    type=cloup.Path(exists=True, path_type=pathlib.Path, dir_okay=False),
    help="Path to the catalogue schema YAML file.",
)
@cloup.option(
    "--format",
    type=cloup.Choice(["csv", "parquet"]),
    default=None,
    help="Input format. If omitted, inferred from the input files.",
)
@cloup.option(
    "--reference-order",
    type=int,
    default=29,
    show_default=True,
    help="Reference HEALPix order for the _healpix column.",
)
@cloup.option_group(
    "Partitioning options",
    "Options to control how the dataset is partitioned into HEALPix pixels.",
    cloup.option(
        "--initial-order",
        type=int,
        default=2,
        show_default=True,
        help="Initial HEALPix order used for partitioning.",
    ),
    cloup.option(
        "--max-order",
        type=int,
        default=None,
        help="Maximum HEALPix order for adaptive tiling.",
    ),
    cloup.option(
        "--max-rows-per-pixel",
        type=int,
        default=1_000_000,
        show_default=True,
        help="Maximum number of rows per pixel.",
    ),
    cloup.option(
        "--max-kilobytes-per-pixel",
        type=int,
        default=None,
        help="Maximum number of kilobytes per pixel.",
    ),
    cloup.option(
        "--n-workers",
        "-w",
        type=int,
        default=None,
        help=(
            "Number of worker processes to use. If not provided, automatically "
            "determined based on the number of CPU cores and the task being run."
        ),
    ),
)
@cloup.option_group(
    "Rechunk options",
    "Options to control object catalogue rechunking.",
    cloup.option(
        "--rechunk/--no-rechunk",
        default=True,
        help="Whether to rechunk the object catalogue after partitioning.",
    ),
    cloup.option(
        "--max-rows-per-file", type=int, help="Maximum number of rows per file."
    ),
    cloup.option(
        "--max-kilobytes-per-file",
        type=int,
        help="Maximum number of kilobytes per file.",
    ),
)
@cloup.option_group(
    "Primary key index",
    "Options to control the creation of a primary key index.",
    cloup.option(
        "--create-primary-key-index/--no-create-primary-key-index",
        default=True,
        help="Whether to create an index on the catalogue primary key column.",
    ),
    cloup.option(
        "--primary-key-column",
        type=str,
        help="Column that contains the primary key. If not provided, "
        "the primary key column will be inferred from the schema.",
    ),
    cloup.option(
        "--extra-index-columns",
        type=str,
        default="",
        help=("Comma-separated list of additional columns to include in the index."),
    ),
    cloup.option(
        "--check-index-duplicates/--no-check-index-duplicates",
        default=False,
        help="Whether to check for duplicate entries in the primary key index. "
        "This may lead to high memory use for large datasets.",
    ),
    cloup.option(
        "--sort-index",
        is_flag=True,
        default=False,
        help="Whether to sort the primary key index by the primary key column. "
        "Sorting can cause OOM errors for large datasets, so it is disabled by "
        "default.",
    ),
)
@cloup.option(
    "--dynamic-planning/--no-dynamic-planning",
    default=True,
    help="Enable/disable dynamic conversion planning.",
)
@cloup.option_group(
    "Logging options",
    "Options to control logging output.",
    cloup.option(
        "--show-progress/--no-show-progress",
        default=True,
        help="Enable/disable progress tracking.",
    ),
    cloup.option(
        "--quiet",
        "-q",
        is_flag=True,
        default=False,
        help="Suppress logging output.",
    ),
    cloup.option(
        "--verbose",
        "-v",
        is_flag=True,
        default=False,
        help="Enable verbose logging output.",
    ),
    constraint=cloup.constraints.mutually_exclusive,
)
@cloup.option(
    "--overwrite",
    is_flag=True,
    default=False,
    help="Allow overwriting existing output directory.",
)
def convert(
    data_paths: tuple[str, ...],
    collection_path: pathlib.Path,
    schema: pathlib.Path | None,
    format: Literal["csv", "parquet"] | None,
    initial_order: int,
    reference_order: int,
    max_order: int | None,
    max_rows_per_pixel: int | None,
    max_kilobytes_per_pixel: int | None,
    rechunk: bool,
    max_rows_per_file: int | None,
    max_kilobytes_per_file: int | None,
    create_primary_key_index: bool,
    primary_key_column: str | None,
    extra_index_columns: str,
    check_index_duplicates: bool,
    sort_index: bool,
    n_workers: int | None,
    dynamic_planning: bool,
    show_progress: bool,
    quiet: bool,
    verbose: bool,
    overwrite: bool,
):
    """Convert a dataset to HATS format."""

    from xmatch_rs.hats import HATS
    from xmatch_rs.tools import get_xmatch_rs_logger

    log = get_xmatch_rs_logger("xmatch_rs.cli.convert")

    if verbose:
        log.set_level(10)
    elif quiet:
        log.set_level(40)
    else:
        log.set_level(20)

    extra_index_columns_list = (
        extra_index_columns.strip().split(",")
        if extra_index_columns.strip() != ""
        else []
    )

    HATS.convert_to_hats(
        data_path=list(data_paths),
        collection_path=collection_path,
        schema=schema,
        format=format,
        initial_order=initial_order,
        reference_order=reference_order,
        max_order=max_order,
        max_rows_per_pixel=max_rows_per_pixel,
        max_kilobytes_per_pixel=max_kilobytes_per_pixel,
        rechunk=rechunk,
        max_rows_per_file=max_rows_per_file,
        max_kilobytes_per_file=max_kilobytes_per_file,
        n_workers=n_workers,
        dynamic_planning=dynamic_planning,
        show_progress=show_progress if not quiet else False,
        log=log,
        overwrite=overwrite,
        create_primary_key_index=create_primary_key_index,
        primary_key_column=primary_key_column,
        extra_index_columns=extra_index_columns_list,
        check_index_duplicates=check_index_duplicates,
        sort_index=sort_index,
    )


@hats_cli.command("create-index")
@cloup.argument(
    "collection_path",
    type=cloup.Path(exists=True, path_type=pathlib.Path, file_okay=False),
)
@cloup.argument("index_column", type=str)
@cloup.option(
    "--index-name",
    "-n",
    type=str,
    help="Name of the index to create. Defaults to 'index_<INDEX_COLUMN>'.",
)
@cloup.option(
    "--extra-columns",
    "-e",
    type=str,
    default="",
    help="Additional columns to include in the index, separated by commas. "
    "These columns will be included in the index file.",
)
@cloup.option(
    "--mode",
    "-m",
    type=cloup.Choice(["sequential", "full"]),
    default="sequential",
    show_default=True,
    help="Mode to use for creating the index.",
)
@cloup.option(
    "--check-duplicates/--no-check-duplicates",
    default=False,
    help=("Whether to check for duplicate entries in the index."),
)
@cloup.option(
    "--sort",
    is_flag=True,
    default=False,
    help="Whether to sort the index by the index column. Sorting can cause OOM errors "
    "for large datasets, so it is disabled by default.",
)
@cloup.option(
    "--max-rows-per-file",
    type=int,
    help="The maximum number of rows per file when chunking the index.",
)
@cloup.option(
    "--max-kilobytes-per-file",
    type=int,
    help="The maximum number of kilobytes per file when chunking the index.",
)
@cloup.option(
    "--overwrite",
    is_flag=True,
    default=False,
    help="Allow overwriting existing index dataset.",
)
def create_index(
    collection_path: pathlib.Path,
    index_column: str,
    index_name: str | None,
    extra_columns: str,
    mode: Literal["sequential", "full"],
    check_duplicates: bool = False,
    sort: bool = False,
    max_rows_per_file: int | None = None,
    max_kilobytes_per_file: int | None = None,
    overwrite: bool = False,
):
    """Creates an index dataset from the object catalogue."""

    from xmatch_rs.hats import HATS

    index_column = index_column.lower()
    index_name = index_name or f"index_{index_column.lower()}"

    hats = HATS(collection_path)

    hats.create_index(
        index_name=index_name,
        index_column=index_column,
        extra_columns=extra_columns.strip().split(","),
        check_duplicates=check_duplicates,
        max_rows_per_file=max_rows_per_file,
        max_kilobytes_per_file=max_kilobytes_per_file,
        mode=mode,
        overwrite=overwrite,
        sort=sort,
    )


@hats_cli.command("create-margin")
@cloup.argument(
    "collection_path",
    type=cloup.Path(exists=True, path_type=pathlib.Path, file_okay=False),
)
@cloup.argument("buffer", type=int)
@cloup.option(
    "--margin-name",
    "-n",
    type=str,
    help="Name of the margin cache to create. Defaults to 'margin_<BUFFER>arcsec'.",
)
@cloup.option(
    "--default-margin",
    is_flag=True,
    default=False,
    help="Sets the margin cache as the default margin in the collection properties.",
)
@cloup.option(
    "--n-workers",
    "-w",
    type=int,
    default=None,
    help=(
        "Number of worker processes to use. If not provided, automatically "
        "determined based on the number of CPU cores."
    ),
)
@cloup.option(
    "--show-progress/--no-show-progress",
    default=True,
    help="Enable/disable progress tracking.",
)
@cloup.option(
    "--quiet",
    "-q",
    is_flag=True,
    default=False,
    help="Suppress logging output.",
)
@cloup.option(
    "--overwrite",
    is_flag=True,
    default=False,
    help="Allow overwriting existing margin cache.",
)
def create_margin(
    collection_path: pathlib.Path,
    buffer: int,
    margin_name: str | None = None,
    default_margin: bool = False,
    n_workers: int | None = None,
    show_progress: bool = True,
    quiet: bool = False,
    overwrite: bool = False,
):
    """Creates a margin cache for a HATS collection."""

    from xmatch_rs.hats import HATS

    margin_name = margin_name or f"margin_{int(buffer)}arcsec"

    hats = HATS(collection_path)

    hats.create_margin_cache(
        margin_name=margin_name,
        buffer=buffer,
        n_workers=n_workers,
        show_progress=show_progress,
        quiet=quiet,
        overwrite=overwrite,
        default_margin=default_margin,
    )


@xmatch_rs_cli.group(
    "schema",
    cls=NaturalOrderGroup,
    context_settings={"obj": {}},
    no_args_is_help=True,
    help="Handle catalogue schemas.",
)
def schema_cli():
    """Handle catalogue schemas."""

    pass


@schema_cli.command("validate")
@cloup.argument(
    "schema_path",
    type=cloup.Path(exists=True, path_type=pathlib.Path, dir_okay=False),
)
@cloup.option(
    "--verbose",
    "-v",
    is_flag=True,
    default=False,
    help="Show detailed output.",
)
def validate_schema(schema_path: pathlib.Path, verbose: bool = False):
    """Validates a catalogue schema YAML file."""

    from pydantic import ValidationError

    from xmatch_rs import console
    from xmatch_rs.schema import Schema

    try:
        Schema(schema_path)
    except ValidationError as err:
        console.print(f"[red]Schema validation failed for {schema_path!s}[/]:\n{err}")
        raise click.exceptions.Exit(65)  # Data format error.

    if verbose:
        print(f"Schema {schema_path} is valid.")


@schema_cli.command("generate")
@cloup.argument(
    "DATA_PATH",
    type=cloup.Path(exists=True, path_type=pathlib.Path),
    required=False,
)
@cloup.option(
    "--output-path",
    "-o",
    type=cloup.Path(exists=False, path_type=pathlib.Path, dir_okay=False),
    help="Path to save the generated schema YAML file. If not provided, "
    "the schema will be printed to stdout.",
)
@cloup.option(
    "--format",
    type=cloup.Choice(["csv", "parquet", "fits"]),
    default=None,
    help="Data format. If not provided, inferred from the file extension.",
)
@cloup.option(
    "--skip-optional/--no-skip-optional",
    default=False,
    help="Whether to skip optional fields and set them to their default value.",
)
@cloup.option(
    "--csv-has-header",
    is_flag=True,
    default=True,
    help="For CSV files, whether the first row contains column names.",
)
@cloup.option(
    "--csv-delimiter",
    type=str,
    default=",",
    show_default=True,
    help="Delimiter to use for CSV files.",
)
@cloup.option(
    "--csv-comment-prefix",
    type=str,
    default="#",
    show_default=True,
    help="Comment prefix to use for CSV files.",
)
@cloup.option(
    "--csv-null-values",
    type=str,
    multiple=True,
    default=("null",),
    help="A list of strings that should be interpreted as null values for CSV files.",
)
def generate_schema(
    data_path: pathlib.Path | None = None,
    format: Literal["csv", "parquet", "fits"] | None = None,
    output_path: pathlib.Path | None = None,
    skip_optional: bool = False,
    csv_has_header: bool = True,
    csv_delimiter: str = ",",
    csv_comment_prefix: str = "#",
    csv_null_values: tuple[str, ...] = ("null",),
):
    """Generates a catalogue schema YAML file from a sample dataset."""

    import yaml

    from xmatch_rs import console
    from xmatch_rs.schema import generate_schema

    schema_model = generate_schema(
        data_path,
        format=format,
        skip_optional=skip_optional,
        csv_has_header=csv_has_header,
        csv_delimiter=csv_delimiter,
        csv_comment_prefix=csv_comment_prefix,
        csv_null_values=list(csv_null_values),
    )

    if schema_model is None:
        console.print("[red]Failed to generate schema.[/red]")
        raise click.exceptions.Exit(1)

    if output_path:
        output_path = pathlib.Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, "w") as f:
            yaml.dump(
                schema_model.model_dump(mode="json"),
                f,
                sort_keys=False,
                indent=2,
            )

        console.print(f"[green]Schema saved to {output_path!s}[/]")
        return

    print(yaml.dump(schema_model.model_dump(mode="json"), sort_keys=False, indent=2))


@xmatch_rs_cli.group(
    "database",
    cls=NaturalOrderGroup,
    context_settings={"obj": {}},
    no_args_is_help=True,
    help="Handle database operations.",
)
def database_cli():
    """Handle database operations."""

    pass


@database_cli.command("load-hats")
@cloup.argument(
    "DATABASE_URI",
    type=str,
    help="URI of the database to load the HATS collection into.",
)
@cloup.argument(
    "HATS_COLLECTION_PATH",
    type=cloup.Path(
        exists=True,
        path_type=pathlib.Path,
        file_okay=False,
    ),
    help="Path to the HATS collection directory.",
)
@cloup.option(
    "--table",
    type=str,
    required=False,
    help="Name of the table to load the HATS collection into.",
)
@cloup.option(
    "--schema",
    type=str,
    required=False,
    help="Name of the schema to load the HATS collection into.",
)
@cloup.option(
    "--create-table/--no-create-table",
    default=True,
    help="Whether to create the table if it does not exist.",
)
@cloup.option(
    "--create-primary-key/--no-create-primary-key",
    default=True,
    help="Whether to create the primary key on the loaded table.",
)
@cloup.option(
    "--create-indices/--no-create-indices",
    default=True,
    help="Whether to create the indices on the loaded table.",
)
@cloup.option(
    "--n-workers",
    "-w",
    type=int,
    default=None,
    help=("Number of worker processes to use."),
)
@cloup.option(
    "--quiet",
    "-q",
    is_flag=True,
    default=False,
    help="Suppress logging output.",
)
def database_load_hats(
    database_uri: str,
    hats_collection_path: pathlib.Path,
    n_workers: int | None = None,
    quiet: bool = False,
    table: str | None = None,
    schema: str | None = None,
    create_table: bool = True,
    create_primary_key: bool = True,
    create_indices: bool = True,
):
    """Load a HATS collection into the database."""

    from xmatch_rs.database.load import write_hats_dataset_to_database
    from xmatch_rs.hats.hats import HATS

    hats = HATS(hats_collection_path)

    write_hats_dataset_to_database(
        hats=hats,
        database_uri=database_uri,
        schema=schema,
        table_name=table,
        create_table=create_table,
        create_primary_key=create_primary_key,
        create_indices=create_indices,
        n_workers=n_workers,
        quiet=quiet,
    )


@database_cli.command("load-xmatch")
@cloup.argument(
    "DATABASE_URI",
    type=str,
    help="URI of the database to load the cross-match into.",
)
@cloup.argument(
    "XMATCH_PATH",
    type=cloup.Path(exists=True, path_type=pathlib.Path, file_okay=False),
    help="Path to the cross-match product directory.",
)
@cloup.option(
    "--schema",
    type=str,
    default="catalogdb",
    show_default=True,
    help="Name of the schema for the catalog and catalog_to tables.",
)
@cloup.option(
    "--catalog-table",
    type=str,
    default="catalog",
    show_default=True,
    help="Name of the catalog table. catalog_to tables are named "
    "<CATALOG_TABLE>_to_<catalogue>.",
)
@cloup.option(
    "--version-table",
    type=str,
    default="version",
    show_default=True,
    help="Name of the table, in --schema, where cross-match versions are stored.",
)
@cloup.option(
    "--chunk-size",
    type=int,
    default=1_000_000,
    show_default=True,
    help="Maximum number of rows to write at a time.",
)
@cloup.option(
    "--create-indices/--no-create-indices",
    default=True,
    help="Whether to create the primary key, indices, and foreign key to the "
    "version table on newly created tables.",
)
@cloup.option(
    "--n-workers",
    "-w",
    type=int,
    default=None,
    help="Number of worker processes to use.",
)
@cloup.option(
    "--quiet",
    "-q",
    is_flag=True,
    default=False,
    help="Suppress logging output.",
)
def database_load_xmatch(
    database_uri: str,
    xmatch_path: pathlib.Path,
    schema: str = "catalogdb",
    catalog_table: str = "catalog",
    version_table: str = "version",
    chunk_size: int = 1_000_000,
    create_indices: bool = True,
    n_workers: int | None = None,
    quiet: bool = False,
):
    """Load a cross-match product into the database.

    Adds the cross-match version to the version table and creates the catalog and
    catalog_to tables if they do not exist, or appends to them. Fails before
    loading anything if the cross-match version is already in the database or the
    datamodel of the existing tables does not match.

    """

    from xmatch_rs.xmatch.xmatch import XMatch

    if not (xmatch_path / "xmatch.yaml").exists():
        raise click.UsageError(
            f"{xmatch_path!s} does not contain a cross-match product."
        )

    xm = XMatch(xmatch_path, quiet=True, logfile=False)

    try:
        xm.load_to_database(
            database_uri,
            schema=schema,
            catalog_table=catalog_table,
            version_table=version_table,
            n_workers=n_workers,
            chunk_size=chunk_size,
            create_indices=create_indices,
            show_progress=not quiet,
            quiet=quiet,
        )
    except (ValueError, RuntimeError, ConnectionError) as err:
        raise click.ClickException(str(err))


@database_cli.command("copy-table")
@cloup.argument(
    "SOURCE_DATABASE_URI",
    type=str,
    help="URI of the source database containing the table to copy.",
)
@cloup.argument(
    "TARGET_DATABASE_URI",
    type=str,
    help="URI of the target database to copy the table into.",
)
@cloup.argument(
    "TABLE_NAME",
    type=str,
    help="Name of the table to copy.",
)
@cloup.option(
    "--source-table",
    type=str,
    required=False,
    help="Name of the source table. Defaults to the same as TABLE_NAME.",
)
@cloup.option(
    "--source-schema",
    type=str,
    required=False,
    help="Name of the schema containing the table to copy. "
    "Defaults to the public schema.",
)
@cloup.option(
    "--target-table",
    type=str,
    required=False,
    help="Name of the target table. Defaults to the same as TABLE_NAME.",
)
@cloup.option(
    "--target-schema",
    type=str,
    required=False,
    help="Name of the schema to copy the table into. Defaults to the public schema.",
)
@cloup.option(
    "--create-primary-key/--no-create-primary-key",
    default=True,
    help="Whether to create the primary key on the loaded table.",
)
@cloup.option(
    "--create-indices/--no-create-indices",
    default=True,
    help="Whether to create the indices on the loaded table.",
)
@cloup.option(
    "--quiet",
    "-q",
    is_flag=True,
    default=False,
    help="Suppress logging output.",
)
def copy_table(
    source_database_uri: str,
    target_database_uri: str,
    table_name: str,
    source_table: str | None = None,
    source_schema: str | None = None,
    target_table: str | None = None,
    target_schema: str | None = None,
    create_primary_key: bool = True,
    create_indices: bool = True,
    quiet: bool = False,
) -> None:
    """Copies a table from one database to another."""

    from xmatch_rs.database.tools import copy_table as copy_table_fn

    copy_table_fn(
        source_uri=source_database_uri,
        target_uri=target_database_uri,
        table_name=source_table or table_name,
        schema=source_schema or "public",
        target_table_name=target_table or table_name,
        target_schema=target_schema or "public",
        create_primary_key=create_primary_key,
        create_indices=create_indices,
        quiet=quiet,
    )


@database_cli.command("download-table")
@cloup.argument(
    "DATABASE_URI",
    type=str,
    help="URI of the database containing the table to download.",
)
@cloup.argument(
    "TABLE_NAME",
    type=str,
    help="Name of the table to download.",
)
@cloup.argument(
    "OUTPUT_PATH",
    type=cloup.Path(exists=False, path_type=pathlib.Path),
    help="Path to save the downloaded table.",
)
@cloup.option(
    "--schema",
    type=str,
    required=False,
    help="Name of the schema containing the table to download. "
    "Defaults to the public schema.",
)
@cloup.option(
    "--chunk-size",
    type=int,
    required=False,
    default=10_000_000,
    help="Number of rows to download at a time. Defaults to 10_000_000 rows.",
)
@cloup.option(
    "--quiet",
    "-q",
    is_flag=True,
    default=False,
    help="Suppress logging output.",
)
@cloup.option(
    "--overwrite",
    is_flag=True,
    default=False,
    help="Whether to overwrite existing files.",
)
@cloup.option(
    "--skip-existing/--no-skip-existing",
    default=True,
    help="Whether to skip downloading if the output file already exists.",
)
@cloup.option(
    "--use-copy/--no-use-copy",
    default=None,
    help="Whether to use the COPY command for faster downloads. If not specified, "
    "the best mode will be decided automatically based on the table size.",
)
def download_table(
    database_uri: str,
    table_name: str,
    output_path: pathlib.Path,
    schema: str | None = None,
    chunk_size: int = 10_000_000,
    quiet: bool = False,
    overwrite: bool = False,
    skip_existing: bool = True,
    use_copy: bool | None = None,
) -> None:
    """Downloads a table from the specified database."""

    from xmatch_rs.database.tools import download_table_from_db as download_table_fn

    download_table_fn(
        database_uri=database_uri,
        table_name=table_name,
        output_path=output_path,
        schema=schema or "public",
        chunk_size=chunk_size,
        quiet=quiet,
        overwrite=overwrite,
        skip_existing=skip_existing,
        use_copy=use_copy,
    )


@database_cli.command("load-table")
@cloup.argument(
    "DATABASE_URI",
    type=str,
    help="URI of the database containing the table to download.",
)
@cloup.argument(
    "TABLE_NAME",
    type=str,
    help="Name of the table to download.",
)
@cloup.argument(
    "DATA_PATH",
    type=cloup.Path(exists=True, path_type=pathlib.Path),
    nargs=-1,
    help="Path to the directory containing the data to load, in Parquet format.",
)
@cloup.option(
    "--schema",
    type=str,
    required=False,
    help="Name of the schema containing the table to download. "
    "Defaults to the public schema.",
)
@cloup.option(
    "--chunk-size",
    type=int,
    required=False,
    default=1_000_000,
    help="Number of rows to load at a time. Defaults to 1_000_000 rows.",
)
@cloup.option(
    "--create-table/--no-create-table",
    default=True,
    help="Whether to create the table if it does not exist.",
)
@cloup.option(
    "--primary-key",
    type=str,
    help="Name of the primary key column for the table.",
)
@cloup.option(
    "--index",
    type=str,
    multiple=True,
    help="Create an index on this column. Can be specified multiple times.",
)
@cloup.option(
    "--quiet",
    "-q",
    is_flag=True,
    default=False,
    help="Suppress logging output.",
)
def load_table(
    database_uri: str,
    table_name: str,
    data_path: tuple[pathlib.Path, ...],
    schema: str | None = None,
    chunk_size: int = 10_000_000,
    create_table: bool = True,
    quiet: bool = False,
    primary_key: str | None = None,
    index: tuple[str, ...] = (),
) -> None:
    """Loads a table into the specified database from a directory of Parquet files."""

    from xmatch_rs.database.load import write_parquet_to_database

    write_parquet_to_database(
        frame=list(data_path),
        database_uri=database_uri,
        table_name=table_name,
        schema=schema or "public",
        chunk_size=chunk_size,
        quiet=quiet,
        create_table=create_table,
        primary_key=primary_key,
        indices=list(index),
    )


@xmatch_rs_cli.group(
    "xmatch",
    cls=NaturalOrderGroup,
    context_settings={"obj": {}},
    no_args_is_help=True,
    help="Create and run cross-match products.",
)
def xmatch_cli():
    """Create and run cross-match products."""

    pass


@xmatch_cli.command("add")
@cloup.argument(
    "XMATCH_PATH",
    type=cloup.Path(path_type=pathlib.Path, file_okay=False),
    help="Path to the cross-match product directory. Created if it does not exist.",
)
@cloup.argument(
    "HATS_PATH",
    type=cloup.Path(exists=True, path_type=pathlib.Path, file_okay=False),
    help="Path to the HATS collection of the catalogue to add.",
)
@cloup.option_group(
    "Catalogue options",
    cloup.option(
        "--name",
        type=str,
        default=None,
        help="Name of the catalogue. Defaults to the short name in the HATS schema.",
    ),
    cloup.option(
        "--schema",
        type=cloup.Path(exists=True, path_type=pathlib.Path, dir_okay=False),
        default=None,
        help="Path to the catalogue schema. Defaults to the schema in the "
        "HATS collection.",
    ),
    cloup.option(
        "--skip-phase",
        "skip_phases",
        type=cloup.Choice(["1", "2", "3"]),
        multiple=True,
        help="Phase to skip. Can be passed multiple times.",
    ),
    cloup.option(
        "--join-paths",
        type=cloup.Path(exists=True, path_type=pathlib.Path, dir_okay=False),
        default=None,
        help="YAML or JSON file with a list of phase 1 join paths.",
    ),
    cloup.option(
        "--query-radius",
        type=float,
        default=1.0,
        show_default=True,
        help="Phase 2 query radius, in arcseconds.",
    ),
    cloup.option(
        "--n-workers",
        "-w",
        type=int,
        default=None,
        help="Number of workers to use for each phase.",
    ),
)
@cloup.option_group(
    "Options to create a new cross-match product",
    cloup.option(
        "--version",
        "xmatch_version",
        type=str,
        default=None,
        help="Version of the cross-match product.",
    ),
    cloup.option(
        "--epoch",
        type=float,
        default=None,
        help="Epoch of the cross-match coordinates, as Julian year.",
    ),
    cloup.option(
        "--pixelation-order",
        type=int,
        default=None,
        help="HEALPix order used to pixelate the sky.",
    ),
    cloup.option(
        "--run-id",
        type=int,
        default=None,
        help="Run ID shared by every catalogue in the product (100-1023). If "
        "provided for an existing product, it must match the product run ID.",
    ),
)
def xmatch_add(
    xmatch_path: pathlib.Path,
    hats_path: pathlib.Path,
    name: str | None = None,
    run_id: int | None = None,
    schema: pathlib.Path | None = None,
    skip_phases: tuple[str, ...] = (),
    join_paths: pathlib.Path | None = None,
    query_radius: float = 1.0,
    n_workers: int | None = None,
    xmatch_version: str | None = None,
    epoch: float | None = None,
    pixelation_order: int | None = None,
):
    """Adds a catalogue to a cross-match product.

    If the cross-match product does not exist, it is created and --version,
    --epoch, --pixelation-order, and --run-id must be provided.

    """

    import yaml

    from xmatch_rs.xmatch.xmatch import XMatch

    is_new = not (xmatch_path / "xmatch.yaml").exists()
    if is_new:
        missing = [
            option
            for option, value in [
                ("--version", xmatch_version),
                ("--epoch", epoch),
                ("--pixelation-order", pixelation_order),
                ("--run-id", run_id),
            ]
            if value is None
        ]
        if len(missing) > 0:
            raise click.UsageError(
                f"{xmatch_path!s} does not contain a cross-match product. "
                f"Missing options to create it: {', '.join(missing)}."
            )
    elif run_id is not None:
        from xmatch_rs.xmatch.models import XMatchModel

        product_run_id = XMatchModel.read(xmatch_path / "xmatch.yaml").run_id
        if run_id != product_run_id:
            raise click.UsageError(
                f"--run-id {run_id} does not match the run ID of the product "
                f"({product_run_id})."
            )

    join_paths_data: list[dict] = []
    if join_paths is not None:
        with open(join_paths) as f:
            join_paths_data = yaml.safe_load(f) or []
        if not isinstance(join_paths_data, list):
            raise click.BadParameter(
                "Join paths file must contain a list.",
                param_hint="--join-paths",
            )

    try:
        xm = XMatch(
            xmatch_path,
            version=xmatch_version,
            epoch=epoch,
            pixelation_order=pixelation_order,
            run_id=run_id,
            logfile=False,
        )
    except ValueError as err:
        raise click.ClickException(str(err))

    try:
        xm.add_catalogue(
            hats_path,
            name=name,
            schema_path=schema,
            skip_phases=[int(phase) for phase in skip_phases] or None,
            join_paths=join_paths_data,
            query_radius=query_radius,
            n_workers=n_workers,
        )
    except ValueError as err:
        raise click.ClickException(str(err))

    cat_model = xm.model.catalogues[-1]
    phases = ", ".join(str(phase.phase) for phase in cat_model.phases)
    click.echo(
        f"Added catalogue {cat_model.name!r} to {xmatch_path!s} "
        f"(run_id={xm.model.run_id}, phases: {phases})."
    )


@xmatch_cli.command("run")
@cloup.argument(
    "XMATCH_PATH",
    type=cloup.Path(exists=True, path_type=pathlib.Path, file_okay=False),
    help="Path to the cross-match product directory.",
)
@cloup.option(
    "--delete-temporary",
    is_flag=True,
    default=False,
    help="Delete existing temporary files before processing each catalogue.",
)
@cloup.option(
    "--skip-checks",
    is_flag=True,
    default=False,
    help="Skip the checks for existing entries and temporary files.",
)
@cloup.option(
    "--n-workers",
    "-w",
    type=int,
    default=None,
    help="Number of workers for phase 4. Overrides phase_4.n_workers in xmatch.yaml. "
    "If neither is set, defaults to the number of CPUs. The workers for phases 1-3 "
    "are set per catalogue in xmatch.yaml.",
)
@cloup.option(
    "--skip-phase-4",
    is_flag=True,
    default=False,
    help="Do not run phase 4 after the catalogues. The product keeps its "
    "provisional catalogids until 'xmatch run-phase-4' is run.",
)
@cloup.option_group(
    "Logging options",
    cloup.option(
        "--log-level",
        "-l",
        type=cloup.Choice(
            ["trace", "debug", "info", "warning", "error", "critical"],
            case_sensitive=False,
        ),
        default="info",
        show_default=True,
        help="Console logging level. 'trace' also enables trace logging "
        "from the Rust code.",
    ),
    cloup.option(
        "--quiet",
        "-q",
        is_flag=True,
        default=False,
        help="Suppress all console logging output. Overrides --log-level.",
    ),
    cloup.option(
        "--log-file",
        type=cloup.Path(path_type=pathlib.Path, dir_okay=False),
        default=None,
        help="Path to the log file. Relative paths are relative to the "
        "cross-match product. Defaults to "
        "~/.local/share/xmatch_rs/logs/xmatch_<version>.log.",
    ),
    cloup.option(
        "--no-log-file",
        is_flag=True,
        default=False,
        help="Do not write a log file.",
    ),
    cloup.option(
        "--trace",
        is_flag=True,
        default=False,
        help="Enable trace logging from the Rust code to the log file. "
        "May add some overhead.",
    ),
)
def xmatch_run(
    xmatch_path: pathlib.Path,
    delete_temporary: bool = False,
    skip_checks: bool = False,
    n_workers: int | None = None,
    skip_phase_4: bool = False,
    log_level: str = "info",
    quiet: bool = False,
    log_file: pathlib.Path | None = None,
    no_log_file: bool = False,
    trace: bool = False,
):
    """Runs the cross-match for all the incomplete catalogues in a product."""

    from xmatch_rs.xmatch.xmatch import XMatch

    if not (xmatch_path / "xmatch.yaml").exists():
        raise click.UsageError(
            f"{xmatch_path!s} does not contain a cross-match product."
        )

    if log_file is not None and no_log_file:
        raise click.UsageError("--log-file and --no-log-file are mutually exclusive.")

    xm = XMatch(
        xmatch_path,
        logfile=False if no_log_file else log_file,
        log_level="critical" if quiet else log_level,
        trace=trace or log_level.lower() == "trace",
    )

    xm.run(
        delete_temporary=delete_temporary,
        skip_checks=skip_checks,
        n_workers_phase_4=n_workers,
        run_phase_4=not skip_phase_4,
    )


def _open_xmatch(
    xmatch_path: pathlib.Path,
    log_level: str = "info",
    quiet: bool = False,
):
    from xmatch_rs.xmatch.xmatch import XMatch

    if not (xmatch_path / "xmatch.yaml").exists():
        raise click.UsageError(
            f"{xmatch_path!s} does not contain a cross-match product."
        )

    return XMatch(
        xmatch_path,
        logfile=False,
        log_level="critical" if quiet else log_level,
    )


@xmatch_cli.command("run-phase-4")
@cloup.argument(
    "XMATCH_PATH",
    type=cloup.Path(exists=True, path_type=pathlib.Path, file_okay=False),
    help="Path to the cross-match product directory.",
)
@cloup.option(
    "--n-workers",
    "-w",
    type=int,
    default=None,
    help="Number of workers. Overrides phase_4.n_workers in xmatch.yaml. If neither "
    "is set, defaults to the number of CPUs.",
)
@cloup.option(
    "--no-check",
    is_flag=True,
    default=False,
    help="Do not check the invariants of the product after phase 4.",
)
@cloup.option(
    "--quiet",
    "-q",
    is_flag=True,
    default=False,
    help="Suppress console logging output.",
)
def xmatch_run_phase_4(
    xmatch_path: pathlib.Path,
    n_workers: int | None = None,
    no_check: bool = False,
    quiet: bool = False,
):
    """Runs phase 4 (stable catalogids) alone.

    Replaces the provisional catalogids with stable ones. Use it to resume
    after a failure in phase 4.

    """

    xm = _open_xmatch(xmatch_path, quiet=quiet)

    if not all(cat.complete for cat in xm.model.catalogues):
        raise click.ClickException(
            "Not all catalogues are complete. Run 'xmatch run' first."
        )

    xm.run_phase_4(n_workers=n_workers, check=not no_check)


@xmatch_cli.command("check-phase-4")
@cloup.argument(
    "XMATCH_PATH",
    type=cloup.Path(exists=True, path_type=pathlib.Path, file_okay=False),
    help="Path to the cross-match product directory.",
)
@cloup.option(
    "--n-workers",
    "-w",
    type=int,
    default=None,
    help="Number of workers. Overrides phase_4.n_workers in xmatch.yaml. If neither "
    "is set, defaults to the number of CPUs.",
)
@cloup.option(
    "--quiet",
    "-q",
    is_flag=True,
    default=False,
    help="Suppress console logging output.",
)
def xmatch_check_phase_4(
    xmatch_path: pathlib.Path,
    n_workers: int | None = None,
    quiet: bool = False,
):
    """Checks the invariants of a product after phase 4.

    Checks that the catalogids are unique and stable, that every catalog_to
    catalogid is in catalog, that minted sdss_ids are valid, and that every
    previous sdss_id is carried or retired exactly once. Exits with an error
    if an invariant fails.

    """

    xm = _open_xmatch(xmatch_path, quiet=quiet)

    try:
        xm.check_phase_4(n_workers=n_workers)
    except Exception as err:
        raise click.ClickException(str(err))

    click.echo("All phase 4 invariants hold.")


@xmatch_cli.command("build-links")
@cloup.argument(
    "XMATCH_PATH",
    type=cloup.Path(exists=True, path_type=pathlib.Path, file_okay=False),
    help="Path to the cross-match product directory.",
)
@cloup.option(
    "--overwrite",
    is_flag=True,
    default=False,
    help="Delete existing links and build them again.",
)
@cloup.option(
    "--n-workers",
    "-w",
    type=int,
    default=None,
    help="Number of workers. Overrides phase_4.n_workers in xmatch.yaml. If neither "
    "is set, defaults to the number of CPUs.",
)
@cloup.option(
    "--quiet",
    "-q",
    is_flag=True,
    default=False,
    help="Suppress console logging output.",
)
def xmatch_build_links(
    xmatch_path: pathlib.Path,
    overwrite: bool = False,
    n_workers: int | None = None,
    quiet: bool = False,
):
    """Builds the links to previous sdss_ids.

    Links are built from the phase_4 configuration in xmatch.yaml: from
    the Parquet copy of sdss_id_to_catalog (bootstrap) or from a previous
    product. No database access is needed.

    """

    xm = _open_xmatch(xmatch_path, quiet=quiet)

    try:
        built = xm.build_links(overwrite=overwrite, n_workers=n_workers)
    except Exception as err:
        raise click.ClickException(str(err))

    if not built:
        raise click.ClickException(
            "The product does not define phase_4.bootstrap or phase_4.previous_product."
        )

    click.echo(f"Links written to {xmatch_path / 'links'!s}.")

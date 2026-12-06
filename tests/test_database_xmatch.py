#!/usr/bin/env python
# -*- coding: utf-8 -*-
#
# @Filename: test_database_xmatch.py
# @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)

"""Tests for loading a cross-match product into the database.

The tests that need a database only run if the ``XMATCH_RS_TEST_DATABASE_URI``
environment variable points to a PostgreSQL database where the user can create
schemas. Each test uses its own schema, which is dropped at the end of the test.

"""

from __future__ import annotations

import os
import uuid

import numpy
import polars
import pytest
from click.testing import CliRunner

from xmatch_rs import __version__
from xmatch_rs.database.create import create_table_sql, polars_dtype_to_sql
from xmatch_rs.database.xmatch import _get_db_schema
from xmatch_rs.xmatch.xmatch import XMatch

from .conftest import XMATCH_EPOCH, XMATCH_ORDER, offset_coords, random_patch


psycopg = pytest.importorskip("psycopg")

DATABASE_URI = os.environ.get("XMATCH_RS_TEST_DATABASE_URI")

requires_db = pytest.mark.skipif(
    DATABASE_URI is None,
    reason="XMATCH_RS_TEST_DATABASE_URI is not set.",
)


@pytest.mark.parametrize(
    "dtype,expected",
    [
        (polars.UInt64, "BIGINT"),
        (polars.UInt8, "SMALLINT"),
        (polars.Float32, "REAL"),
        (polars.String, "TEXT"),
        (polars.Datetime("ms", "UTC"), "TIMESTAMP WITH TIME ZONE"),
        (polars.Datetime("us"), "TIMESTAMP WITHOUT TIME ZONE"),
        (polars.Date, "DATE"),
        (polars.Array(polars.Float32, 3), "REAL[3]"),
        (polars.List(polars.Int32), "INTEGER[]"),
    ],
)
def test_polars_dtype_to_sql(dtype, expected):
    assert polars_dtype_to_sql(dtype) == expected


def test_polars_dtype_to_sql_unsupported():
    with pytest.raises(ValueError, match="Unsupported data type"):
        polars_dtype_to_sql(polars.Object, "col")


def test_create_table_sql_datetime():
    frame = polars.DataFrame(
        schema={"id": polars.Int64, "added_on": polars.Datetime("ms", "UTC")}
    )
    sql = create_table_sql(frame=frame, table_name="test", schema="public")

    assert '"added_on" TIMESTAMP WITH TIME ZONE' in sql


def test_get_db_schema():
    file_schema = polars.Schema(
        {
            "catalogid": polars.UInt64,
            "_healpix_29": polars.Int64,
            "version": polars.String,
            "ra": polars.Float64,
        }
    )

    db_schema = _get_db_schema(file_schema)

    assert list(db_schema) == ["catalogid", "healpix_29", "version_id", "ra"]
    assert db_schema["version_id"] == polars.Int32


def test_get_db_schema_no_version():
    with pytest.raises(ValueError, match="'version' column"):
        _get_db_schema(polars.Schema({"catalogid": polars.UInt64}))


@pytest.fixture
def db_schema():
    """Yields a unique database schema and drops it after the test."""

    assert DATABASE_URI is not None

    schema = f"test_xmatch_{uuid.uuid4().hex[:12]}"
    yield schema

    with psycopg.connect(DATABASE_URI) as conn:
        conn.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")


def _query(sql: str, params: tuple = ()) -> list[tuple]:
    assert DATABASE_URI is not None

    with psycopg.connect(DATABASE_URI) as conn, conn.cursor() as cursor:
        cursor.execute(sql, params)  # type: ignore
        return cursor.fetchall()


def _table_exists(schema: str, table: str) -> bool:
    return _query(
        "SELECT EXISTS (SELECT 1 FROM information_schema.tables "
        "WHERE table_schema = %s AND table_name = %s)",
        (schema, table),
    )[0][0]


@pytest.fixture
def make_product(tmp_path, make_hats):
    """Returns a function that creates and runs a two-catalogue cross-match."""

    def _make_product(version: str, run_id: int) -> XMatch:
        ra, dec = random_patch(100, 10.0, 10.0)
        cat_a = polars.DataFrame({"a_id": numpy.arange(100), "ra": ra, "dec": dec})

        ra_b, dec_b = offset_coords(ra[:50], dec[:50], 0.3)
        cat_b = polars.DataFrame({"b_id": numpy.arange(50), "ra": ra_b, "dec": dec_b})

        hats_a = make_hats(f"cat_a_{version}", cat_a, "a_id")
        hats_b = make_hats(f"cat_b_{version}", cat_b, "b_id")

        xm = XMatch(
            tmp_path / f"xmatch_{version}",
            version=version,
            epoch=XMATCH_EPOCH,
            pixelation_order=XMATCH_ORDER,
            quiet=True,
            logfile=False,
        )
        xm.add_catalogue(hats_a.path, name="cat_a", run_id=run_id)
        xm.add_catalogue(hats_b.path, name="cat_b")
        xm.run()

        return xm

    return _make_product


@requires_db
def test_load_xmatch(make_product, run_id, db_schema):
    xm = make_product("test", run_id)
    xm.load_to_database(DATABASE_URI, schema=db_schema, quiet=True)

    for table in ["catalog", "catalog_to_cat_a", "catalog_to_cat_b"]:
        assert _table_exists(db_schema, table)

    catalog = polars.read_database_uri(
        f"SELECT * FROM {db_schema}.catalog",
        uri=DATABASE_URI,
        engine="adbc",
    )
    assert catalog.height == 100
    assert "healpix_29" in catalog.columns
    assert "_healpix_29" not in catalog.columns
    assert "version" not in catalog.columns

    versions = _query(f"SELECT id, plan, tag FROM {db_schema}.version")
    assert len(versions) == 1
    version_id, plan, tag = versions[0]
    assert plan == "test"
    assert tag == __version__

    assert catalog["version_id"].unique().to_list() == [version_id]

    expected = xm.get_as_lazyframe().collect()
    assert sorted(catalog["catalogid"].to_list()) == sorted(
        expected["catalogid"].cast(polars.Int64).to_list()
    )

    n_cat_b = _query(f"SELECT COUNT(*) FROM {db_schema}.catalog_to_cat_b")[0][0]
    assert n_cat_b == xm.get_as_lazyframe("cat_b").collect().height

    pk = _query(
        "SELECT a.attname::text FROM pg_index i JOIN pg_attribute a "
        "ON a.attrelid = i.indrelid AND a.attnum = ANY(i.indkey) "
        "WHERE i.indrelid = %s::regclass AND i.indisprimary",
        (f"{db_schema}.catalog",),
    )
    assert pk == [("catalogid",)]

    # All tables have a foreign key to the version table.
    for table in ["catalog", "catalog_to_cat_a", "catalog_to_cat_b"]:
        fks = _query(
            "SELECT confrelid::regclass::text FROM pg_constraint "
            "WHERE conrelid = %s::regclass AND contype = 'f'",
            (f"{db_schema}.{table}",),
        )
        assert fks == [(f"{db_schema}.version",)]


@requires_db
def test_load_xmatch_version_exists(make_product, run_id, db_schema):
    xm = make_product("test", run_id)
    xm.load_to_database(DATABASE_URI, schema=db_schema, quiet=True)

    # Remove the rows from one of the catalog_to tables. The version check on the
    # catalog table must fail before anything is written to catalog_to_cat_a.
    _query(f"DELETE FROM {db_schema}.catalog_to_cat_a RETURNING 1")

    with pytest.raises(ValueError, match="already contains entries"):
        xm.load_to_database(DATABASE_URI, schema=db_schema, quiet=True)

    assert _query(f"SELECT COUNT(*) FROM {db_schema}.catalog")[0][0] == 100
    assert _query(f"SELECT COUNT(*) FROM {db_schema}.catalog_to_cat_a")[0][0] == 0


@requires_db
def test_load_xmatch_append(make_product, run_id, db_schema):
    xm1 = make_product("v1", run_id)
    xm1.load_to_database(DATABASE_URI, schema=db_schema, quiet=True)

    xm2 = make_product("v2", run_id + 500)
    xm2.load_to_database(DATABASE_URI, schema=db_schema, quiet=True)

    rows = _query(
        f"SELECT v.plan, COUNT(*) FROM {db_schema}.catalog c "
        f"JOIN {db_schema}.version v ON v.id = c.version_id "
        "GROUP BY v.plan ORDER BY v.plan"
    )
    assert rows == [("v1", 100), ("v2", 100)]

    rows = _query(
        f"SELECT v.plan, COUNT(*) FROM {db_schema}.catalog_to_cat_b c "
        f"JOIN {db_schema}.version v ON v.id = c.version_id "
        "GROUP BY v.plan ORDER BY v.plan"
    )
    assert rows == [("v1", 50), ("v2", 50)]


@requires_db
def test_load_xmatch_existing_version(make_product, run_id, db_schema):
    xm = make_product("test", run_id)

    # Pre-populate the version table with the cross-match version.
    with psycopg.connect(DATABASE_URI) as conn:
        conn.execute(f"CREATE SCHEMA {db_schema}")
        conn.execute(
            f"CREATE TABLE {db_schema}.version "
            "(id SERIAL PRIMARY KEY, plan TEXT, tag TEXT)"
        )
        conn.execute(
            f"INSERT INTO {db_schema}.version (id, plan, tag) VALUES "
            "(10, 'other', '0.0.1'), (20, 'test', '0.0.1')"
        )

    xm.load_to_database(DATABASE_URI, schema=db_schema, quiet=True)

    # No new version is added and the existing id is used.
    assert _query(f"SELECT COUNT(*) FROM {db_schema}.version")[0][0] == 2
    rows = _query(f"SELECT DISTINCT version_id FROM {db_schema}.catalog_to_cat_a")
    assert rows == [(20,)]


@requires_db
def test_load_xmatch_legacy_version_column(make_product, run_id, db_schema):
    xm = make_product("v1", run_id)
    xm.load_to_database(DATABASE_URI, schema=db_schema, quiet=True)

    # Add the legacy version column to the tables. It must be ignored.
    with psycopg.connect(DATABASE_URI) as conn:
        for table in ["catalog", "catalog_to_cat_a", "catalog_to_cat_b"]:
            conn.execute(f"ALTER TABLE {db_schema}.{table} ADD COLUMN version TEXT")

    xm2 = make_product("v2", run_id + 500)
    xm2.load_to_database(DATABASE_URI, schema=db_schema, quiet=True)

    rows = _query(
        f"SELECT version_id IS NOT NULL, version IS NULL, COUNT(*) "
        f"FROM {db_schema}.catalog GROUP BY 1, 2"
    )
    assert rows == [(True, True, 200)]


@requires_db
def test_load_xmatch_datamodel_mismatch(make_product, run_id, db_schema):
    xm = make_product("test", run_id)

    # Create the catalog_to_cat_b table with a different datamodel.
    with psycopg.connect(DATABASE_URI) as conn:
        conn.execute(f"CREATE SCHEMA {db_schema}")
        conn.execute(
            f"CREATE TABLE {db_schema}.catalog_to_cat_b "
            "(catalogid BIGINT, b_id INTEGER, version_id INTEGER)"
        )

    with pytest.raises(ValueError, match="datamodel of table"):
        xm.load_to_database(DATABASE_URI, schema=db_schema, quiet=True)

    # Nothing has been created or loaded.
    assert not _table_exists(db_schema, "version")
    assert not _table_exists(db_schema, "catalog")
    assert not _table_exists(db_schema, "catalog_to_cat_a")
    assert _query(f"SELECT COUNT(*) FROM {db_schema}.catalog_to_cat_b")[0][0] == 0


@requires_db
def test_load_xmatch_incomplete(tmp_path, make_hats, run_id, db_schema):
    ra, dec = random_patch(10, 10.0, 10.0)
    cat_a = polars.DataFrame({"a_id": numpy.arange(10), "ra": ra, "dec": dec})
    hats_a = make_hats("cat_a", cat_a, "a_id")

    xm = XMatch(
        tmp_path / "xmatch",
        version="test",
        epoch=XMATCH_EPOCH,
        pixelation_order=XMATCH_ORDER,
        quiet=True,
        logfile=False,
    )
    xm.add_catalogue(hats_a.path, run_id=run_id)

    with pytest.raises(RuntimeError, match="not complete"):
        xm.load_to_database(DATABASE_URI, schema=db_schema, quiet=True)

    assert not _table_exists(db_schema, "catalog")


@requires_db
def test_cli_load_xmatch(make_product, run_id, db_schema):
    from xmatch_rs.cli import xmatch_rs_cli

    xm = make_product("test", run_id)
    runner = CliRunner()

    args = [
        "database",
        "load-xmatch",
        str(DATABASE_URI),
        str(xm.path),
        "--schema",
        db_schema,
        "--quiet",
    ]

    result = runner.invoke(xmatch_rs_cli, args)
    assert result.exit_code == 0, result.output
    assert _query(f"SELECT COUNT(*) FROM {db_schema}.catalog")[0][0] == 100

    result = runner.invoke(xmatch_rs_cli, args)
    assert result.exit_code != 0
    assert "already contains entries" in result.output

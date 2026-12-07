/*
 *  @Author: José Sánchez-Gallego (gallegoj@uw.edu)
 *  @Date: 2026-12-05
 *  @Filename: database.rs
 *  @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)
 */

//! Tests for loading a cross-match product into the database.
//!
//! The tests that need a database only run if the `XMATCH_RS_TEST_DATABASE_URI`
//! environment variable points to a PostgreSQL database where the user can create schemas.
//! Each test uses its own schema, which is dropped at the end of the test.

use std::path::Path;
use std::process::Command;

use polars::prelude::*;
use postgres::Client;
use postgres::types::ToSql;
use tempfile::TempDir;
use xmatch_rs::database::xmatch::{LoadXMatchOptions, load_xmatch};
use xmatch_rs::database::{connect, create_table_sql, polars_to_sql_type};
use xmatch_rs::xmatch::XMatch;
use xmatch_rs::xmatch::product::{AddCatalogueOptions, NewProduct, UpdateCatalogueOptions};

use crate::common::*;

const DATABASE_URI_VAR: &str = "XMATCH_RS_TEST_DATABASE_URI";

/// Run ID of the test products.
const RUN_ID: i64 = 100;

/// Returns the test database URI, or `None` (and the test is skipped) if it is not set.
fn database_uri() -> Option<String> {
    let uri = std::env::var(DATABASE_URI_VAR).ok();
    if uri.is_none() {
        eprintln!("{DATABASE_URI_VAR} is not set. Skipping test.");
    }
    uri
}

/// A unique database schema that is dropped when the value is dropped.
struct DbSchema {
    uri: String,
    name: String,
}

impl DbSchema {
    fn new(uri: &str) -> Self {
        let uuid = uuid::Uuid::new_v4().simple().to_string();
        Self {
            uri: uri.to_string(),
            name: format!("test_xmatch_{}", &uuid[..12]),
        }
    }
}

impl Drop for DbSchema {
    fn drop(&mut self) {
        if let Ok(mut client) = connect(&self.uri) {
            let _ = client.batch_execute(&format!("DROP SCHEMA IF EXISTS {} CASCADE", self.name));
        }
    }
}

fn client(uri: &str) -> Client {
    connect(uri).unwrap()
}

fn execute(uri: &str, sql: &str) {
    client(uri).batch_execute(sql).unwrap();
}

fn count(uri: &str, sql: &str) -> i64 {
    client(uri).query_one(sql, &[]).unwrap().get(0)
}

fn table_exists(uri: &str, schema: &str, table: &str) -> bool {
    client(uri)
        .query_one(
            "SELECT EXISTS (SELECT 1 FROM information_schema.tables \
             WHERE table_schema = $1 AND table_name = $2)",
            &[&schema, &table],
        )
        .unwrap()
        .get(0)
}

fn column_names(uri: &str, schema: &str, table: &str) -> Vec<String> {
    xmatch_rs::database::get_table_columns(&mut client(uri), schema, table)
        .unwrap()
        .into_iter()
        .map(|(name, _, _)| name)
        .collect()
}

fn query_strings(uri: &str, sql: &str, params: &[&(dyn ToSql + Sync)]) -> Vec<String> {
    client(uri)
        .query(sql, params)
        .unwrap()
        .iter()
        .map(|row| row.get(0))
        .collect()
}

fn load_options(schema: &str) -> LoadXMatchOptions {
    LoadXMatchOptions {
        schema: schema.to_string(),
        quiet: true,
        ..Default::default()
    }
}

/// Creates and runs a two-catalogue cross-match.
fn make_product(root: &Path, plan: &str, run_id: i64) -> XMatch {
    let (ra, dec) = patch(100, 10.0, 10.0);
    let cat_a = coords_df("a_id", arange(0, 100), ra.clone(), dec.clone());

    let (ra_b, dec_b) = offset_coords(&ra[..50], &dec[..50], 0.3);
    let cat_b = coords_df("b_id", arange(0, 50), ra_b, dec_b);

    let hats_a = make_hats(root, &format!("cat_a_{plan}"), &cat_a, "a_id");
    let hats_b = make_hats(root, &format!("cat_b_{plan}"), &cat_b, "b_id");

    let mut xm = XMatch::create(
        root.join(format!("xmatch_{plan}")),
        NewProduct {
            plan: plan.to_string(),
            epoch: XMATCH_EPOCH,
            pixelation_order: XMATCH_ORDER,
            run_id,
        },
    )
    .unwrap();

    for (name, hats) in [("cat_a", &hats_a), ("cat_b", &hats_b)] {
        xm.add_catalogue(
            hats,
            AddCatalogueOptions {
                name: Some(name.into()),
                ..Default::default()
            },
        )
        .unwrap();
    }

    run(&mut xm);
    xm
}

#[test]
fn test_polars_dtype_to_sql() {
    let cases = [
        (DataType::UInt64, "BIGINT"),
        (DataType::UInt8, "SMALLINT"),
        (DataType::Float32, "REAL"),
        (DataType::String, "TEXT"),
        (
            DataType::Datetime(TimeUnit::Milliseconds, Some(TimeZone::UTC)),
            "TIMESTAMP WITH TIME ZONE",
        ),
        (
            DataType::Datetime(TimeUnit::Microseconds, None),
            "TIMESTAMP WITHOUT TIME ZONE",
        ),
        (DataType::Date, "DATE"),
        (DataType::Array(Box::new(DataType::Float32), 3), "REAL[3]"),
        (DataType::List(Box::new(DataType::Int32)), "INTEGER[]"),
    ];

    for (dtype, expected) in cases {
        assert_eq!(polars_to_sql_type(&dtype).unwrap(), expected, "{dtype:?}");
    }
}

#[test]
fn test_polars_dtype_to_sql_unsupported() {
    let err = polars_to_sql_type(&DataType::Null).unwrap_err();
    assert!(err.to_string().contains("Unsupported data type"), "{err}");
}

#[test]
fn test_create_table_sql_datetime() {
    let schema = Schema::from_iter([
        Field::new("id".into(), DataType::Int64),
        Field::new(
            "added_on".into(),
            DataType::Datetime(TimeUnit::Milliseconds, Some(TimeZone::UTC)),
        ),
    ]);
    let sql = create_table_sql("public", "test", &schema).unwrap();

    assert!(
        sql.contains("\"added_on\" TIMESTAMP WITH TIME ZONE"),
        "{sql}"
    );
}

#[test]
fn test_load_xmatch() {
    let Some(uri) = database_uri() else { return };
    let tmp = TempDir::new().unwrap();
    let db_schema = DbSchema::new(&uri);
    let schema = db_schema.name.as_str();

    let xm = make_product(tmp.path(), "test", RUN_ID);
    load_xmatch(&xm, &uri, &load_options(schema)).unwrap();

    for table in ["catalog", "catalog_to_cat_a", "catalog_to_cat_b"] {
        assert!(table_exists(&uri, schema, table), "{table}");
    }

    assert_eq!(
        count(&uri, &format!("SELECT COUNT(*) FROM {schema}.catalog")),
        100
    );
    let columns = column_names(&uri, schema, "catalog");
    assert!(columns.contains(&"healpix_29".to_string()));
    assert!(!columns.contains(&"_healpix_29".to_string()));
    assert!(!columns.contains(&"version".to_string()));
    assert!(!columns.contains(&"plan".to_string()));

    let rows = client(&uri)
        .query(&format!("SELECT id, plan, tag FROM {schema}.version"), &[])
        .unwrap();
    assert_eq!(rows.len(), 1);
    let version_id: i32 = rows[0].get(0);
    let plan: String = rows[0].get(1);
    let tag: String = rows[0].get(2);
    assert_eq!(plan, "test");
    assert_eq!(tag, env!("CARGO_PKG_VERSION"));

    let version_ids: Vec<i32> = client(&uri)
        .query(
            &format!("SELECT DISTINCT version_id FROM {schema}.catalog"),
            &[],
        )
        .unwrap()
        .iter()
        .map(|row| row.get(0))
        .collect();
    assert_eq!(version_ids, vec![version_id]);

    let mut db_catalogids: Vec<i64> = client(&uri)
        .query(&format!("SELECT catalogid FROM {schema}.catalog"), &[])
        .unwrap()
        .iter()
        .map(|row| row.get(0))
        .collect();
    db_catalogids.sort();
    let mut expected: Vec<i64> = u64s(&read_catalog(&xm), "catalogid")
        .into_iter()
        .map(|c| c as i64)
        .collect();
    expected.sort();
    assert_eq!(db_catalogids, expected);

    let n_cat_b = count(
        &uri,
        &format!("SELECT COUNT(*) FROM {schema}.catalog_to_cat_b"),
    );
    assert_eq!(n_cat_b as usize, read_catalog_to(&xm, "cat_b").height());

    let pk = query_strings(
        &uri,
        "SELECT a.attname::text FROM pg_index i JOIN pg_attribute a \
         ON a.attrelid = i.indrelid AND a.attnum = ANY(i.indkey) \
         WHERE i.indrelid = $1::text::regclass AND i.indisprimary",
        &[&format!("{schema}.catalog")],
    );
    assert_eq!(pk, vec!["catalogid"]);

    // All tables have a foreign key to the version table.
    for table in ["catalog", "catalog_to_cat_a", "catalog_to_cat_b"] {
        let fks = query_strings(
            &uri,
            "SELECT confrelid::regclass::text FROM pg_constraint \
             WHERE conrelid = $1::text::regclass AND contype = 'f'",
            &[&format!("{schema}.{table}")],
        );
        assert_eq!(fks, vec![format!("{schema}.version")], "{table}");
    }
}

#[test]
fn test_load_xmatch_version_exists() {
    let Some(uri) = database_uri() else { return };
    let tmp = TempDir::new().unwrap();
    let db_schema = DbSchema::new(&uri);
    let schema = db_schema.name.as_str();

    let xm = make_product(tmp.path(), "test", RUN_ID);
    load_xmatch(&xm, &uri, &load_options(schema)).unwrap();

    // Remove the rows from one of the catalog_to tables. The version check on the catalog
    // table must fail before anything is written to catalog_to_cat_a.
    execute(&uri, &format!("DELETE FROM {schema}.catalog_to_cat_a"));

    let err = load_xmatch(&xm, &uri, &load_options(schema)).unwrap_err();
    assert!(
        format!("{err:#}").contains("already contains entries"),
        "{err:#}"
    );

    assert_eq!(
        count(&uri, &format!("SELECT COUNT(*) FROM {schema}.catalog")),
        100
    );
    assert_eq!(
        count(
            &uri,
            &format!("SELECT COUNT(*) FROM {schema}.catalog_to_cat_a")
        ),
        0
    );
}

/// Returns the number of rows per plan in a table.
fn rows_per_plan(uri: &str, schema: &str, table: &str) -> Vec<(String, i64)> {
    client(uri)
        .query(
            &format!(
                "SELECT v.plan, COUNT(*) FROM {schema}.{table} c \
                 JOIN {schema}.version v ON v.id = c.version_id \
                 GROUP BY v.plan ORDER BY v.plan"
            ),
            &[],
        )
        .unwrap()
        .iter()
        .map(|row| (row.get(0), row.get(1)))
        .collect()
}

#[test]
fn test_load_xmatch_append() {
    let Some(uri) = database_uri() else { return };
    let tmp = TempDir::new().unwrap();
    let db_schema = DbSchema::new(&uri);
    let schema = db_schema.name.as_str();

    let xm1 = make_product(tmp.path(), "v1", RUN_ID);
    load_xmatch(&xm1, &uri, &load_options(schema)).unwrap();

    let xm2 = make_product(tmp.path(), "v2", RUN_ID + 500);
    load_xmatch(&xm2, &uri, &load_options(schema)).unwrap();

    assert_eq!(
        rows_per_plan(&uri, schema, "catalog"),
        vec![("v1".to_string(), 100), ("v2".to_string(), 100)]
    );
    assert_eq!(
        rows_per_plan(&uri, schema, "catalog_to_cat_b"),
        vec![("v1".to_string(), 50), ("v2".to_string(), 50)]
    );
}

#[test]
fn test_load_xmatch_existing_version() {
    let Some(uri) = database_uri() else { return };
    let tmp = TempDir::new().unwrap();
    let db_schema = DbSchema::new(&uri);
    let schema = db_schema.name.as_str();

    let xm = make_product(tmp.path(), "test", RUN_ID);

    // Pre-populate the version table with the cross-match version.
    execute(
        &uri,
        &format!(
            "CREATE SCHEMA {schema}; \
             CREATE TABLE {schema}.version (id SERIAL PRIMARY KEY, plan TEXT, tag TEXT); \
             INSERT INTO {schema}.version (id, plan, tag) VALUES \
             (10, 'other', '0.0.1'), (20, 'test', '0.0.1');"
        ),
    );

    load_xmatch(&xm, &uri, &load_options(schema)).unwrap();

    // No new version is added and the existing id is used.
    assert_eq!(
        count(&uri, &format!("SELECT COUNT(*) FROM {schema}.version")),
        2
    );
    let version_ids: Vec<i32> = client(&uri)
        .query(
            &format!("SELECT DISTINCT version_id FROM {schema}.catalog_to_cat_a"),
            &[],
        )
        .unwrap()
        .iter()
        .map(|row| row.get(0))
        .collect();
    assert_eq!(version_ids, vec![20]);
}

#[test]
fn test_load_xmatch_legacy_version_column() {
    let Some(uri) = database_uri() else { return };
    let tmp = TempDir::new().unwrap();
    let db_schema = DbSchema::new(&uri);
    let schema = db_schema.name.as_str();

    let xm = make_product(tmp.path(), "v1", RUN_ID);
    load_xmatch(&xm, &uri, &load_options(schema)).unwrap();

    // Add the legacy version column to the tables. It must be ignored.
    for table in ["catalog", "catalog_to_cat_a", "catalog_to_cat_b"] {
        execute(
            &uri,
            &format!("ALTER TABLE {schema}.{table} ADD COLUMN version TEXT"),
        );
    }

    let xm2 = make_product(tmp.path(), "v2", RUN_ID + 500);
    load_xmatch(&xm2, &uri, &load_options(schema)).unwrap();

    let rows: Vec<(bool, bool, i64)> = client(&uri)
        .query(
            &format!(
                "SELECT version_id IS NOT NULL, version IS NULL, COUNT(*) \
                 FROM {schema}.catalog GROUP BY 1, 2"
            ),
            &[],
        )
        .unwrap()
        .iter()
        .map(|row| (row.get(0), row.get(1), row.get(2)))
        .collect();
    assert_eq!(rows, vec![(true, true, 200)]);
}

#[test]
fn test_load_xmatch_datamodel_mismatch() {
    let Some(uri) = database_uri() else { return };
    let tmp = TempDir::new().unwrap();
    let db_schema = DbSchema::new(&uri);
    let schema = db_schema.name.as_str();

    let xm = make_product(tmp.path(), "test", RUN_ID);

    // Create the catalog_to_cat_b table with a different datamodel.
    execute(
        &uri,
        &format!(
            "CREATE SCHEMA {schema}; \
             CREATE TABLE {schema}.catalog_to_cat_b \
             (catalogid BIGINT, b_id INTEGER, version_id INTEGER);"
        ),
    );

    let err = load_xmatch(&xm, &uri, &load_options(schema)).unwrap_err();
    assert!(format!("{err:#}").contains("datamodel of table"), "{err:#}");

    // Nothing has been created or loaded.
    assert!(!table_exists(&uri, schema, "version"));
    assert!(!table_exists(&uri, schema, "catalog"));
    assert!(!table_exists(&uri, schema, "catalog_to_cat_a"));
    assert_eq!(
        count(
            &uri,
            &format!("SELECT COUNT(*) FROM {schema}.catalog_to_cat_b")
        ),
        0
    );
}

#[test]
fn test_load_xmatch_incomplete() {
    let Some(uri) = database_uri() else { return };
    let tmp = TempDir::new().unwrap();
    let db_schema = DbSchema::new(&uri);
    let schema = db_schema.name.as_str();

    let (ra, dec) = patch(10, 10.0, 10.0);
    let cat_a = coords_df("a_id", arange(0, 10), ra, dec);
    let hats_a = make_hats(tmp.path(), "cat_a", &cat_a, "a_id");

    let mut xm = make_xmatch(tmp.path(), "xmatch");
    xm.add_catalogue(&hats_a, AddCatalogueOptions::default())
        .unwrap();

    let err = load_xmatch(&xm, &uri, &load_options(schema)).unwrap_err();
    assert!(err.to_string().contains("not complete"), "{err}");

    assert!(!table_exists(&uri, schema, "catalog"));
}

#[test]
fn test_cli_load_xmatch() {
    let Some(uri) = database_uri() else { return };
    let tmp = TempDir::new().unwrap();
    let db_schema = DbSchema::new(&uri);
    let schema = db_schema.name.as_str();

    let xm = make_product(tmp.path(), "test", RUN_ID);

    let load = || {
        Command::new(env!("CARGO_BIN_EXE_xmatch-rs"))
            .args(["database", "load-xmatch", &uri])
            .arg(&xm.path)
            .args(["--schema", schema, "--quiet"])
            .output()
            .unwrap()
    };

    let output = load();
    assert!(output.status.success(), "{output:?}");
    assert_eq!(
        count(&uri, &format!("SELECT COUNT(*) FROM {schema}.catalog")),
        100
    );

    let output = load();
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("already contains entries"));
}

#[test]
fn test_load_xmatch_update() {
    let Some(uri) = database_uri() else { return };
    let tmp = TempDir::new().unwrap();
    let db_schema = DbSchema::new(&uri);
    let schema = db_schema.name.as_str();

    let mut xm = make_product(tmp.path(), "test", RUN_ID);

    let update_options = |update: u32| LoadXMatchOptions {
        update: Some(update),
        ..load_options(schema)
    };

    load_xmatch(&xm, &uri, &load_options(schema)).unwrap();

    // B with 20 new rows: 10 match A and 10 are new targets.
    let (ra, dec) = patch(100, 10.0, 10.0);
    let (ra_b, mut dec_b) = offset_coords(&ra[..70], &dec[..70], 0.3);
    for dec in dec_b.iter_mut().skip(60) {
        *dec += 60.0 / 3600.0;
    }
    let cat_b2 = coords_df("b_id", arange(0, 70), ra_b, dec_b);
    let hats_b2 = make_hats(tmp.path(), "cat_b_v2", &cat_b2, "b_id");

    xm.update_catalogue(
        "cat_b",
        UpdateCatalogueOptions {
            hats_path: Some(hats_b2),
            ..Default::default()
        },
    )
    .unwrap();
    run(&mut xm);

    // The version must be in the database.
    let empty_schema = DbSchema::new(&uri);
    let err = load_xmatch(
        &xm,
        &uri,
        &LoadXMatchOptions {
            update: Some(1),
            ..load_options(&empty_schema.name)
        },
    )
    .unwrap_err();
    assert!(
        err.to_string().contains("is not in the database"),
        "{err:#}"
    );

    // The update does not exist.
    let err = load_xmatch(&xm, &uri, &update_options(2)).unwrap_err();
    assert!(
        err.to_string().contains("does not have an update 2"),
        "{err:#}"
    );

    load_xmatch(&xm, &uri, &update_options(1)).unwrap();

    assert_eq!(
        count(&uri, &format!("SELECT COUNT(*) FROM {schema}.catalog")),
        110
    );
    assert_eq!(
        count(
            &uri,
            &format!("SELECT COUNT(*) FROM {schema}.catalog_to_cat_a")
        ),
        100
    );
    assert_eq!(
        count(
            &uri,
            &format!("SELECT COUNT(*) FROM {schema}.catalog_to_cat_b")
        ),
        70
    );
    assert_eq!(
        count(&uri, &format!("SELECT COUNT(*) FROM {schema}.version")),
        1
    );

    // The database has the same catalogids as the product.
    let mut db_catalogids: Vec<i64> = client(&uri)
        .query(&format!("SELECT catalogid FROM {schema}.catalog"), &[])
        .unwrap()
        .iter()
        .map(|row| row.get(0))
        .collect();
    db_catalogids.sort();
    let mut expected: Vec<i64> = u64s(&read_catalog(&xm), "catalogid")
        .into_iter()
        .map(|c| c as i64)
        .collect();
    expected.sort();
    assert_eq!(db_catalogids, expected);

    // The update cannot be loaded twice.
    let err = load_xmatch(&xm, &uri, &update_options(1)).unwrap_err();
    assert!(
        err.to_string()
            .contains("already contains entries from update 1"),
        "{err:#}"
    );
    assert_eq!(
        count(&uri, &format!("SELECT COUNT(*) FROM {schema}.catalog")),
        110
    );
}

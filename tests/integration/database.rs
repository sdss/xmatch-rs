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
use xmatch_rs::database::{
    LoadSdssIdOptions, LoadTableOptions, SdssIdSource, connect, create_table_sql, load_sdss_id,
    load_table, polars_to_sql_type,
};
use xmatch_rs::xmatch::XMatch;
use xmatch_rs::xmatch::product::{AddCatalogueOptions, NewProduct, UpdateCatalogueOptions};
use xmatch_rs::xmatch::tools::SDSS_ID_MASK;

use crate::common::*;
// Explicit import: shadows polars::prelude::arange, which rust-analyzer sees as enabled.
use crate::common::arange;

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
    assert!(columns.iter().any(|c| c == "healpix_29"));
    assert!(!columns.iter().any(|c| c == "_healpix_29"));
    assert!(!columns.iter().any(|c| c == "version"));
    assert!(!columns.iter().any(|c| c == "plan"));

    let rows = client(&uri)
        .query(
            &format!("SELECT id, plan, tag, run_id FROM {schema}.version"),
            &[],
        )
        .unwrap();
    assert_eq!(rows.len(), 1);
    let version_id: i32 = rows[0].get(0);
    let plan: String = rows[0].get(1);
    let tag: String = rows[0].get(2);
    let run_id: i32 = rows[0].get(3);
    assert_eq!(plan, "test");
    assert_eq!(tag, env!("CARGO_PKG_VERSION"));
    assert_eq!(i64::from(run_id), RUN_ID);

    // The version table has a unique constraint on plan.
    let duplicate = client(&uri).execute(
        &format!("INSERT INTO {schema}.version (plan, tag) VALUES ('test', 'other')"),
        &[],
    );
    assert!(duplicate.is_err());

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

    // The catalog_to tables have a serial primary key as the first column.
    for table in ["catalog_to_cat_a", "catalog_to_cat_b"] {
        let columns =
            xmatch_rs::database::get_table_columns(&mut client(&uri), schema, table).unwrap();
        assert_eq!(columns[0].0, "pk", "{table}");
        assert_eq!(columns[0].1, "bigint", "{table}");

        let pk = query_strings(
            &uri,
            "SELECT a.attname::text FROM pg_index i JOIN pg_attribute a \
             ON a.attrelid = i.indrelid AND a.attnum = ANY(i.indkey) \
             WHERE i.indrelid = $1::text::regclass AND i.indisprimary",
            &[&format!("{schema}.{table}")],
        );
        assert_eq!(pk, vec!["pk"], "{table}");
    }

    let n_pk = count(
        &uri,
        &format!("SELECT COUNT(DISTINCT pk) FROM {schema}.catalog_to_cat_b"),
    );
    assert_eq!(n_pk, n_cat_b);

    // No foreign keys to the version table are created.
    for table in ["catalog", "catalog_to_cat_a", "catalog_to_cat_b"] {
        let fks = query_strings(
            &uri,
            "SELECT conname::text FROM pg_constraint \
             WHERE conrelid = $1::text::regclass AND contype = 'f'",
            &[&format!("{schema}.{table}")],
        );
        assert!(fks.is_empty(), "{table}: {fks:?}");
    }
}

/// Returns the rows of the catalog and catalog_to tables, as sorted JSON strings. The serial
/// primary key depends on the order in which the files are loaded and is removed.
fn xmatch_rows(uri: &str, schema: &str) -> Vec<Vec<String>> {
    ["catalog", "catalog_to_cat_a", "catalog_to_cat_b"]
        .iter()
        .map(|table| {
            query_strings(
                uri,
                &format!(
                    "SELECT (to_jsonb(t) - 'pk')::text AS row FROM {schema}.{table} t ORDER BY row"
                ),
                &[],
            )
        })
        .collect()
}

#[test]
fn test_load_xmatch_file_groups() {
    let Some(uri) = database_uri() else { return };
    let tmp = TempDir::new().unwrap();
    let xm = make_product(tmp.path(), "test", RUN_ID);

    // Split the catalog into files of different sizes, so that files are combined, loaded on
    // their own, or sent in several chunks depending on the chunk size.
    let pattern = format!("{}/catalog/dataset/**/*.parquet", xm.path.display());
    let files: Vec<_> = glob::glob(&pattern).unwrap().flatten().collect();
    for file in files {
        let df = ParquetReader::new(std::fs::File::open(&file).unwrap())
            .finish()
            .unwrap();
        let (mut start, mut size) = (0, 1);
        while start < df.height() {
            let path = file.with_file_name(format!("split-{start:03}.parquet"));
            ParquetWriter::new(std::fs::File::create(path).unwrap())
                .finish(&mut df.slice(start as i64, size))
                .unwrap();
            start += size;
            size *= 2;
        }
        std::fs::remove_file(file).unwrap();
    }

    let mut results = Vec::new();
    for (chunk_size, n_workers) in [(1, 1), (10, 1), (10, 3), (1_000_000, 2)] {
        let db_schema = DbSchema::new(&uri);
        let schema = db_schema.name.as_str();
        let options = LoadXMatchOptions {
            chunk_size,
            n_workers,
            ..load_options(schema)
        };
        load_xmatch(&xm, &uri, &options).unwrap();
        results.push(xmatch_rows(&uri, schema));
    }

    assert_eq!(results[0][0].len(), 100);
    for result in &results[1..] {
        assert_eq!(result, &results[0]);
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
fn test_load_xmatch_append_serial_pk() {
    let Some(uri) = database_uri() else { return };
    let tmp = TempDir::new().unwrap();
    let db_schema = DbSchema::new(&uri);
    let schema = db_schema.name.as_str();

    let xm1 = make_product(tmp.path(), "v1", RUN_ID);
    load_xmatch(&xm1, &uri, &load_options(schema)).unwrap();

    // Tables created before the serial primary key was added do not have it.
    execute(
        &uri,
        &format!("ALTER TABLE {schema}.catalog_to_cat_a DROP COLUMN pk"),
    );

    let xm2 = make_product(tmp.path(), "v2", RUN_ID + 500);
    load_xmatch(&xm2, &uri, &load_options(schema)).unwrap();

    assert!(
        !column_names(&uri, schema, "catalog_to_cat_a")
            .iter()
            .any(|i| i == "pk")
    );

    // The serial primary key continues the sequence when appending.
    assert_eq!(
        count(
            &uri,
            &format!("SELECT COUNT(DISTINCT pk) FROM {schema}.catalog_to_cat_b")
        ),
        100
    );
    assert_eq!(
        count(
            &uri,
            &format!("SELECT COUNT(*) FROM {schema}.catalog_to_cat_b WHERE pk IS NULL")
        ),
        0
    );
}

/// Returns the definitions of the indices of a table, sorted by name.
fn index_definitions(uri: &str, schema: &str, table: &str) -> Vec<String> {
    query_strings(
        uri,
        "SELECT indexdef FROM pg_indexes WHERE schemaname = $1 AND tablename = $2 \
         ORDER BY indexname",
        &[&schema, &table],
    )
}

/// Returns the name of the index on which a table is clustered.
fn clustered_index(uri: &str, schema: &str, table: &str) -> Vec<String> {
    query_strings(
        uri,
        "SELECT ci.relname::text FROM pg_index i JOIN pg_class ci ON ci.oid = i.indexrelid \
         WHERE i.indrelid = $1::text::regclass AND i.indisclustered",
        &[&format!("{schema}.{table}")],
    )
}

#[test]
fn test_load_xmatch_rebuild_indices() {
    let Some(uri) = database_uri() else { return };
    let tmp = TempDir::new().unwrap();
    let db_schema = DbSchema::new(&uri);
    let schema = db_schema.name.as_str();

    let xm1 = make_product(tmp.path(), "v1", RUN_ID);
    load_xmatch(&xm1, &uri, &load_options(schema)).unwrap();

    let tables = ["catalog", "catalog_to_cat_a", "catalog_to_cat_b"];
    let before: Vec<Vec<String>> = tables
        .iter()
        .map(|table| index_definitions(&uri, schema, table))
        .collect();
    assert!(before.iter().all(|defs| !defs.is_empty()));

    execute(
        &uri,
        &format!("ALTER TABLE {schema}.catalog CLUSTER ON catalog_pkey"),
    );

    let xm2 = make_product(tmp.path(), "v2", RUN_ID + 500);
    load_xmatch(
        &xm2,
        &uri,
        &LoadXMatchOptions {
            rebuild_indices: true,
            analyze: true,
            ..load_options(schema)
        },
    )
    .unwrap();

    assert_eq!(
        rows_per_plan(&uri, schema, "catalog"),
        vec![("v1".to_string(), 100), ("v2".to_string(), 100)]
    );
    assert_eq!(
        rows_per_plan(&uri, schema, "catalog_to_cat_b"),
        vec![("v1".to_string(), 50), ("v2".to_string(), 50)]
    );

    for (table, defs) in tables.iter().zip(&before) {
        assert_eq!(&index_definitions(&uri, schema, table), defs, "{table}");
    }
    assert_eq!(
        clustered_index(&uri, schema, "catalog"),
        vec!["catalog_pkey"]
    );

    // ANALYZE updates the number of rows in pg_class.
    let reltuples = count(
        &uri,
        &format!("SELECT reltuples::bigint FROM pg_class WHERE oid = '{schema}.catalog'::regclass"),
    );
    assert_eq!(reltuples, 200);
}

/// Loads a frame into a table with [`load_table`].
fn load_frame(
    uri: &str,
    dir: &Path,
    df: &DataFrame,
    table: &str,
    options: &LoadTableOptions,
) -> anyhow::Result<()> {
    let path = dir.join(format!("{table}_{}.parquet", uuid::Uuid::new_v4().simple()));
    write_parquet(df, &path);
    load_table(std::slice::from_ref(&path), uri, table, options)
}

fn table_options(schema: &str) -> LoadTableOptions {
    LoadTableOptions {
        schema: schema.to_string(),
        quiet: true,
        ..Default::default()
    }
}

#[test]
fn test_load_table_binary_types() {
    let Some(uri) = database_uri() else { return };
    let tmp = TempDir::new().unwrap();
    let db_schema = DbSchema::new(&uri);
    let schema = db_schema.name.as_str();

    let datetime = |values: Vec<i64>, unit: TimeUnit, tz: Option<TimeZone>| {
        Series::new("".into(), values)
            .cast(&DataType::Datetime(unit, tz))
            .unwrap()
    };

    let mut df = df!(
        "id" => [(100_u64 << 53) | 1, 2, 3],
        "small" => [Some(-5_i8), None, Some(7)],
        "real" => [1.5_f32, -2.25, 0.0],
        "double" => [Some(1.0e300_f64), None, Some(f64::NAN)],
        "flag" => [Some(true), Some(false), None],
        "name" => [Some("José"), None, Some("a\"b,c")],
        "ints" => [
            Some(Series::new("".into(), [Some(1_i32), None, Some(3)])),
            Some(Series::new("".into(), Vec::<i32>::new())),
            None,
        ],
        "words" => [
            Series::new("".into(), ["a", "b c"]),
            Series::new("".into(), ["{x}"]),
            Series::new("".into(), Vec::<&str>::new()),
        ],
    )
    .unwrap();

    df.with_column(
        Series::new("day".into(), [0_i32, 19_675, -1])
            .cast(&DataType::Date)
            .unwrap()
            .into_column(),
    )
    .unwrap();
    df.with_column(
        datetime(
            vec![1_700_000_000_123_456, 0, -1],
            TimeUnit::Microseconds,
            None,
        )
        .with_name("ts".into())
        .into_column(),
    )
    .unwrap();
    df.with_column(
        datetime(
            vec![1_700_000_000_123, 0, 1],
            TimeUnit::Milliseconds,
            Some(TimeZone::UTC),
        )
        .with_name("tstz".into())
        .into_column(),
    )
    .unwrap();
    df.with_column(
        Series::new("pair".into(), [1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0])
            .reshape_array(&[ReshapeDimension::Infer, ReshapeDimension::new_dimension(2)])
            .unwrap()
            .into_column(),
    )
    .unwrap();

    let options = table_options(schema);
    load_frame(&uri, tmp.path(), &df, "types", &options).unwrap();

    // The table was not analysed.
    let reltuples = count(
        &uri,
        &format!("SELECT reltuples::bigint FROM pg_class WHERE oid = '{schema}.types'::regclass"),
    );
    assert_eq!(reltuples, -1);

    let row = |column: &str| -> Vec<String> {
        query_strings(
            &uri,
            &format!(
                "SELECT COALESCE({column}::text, 'NULL') FROM {schema}.types ORDER BY id DESC"
            ),
            &[],
        )
    };

    assert_eq!(
        row("id"),
        vec![((100_i64 << 53) | 1).to_string(), "3".into(), "2".into()]
    );
    assert_eq!(row("small"), vec!["-5", "7", "NULL"]);
    assert_eq!(row("real"), vec!["1.5", "0", "-2.25"]);
    assert_eq!(row("double"), vec!["1e+300", "NaN", "NULL"]);
    assert_eq!(row("flag"), vec!["true", "NULL", "false"]);
    assert_eq!(row("name"), vec!["José", "a\"b,c", "NULL"]);
    assert_eq!(row("ints"), vec!["{1,NULL,3}", "NULL", "{}"]);
    assert_eq!(row("words"), vec![r#"{a,"b c"}"#, "{}", r#"{"{x}"}"#]);
    assert_eq!(row("day"), vec!["1970-01-01", "1969-12-31", "2023-11-14"]);
    assert_eq!(
        row("ts"),
        vec![
            "2023-11-14 22:13:20.123456",
            "1969-12-31 23:59:59.999999",
            "1970-01-01 00:00:00"
        ]
    );
    assert_eq!(
        row("(tstz AT TIME ZONE 'UTC')"),
        vec![
            "2023-11-14 22:13:20.123",
            "1970-01-01 00:00:00.001",
            "1970-01-01 00:00:00"
        ]
    );
    assert_eq!(row("pair"), vec!["{1,2}", "{5,6}", "{3,4}"]);

    // Appending to an existing table with columns that cannot be sent in binary format
    // falls back to CSV.
    execute(
        &uri,
        &format!("CREATE TABLE {schema}.mixed (id BIGINT, value NUMERIC, label VARCHAR(5))"),
    );
    let mixed = df!(
        "id" => [1_i32, 2],
        "value" => [Some(1.25_f64), None],
        "label" => ["ab", "cde"],
    )
    .unwrap();
    load_frame(
        &uri,
        tmp.path(),
        &mixed,
        "mixed",
        &LoadTableOptions {
            analyze: true,
            ..options
        },
    )
    .unwrap();

    assert_eq!(
        query_strings(
            &uri,
            &format!(
                "SELECT id || ':' || COALESCE(value::text, 'NULL') || ':' || label \
                 FROM {schema}.mixed ORDER BY id"
            ),
            &[],
        ),
        vec!["1:1.25:ab", "2:NULL:cde"]
    );
    let reltuples = count(
        &uri,
        &format!("SELECT reltuples::bigint FROM pg_class WHERE oid = '{schema}.mixed'::regclass"),
    );
    assert_eq!(reltuples, 2);
}

#[test]
fn test_load_table_rebuild_indices() {
    let Some(uri) = database_uri() else { return };
    let tmp = TempDir::new().unwrap();
    let db_schema = DbSchema::new(&uri);
    let schema = db_schema.name.as_str();

    execute(
        &uri,
        &format!(
            "CREATE SCHEMA {schema};
             CREATE TABLE {schema}.data (id BIGINT PRIMARY KEY, ra DOUBLE PRECISION, \
                                         name TEXT UNIQUE);
             CREATE INDEX data_ra_idx ON {schema}.data (ra);
             CREATE INDEX data_lower_name_idx ON {schema}.data (lower(name)) WHERE ra > 0;"
        ),
    );
    let before = index_definitions(&uri, schema, "data");
    assert_eq!(before.len(), 4);

    let options = LoadTableOptions {
        rebuild_indices: true,
        ..table_options(schema)
    };

    let df = df!(
        "id" => [1_i64, 2, 3],
        "ra" => [10.0, 20.0, 30.0],
        "name" => ["a", "b", "c"],
    )
    .unwrap();
    load_frame(&uri, tmp.path(), &df, "data", &options).unwrap();

    assert_eq!(
        count(&uri, &format!("SELECT COUNT(*) FROM {schema}.data")),
        3
    );
    assert_eq!(index_definitions(&uri, schema, "data"), before);

    // A duplicate primary key cannot be recreated. The other indices are recreated and the
    // error shows how to recreate the primary key.
    let duplicate = df!("id" => [1_i64], "ra" => [40.0], "name" => ["d"]).unwrap();
    let err = load_frame(&uri, tmp.path(), &duplicate, "data", &options).unwrap_err();
    let message = format!("{err:#}");
    assert!(message.contains("Recreate them with"), "{message}");
    assert!(message.contains("PRIMARY KEY (id)"), "{message}");
    assert_eq!(index_definitions(&uri, schema, "data").len(), 3);

    // Indices are not dropped if another table depends on them, and nothing is loaded.
    execute(
        &uri,
        &format!(
            "DELETE FROM {schema}.data WHERE ra = 40;
             ALTER TABLE {schema}.data ADD PRIMARY KEY (id);
             CREATE TABLE {schema}.child (id BIGINT REFERENCES {schema}.data (id));"
        ),
    );
    let more = df!("id" => [5_i64], "ra" => [50.0], "name" => ["e"]).unwrap();
    let err = load_frame(&uri, tmp.path(), &more, "data", &options).unwrap_err();
    assert!(
        format!("{err:#}").contains("Failed dropping the indices"),
        "{err:#}"
    );
    assert_eq!(
        count(&uri, &format!("SELECT COUNT(*) FROM {schema}.data")),
        3
    );
    assert_eq!(index_definitions(&uri, schema, "data").len(), 4);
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
fn test_load_xmatch_version_table_without_run_id() {
    let Some(uri) = database_uri() else { return };
    let tmp = TempDir::new().unwrap();
    let db_schema = DbSchema::new(&uri);
    let schema = db_schema.name.as_str();

    let xm = make_product(tmp.path(), "test", RUN_ID);

    // A version table created before the run_id column was added.
    execute(
        &uri,
        &format!(
            "CREATE SCHEMA {schema}; \
             CREATE TABLE {schema}.version (id SERIAL PRIMARY KEY, plan TEXT, tag TEXT);"
        ),
    );

    load_xmatch(&xm, &uri, &load_options(schema)).unwrap();

    // The plan is added and the table is not modified.
    assert_eq!(
        column_names(&uri, schema, "version"),
        vec!["id", "plan", "tag"]
    );
    assert_eq!(
        rows_per_plan(&uri, schema, "catalog"),
        vec![("test".to_string(), 100)]
    );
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

/// Creates the `sdss_id_flat` and `sdss_id_to_catalog` tables, with the datamodel in
/// sdss6db and indices on sdss_id and catalogid, and a row in each for a catalogid from a
/// previous cross-match. The `sdss_id_to_catalog` table has a column for `cat_a` but not
/// for `cat_b`.
fn create_sdss_id_tables(uri: &str, schema: &str) {
    execute(
        uri,
        &format!(
            "CREATE TABLE {schema}.sdss_id_flat (
                sdss_id BIGINT, catalogid BIGINT, version_id SMALLINT,
                ra_sdss_id DOUBLE PRECISION, dec_sdss_id DOUBLE PRECISION,
                n_associated SMALLINT, ra_catalogid DOUBLE PRECISION,
                dec_catalogid DOUBLE PRECISION, pk BIGINT PRIMARY KEY, rank INTEGER);
             CREATE TABLE {schema}.sdss_id_to_catalog (
                pk BIGINT PRIMARY KEY, sdss_id BIGINT, catalogid BIGINT, version_id INTEGER,
                lead TEXT, cat_a__a_id BIGINT, gaia_dr2_source__source_id BIGINT);
             CREATE INDEX ON {schema}.sdss_id_flat (sdss_id);
             CREATE INDEX ON {schema}.sdss_id_flat (catalogid);
             INSERT INTO {schema}.sdss_id_flat VALUES (7, 5, 21, 1, 1, 1, 1, 1, 10, 1);
             INSERT INTO {schema}.sdss_id_to_catalog VALUES (20, 7, 5, 21, 'gaia', NULL, 3);"
        ),
    );
}

fn sdss_id_options(schema: &str) -> LoadSdssIdOptions {
    LoadSdssIdOptions {
        schema: schema.to_string(),
        quiet: true,
        ..Default::default()
    }
}

/// Returns every other catalogid of the product, in ascending order.
fn alternate_catalogids(xm: &XMatch) -> Vec<i64> {
    let mut catalogids: Vec<i64> = u64s(&read_catalog(xm), "catalogid")
        .into_iter()
        .map(|catalogid| catalogid as i64)
        .collect();
    catalogids.sort();
    catalogids.into_iter().step_by(2).collect()
}

#[test]
fn test_load_sdss_id() {
    let Some(uri) = database_uri() else { return };
    let tmp = TempDir::new().unwrap();
    let db_schema = DbSchema::new(&uri);
    let schema = db_schema.name.as_str();

    let xm = make_product(tmp.path(), "test", RUN_ID);
    load_xmatch(&xm, &uri, &load_options(schema)).unwrap();
    create_sdss_id_tables(&uri, schema);

    // The selection also has a catalogid that is not in the product and one from a
    // previous cross-match, which are not loaded.
    let selected = alternate_catalogids(&xm);
    assert!(!selected.is_empty());
    assert!(selected.len() < read_catalog(&xm).height());
    let mut catalogids = selected.clone();
    catalogids.extend([(RUN_ID << 53) | ((1 << 52) - 1), 5]);
    let parquet = tmp.path().join("catalogids.parquet");
    write_parquet(&df!("catalogid" => catalogids).unwrap(), &parquet);

    // The first sdss_id was in a previous cross-match, with two rows. The coordinates of
    // the catalogid are used, not those of the existing rows.
    let inherited = selected[0] & SDSS_ID_MASK as i64;
    execute(
        &uri,
        &format!(
            "INSERT INTO {schema}.sdss_id_flat VALUES
                ({inherited}, 6, 21, 123.5, -45.5, 1, 1, 1, 8, 1),
                ({inherited}, 7, 25, 200.0, 10.0, 1, 1, 1, 9, 1);"
        ),
    );

    let source = SdssIdSource::Parquet(vec![parquet]);

    load_sdss_id(&xm, &uri, &source, &sdss_id_options(schema)).unwrap();

    let n = selected.len() as i64;
    let version_id = count(&uri, &format!("SELECT id::bigint FROM {schema}.version"));

    // sdss_id_flat.
    let rows = client(&uri)
        .query(
            &format!(
                "SELECT pk, sdss_id, catalogid, version_id::integer, n_associated::integer, \
                 rank, ra_sdss_id = ra_catalogid AND dec_sdss_id = dec_catalogid, \
                 ra_sdss_id, dec_sdss_id \
                 FROM {schema}.sdss_id_flat WHERE pk > 10 ORDER BY pk"
            ),
            &[],
        )
        .unwrap();
    assert_eq!(rows.len() as i64, n);
    for (ii, row) in rows.iter().enumerate() {
        let catalogid: i64 = row.get(2);
        assert_eq!(row.get::<_, i64>(0), 11 + ii as i64);
        assert_eq!(row.get::<_, i64>(1), catalogid & SDSS_ID_MASK as i64);
        assert_eq!(catalogid, selected[ii]);
        assert_eq!(row.get::<_, i32>(3) as i64, version_id);
        assert_eq!(row.get::<_, i32>(4), 1);
        assert_eq!(row.get::<_, i32>(5), 1);
        assert!(row.get::<_, bool>(6));
        assert_ne!(row.get::<_, f64>(7), 123.5);
        assert_ne!(row.get::<_, f64>(8), -45.5);
    }

    // sdss_id_to_catalog. The column for cat_b is added.
    let columns = column_names(&uri, schema, "sdss_id_to_catalog");
    assert!(columns.iter().any(|c| c == "cat_b__b_id"), "{columns:?}");

    // No index is added on the new cat_b column or the existing cat_a column.
    let indexed = query_strings(
        &uri,
        "SELECT a.attname::text FROM pg_index i JOIN pg_attribute a \
         ON a.attrelid = i.indrelid AND a.attnum = ANY(i.indkey) \
         WHERE i.indrelid = $1::text::regclass ORDER BY 1",
        &[&format!("{schema}.sdss_id_to_catalog")],
    );
    assert_eq!(indexed, vec!["pk"]);
    assert_eq!(
        count(
            &uri,
            &format!("SELECT COUNT(*) FROM {schema}.sdss_id_to_catalog")
        ),
        n + 1
    );
    assert_eq!(
        count(
            &uri,
            &format!(
                "SELECT MIN(pk) FROM {schema}.sdss_id_to_catalog WHERE version_id = {version_id}"
            )
        ),
        21
    );
    assert_eq!(
        count(
            &uri,
            &format!(
                "SELECT COUNT(*) FROM {schema}.sdss_id_to_catalog s \
                 JOIN {schema}.catalog c USING (catalogid) \
                 WHERE s.version_id = {version_id} AND s.lead = c.added_by \
                 AND s.sdss_id = s.catalogid & {SDSS_ID_MASK}"
            )
        ),
        n
    );

    // The catalogue columns match the best entries in the catalog_to tables.
    for (table, column, pk) in [
        ("catalog_to_cat_a", "cat_a__a_id", "a_id"),
        ("catalog_to_cat_b", "cat_b__b_id", "b_id"),
    ] {
        let n_best = count(
            &uri,
            &format!(
                "SELECT COUNT(*) FROM {schema}.{table} \
                 WHERE best AND catalogid = ANY(ARRAY{selected:?}::bigint[])"
            ),
        );
        assert!(n_best > 0, "{table}");

        let n_match = count(
            &uri,
            &format!(
                "SELECT COUNT(*) FROM {schema}.sdss_id_to_catalog s \
                 JOIN {schema}.{table} t ON t.catalogid = s.catalogid AND t.best \
                 AND t.{pk} = s.{column}"
            ),
        );
        let n_not_null = count(
            &uri,
            &format!(
                "SELECT COUNT(*) FROM {schema}.sdss_id_to_catalog \
                 WHERE {column} IS NOT NULL"
            ),
        );
        assert_eq!(n_match, n_best, "{table}");
        assert_eq!(n_not_null, n_best, "{table}");
    }

    // The run_id has already been loaded.
    let err = load_sdss_id(&xm, &uri, &source, &sdss_id_options(schema)).unwrap_err();
    assert!(
        err.to_string()
            .contains("already contains catalogids with run_id 100"),
        "{err:#}"
    );
}

#[test]
fn test_load_sdss_id_update() {
    let Some(uri) = database_uri() else { return };
    let tmp = TempDir::new().unwrap();
    let db_schema = DbSchema::new(&uri);
    let schema = db_schema.name.as_str();

    let xm = make_product(tmp.path(), "test", RUN_ID);
    load_xmatch(&xm, &uri, &load_options(schema)).unwrap();
    create_sdss_id_tables(&uri, schema);

    let mut all: Vec<i64> = u64s(&read_catalog(&xm), "catalogid")
        .into_iter()
        .map(|catalogid| catalogid as i64)
        .collect();
    all.sort();
    let first = alternate_catalogids(&xm);
    assert!(first.len() < all.len());

    let first_parquet = tmp.path().join("first.parquet");
    write_parquet(&df!("catalogid" => first.clone()).unwrap(), &first_parquet);
    load_sdss_id(
        &xm,
        &uri,
        &SdssIdSource::Parquet(vec![first_parquet]),
        &sdss_id_options(schema),
    )
    .unwrap();

    // All the catalogids are now selected. Without --update the load fails; with it, only
    // the catalogids that were not loaded are added.
    let all_parquet = tmp.path().join("all.parquet");
    write_parquet(&df!("catalogid" => all.clone()).unwrap(), &all_parquet);
    let source = SdssIdSource::Parquet(vec![all_parquet]);

    let err = load_sdss_id(&xm, &uri, &source, &sdss_id_options(schema)).unwrap_err();
    assert!(
        err.to_string()
            .contains("already contains catalogids with run_id 100"),
        "{err:#}"
    );

    let update_options = LoadSdssIdOptions {
        update: true,
        ..sdss_id_options(schema)
    };
    load_sdss_id(&xm, &uri, &source, &update_options).unwrap();

    let n_first = first.len() as i64;
    let n_all = all.len() as i64;
    for table in ["sdss_id_flat", "sdss_id_to_catalog"] {
        let catalogids = client(&uri)
            .query(
                &format!(
                    "SELECT catalogid FROM {schema}.{table} \
                     WHERE catalogid >> 53 = {RUN_ID} ORDER BY catalogid"
                ),
                &[],
            )
            .unwrap()
            .iter()
            .map(|row| row.get::<_, i64>(0))
            .collect::<Vec<_>>();
        assert_eq!(catalogids, all, "{table}");
    }

    // The pks of the new rows continue from those of the first load.
    assert_eq!(
        count(&uri, &format!("SELECT MAX(pk) FROM {schema}.sdss_id_flat")),
        10 + n_all
    );
    assert_eq!(
        count(
            &uri,
            &format!("SELECT MAX(pk) FROM {schema}.sdss_id_to_catalog")
        ),
        20 + n_all
    );
    assert_eq!(
        count(
            &uri,
            &format!(
                "SELECT COUNT(*) FROM {schema}.sdss_id_flat \
                 WHERE pk > {} AND catalogid = ANY(ARRAY{first:?}::bigint[])",
                10 + n_first
            )
        ),
        0
    );

    // Updating again adds nothing.
    load_sdss_id(&xm, &uri, &source, &update_options).unwrap();
    assert_eq!(
        count(&uri, &format!("SELECT COUNT(*) FROM {schema}.sdss_id_flat")),
        1 + n_all
    );
}

#[test]
fn test_load_sdss_id_unmatched_catalogue() {
    let Some(uri) = database_uri() else { return };
    let tmp = TempDir::new().unwrap();
    let db_schema = DbSchema::new(&uri);
    let schema = db_schema.name.as_str();

    let xm = make_product(tmp.path(), "test", RUN_ID);
    load_xmatch(&xm, &uri, &load_options(schema)).unwrap();
    create_sdss_id_tables(&uri, schema);

    // Only the catalogids without a best match in cat_b are selected, so the cat_b column
    // is not added to sdss_id_to_catalog.
    let catalog_to_b = read_catalog_to(&xm, "cat_b")
        .lazy()
        .filter(col("best"))
        .collect()
        .unwrap();
    let matched_b = u64s(&catalog_to_b, "catalogid");
    assert!(!matched_b.is_empty());
    let selected: Vec<i64> = u64s(&read_catalog(&xm), "catalogid")
        .into_iter()
        .filter(|catalogid| !matched_b.contains(catalogid))
        .map(|catalogid| catalogid as i64)
        .collect();
    assert!(!selected.is_empty());

    let parquet = tmp.path().join("catalogids.parquet");
    write_parquet(&df!("catalogid" => selected.clone()).unwrap(), &parquet);
    let source = SdssIdSource::Parquet(vec![parquet]);
    load_sdss_id(&xm, &uri, &source, &sdss_id_options(schema)).unwrap();

    let columns = column_names(&uri, schema, "sdss_id_to_catalog");
    assert!(!columns.iter().any(|c| c == "cat_b__b_id"), "{columns:?}");
    assert_eq!(
        count(
            &uri,
            &format!(
                "SELECT COUNT(*) FROM {schema}.sdss_id_to_catalog \
                 WHERE catalogid = ANY(ARRAY{selected:?}::bigint[]) AND cat_a__a_id IS NOT NULL"
            )
        ),
        selected.len() as i64
    );
}

#[test]
fn test_load_sdss_id_plan_not_loaded() {
    let Some(uri) = database_uri() else { return };
    let tmp = TempDir::new().unwrap();
    let db_schema = DbSchema::new(&uri);
    let schema = db_schema.name.as_str();

    let xm = make_product(tmp.path(), "test", RUN_ID);
    execute(&uri, &format!("CREATE SCHEMA {schema}"));
    create_sdss_id_tables(&uri, schema);

    let source = SdssIdSource::Table {
        schema: schema.to_string(),
        table: "target".to_string(),
    };

    let err = load_sdss_id(&xm, &uri, &source, &sdss_id_options(schema)).unwrap_err();
    assert!(format!("{err:#}").contains("is not in"), "{err:#}");

    // The plan is in the version table but the catalogids have not been loaded.
    execute(
        &uri,
        &format!(
            "CREATE TABLE {schema}.version (id SERIAL PRIMARY KEY, plan TEXT, tag TEXT);
             INSERT INTO {schema}.version (plan, tag) VALUES ('test', 'test');
             CREATE TABLE {schema}.catalog (catalogid BIGINT, version_id INTEGER);"
        ),
    );
    let err = load_sdss_id(&xm, &uri, &source, &sdss_id_options(schema)).unwrap_err();
    assert!(
        format!("{err:#}").contains("does not contain catalogids"),
        "{err:#}"
    );

    assert_eq!(
        count(&uri, &format!("SELECT COUNT(*) FROM {schema}.sdss_id_flat")),
        1
    );
}

#[test]
fn test_cli_load_sdss_id_targetdb() {
    let Some(uri) = database_uri() else { return };
    let tmp = TempDir::new().unwrap();
    let db_schema = DbSchema::new(&uri);
    let schema = db_schema.name.as_str();

    let xm = make_product(tmp.path(), "test", RUN_ID);
    load_xmatch(&xm, &uri, &load_options(schema)).unwrap();
    create_sdss_id_tables(&uri, schema);

    // A targetdb with all the catalogids of the product and a catalogid from a previous
    // cross-match. The first two catalogids are in ops_sky cartons and are skipped, although
    // the second one is also in a science carton. The third one is not in any carton and the
    // rest are in a science carton.
    let mut all: Vec<i64> = u64s(&read_catalog(&xm), "catalogid")
        .into_iter()
        .map(|catalogid| catalogid as i64)
        .collect();
    all.sort();
    assert!(all.len() > 3);
    let (sky_only, sky_science) = (all[0], all[1]);

    let mut science = all[3..].to_vec();
    science.extend([5, sky_science]);
    let mut target = all.clone();
    target.push(5);
    execute(
        &uri,
        &format!(
            "CREATE TABLE {schema}.target (catalogid BIGINT PRIMARY KEY);
             CREATE TABLE {schema}.carton (pk SERIAL PRIMARY KEY, carton TEXT);
             CREATE TABLE {schema}.carton_to_target (
                 pk BIGSERIAL PRIMARY KEY, carton_pk INTEGER, catalogid BIGINT);
             INSERT INTO {schema}.target (catalogid) SELECT unnest(ARRAY{target:?}::bigint[]);
             INSERT INTO {schema}.carton (pk, carton)
                 VALUES (1, 'mwm_science'), (2, 'ops_sky_boss_best'), (3, 'ops_sky_apogee_good');
             INSERT INTO {schema}.carton_to_target (carton_pk, catalogid)
                 SELECT 1, unnest(ARRAY{science:?}::bigint[]);
             INSERT INTO {schema}.carton_to_target (carton_pk, catalogid)
                 SELECT carton_pk, catalogid
                 FROM (VALUES (2), (3)) AS v (carton_pk),
                      unnest(ARRAY[{sky_only}, {sky_science}]::bigint[]) AS catalogid;"
        ),
    );

    let selected = all[2..].to_vec();

    let output = Command::new(env!("CARGO_BIN_EXE_xmatch-rs"))
        .args(["database", "load-sdss-id", &uri])
        .arg(&xm.path)
        .args(["--targetdb", "--target-schema", schema])
        .args(["--schema", schema, "--quiet"])
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");

    let mut catalogids: Vec<i64> = client(&uri)
        .query(
            &format!("SELECT catalogid FROM {schema}.sdss_id_flat WHERE pk > 10"),
            &[],
        )
        .unwrap()
        .iter()
        .map(|row| row.get(0))
        .collect();
    catalogids.sort();
    assert_eq!(catalogids, selected);

    assert_eq!(
        count(
            &uri,
            &format!("SELECT COUNT(*) FROM {schema}.sdss_id_to_catalog")
        ),
        selected.len() as i64 + 1
    );
}

#[test]
fn test_load_xmatch_added_catalogue() {
    let Some(uri) = database_uri() else { return };
    let tmp = TempDir::new().unwrap();
    let db_schema = DbSchema::new(&uri);
    let schema = db_schema.name.as_str();

    let mut xm = make_product(tmp.path(), "test", RUN_ID);
    load_xmatch(&xm, &uri, &load_options(schema)).unwrap();

    let count_table = |table: &str| count(&uri, &format!("SELECT COUNT(*) FROM {schema}.{table}"));
    let n_catalog = count_table("catalog");
    let n_cat_b = count_table("catalog_to_cat_b");

    // Add a catalogue with 10 rows that match A and 10 new targets.
    let (ra, dec) = patch(100, 10.0, 10.0);
    let (ra_c, mut dec_c) = offset_coords(&ra[..20], &dec[..20], 0.3);
    for dec in dec_c.iter_mut().skip(10) {
        *dec += 60.0 / 3600.0;
    }
    let cat_c = coords_df("c_id", arange(0, 20), ra_c, dec_c);
    let hats_c = make_hats(tmp.path(), "cat_c", &cat_c, "c_id");
    xm.add_catalogue(&hats_c, AddCatalogueOptions::default())
        .unwrap();
    run(&mut xm);

    let options = LoadXMatchOptions {
        update: Some(1),
        ..load_options(schema)
    };
    load_xmatch(&xm, &uri, &options).unwrap();

    assert_eq!(count_table("catalog"), n_catalog + 10);
    assert_eq!(count_table("catalog_to_cat_b"), n_cat_b);
    assert_eq!(count_table("catalog_to_cat_c"), 20);
    assert_eq!(count_table("version"), 1);

    // It cannot be loaded twice.
    let err = load_xmatch(&xm, &uri, &options).unwrap_err();
    assert!(err.to_string().contains("already contains"), "{err:#}");
}

/*
 *  @Author: José Sánchez-Gallego (gallegoj@uw.edu)
 *  @Date: 2026-12-05
 *  @Filename: mod.rs
 *  @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)
 */

//! Database utilities.
//!
//! Tools to load cross-match products, the sdss_id tables, and Parquet files into PostgreSQL,
//! and to download and copy tables. Data is streamed with `COPY` so that large tables can be
//! loaded and downloaded without materialising them in memory.

mod binary_copy;
pub mod copy;
pub mod download;
pub mod load;
pub mod pgpass;
pub mod sdss_id;
pub mod xmatch;

use std::sync::LazyLock;

use anyhow::{Context, Result, bail};
use console::style;
use polars::prelude::*;
use postgres::{Client, Config, NoTls};
use regex::Regex;

pub use copy::{CopyTableOptions, copy_table};
pub use download::{DownloadTableOptions, download_table};
pub use load::{LoadTableOptions, check_no_provisional_catalogids, load_table};
pub use sdss_id::{LoadSdssIdOptions, SdssIdSource, load_sdss_id};
pub use xmatch::{LoadXMatchOptions, load_xmatch};

/// Connects to a database using a URI (e.g., `postgresql://user@host:5432/dbname`).
///
/// If the URI does not include a password, it is looked up in the PostgreSQL password file
/// (`.pgpass`), as libpq does. See [`pgpass`].
pub fn connect(database_uri: &str) -> Result<Client> {
    let mut config = database_uri
        .parse::<Config>()
        .context("Invalid database URI")?;

    if config.get_password().is_none()
        && let Some(password) = pgpass::find_password(&config)
    {
        config.password(password);
    }

    config
        .connect(NoTls)
        .context("Could not connect to the database")
}

/// Connects to a database to load data. See [`connect`].
///
/// `synchronous_commit` is turned off for the session, so that commits do not wait for the
/// WAL to be flushed to disk. This does not risk the consistency of the database, but the
/// last transactions may be lost if the server crashes.
pub fn connect_for_loading(database_uri: &str) -> Result<Client> {
    let mut client = connect(database_uri)?;
    client.batch_execute("SET synchronous_commit = off")?;
    Ok(client)
}

/// Quotes an SQL identifier.
pub fn quote_ident(ident: &str) -> String {
    format!("\"{}\"", ident.replace('"', "\"\""))
}

/// Returns the quoted, schema-qualified name of a table.
pub fn qualified_name(schema: &str, table: &str) -> String {
    format!("{}.{}", quote_ident(schema), quote_ident(table))
}

/// Checks if a table exists in the database.
pub fn table_exists(client: &mut Client, schema: &str, table: &str) -> Result<bool> {
    let row = client.query_one(
        "SELECT EXISTS (SELECT 1 FROM information_schema.tables \
         WHERE table_schema = $1 AND table_name = $2)",
        &[&schema, &table],
    )?;
    Ok(row.get(0))
}

/// Returns the columns of a table as tuples of name, SQL type, and whether the column is
/// `NOT NULL`.
pub fn get_table_columns(
    client: &mut Client,
    schema: &str,
    table: &str,
) -> Result<Vec<(String, String, bool)>> {
    let rows = client.query(
        "SELECT a.attname::text, format_type(a.atttypid, a.atttypmod), a.attnotnull \
         FROM pg_attribute a \
         JOIN pg_class c ON a.attrelid = c.oid \
         JOIN pg_namespace n ON c.relnamespace = n.oid \
         WHERE n.nspname = $1 AND c.relname = $2 AND a.attnum > 0 AND NOT a.attisdropped \
         ORDER BY a.attnum",
        &[&schema, &table],
    )?;

    Ok(rows
        .iter()
        .map(|row| (row.get(0), row.get(1), row.get(2)))
        .collect())
}

/// Returns the primary key columns of a table, in order.
pub fn get_primary_key_columns(
    client: &mut Client,
    schema: &str,
    table: &str,
) -> Result<Vec<String>> {
    let rows = client.query(
        "SELECT a.attname::text FROM pg_index i \
         JOIN pg_attribute a ON a.attrelid = i.indrelid AND a.attnum = ANY(i.indkey) \
         WHERE i.indrelid = $1::text::regclass AND i.indisprimary \
         ORDER BY array_position(i.indkey, a.attnum)",
        &[&qualified_name(schema, table)],
    )?;

    Ok(rows.iter().map(|row| row.get(0)).collect())
}

/// Returns the name of the index of the primary key of a table, if it has one.
pub fn get_primary_key_index_name(
    client: &mut Client,
    schema: &str,
    table: &str,
) -> Result<Option<String>> {
    let row = client.query_opt(
        "SELECT ci.relname::text FROM pg_index i \
         JOIN pg_class ci ON ci.oid = i.indexrelid \
         WHERE i.indrelid = $1::text::regclass AND i.indisprimary",
        &[&qualified_name(schema, table)],
    )?;

    Ok(row.map(|row| row.get(0)))
}

/// Information about an index.
#[derive(Debug, Clone, PartialEq)]
pub struct IndexInfo {
    pub name: String,
    pub definition: String,
    pub is_unique: bool,
    /// The `USING ...` clause of the index definition.
    pub using_clause: String,
}

static INDEX_DEF_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^CREATE (UNIQUE )?INDEX (\S+) ON \S+ (USING .+)$").unwrap());

/// Parses an index definition from `pg_indexes`.
pub fn parse_index_definition(definition: &str) -> Option<IndexInfo> {
    let captures = INDEX_DEF_RE.captures(definition)?;
    Some(IndexInfo {
        name: captures[2].to_string(),
        definition: definition.to_string(),
        is_unique: captures.get(1).is_some(),
        using_clause: captures[3].to_string(),
    })
}

/// Returns the indices defined on a table.
pub fn get_index_info(client: &mut Client, schema: &str, table: &str) -> Result<Vec<IndexInfo>> {
    let rows = client.query(
        "SELECT indexdef FROM pg_indexes WHERE schemaname = $1 AND tablename = $2",
        &[&schema, &table],
    )?;

    Ok(rows
        .iter()
        .filter_map(|row| parse_index_definition(&row.get::<_, String>(0)))
        .collect())
}

/// Returns the number of rows in a table. If `approximate`, the estimate from `pg_class` is
/// returned, which is much faster for large tables.
pub fn get_row_count(
    client: &mut Client,
    schema: &str,
    table: &str,
    approximate: bool,
) -> Result<i64> {
    if approximate {
        let row = client.query_opt(
            "SELECT reltuples::bigint FROM pg_class \
             JOIN pg_namespace ON pg_namespace.oid = pg_class.relnamespace \
             WHERE pg_namespace.nspname = $1 AND relname = $2",
            &[&schema, &table],
        )?;
        // reltuples is -1 for tables that have never been analysed.
        return Ok(row.map(|row| row.get::<_, i64>(0)).unwrap_or(0).max(0));
    }

    let row = client.query_one(
        &format!("SELECT COUNT(*) FROM {}", qualified_name(schema, table)),
        &[],
    )?;
    Ok(row.get(0))
}

/// Returns the SQL type for a Polars data type.
pub fn polars_to_sql_type(dtype: &DataType) -> Result<String> {
    let sql_type = match dtype {
        DataType::UInt8 | DataType::Int8 | DataType::Int16 => "SMALLINT",
        DataType::UInt16 | DataType::Int32 => "INTEGER",
        DataType::UInt32 | DataType::UInt64 | DataType::Int64 => "BIGINT",
        DataType::Float32 => "REAL",
        DataType::Float64 => "DOUBLE PRECISION",
        DataType::String => "TEXT",
        DataType::Boolean => "BOOLEAN",
        DataType::Date => "DATE",
        DataType::Datetime(_, Some(_)) => "TIMESTAMP WITH TIME ZONE",
        DataType::Datetime(_, None) => "TIMESTAMP WITHOUT TIME ZONE",
        DataType::List(inner) => return Ok(format!("{}[]", polars_to_sql_type(inner)?)),
        DataType::Array(inner, size) => {
            return Ok(format!("{}[{size}]", polars_to_sql_type(inner)?));
        }
        other => bail!("Unsupported data type {other:?}."),
    };

    Ok(sql_type.to_string())
}

/// Returns the Polars data type for a PostgreSQL data type, as listed in
/// `information_schema.columns.data_type`. Unknown types are mapped to `String`.
pub fn sql_to_polars_type(sql_type: &str) -> DataType {
    match sql_type.to_lowercase().as_str() {
        "smallint" | "smallserial" => DataType::Int16,
        "integer" | "serial" => DataType::Int32,
        "bigint" | "bigserial" => DataType::Int64,
        "real" => DataType::Float32,
        "double precision" | "numeric" | "decimal" => DataType::Float64,
        "boolean" => DataType::Boolean,
        "date" => DataType::Date,
        "timestamp" | "timestamp without time zone" => {
            DataType::Datetime(TimeUnit::Microseconds, None)
        }
        "timestamp with time zone" => {
            DataType::Datetime(TimeUnit::Microseconds, Some(TimeZone::UTC))
        }
        _ => DataType::String,
    }
}

/// Returns the `CREATE TABLE` statement for a table with the columns of a Polars schema.
pub fn create_table_sql(schema: &str, table: &str, columns: &Schema) -> Result<String> {
    create_table_sql_with_serial(schema, table, columns, None)
}

/// Returns the `CREATE TABLE` statement for a table with the columns of a Polars schema,
/// preceded by a `BIGSERIAL` column named `serial`, if given.
pub(crate) fn create_table_sql_with_serial(
    schema: &str,
    table: &str,
    columns: &Schema,
    serial: Option<&str>,
) -> Result<String> {
    let serial_def = serial.map(|name| Ok(format!("  {} BIGSERIAL", quote_ident(name))));

    let column_defs = serial_def
        .into_iter()
        .chain(columns.iter().map(|(name, dtype)| {
            polars_to_sql_type(dtype)
                .map(|sql_type| format!("  {} {sql_type}", quote_ident(name)))
                .with_context(|| format!("Cannot create column {name:?}"))
        }))
        .collect::<Result<Vec<_>>>()?;

    Ok(format!(
        "CREATE TABLE {} (\n{}\n);",
        qualified_name(schema, table),
        column_defs.join(",\n")
    ))
}

static FUNCTION_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^\s*(\w+)\((.*)\)\s*$").unwrap());

/// Returns the column expression of an index on a list of columns or a function of columns
/// (e.g., `q3c_ang2ipix(ra, dec)`), with all the identifiers quoted.
pub fn index_expression(columns: &[String]) -> Result<String> {
    if columns.is_empty() {
        bail!("An index must have at least one column.");
    }

    if columns.len() == 1 && columns[0].contains('(') {
        let Some(captures) = FUNCTION_RE.captures(&columns[0]) else {
            bail!("Invalid function index {:?}.", columns[0]);
        };

        let args: Vec<String> = captures[2]
            .split(',')
            .map(str::trim)
            .filter(|arg| !arg.is_empty())
            .map(quote_ident)
            .collect();

        // Function indices need an extra pair of parentheses.
        return Ok(format!(
            "({}({}))",
            quote_ident(&captures[1]),
            args.join(", ")
        ));
    }

    Ok(columns
        .iter()
        .map(|column| quote_ident(column))
        .collect::<Vec<_>>()
        .join(", "))
}

/// Creates the schema if it does not exist.
pub fn create_schema(client: &mut Client, schema: &str) -> Result<()> {
    client.batch_execute(&format!(
        "CREATE SCHEMA IF NOT EXISTS {}",
        quote_ident(schema)
    ))?;
    Ok(())
}

/// Adds a primary key to a table.
pub fn add_primary_key(
    client: &mut Client,
    schema: &str,
    table: &str,
    columns: &[String],
) -> Result<()> {
    let columns = columns
        .iter()
        .map(|column| quote_ident(column))
        .collect::<Vec<_>>()
        .join(", ");

    client.batch_execute(&format!(
        "ALTER TABLE {} ADD PRIMARY KEY ({columns})",
        qualified_name(schema, table)
    ))?;
    Ok(())
}

/// Creates an index on a table. See [`index_expression`].
pub fn create_index(
    client: &mut Client,
    schema: &str,
    table: &str,
    columns: &[String],
) -> Result<()> {
    client.batch_execute(&format!(
        "CREATE INDEX ON {} ({})",
        qualified_name(schema, table),
        index_expression(columns)?
    ))?;
    Ok(())
}

/// Prints a message unless `quiet`.
pub(crate) fn print_info(quiet: bool, message: &str) {
    if !quiet {
        crate::progress::suspend(|| println!("{} {message}", style("[i]").blue()));
    }
}

/// Prints a success message unless `quiet`.
pub(crate) fn print_success(quiet: bool, message: &str) {
    if !quiet {
        crate::progress::suspend(|| println!("{} {message}", style("[✔]").green()));
    }
}

/// Prints a warning message unless `quiet`.
pub(crate) fn print_warning(quiet: bool, message: &str) {
    if !quiet {
        crate::progress::suspend(|| println!("{} {message}", style("[!]").yellow()));
    }
}

/// Returns the current UTC time as a string.
pub(crate) fn now_utc() -> String {
    chrono::Utc::now()
        .format("%Y-%m-%d %H:%M:%S UTC")
        .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_create_table_sql_with_serial() {
        let columns = Schema::from_iter([Field::new("catalogid".into(), DataType::Int64)]);
        let sql = create_table_sql_with_serial("catalogdb", "test", &columns, Some("pk")).unwrap();
        assert_eq!(
            sql,
            "CREATE TABLE \"catalogdb\".\"test\" (\n  \"pk\" BIGSERIAL,\n  \"catalogid\" BIGINT\n);"
        );
        assert_eq!(
            create_table_sql_with_serial("catalogdb", "test", &columns, None).unwrap(),
            create_table_sql("catalogdb", "test", &columns).unwrap()
        );
    }

    #[test]
    fn test_quote_ident() {
        assert_eq!(quote_ident("ra"), "\"ra\"");
        assert_eq!(quote_ident("we\"ird"), "\"we\"\"ird\"");
        assert_eq!(
            qualified_name("catalogdb", "gaia"),
            "\"catalogdb\".\"gaia\""
        );
    }

    #[test]
    fn test_index_expression() {
        assert_eq!(index_expression(&["ra".into()]).unwrap(), "\"ra\"");
        assert_eq!(
            index_expression(&["ra".into(), "dec".into()]).unwrap(),
            "\"ra\", \"dec\""
        );
        assert_eq!(
            index_expression(&["q3c_ang2ipix(ra, dec)".into()]).unwrap(),
            "(\"q3c_ang2ipix\"(\"ra\", \"dec\"))"
        );
        assert!(index_expression(&[]).is_err());
    }

    #[test]
    fn test_create_table_sql() {
        let schema = Schema::from_iter([
            Field::new("id".into(), DataType::UInt64),
            Field::new("ra".into(), DataType::Float64),
            Field::new("flags".into(), DataType::List(Box::new(DataType::Int16))),
            Field::new(
                "mags".into(),
                DataType::Array(Box::new(DataType::Float32), 3),
            ),
            Field::new(
                "added_on".into(),
                DataType::Datetime(TimeUnit::Milliseconds, Some(TimeZone::UTC)),
            ),
        ]);

        let sql = create_table_sql("catalogdb", "test", &schema).unwrap();
        assert_eq!(
            sql,
            "CREATE TABLE \"catalogdb\".\"test\" (\n  \"id\" BIGINT,\n  \"ra\" DOUBLE PRECISION,\n  \
             \"flags\" SMALLINT[],\n  \"mags\" REAL[3],\n  \"added_on\" TIMESTAMP WITH TIME ZONE\n);"
        );
    }

    #[test]
    fn test_parse_index_definition() {
        let info = parse_index_definition(
            "CREATE UNIQUE INDEX gaia_pkey ON catalogdb.gaia USING btree (source_id)",
        )
        .unwrap();
        assert_eq!(info.name, "gaia_pkey");
        assert!(info.is_unique);
        assert_eq!(info.using_clause, "USING btree (source_id)");

        assert!(parse_index_definition("something else").is_none());
    }
}

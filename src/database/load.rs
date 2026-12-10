/*
 *  @Author: José Sánchez-Gallego (gallegoj@uw.edu)
 *  @Date: 2026-12-05
 *  @Filename: load.rs
 *  @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)
 */

//! Loads Parquet files into the database.

use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use polars::prelude::*;
use postgres::{Client, GenericClient};

use super::binary_copy::{binary_casts, get_column_types, write_binary};
use super::{
    add_primary_key, connect_for_loading, create_index, create_schema, create_table_sql, now_utc,
    print_info, print_success, qualified_name, quote_ident, table_exists,
};
use crate::polars_expressions::lit_u64;
use crate::tools::{lf_row_count, to_pl_path};
use crate::xmatch::tools::RUN_ID_BIT_SHIFT;

/// Run ID of the provisional catalogids assigned in phase 3 and replaced in phase 4.
const PROVISIONAL_RUN_ID: u64 = 2047;

/// String used to represent nulls in the CSV data sent with `COPY`.
const NULL_VALUE: &str = "\\N";

/// Options to load Parquet files into a table.
#[derive(Debug, Clone)]
pub struct LoadTableOptions {
    /// Database schema.
    pub schema: String,
    /// Maximum number of rows sent in each `COPY` command.
    pub chunk_size: usize,
    /// Create the table if it does not exist.
    pub create_table: bool,
    /// Primary key column, created after loading the data.
    pub primary_key: Option<String>,
    /// Indices created after loading the data. Each index is a column, a function of
    /// columns (e.g., `q3c_ang2ipix(ra, dec)`), or a comma-separated list of columns.
    pub indices: Vec<String>,
    /// If the table exists, drop its indices and primary key before loading the data and
    /// recreate them afterwards.
    pub rebuild_indices: bool,
    /// Do not print messages or show progress bars.
    pub quiet: bool,
    /// Run `VACUUM` on the table after loading.
    pub vacuum: bool,
    /// Run `ANALYZE` on the table after loading.
    pub analyze: bool,
}

impl Default for LoadTableOptions {
    fn default() -> Self {
        Self {
            schema: "public".to_string(),
            chunk_size: 1_000_000,
            create_table: true,
            primary_key: None,
            indices: Vec::new(),
            rebuild_indices: false,
            quiet: false,
            vacuum: false,
            analyze: false,
        }
    }
}

/// Runs a load function over a list of items in parallel.
///
/// Each worker thread has its own connection (`client` is used by the first one) and pulls
/// the next item to load. The progress bar is incremented after each item. Returns the
/// connections when all the items have been loaded. Rayon is not used here because Polars
/// can run other tasks of the pool on a thread that is waiting, which would need more
/// connections than workers.
pub(crate) fn parallel_load<T, F>(
    items: &[T],
    n_workers: usize,
    database_uri: &str,
    client: Client,
    bar: &indicatif::ProgressBar,
    load: F,
) -> Result<Vec<Client>>
where
    T: Sync,
    F: Fn(&mut Client, &T) -> Result<()> + Sync,
{
    let n_workers = n_workers.max(1).min(items.len().max(1));
    let mut clients = vec![client];
    for _ in 1..n_workers {
        clients.push(connect_for_loading(database_uri)?);
    }

    let next_item = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);

    let results: Vec<(Client, Result<()>)> = std::thread::scope(|scope| {
        let handles: Vec<_> = clients
            .into_iter()
            .map(|mut client| {
                let (next_item, failed, load) = (&next_item, &failed, &load);

                scope.spawn(move || {
                    let result = (|| -> Result<()> {
                        loop {
                            if failed.load(Ordering::Relaxed) {
                                return Ok(());
                            }

                            let index = next_item.fetch_add(1, Ordering::Relaxed);
                            let Some(item) = items.get(index) else {
                                return Ok(());
                            };

                            load(&mut client, item)?;
                            bar.inc(1);
                        }
                    })();

                    if result.is_err() {
                        failed.store(true, Ordering::Relaxed);
                    }

                    (client, result)
                })
            })
            .collect();

        handles
            .into_iter()
            .map(|handle| handle.join().expect("A load worker panicked."))
            .collect()
    });

    let mut clients: Vec<Client> = Vec::new();
    for (client, result) in results {
        result?;
        clients.push(client);
    }

    Ok(clients)
}

/// Loads Parquet files (or directories of Parquet files) into a table.
pub fn load_table(
    paths: &[PathBuf],
    database_uri: &str,
    table: &str,
    options: &LoadTableOptions,
) -> Result<()> {
    let quiet = options.quiet;
    let schema = options.schema.as_str();
    let qualified = format!("{schema}.{table}");

    let lf = scan_parquet_paths(paths)?;

    check_no_provisional_catalogids(&lf)?;

    print_info(
        quiet,
        &format!("Starting DB load process on {}.", now_utc()),
    );

    let columns = lf.clone().collect_schema()?;

    if let Some(primary_key) = &options.primary_key
        && !columns.contains(primary_key)
    {
        bail!("Primary key {primary_key} not found in the dataset.");
    }

    let mut client = connect_for_loading(database_uri)?;
    let exists = table_exists(&mut client, schema, table)?;
    if !exists {
        if !options.create_table {
            bail!("Table {qualified} does not exist in the database.");
        }

        create_schema(&mut client, schema)?;
        client.batch_execute(&create_table_sql(schema, table, &columns)?)?;
        print_success(
            quiet,
            &format!("Created table {qualified} in the database."),
        );
    }

    let n_rows = lf_row_count(&lf)? as u64;

    let dropped = if exists && options.rebuild_indices {
        drop_indices_with_status(&mut client, schema, table, quiet)?
    } else {
        Vec::new()
    };

    let t0 = Instant::now();
    let bar = if quiet {
        indicatif::ProgressBar::hidden()
    } else {
        crate::progress::progress_bar("Loading data into database", n_rows)
    };

    let result = copy_lazyframe(
        &mut client,
        lf,
        schema,
        table,
        options.chunk_size,
        Some(&bar),
    );
    bar.finish_and_clear();

    if let Err(err) = result {
        if let Err(restore_err) =
            restore_indices_with_status(&mut client, schema, table, &dropped, quiet)
        {
            log::error!("{restore_err:#}");
        }
        return Err(err);
    }

    print_success(
        quiet,
        &format!(
            "Loaded {n_rows} rows into database {qualified} in {:.1} seconds.",
            t0.elapsed().as_secs_f64()
        ),
    );

    restore_indices_with_status(&mut client, schema, table, &dropped, quiet)?;

    if let Some(primary_key) = &options.primary_key {
        create_primary_key_with_status(&mut client, schema, table, primary_key, quiet)?;
    }

    if !options.indices.is_empty() {
        let indices: Vec<Vec<String>> = options
            .indices
            .iter()
            .map(|index| {
                if index.contains('(') {
                    vec![index.clone()]
                } else {
                    index
                        .split(',')
                        .map(|column| column.trim().to_string())
                        .collect()
                }
            })
            .collect();
        create_indices_with_status(&mut client, schema, table, &indices, quiet)?;
    }

    vacuum_analyze_with_status(
        &mut client,
        schema,
        table,
        options.vacuum,
        options.analyze,
        quiet,
    )?;

    Ok(())
}

/// Scans a list of Parquet files or directories with Parquet files.
pub fn scan_parquet_paths(paths: &[PathBuf]) -> Result<LazyFrame> {
    if paths.is_empty() {
        bail!("No paths provided.");
    }

    let mut files: Vec<PathBuf> = Vec::new();
    for path in paths {
        if !path.exists() {
            bail!("Path {} does not exist.", path.display());
        }

        if path.is_dir() {
            let pattern = format!("{}/**/*.parquet", path.display());
            let mut dir_files: Vec<PathBuf> =
                glob::glob(&pattern)?.filter_map(|p| p.ok()).collect();
            dir_files.sort();
            files.extend(dir_files);
        } else {
            files.push(path.clone());
        }
    }

    if files.is_empty() {
        bail!("No Parquet files found.");
    }

    let args = ScanArgsParquet {
        hive_options: HiveOptions::new_disabled(),
        ..Default::default()
    };

    let frames = files
        .iter()
        .map(|file| Ok(LazyFrame::scan_parquet(to_pl_path(file)?, args.clone())?))
        .collect::<Result<Vec<_>>>()?;

    Ok(concat(frames, UnionArgs::default())?)
}

/// Fails if a frame has provisional catalogids.
///
/// Provisional catalogids (run_id 2047) are not stable and are replaced in phase 4; they
/// must never be loaded into the database. As signed 64-bit integers they are negative, so
/// a negative catalogid is also rejected.
pub fn check_no_provisional_catalogids(lf: &LazyFrame) -> Result<()> {
    let schema = lf.clone().collect_schema()?;

    let Some(dtype) = schema.get("catalogid") else {
        return Ok(());
    };

    let bad = if dtype.is_unsigned_integer() {
        col("catalogid")
            .cast(DataType::UInt64)
            .gt_eq(lit_u64(PROVISIONAL_RUN_ID << RUN_ID_BIT_SHIFT))
    } else if dtype.is_signed_integer() {
        col("catalogid").lt(lit(0))
    } else {
        return Ok(());
    };

    let n_bad = lf
        .clone()
        .select([bad
            .fill_null(lit(false))
            .cast(DataType::UInt64)
            .sum()
            .alias("n_bad")])
        .collect_with_engine(Engine::Streaming)?
        .unwrap_single()
        .column("n_bad")?
        .u64()?
        .get(0)
        .unwrap_or(0);

    if n_bad > 0 {
        bail!(
            "The data contains {n_bad} provisional catalogids. Run phase 4 on the cross-match \
             product before loading it into the database."
        );
    }

    Ok(())
}

/// Streams a lazy frame into a table using `COPY ... FROM STDIN`.
///
/// The data is sent in binary format when all the columns of the frame can be converted
/// exactly to the types of the table columns (see [`binary_casts`]), and in CSV format
/// otherwise. The columns of the frame must exist in the table. Returns the number of rows
/// loaded.
pub fn copy_lazyframe<C: GenericClient>(
    client: &mut C,
    lf: LazyFrame,
    schema: &str,
    table: &str,
    chunk_size: usize,
    bar: Option<&indicatif::ProgressBar>,
) -> Result<u64> {
    let columns: Vec<String> = lf
        .clone()
        .collect_schema()?
        .iter_names()
        .map(|name| quote_ident(name))
        .collect();

    let frame_schema = lf.clone().collect_schema()?;
    let pg_types = get_column_types(client, schema, table)?;

    let (statement, lf, binary_types) = match binary_casts(&frame_schema, &pg_types) {
        Ok((casts, types)) => (
            format!(
                "COPY {} ({}) FROM STDIN WITH (FORMAT BINARY)",
                qualified_name(schema, table),
                columns.join(", ")
            ),
            lf.select(casts),
            Some(types),
        ),
        Err(reason) => {
            log::info!("Loading {schema}.{table} in CSV format: {reason}.");
            (
                format!(
                    "COPY {} ({}) FROM STDIN WITH (FORMAT CSV, NULL '{}')",
                    qualified_name(schema, table),
                    columns.join(", "),
                    NULL_VALUE
                ),
                prepare_for_csv(lf)?,
                None,
            )
        }
    };

    let batches =
        lf.collect_batches(Engine::Streaming, true, NonZeroUsize::new(chunk_size), true)?;

    let mut n_rows: u64 = 0;
    for batch in batches {
        let mut df = batch?;
        if df.height() == 0 {
            continue;
        }

        let mut writer = client.copy_in(&statement)?;
        match &binary_types {
            Some(types) => write_binary(&mut writer, &df, types)?,
            None => CsvWriter::new(&mut writer)
                .include_header(false)
                .with_null_value(NULL_VALUE.into())
                .finish(&mut df)?,
        }
        n_rows += writer.finish()?;

        if let Some(bar) = bar {
            bar.inc(df.height() as u64);
        }
    }

    Ok(n_rows)
}

/// Converts the columns of a frame that cannot be written as CSV in a format that PostgreSQL
/// understands: lists and arrays become array literals (`{1,2,3}`) and datetimes are
/// formatted as ISO 8601 strings.
fn prepare_for_csv(lf: LazyFrame) -> Result<LazyFrame> {
    let schema = lf.clone().collect_schema()?;

    let mut exprs: Vec<Expr> = Vec::new();
    for (name, dtype) in schema.iter() {
        let name = name.as_str();
        let expr = match dtype {
            DataType::List(inner) | DataType::Array(inner, _) => {
                let list = match dtype {
                    DataType::Array(inner, _) => col(name).cast(DataType::List(inner.clone())),
                    _ => col(name),
                };

                let element = if matches!(inner.as_ref(), DataType::String) {
                    // Quote strings and escape backslashes and quotes.
                    concat_str(
                        [
                            lit("\""),
                            element()
                                .str()
                                .replace_all(lit("\\"), lit("\\\\"), true)
                                .str()
                                .replace_all(lit("\""), lit("\\\""), true),
                            lit("\""),
                        ],
                        "",
                        false,
                    )
                } else if matches!(inner.as_ref(), DataType::List(_) | DataType::Array(_, _)) {
                    bail!("Nested lists are not supported (column {name:?}).");
                } else {
                    element().cast(DataType::String)
                };

                let joined = list
                    .list()
                    .eval(element.fill_null(lit("NULL")))
                    .list()
                    .join(lit(","), true);

                concat_str([lit("{"), joined, lit("}")], "", false).alias(name)
            }
            DataType::Datetime(_, tz) => {
                let format = if tz.is_some() {
                    "%Y-%m-%dT%H:%M:%S%.f%:z"
                } else {
                    "%Y-%m-%dT%H:%M:%S%.f"
                };
                col(name).dt().strftime(format).alias(name)
            }
            _ => col(name),
        };
        exprs.push(expr);
    }

    Ok(lf.select(exprs))
}

pub(crate) fn create_primary_key_with_status(
    client: &mut Client,
    schema: &str,
    table: &str,
    primary_key: &str,
    quiet: bool,
) -> Result<()> {
    let qualified = format!("{schema}.{table}");
    let t0 = Instant::now();

    let spinner = status_spinner(
        quiet,
        &format!("Creating PK on {qualified} ({primary_key})"),
    );
    let result = add_primary_key(client, schema, table, &[primary_key.to_string()]);
    spinner.finish_and_clear();
    result?;

    print_success(
        quiet,
        &format!(
            "Created PK on {qualified} in {:.1} seconds.",
            t0.elapsed().as_secs_f64()
        ),
    );

    Ok(())
}

pub(crate) fn create_indices_with_status(
    client: &mut Client,
    schema: &str,
    table: &str,
    indices: &[Vec<String>],
    quiet: bool,
) -> Result<()> {
    let qualified = format!("{schema}.{table}");
    let t0 = Instant::now();

    for index in indices {
        let spinner = status_spinner(quiet, &format!("Creating index {}", index.join(", ")));
        let result = create_index(client, schema, table, index);
        spinner.finish_and_clear();
        result.with_context(|| format!("Failed creating index {index:?}"))?;
    }

    print_success(
        quiet,
        &format!(
            "Created indices on {qualified} in {:.1} seconds.",
            t0.elapsed().as_secs_f64()
        ),
    );

    Ok(())
}

/// A statement that recreates an index or constraint dropped by [`drop_indices_with_status`].
pub(crate) struct DroppedIndex {
    name: String,
    sql: String,
}

/// Drops the indices of a table, including its primary key and unique and exclusion
/// constraints, and returns the statements that recreate them, in order.
///
/// The indices are dropped in a single transaction. It fails if other objects depend on them
/// (e.g., a foreign key in another table that references the primary key).
pub(crate) fn drop_indices_with_status(
    client: &mut Client,
    schema: &str,
    table: &str,
    quiet: bool,
) -> Result<Vec<DroppedIndex>> {
    let qualified = qualified_name(schema, table);
    let mut dropped: Vec<DroppedIndex> = Vec::new();
    let mut drops: Vec<String> = Vec::new();
    let mut cluster: Option<String> = None;

    let mut transaction = client.transaction()?;

    let constraints = transaction.query(
        "SELECT c.conname::text, pg_get_constraintdef(c.oid), ts.spcname::text, \
                i.indisclustered \
         FROM pg_constraint c \
         JOIN pg_index i ON i.indexrelid = c.conindid \
         JOIN pg_class ci ON ci.oid = c.conindid \
         LEFT JOIN pg_tablespace ts ON ts.oid = ci.reltablespace \
         WHERE c.conrelid = $1::text::regclass AND c.contype IN ('p', 'u', 'x') \
         ORDER BY c.contype, c.conname",
        &[&qualified],
    )?;

    for row in &constraints {
        let name: String = row.get(0);
        let definition: String = row.get(1);
        let tablespace: Option<String> = row.get(2);

        let mut sql = format!(
            "ALTER TABLE {qualified} ADD CONSTRAINT {} {definition}",
            quote_ident(&name)
        );
        if let Some(tablespace) = tablespace {
            sql.push_str(&format!(
                " USING INDEX TABLESPACE {}",
                quote_ident(&tablespace)
            ));
        }

        if row.get::<_, bool>(3) {
            cluster = Some(name.clone());
        }

        drops.push(format!(
            "ALTER TABLE {qualified} DROP CONSTRAINT {}",
            quote_ident(&name)
        ));
        dropped.push(DroppedIndex { name, sql });
    }

    let indices = transaction.query(
        "SELECT ci.relname::text, pg_get_indexdef(i.indexrelid), ts.spcname::text, \
                i.indisclustered \
         FROM pg_index i \
         JOIN pg_class ci ON ci.oid = i.indexrelid \
         LEFT JOIN pg_tablespace ts ON ts.oid = ci.reltablespace \
         WHERE i.indrelid = $1::text::regclass \
           AND NOT EXISTS (SELECT 1 FROM pg_constraint c \
                           WHERE c.conindid = i.indexrelid AND c.conrelid = i.indrelid \
                             AND c.contype IN ('p', 'u', 'x')) \
         ORDER BY ci.relname",
        &[&qualified],
    )?;

    for row in &indices {
        let name: String = row.get(0);
        let mut sql: String = row.get(1);
        if let Some(tablespace) = row.get::<_, Option<String>>(2) {
            sql.push_str(&format!(" TABLESPACE {}", quote_ident(&tablespace)));
        }

        if row.get::<_, bool>(3) {
            cluster = Some(name.clone());
        }

        drops.push(format!("DROP INDEX {}", qualified_name(schema, &name)));
        dropped.push(DroppedIndex { name, sql });
    }

    if let Some(name) = cluster {
        dropped.push(DroppedIndex {
            sql: format!("ALTER TABLE {qualified} CLUSTER ON {}", quote_ident(&name)),
            name: format!("{name} (CLUSTER)"),
        });
    }

    if drops.is_empty() {
        return Ok(dropped);
    }

    for drop in &drops {
        transaction.batch_execute(drop).with_context(|| {
            format!(
                "Failed dropping the indices of {schema}.{table}. Other objects, such as \
                 foreign keys, may depend on them."
            )
        })?;
    }
    transaction.commit()?;

    for index in &dropped {
        log::debug!("Dropped index on {schema}.{table}: {}", index.sql);
    }

    print_info(
        quiet,
        &format!(
            "Dropped {} indices and constraints on {schema}.{table}. They will be recreated \
             after loading.",
            drops.len()
        ),
    );

    Ok(dropped)
}

/// Recreates the indices dropped by [`drop_indices_with_status`].
///
/// All the indices are recreated even if one fails, in which case the statements of the
/// indices that could not be created are returned in the error.
pub(crate) fn restore_indices_with_status(
    client: &mut Client,
    schema: &str,
    table: &str,
    dropped: &[DroppedIndex],
    quiet: bool,
) -> Result<()> {
    if dropped.is_empty() {
        return Ok(());
    }

    let t0 = Instant::now();
    let mut failed: Vec<String> = Vec::new();

    for index in dropped {
        let spinner = status_spinner(quiet, &format!("Recreating index {}", index.name));
        let result = client.batch_execute(&index.sql);
        spinner.finish_and_clear();

        if let Err(err) = result {
            log::error!("Failed recreating index {}: {err}", index.name);
            failed.push(format!("{};", index.sql));
        }
    }

    if !failed.is_empty() {
        bail!(
            "Failed recreating {} indices on {schema}.{table}. Recreate them with:\n{}",
            failed.len(),
            failed.join("\n")
        );
    }

    print_success(
        quiet,
        &format!(
            "Recreated indices on {schema}.{table} in {:.1} seconds.",
            t0.elapsed().as_secs_f64()
        ),
    );

    Ok(())
}

/// Runs `VACUUM`, `ANALYZE`, or `VACUUM ANALYZE` on a table. Does nothing if neither
/// `vacuum` nor `analyze` is set.
pub(crate) fn vacuum_analyze_with_status(
    client: &mut Client,
    schema: &str,
    table: &str,
    vacuum: bool,
    analyze: bool,
    quiet: bool,
) -> Result<()> {
    let command = match (vacuum, analyze) {
        (true, true) => "VACUUM ANALYZE",
        (true, false) => "VACUUM",
        (false, true) => "ANALYZE",
        (false, false) => return Ok(()),
    };

    let qualified = format!("{schema}.{table}");
    let t0 = Instant::now();

    let spinner = status_spinner(quiet, &format!("Running {command} on {qualified}"));
    let result = client.batch_execute(&format!("{command} {}", qualified_name(schema, table)));
    spinner.finish_and_clear();
    result?;

    print_success(
        quiet,
        &format!(
            "{command} completed on {qualified} in {:.1} seconds.",
            t0.elapsed().as_secs_f64()
        ),
    );

    Ok(())
}

pub(crate) fn status_spinner(quiet: bool, message: &str) -> indicatif::ProgressBar {
    if quiet {
        indicatif::ProgressBar::hidden()
    } else {
        crate::progress::spinner(message)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_check_no_provisional_catalogids() {
        let good = df!("catalogid" => [100_u64 << 53 | 5, 101_u64 << 53]).unwrap();
        assert!(check_no_provisional_catalogids(&good.lazy()).is_ok());

        let bad = df!("catalogid" => [100_u64 << 53, 2047_u64 << 53 | 1]).unwrap();
        let err = check_no_provisional_catalogids(&bad.lazy()).unwrap_err();
        assert!(err.to_string().contains("1 provisional catalogids"));

        let signed = df!("catalogid" => [5_i64, -1]).unwrap();
        assert!(check_no_provisional_catalogids(&signed.lazy()).is_err());

        let no_column = df!("id" => [1_i64]).unwrap();
        assert!(check_no_provisional_catalogids(&no_column.lazy()).is_ok());
    }

    #[test]
    fn test_prepare_for_csv() {
        let df = df!(
            "id" => [1_i64, 2],
            "flags" => [Series::new("".into(), [1_i32, 2]), Series::new("".into(), [3_i32])],
        )
        .unwrap();

        let out = prepare_for_csv(df.lazy()).unwrap().collect().unwrap();
        let flags: Vec<Option<&str>> = out.column("flags").unwrap().str().unwrap().iter().collect();
        assert_eq!(flags, vec![Some("{1,2}"), Some("{3}")]);
    }
}

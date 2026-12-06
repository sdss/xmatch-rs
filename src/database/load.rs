/*
 *  @Author: José Sánchez-Gallego (gallegoj@uw.edu)
 *  @Date: 2026-12-05
 *  @Filename: load.rs
 *  @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)
 */

//! Loads HATS collections and Parquet files into the database.

use std::collections::BTreeMap;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use polars::prelude::*;
use postgres::Client;

use super::{
    add_primary_key, connect, create_index, create_schema, create_table_sql, now_utc, print_info,
    print_success, qualified_name, quote_ident, table_exists,
};
use crate::hats::dataset::PartitionInfo;
use crate::hats::tools::get_pixel_path;
use crate::polars_expressions::lit_u64;
use crate::schema::{CatalogueSchema, IndexSchema};
use crate::tools::{lf_row_count, to_pl_path};
use crate::xmatch::tools::RUN_ID_BIT_SHIFT;

/// Run ID of the provisional catalogids assigned in phase 3 and replaced in phase 4.
const PROVISIONAL_RUN_ID: u64 = 2047;

/// String used to represent nulls in the CSV data sent with `COPY`.
const NULL_VALUE: &str = "\\N";

/// Options to load a HATS collection.
#[derive(Debug, Clone)]
pub struct LoadHatsOptions {
    /// Table name. Defaults to the table name in the catalogue schema.
    pub table: Option<String>,
    /// Database schema. Defaults to the database schema in the catalogue schema.
    pub schema: Option<String>,
    /// Path to the catalogue schema. Defaults to the schema in the HATS collection.
    pub catalogue_schema: Option<PathBuf>,
    /// Load the HATS columns (`healpix_29`, `hats_norder`, `hats_dir`, `hats_npix`).
    pub load_hats_columns: bool,
    /// Create the table if it does not exist.
    pub create_table: bool,
    /// Create the primary key after loading the data.
    pub create_primary_key: bool,
    /// Create the indices in the catalogue schema after loading the data.
    pub create_indices: bool,
    /// Number of pixels loaded in parallel.
    pub n_workers: usize,
    /// Maximum number of rows sent in each `COPY` command.
    pub chunk_size: usize,
    /// Do not print messages or show progress bars.
    pub quiet: bool,
}

impl Default for LoadHatsOptions {
    fn default() -> Self {
        Self {
            table: None,
            schema: None,
            catalogue_schema: None,
            load_hats_columns: true,
            create_table: true,
            create_primary_key: true,
            create_indices: true,
            n_workers: 1,
            chunk_size: 1_000_000,
            quiet: false,
        }
    }
}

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
    /// Do not print messages or show progress bars.
    pub quiet: bool,
}

impl Default for LoadTableOptions {
    fn default() -> Self {
        Self {
            schema: "public".to_string(),
            chunk_size: 1_000_000,
            create_table: true,
            primary_key: None,
            indices: Vec::new(),
            quiet: false,
        }
    }
}

/// Loads the object catalogue of a HATS collection into the database.
///
/// The table columns are those of the Parquet files in the collection, renamed to their
/// `database_name` in the catalogue schema. The pixels are loaded in parallel. If
/// `load_hats_columns`, the `_healpix_29` column is loaded as `healpix_29` and the
/// `hats_norder`, `hats_dir`, and `hats_npix` columns are added; otherwise `_healpix_29` is
/// dropped.
pub fn load_hats(hats_path: &Path, database_uri: &str, options: &LoadHatsOptions) -> Result<()> {
    let quiet = options.quiet;
    print_info(
        quiet,
        &format!("Starting DB load process on {}.", now_utc()),
    );

    let dataset_path = hats_path.join("object").join("dataset");
    if !dataset_path.is_dir() {
        bail!("No dataset found at {}.", dataset_path.display());
    }

    let cat_schema =
        CatalogueSchema::for_collection(hats_path, options.catalogue_schema.as_deref())?;
    let schema = options
        .schema
        .clone()
        .unwrap_or_else(|| cat_schema.database.schema.clone());
    let table = options
        .table
        .clone()
        .unwrap_or_else(|| cat_schema.database.table_name.clone());
    let qualified = format!("{schema}.{table}");

    let partition_info = PartitionInfo::from_dataset(&hats_path.join("object"), true)?;
    let pixels: Vec<(u8, u64)> = partition_info.into_iter().collect();
    if pixels.is_empty() {
        bail!("The HATS collection has no pixels.");
    }

    let renames = cat_schema.database_names();

    // Get the final schema of the table from the first pixel.
    let (order, npix) = pixels[0];
    let mut sample = prepare_pixel(
        &dataset_path,
        order,
        npix,
        &renames,
        options.load_hats_columns,
    )?;
    let columns = sample.collect_schema()?;

    let mut client = connect(database_uri)?;
    if !table_exists(&mut client, &schema, &table)? {
        if !options.create_table {
            bail!("Table {qualified} does not exist in the database.");
        }

        create_schema(&mut client, &schema)?;
        client.batch_execute(&create_table_sql(&schema, &table, &columns)?)?;
        print_success(
            quiet,
            &format!("Created table {qualified} in the database."),
        );
    }

    let column_names: Vec<String> = columns.iter_names().map(|name| name.to_string()).collect();

    let t0 = Instant::now();
    let bar = if quiet {
        indicatif::ProgressBar::hidden()
    } else {
        crate::progress::progress_bar("Loading dataset into database", pixels.len() as u64)
    };

    // Each worker thread has its own connection and pulls the next pixel to load. Rayon is
    // not used here because Polars can run other tasks of the pool on a thread that is
    // waiting, which would need more connections than workers.
    let n_workers = options.n_workers.max(1).min(pixels.len());
    let mut clients = vec![client];
    for _ in 1..n_workers {
        clients.push(connect(database_uri)?);
    }

    let next_pixel = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);

    let results: Vec<(Client, Result<()>)> = std::thread::scope(|scope| {
        let handles: Vec<_> = clients
            .into_iter()
            .map(|mut client| {
                let next_pixel = &next_pixel;
                let failed = &failed;
                let (dataset_path, renames, column_names, schema, table, pixels, bar) = (
                    &dataset_path,
                    &renames,
                    &column_names,
                    &schema,
                    &table,
                    &pixels,
                    &bar,
                );

                scope.spawn(move || {
                    let result = (|| -> Result<()> {
                        loop {
                            if failed.load(Ordering::Relaxed) {
                                return Ok(());
                            }

                            let index = next_pixel.fetch_add(1, Ordering::Relaxed);
                            let Some(&(order, npix)) = pixels.get(index) else {
                                return Ok(());
                            };

                            let lf = prepare_pixel(
                                dataset_path,
                                order,
                                npix,
                                renames,
                                options.load_hats_columns,
                            )?
                            .select(
                                column_names
                                    .iter()
                                    .map(|name| col(name.as_str()))
                                    .collect::<Vec<_>>(),
                            );

                            copy_lazyframe(
                                &mut client,
                                lf,
                                schema,
                                table,
                                options.chunk_size,
                                None,
                            )
                            .with_context(|| {
                                format!("Failed loading pixel Norder={order}/Npix={npix}")
                            })?;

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
    bar.finish_and_clear();

    let mut clients: Vec<Client> = Vec::new();
    for (client, result) in results {
        result?;
        clients.push(client);
    }

    print_success(
        quiet,
        &format!(
            "Loaded dataset into database {qualified} in {:.1} seconds.",
            t0.elapsed().as_secs_f64()
        ),
    );

    let mut client = clients.pop().unwrap();

    if options.create_primary_key {
        let primary_key = cat_schema.database_name(&cat_schema.primary_key);
        create_primary_key_with_status(&mut client, &schema, &table, &primary_key, quiet)?;
    }

    if options.create_indices && !cat_schema.database.indices.is_empty() {
        let indices: Vec<Vec<String>> = cat_schema
            .database
            .indices
            .iter()
            .map(|index| match index {
                IndexSchema::Column(column) => vec![column.clone()],
                IndexSchema::Columns(columns) => columns.clone(),
            })
            .collect();
        create_indices_with_status(&mut client, &schema, &table, &indices, quiet)?;
    }

    Ok(())
}

/// Returns a lazy frame with the data of a pixel, ready to be loaded into the database.
fn prepare_pixel(
    dataset_path: &Path,
    order: u8,
    npix: u64,
    renames: &BTreeMap<String, String>,
    load_hats_columns: bool,
) -> Result<LazyFrame> {
    let pixel_path = get_pixel_path(&dataset_path.to_path_buf(), order, npix);
    let lf = LazyFrame::scan_parquet(
        to_pl_path(&pixel_path)?.join("**/*.parquet"),
        ScanArgsParquet {
            hive_options: HiveOptions::new_disabled(),
            ..Default::default()
        },
    )?;

    let names: Vec<String> = lf
        .clone()
        .collect_schema()?
        .iter_names()
        .map(|name| name.to_string())
        .collect();

    let (old, new): (Vec<&str>, Vec<&str>) = names
        .iter()
        .filter_map(|name| {
            renames
                .get(name)
                .filter(|db_name| *db_name != name)
                .map(|db_name| (name.as_str(), db_name.as_str()))
        })
        .unzip();
    let mut lf = lf.rename(old, new, true);

    if names.iter().any(|name| name == "_healpix_29") {
        if load_hats_columns {
            lf = lf.rename(["_healpix_29"], ["healpix_29"], true);
        } else {
            lf = lf.drop(Selector::ByName {
                names: Arc::new(["_healpix_29".into()]),
                strict: true,
            });
        }
    }

    if load_hats_columns {
        lf = lf.with_columns([
            lit(order).cast(DataType::UInt8).alias("hats_norder"),
            lit((npix / 10_000 * 10_000) as u32)
                .cast(DataType::UInt32)
                .alias("hats_dir"),
            lit_u64(npix).alias("hats_npix"),
        ]);
    }

    Ok(lf)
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

    if let Some(primary_key) = &options.primary_key {
        if !columns.contains(primary_key) {
            bail!("Primary key {primary_key} not found in the dataset.");
        }
    }

    let mut client = connect(database_uri)?;
    if !table_exists(&mut client, schema, table)? {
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
    result?;

    print_success(
        quiet,
        &format!(
            "Loaded {n_rows} rows into database {qualified} in {:.1} seconds.",
            t0.elapsed().as_secs_f64()
        ),
    );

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

/// Streams a lazy frame into a table using `COPY ... FROM STDIN` in CSV format.
///
/// The columns of the frame must exist in the table. Returns the number of rows loaded.
pub fn copy_lazyframe(
    client: &mut Client,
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

    let statement = format!(
        "COPY {} ({}) FROM STDIN WITH (FORMAT CSV, NULL '{}')",
        qualified_name(schema, table),
        columns.join(", "),
        NULL_VALUE
    );

    let lf = prepare_for_csv(lf)?;
    let batches =
        lf.collect_batches(Engine::Streaming, true, NonZeroUsize::new(chunk_size), true)?;

    let mut n_rows: u64 = 0;
    for batch in batches {
        let mut df = batch?;
        if df.height() == 0 {
            continue;
        }

        let mut writer = client.copy_in(&statement)?;
        CsvWriter::new(&mut writer)
            .include_header(false)
            .with_null_value(NULL_VALUE.into())
            .finish(&mut df)?;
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

fn create_primary_key_with_status(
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
        &format!("Creating PK on {qualified} ({primary_key}) ..."),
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

fn create_indices_with_status(
    client: &mut Client,
    schema: &str,
    table: &str,
    indices: &[Vec<String>],
    quiet: bool,
) -> Result<()> {
    let qualified = format!("{schema}.{table}");
    let t0 = Instant::now();

    for index in indices {
        let spinner = status_spinner(quiet, &format!("Creating index {} ...", index.join(", ")));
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

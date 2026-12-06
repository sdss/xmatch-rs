/*
 *  @Author: José Sánchez-Gallego (gallegoj@uw.edu)
 *  @Date: 2026-12-05
 *  @Filename: download.rs
 *  @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)
 */

//! Downloads a table from the database to Parquet files.

use std::io::{BufRead, BufReader, Cursor};
use std::path::{Path, PathBuf};
use std::sync::mpsc::sync_channel;
use std::time::Instant;

use anyhow::{Context, Result, anyhow, bail};
use polars::prelude::*;

use super::{
    connect, get_row_count, now_utc, print_info, print_success, qualified_name, quote_ident,
    sql_to_polars_type, table_exists,
};

/// Format used to download timestamps (PostgreSQL `to_char`) and to parse them (Polars).
const TIMESTAMP_SQL_FORMAT: &str = "YYYY-MM-DD\"T\"HH24:MI:SS.US";
const TIMESTAMP_FORMAT: &str = "%Y-%m-%dT%H:%M:%S%.6f";

/// Options to download a table.
#[derive(Debug, Clone)]
pub struct DownloadTableOptions {
    /// Database schema of the table.
    pub schema: String,
    /// Maximum number of rows in each Parquet file. `None` writes a single file.
    pub chunk_size: Option<usize>,
    /// Number of threads converting chunks to Parquet while the table is downloaded.
    pub n_workers: usize,
    /// Delete existing Parquet files for the table in the output directory.
    pub overwrite: bool,
    /// Do not print messages or show progress bars.
    pub quiet: bool,
}

impl Default for DownloadTableOptions {
    fn default() -> Self {
        Self {
            schema: "public".to_string(),
            chunk_size: Some(10_000_000),
            n_workers: 4,
            overwrite: false,
            quiet: false,
        }
    }
}

/// Downloads a table to Parquet files `<output_path>/<table>_NNNN.parquet`.
///
/// The table is streamed with `COPY ... TO STDOUT` and split into chunks of at most
/// `chunk_size` rows, which are converted to Parquet in parallel while the download
/// continues. No intermediate files are written. Returns the number of rows downloaded.
///
/// Columns are typed from `information_schema.columns`; PostgreSQL types without a Polars
/// equivalent (e.g., arrays, JSON, intervals) are downloaded as strings.
pub fn download_table(
    database_uri: &str,
    table: &str,
    output_path: &Path,
    options: &DownloadTableOptions,
) -> Result<u64> {
    let quiet = options.quiet;
    let schema = options.schema.as_str();
    let qualified = format!("{schema}.{table}");

    let mut client = connect(database_uri)?;
    if !table_exists(&mut client, schema, table)? {
        bail!("Table {qualified} does not exist.");
    }

    std::fs::create_dir_all(output_path)?;

    let existing = existing_files(output_path, table)?;
    if !existing.is_empty() {
        if !options.overwrite {
            bail!(
                "Parquet files for {table} already exist in {}. Use --overwrite to replace them.",
                output_path.display()
            );
        }
        for file in existing {
            std::fs::remove_file(file)?;
        }
    }

    print_info(
        quiet,
        &format!("Starting download process on {}.", now_utc()),
    );

    let columns = get_column_types(&mut client, schema, table)?;
    let approx_rows = get_row_count(&mut client, schema, table, true)? as u64;
    print_info(
        quiet,
        &format!("Approximate number of rows: {approx_rows}."),
    );

    // Timestamps are formatted as ISO 8601 (in UTC for timestamps with time zone) so that
    // they can be parsed with a fixed format.
    let column_list = columns
        .iter()
        .map(|(name, dtype)| {
            let ident = quote_ident(name);
            match dtype {
                DataType::Datetime(_, Some(_)) => format!(
                    "to_char({ident} AT TIME ZONE 'UTC', '{TIMESTAMP_SQL_FORMAT}') AS {ident}"
                ),
                DataType::Datetime(_, None) => {
                    format!("to_char({ident}, '{TIMESTAMP_SQL_FORMAT}') AS {ident}")
                }
                _ => ident,
            }
        })
        .collect::<Vec<_>>()
        .join(", ");
    let statement = format!(
        "COPY (SELECT {column_list} FROM {}) TO STDOUT WITH (FORMAT CSV, HEADER FALSE)",
        qualified_name(schema, table)
    );

    let t0 = Instant::now();
    let bar = super::load::status_spinner(quiet, "");
    if !quiet {
        bar.set_length(approx_rows.max(1));
        bar.set_style(
            indicatif::ProgressStyle::with_template(
                "{spinner:.green} {msg} [{bar:40.cyan/blue}] ~{human_pos}/{human_len} ({elapsed})",
            )
            .unwrap()
            .tick_strings(crate::progress::TICK_STRINGS)
            .progress_chars(crate::progress::PROGRESS_CHARS),
        );
        bar.set_message(format!("Downloading {qualified}"));
    }

    let reader = client.copy_out(&statement)?;
    let mut reader = BufReader::with_capacity(1 << 20, reader);

    let chunk_size = options.chunk_size.unwrap_or(usize::MAX);
    let n_workers = options.n_workers.max(1);

    let (sender, receiver) = sync_channel::<(usize, Vec<u8>)>(n_workers);
    let receiver = std::sync::Mutex::new(receiver);

    let n_rows = std::thread::scope(|scope| -> Result<u64> {
        let mut handles = Vec::new();
        for _ in 0..n_workers {
            handles.push(scope.spawn(|| -> Result<()> {
                loop {
                    let message = receiver.lock().unwrap().recv();
                    let Ok((index, data)) = message else {
                        return Ok(());
                    };
                    let file = output_path.join(format!("{table}_{index:04}.parquet"));
                    write_chunk(data, &columns, &file)
                        .with_context(|| format!("Failed writing {}", file.display()))?;
                }
            }));
        }

        let read_result = (|| -> Result<u64> {
            let mut n_rows: u64 = 0;
            let mut index = 1;
            loop {
                // The COPY reader must not be read again after it returns EOF.
                let (data, rows, eof) = read_records(&mut reader, chunk_size)?;
                if rows > 0 {
                    n_rows += rows as u64;
                    bar.set_position(n_rows);
                    if sender.send((index, data)).is_err() {
                        // A worker failed. Its error is reported below.
                        break;
                    }
                    index += 1;
                }
                if eof {
                    break;
                }
            }
            Ok(n_rows)
        })();
        drop(sender);

        for handle in handles {
            handle
                .join()
                .map_err(|_| anyhow!("A download worker panicked."))??;
        }

        read_result
    })?;
    bar.finish_and_clear();

    print_success(
        quiet,
        &format!(
            "Downloaded {n_rows} rows from {qualified} in {:.1} seconds.",
            t0.elapsed().as_secs_f64()
        ),
    );
    print_info(quiet, &format!("Table saved to {}.", output_path.display()));

    Ok(n_rows)
}

/// Returns the existing Parquet files for a table in a directory.
fn existing_files(output_path: &Path, table: &str) -> Result<Vec<PathBuf>> {
    let pattern = format!(
        "{}/{}_*.parquet",
        output_path.display(),
        glob::Pattern::escape(table)
    );
    Ok(glob::glob(&pattern)?.filter_map(|path| path.ok()).collect())
}

/// Returns the columns of a table and their Polars data types.
fn get_column_types(
    client: &mut postgres::Client,
    schema: &str,
    table: &str,
) -> Result<Vec<(String, DataType)>> {
    let rows = client.query(
        "SELECT column_name::text, data_type::text FROM information_schema.columns \
         WHERE table_schema = $1 AND table_name = $2 ORDER BY ordinal_position",
        &[&schema, &table],
    )?;

    if rows.is_empty() {
        bail!("Table {schema}.{table} not found or has no columns.");
    }

    Ok(rows
        .iter()
        .map(|row| {
            let name: String = row.get(0);
            let data_type: String = row.get(1);
            (name, sql_to_polars_type(&data_type))
        })
        .collect())
}

/// Reads up to `max_records` CSV records. A record can span several lines if a quoted
/// field contains line breaks, so lines are joined until the number of quotes is even.
///
/// Returns the data, the number of records, and whether the end of the data was reached.
fn read_records<R: BufRead>(reader: &mut R, max_records: usize) -> Result<(Vec<u8>, usize, bool)> {
    let mut data: Vec<u8> = Vec::new();
    let mut n_records = 0;
    let mut quotes_open = false;
    let mut eof = false;

    while n_records < max_records {
        let start = data.len();
        let n_bytes = reader.read_until(b'\n', &mut data)?;
        if n_bytes == 0 {
            if quotes_open {
                bail!("Unexpected end of data in a quoted field.");
            }
            eof = true;
            break;
        }

        let n_quotes = data[start..].iter().filter(|&&byte| byte == b'"').count();
        if n_quotes % 2 == 1 {
            quotes_open = !quotes_open;
        }

        if !quotes_open {
            n_records += 1;
        }
    }

    Ok((data, n_records, eof))
}

/// Parses a chunk of CSV data and writes it to a Parquet file.
fn write_chunk(data: Vec<u8>, columns: &[(String, DataType)], path: &Path) -> Result<()> {
    // Booleans are written by PostgreSQL as t/f, and timestamps in its own format, so read
    // them as strings and convert them afterwards.
    let read_schema = Schema::from_iter(columns.iter().map(|(name, dtype)| {
        let read_dtype = match dtype {
            DataType::Boolean | DataType::Datetime(_, _) => DataType::String,
            other => other.clone(),
        };
        Field::new(name.as_str().into(), read_dtype)
    }));

    let df = CsvReadOptions::default()
        .with_has_header(false)
        .with_schema(Some(Arc::new(read_schema)))
        .into_reader_with_file_handle(Cursor::new(data))
        .finish()?;

    let exprs: Vec<Expr> = columns
        .iter()
        .map(|(name, dtype)| {
            let name = name.as_str();
            match dtype {
                DataType::Boolean => when(col(name).is_null())
                    .then(lit(NULL).cast(DataType::Boolean))
                    .otherwise(
                        col(name)
                            .eq(lit("t"))
                            .or(col(name).eq(lit("true")))
                            .or(col(name).eq(lit("1"))),
                    )
                    .alias(name),
                DataType::Datetime(unit, tz) => col(name)
                    .str()
                    .to_datetime(
                        Some(*unit),
                        tz.clone(),
                        StrptimeOptions {
                            format: Some(TIMESTAMP_FORMAT.into()),
                            strict: true,
                            exact: true,
                            cache: true,
                        },
                        lit("raise"),
                    )
                    .alias(name),
                _ => col(name),
            }
        })
        .collect();

    let mut df = df.lazy().select(exprs).collect()?;

    let file = std::fs::File::create(path)?;
    ParquetWriter::new(file).finish(&mut df)?;

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_read_records() {
        let data = b"1,a\n2,\"multi\nline\"\n3,c\n4,d\n";
        let mut reader = Cursor::new(&data[..]);

        let (chunk, n, eof) = read_records(&mut reader, 2).unwrap();
        assert_eq!(n, 2);
        assert!(!eof);
        assert_eq!(chunk, b"1,a\n2,\"multi\nline\"\n");

        let (chunk, n, eof) = read_records(&mut reader, 10).unwrap();
        assert_eq!(n, 2);
        assert!(eof);
        assert_eq!(chunk, b"3,c\n4,d\n");
    }

    #[test]
    fn test_write_chunk() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("chunk.parquet");

        let columns = vec![
            ("id".to_string(), DataType::Int64),
            ("flag".to_string(), DataType::Boolean),
            ("name".to_string(), DataType::String),
            (
                "added_on".to_string(),
                DataType::Datetime(TimeUnit::Microseconds, None),
            ),
        ];
        let data =
            b"1,t,\"a, b\",2026-12-05T10:00:00.000000\n2,f,,2026-12-05T10:00:01.500000\n3,,c,\n"
                .to_vec();

        write_chunk(data, &columns, &path).unwrap();

        let df =
            LazyFrame::scan_parquet(crate::tools::to_pl_path(&path).unwrap(), Default::default())
                .unwrap()
                .collect()
                .unwrap();

        assert_eq!(df.height(), 3);
        let flags: Vec<Option<bool>> = df.column("flag").unwrap().bool().unwrap().iter().collect();
        assert_eq!(flags, vec![Some(true), Some(false), None]);
        assert_eq!(
            df.column("name").unwrap().str().unwrap().get(0),
            Some("a, b")
        );
        assert!(matches!(
            df.column("added_on").unwrap().dtype(),
            DataType::Datetime(_, None)
        ));
    }
}

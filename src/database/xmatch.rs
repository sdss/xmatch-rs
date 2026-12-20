/*
 *  @Author: José Sánchez-Gallego (gallegoj@uw.edu)
 *  @Date: 2026-12-05
 *  @Filename: xmatch.rs
 *  @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)
 */

//! Loads a cross-match product into the database.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::LazyLock;
use std::time::Instant;

use anyhow::{Context, Result, anyhow, bail};
use polars::prelude::*;
use postgres::Client;
use rayon::prelude::*;
use regex::Regex;

use super::load::{
    check_no_provisional_catalogids, copy_lazyframe, create_indices_with_status,
    create_primary_key_with_status, drop_indices_with_status, parallel_load,
    restore_indices_with_status, scan_parquet_paths, vacuum_analyze_with_status,
};
use super::{
    connect_for_loading, create_schema, create_table_sql_with_serial, get_table_columns, now_utc,
    polars_to_sql_type, print_info, print_success, print_warning, qualified_name, table_exists,
};
use crate::tools::to_pl_path;
use crate::xmatch::XMatch;
use crate::xmatch::models::{CATALOG_SCHEMA, CATALOG_TO_TABLE_SCHEMA};

/// Indices created on the `catalog` table when it is first created.
const CATALOG_INDICES: &[&str] = &["healpix_29", "version_id", "added_by"];

/// Indices created on the `catalog_to` tables when they are first created. The primary key
/// of the catalogue is also indexed.
const CATALOG_TO_INDICES: &[&str] = &["catalogid", "version_id"];

/// `BIGSERIAL` column added as the first column of the `catalog_to` tables when they are
/// created, and used as their primary key. It is not in the cross-match files.
const CATALOG_TO_SERIAL_PK: &str = "pk";

/// Columns that may exist in the database tables but are not loaded. The `version` column
/// is being replaced by `version_id` and will be dropped from the tables.
const LEGACY_COLUMNS: &[&str] = &["version"];

/// Options to load a cross-match product.
#[derive(Debug, Clone)]
pub struct LoadXMatchOptions {
    /// Database schema of the `catalog` and `catalog_to` tables. Created if needed.
    pub schema: String,
    /// Name of the `catalog` table. `catalog_to` tables are `<catalog_table>_to_<catalogue>`.
    pub catalog_table: String,
    /// Name of the table, in `schema`, where the cross-match versions are stored.
    pub version_table: String,
    /// Number of files, or groups of small files, loaded in parallel.
    pub n_workers: usize,
    /// Maximum number of rows sent in each `COPY` command. Files with fewer rows are combined
    /// up to this number of rows.
    pub chunk_size: usize,
    /// Create the primary key and indices on the tables that are created. Indices are not
    /// created on existing tables.
    pub create_indices: bool,
    /// Drop the indices and primary key of the existing tables before loading them and
    /// recreate them afterwards.
    pub rebuild_indices: bool,
    /// Do not print messages or show progress bars.
    pub quiet: bool,
    /// Run `VACUUM` on the tables after loading.
    pub vacuum: bool,
    /// Run `ANALYZE` on the tables after loading.
    pub analyze: bool,
    /// Only load the rows added by this update of the last catalogue. The cross-match plan
    /// must already be in the database.
    pub update: Option<u32>,
}

impl Default for LoadXMatchOptions {
    fn default() -> Self {
        Self {
            schema: "catalogdb".to_string(),
            catalog_table: "catalog".to_string(),
            version_table: "version".to_string(),
            n_workers: 1,
            chunk_size: 1_000_000,
            create_indices: true,
            rebuild_indices: false,
            quiet: false,
            vacuum: false,
            analyze: false,
            update: None,
        }
    }
}

/// A cross-match table to load into the database.
#[derive(Debug, Clone)]
struct XMatchTable {
    table_name: String,
    dataset_path: PathBuf,
    /// Schema of the cross-match files.
    file_schema: Schema,
    /// Schema of the database table.
    db_schema: Schema,
    primary_key: Option<String>,
    /// `BIGSERIAL` column, not in the files, added when the table is created. Existing
    /// tables may or may not have it.
    serial_column: Option<String>,
    indices: Vec<String>,
    exists: bool,
    /// Files to load. If `None`, all the files in `dataset_path` are loaded.
    files: Option<Vec<PathBuf>>,
}

impl XMatchTable {
    fn files(&self) -> Result<Vec<PathBuf>> {
        if let Some(files) = &self.files {
            return Ok(files.clone());
        }

        if !self.dataset_path.exists() {
            return Ok(Vec::new());
        }

        let pattern = format!("{}/**/*.parquet", self.dataset_path.display());
        let mut files: Vec<PathBuf> = glob::glob(&pattern)?.filter_map(|p| p.ok()).collect();
        files.sort();
        Ok(files)
    }
}

/// Loads a cross-match product into the database.
///
/// Loads the `catalog` dataset and the `catalog_to_<catalogue>` dataset of each catalogue.
/// The tables are created if they do not exist; otherwise the data is appended. The
/// `_healpix_29` column is renamed to `healpix_29`.
///
/// The cross-match plan is recorded in the version table, as `plan`, with the `xmatch-rs`
/// version as `tag` and the `run_id` of the product; an existing row with the same `plan` is
/// reused. The `run_id` is not recorded if the version table already exists without a
/// `run_id` column. The `plan` column of the files is replaced by a `version_id` column that
/// references `version.id`. A legacy `version` column in existing tables is ignored.
///
/// Before any data is loaded, checks that all the catalogues are complete, that the product
/// has no provisional catalogids, that the columns and types of the existing tables match
/// the cross-match datasets, and that the tables do not already contain rows for the plan.
/// If a check fails, nothing is written to the database.
///
/// If `options.update` is set, only the rows added by that update of the last catalogue are
/// loaded, into the `catalog` table and the `catalog_to` table of the catalogue. The plan
/// must already be in the database, and the tables must not contain the rows of the update.
pub fn load_xmatch(xmatch: &XMatch, database_uri: &str, options: &LoadXMatchOptions) -> Result<()> {
    let quiet = options.quiet;
    let schema = options.schema.as_str();
    let plan = xmatch.plan();

    print_info(
        quiet,
        &format!("Starting DB load process on {}.", now_utc()),
    );

    let incomplete: Vec<&str> = xmatch
        .model
        .catalogues
        .iter()
        .filter(|cat| !cat.complete)
        .map(|cat| cat.name.as_str())
        .collect();
    if !incomplete.is_empty() {
        bail!("Cannot load cross-match {plan:?}. Catalogues {incomplete:?} are not complete.");
    }

    if xmatch.model.catalogues.is_empty() {
        bail!("Cross-match {plan:?} does not contain catalogues.");
    }

    let mut tables = get_xmatch_tables(xmatch, &options.catalog_table)?;
    if let Some(update) = options.update {
        tables = get_update_tables(xmatch, tables, update)?;
    }

    // Provisional catalogids must never be loaded. Phase 4 replaces them.
    let catalog_files = tables[0].files()?;
    if !catalog_files.is_empty() {
        check_no_provisional_catalogids(&scan_parquet_paths(&catalog_files)?)?;
    }

    // Run all the checks before writing anything to the database.
    let mut client = connect_for_loading(database_uri)?;

    let version_id = get_version_id(&mut client, schema, &options.version_table, plan)?;

    if options.update.is_some() && version_id.is_none() {
        bail!(
            "Cross-match plan {plan:?} is not in the database. Load the whole \
             cross-match before loading an update."
        );
    }

    for table in tables.iter_mut() {
        table.exists = table_exists(&mut client, schema, &table.table_name)?;
        if !table.exists {
            continue;
        }

        check_datamodel(&mut client, schema, table)?;
        match (version_id, options.update) {
            (Some(version_id), Some(update)) => {
                check_update_not_loaded(&mut client, schema, table, version_id, update)?
            }
            (Some(version_id), None) => {
                check_version(&mut client, schema, &table.table_name, plan, version_id)?
            }
            _ => {}
        }
    }

    print_success(
        quiet,
        &format!(
            "Checks passed for {} tables in schema {schema}.",
            tables.len()
        ),
    );

    create_schema(&mut client, schema)?;

    let version_id = match version_id {
        Some(version_id) => {
            print_info(
                quiet,
                &format!("Using existing plan {plan} with id {version_id}."),
            );
            version_id
        }
        None => {
            let version_id = add_version(&mut client, xmatch, options)?;
            print_success(
                quiet,
                &format!(
                    "Added plan {plan} to {schema}.{} with id {version_id}.",
                    options.version_table
                ),
            );
            version_id
        }
    };

    for table in &tables {
        client = write_table(table, client, database_uri, version_id, options)?;
    }

    print_success(
        quiet,
        &format!("Loaded cross-match {plan} into the database."),
    );

    Ok(())
}

/// Returns the tables to load for a cross-match product.
fn get_xmatch_tables(xmatch: &XMatch, catalog_table: &str) -> Result<Vec<XMatchTable>> {
    let mut tables: Vec<XMatchTable> = Vec::new();

    let catalog_schema = CATALOG_SCHEMA.clone();
    tables.push(XMatchTable {
        table_name: catalog_table.to_string(),
        dataset_path: xmatch.path.join("catalog").join("dataset"),
        db_schema: get_db_schema(&catalog_schema)?,
        file_schema: catalog_schema,
        primary_key: Some("catalogid".to_string()),
        serial_column: None,
        indices: CATALOG_INDICES.iter().map(|s| s.to_string()).collect(),
        exists: false,
        files: None,
    });

    for cat in &xmatch.model.catalogues {
        let dataset_path = xmatch
            .path
            .join(format!("catalog_to_{}", cat.name))
            .join("dataset");
        let file_schema = catalog_to_file_schema(&dataset_path, &cat.primary_key)?;

        let mut indices: Vec<String> = CATALOG_TO_INDICES.iter().map(|s| s.to_string()).collect();
        indices.push(cat.primary_key.clone());

        let table_name = format!("{catalog_table}_to_{}", cat.name);

        // The serial primary key cannot be added if a column of the files has its name
        // (e.g., the primary key of the catalogue).
        let serial_column = if file_schema.contains(CATALOG_TO_SERIAL_PK) {
            log::warn!(
                "Column {CATALOG_TO_SERIAL_PK:?} is in the catalog_to_{} dataset. Table \
                 {table_name} will not have a serial primary key.",
                cat.name
            );
            None
        } else {
            Some(CATALOG_TO_SERIAL_PK.to_string())
        };

        tables.push(XMatchTable {
            table_name,
            dataset_path,
            db_schema: get_db_schema(&file_schema)?,
            file_schema,
            primary_key: serial_column.clone(),
            serial_column,
            indices,
            exists: false,
            files: None,
        });
    }

    Ok(tables)
}

/// Restricts the tables to load to the files with the rows added by an update of the last
/// catalogue: the `catalog` table and the `catalog_to` table of the catalogue.
fn get_update_tables(
    xmatch: &XMatch,
    tables: Vec<XMatchTable>,
    update: u32,
) -> Result<Vec<XMatchTable>> {
    let name = &xmatch.model.catalogues.last().unwrap().name;
    let files = xmatch.update_files(name, update)?;

    // The catalog table is first, and the catalog_to tables are in catalogue order.
    let mut tables = tables.into_iter();
    let mut catalog = tables.next().unwrap();
    let mut catalog_to = tables.next_back().unwrap();

    catalog.files = Some(files.catalog);
    catalog_to.files = Some(files.catalog_to);

    Ok(vec![catalog, catalog_to])
}

/// Number of catalogids of an update checked against the database.
const UPDATE_CHECK_SAMPLE: u32 = 1000;

/// Checks that a table does not contain the rows of an update.
///
/// The catalogids of an update are new in the `catalog` table and in the `catalog_to` table
/// of the updated catalogue, so it is enough to check a sample of them.
fn check_update_not_loaded(
    client: &mut Client,
    schema: &str,
    table: &XMatchTable,
    version_id: i32,
    update: u32,
) -> Result<()> {
    let files = table.files()?;
    if files.is_empty() {
        return Ok(());
    }

    let catalogids: Vec<i64> = scan_parquet_paths(&files)?
        .select([col("catalogid").cast(DataType::Int64)])
        .limit(UPDATE_CHECK_SAMPLE)
        .collect()?
        .column("catalogid")?
        .i64()?
        .into_no_null_iter()
        .collect();

    let row = client.query_one(
        &format!(
            "SELECT EXISTS (SELECT 1 FROM {} WHERE version_id = $1 AND catalogid = ANY($2))",
            qualified_name(schema, &table.table_name)
        ),
        &[&version_id, &catalogids],
    )?;

    if row.get::<_, bool>(0) {
        bail!(
            "Table {schema}.{} already contains entries from update {update}.",
            table.table_name
        );
    }

    Ok(())
}

/// Returns the schema of the `catalog_to` files: the `catalog_to` schema with the primary
/// key of the catalogue after `catalogid`. The primary key data type is read from the files
/// (`Int64` if there are no files).
fn catalog_to_file_schema(dataset_path: &Path, primary_key: &str) -> Result<Schema> {
    let pattern = format!("{}/**/*.parquet", dataset_path.display());
    let first_file = glob::glob(&pattern)?.filter_map(|p| p.ok()).next();

    let pk_dtype = match first_file {
        Some(file) => {
            let schema = LazyFrame::scan_parquet(to_pl_path(&file)?, Default::default())?
                .collect_schema()?;
            schema
                .get(primary_key)
                .cloned()
                .ok_or_else(|| anyhow!("Column {primary_key:?} not found in {}.", file.display()))?
        }
        None => DataType::Int64,
    };

    let mut schema = CATALOG_TO_TABLE_SCHEMA.clone();
    schema.insert_at_index(1, primary_key.into(), pk_dtype)?;

    Ok(schema)
}

/// Returns the schema of a database table from the schema of the files.
///
/// Renames `_healpix_29` to `healpix_29` and replaces the `plan` column with an `Int32`
/// `version_id` column in the same position.
fn get_db_schema(file_schema: &Schema) -> Result<Schema> {
    let mut has_plan = false;

    let db_schema =
        Schema::from_iter(file_schema.iter().map(|(name, dtype)| match name.as_str() {
            "plan" => {
                has_plan = true;
                Field::new("version_id".into(), DataType::Int32)
            }
            "_healpix_29" => Field::new("healpix_29".into(), dtype.clone()),
            _ => Field::new(name.clone(), dtype.clone()),
        }));

    if !has_plan {
        bail!("The cross-match files do not contain a 'plan' column.");
    }

    Ok(db_schema)
}

static ARRAY_DIMS_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\[\d*\]").unwrap());

/// Normalises a PostgreSQL type for comparison. Array dimensions are ignored since
/// PostgreSQL does not enforce them.
fn normalise_sql_type(sql_type: &str) -> String {
    ARRAY_DIMS_RE
        .replace_all(sql_type.trim(), "[]")
        .to_lowercase()
}

/// Checks that the columns of a database table match the expected datamodel.
fn check_datamodel(client: &mut Client, schema: &str, table: &XMatchTable) -> Result<()> {
    let db_columns: BTreeMap<String, String> =
        get_table_columns(client, schema, &table.table_name)?
            .into_iter()
            .map(|(name, dtype, _)| (name, normalise_sql_type(&dtype)))
            .collect();

    let expected: Vec<(String, String)> = table
        .db_schema
        .iter()
        .map(|(name, dtype)| {
            Ok((
                name.to_string(),
                normalise_sql_type(&polars_to_sql_type(dtype)?),
            ))
        })
        .collect::<Result<_>>()?;

    let mut problems: Vec<String> = Vec::new();

    let missing: Vec<&str> = expected
        .iter()
        .filter(|(name, _)| !db_columns.contains_key(name))
        .map(|(name, _)| name.as_str())
        .collect();
    if !missing.is_empty() {
        problems.push(format!("columns missing in the database: {missing:?}"));
    }

    let extra: Vec<&str> = db_columns
        .keys()
        .filter(|name| {
            !expected.iter().any(|(expected, _)| expected == *name)
                && !LEGACY_COLUMNS.contains(&name.as_str())
                && table.serial_column.as_ref() != Some(*name)
        })
        .map(|name| name.as_str())
        .collect();
    if !extra.is_empty() {
        problems.push(format!("columns not in the cross-match files: {extra:?}"));
    }

    for (name, dtype) in &expected {
        if let Some(db_dtype) = db_columns.get(name)
            && db_dtype != dtype
        {
            problems.push(format!(
                "column {name:?} has type {db_dtype:?} in the database but {dtype:?} is \
                     expected"
            ));
        }
    }

    if let Some(serial) = &table.serial_column
        && let Some(db_dtype) = db_columns.get(serial)
        && db_dtype != "bigint"
    {
        problems.push(format!(
            "column {serial:?} has type {db_dtype:?} in the database but \"bigint\" is expected"
        ));
    }

    if !problems.is_empty() {
        bail!(
            "The datamodel of table {schema}.{} does not match the cross-match files: {}.",
            table.table_name,
            problems.join("; ")
        );
    }

    Ok(())
}

/// Returns the id of a cross-match plan in the version table, or `None` if the table does
/// not exist or does not contain the plan. Fails if the plan appears more than once.
pub(crate) fn get_version_id(
    client: &mut Client,
    schema: &str,
    version_table: &str,
    plan: &str,
) -> Result<Option<i32>> {
    if !table_exists(client, schema, version_table)? {
        return Ok(None);
    }

    let rows = client.query(
        &format!(
            "SELECT id::integer FROM {} WHERE plan = $1",
            qualified_name(schema, version_table)
        ),
        &[&plan],
    )?;

    match rows.len() {
        0 => Ok(None),
        1 => Ok(Some(rows[0].get(0))),
        _ => bail!("Plan {plan:?} appears more than once in table {schema}.{version_table}."),
    }
}

/// Adds the plan and run_id of a cross-match to the version table, creating it if needed,
/// and returns its id. New version tables have a unique constraint on `plan`. Version tables
/// created by previous versions may not have a `run_id` column or the unique constraint; they
/// are not modified and the run_id is not recorded.
fn add_version(client: &mut Client, xmatch: &XMatch, options: &LoadXMatchOptions) -> Result<i32> {
    let (schema, version_table) = (options.schema.as_str(), options.version_table.as_str());
    let (plan, tag) = (xmatch.plan(), env!("CARGO_PKG_VERSION"));
    let table = qualified_name(schema, version_table);

    client.batch_execute(&format!(
        "CREATE TABLE IF NOT EXISTS {table} \
         (id SERIAL PRIMARY KEY, plan TEXT UNIQUE, tag TEXT, run_id INTEGER)"
    ))?;

    let has_run_id = get_table_columns(client, schema, version_table)?
        .iter()
        .any(|(name, _, _)| name == "run_id");

    let row = if has_run_id {
        client.query_one(
            &format!(
                "INSERT INTO {table} (plan, tag, run_id) VALUES ($1, $2, $3::bigint) \
                 RETURNING id::integer"
            ),
            &[&plan, &tag, &xmatch.model.run_id],
        )?
    } else {
        print_warning(
            options.quiet,
            &format!(
                "Table {schema}.{version_table} does not have a run_id column. \
                 The run_id will not be recorded."
            ),
        );
        client.query_one(
            &format!("INSERT INTO {table} (plan, tag) VALUES ($1, $2) RETURNING id::integer"),
            &[&plan, &tag],
        )?
    };

    Ok(row.get(0))
}

/// Checks that a table does not contain rows for a cross-match plan.
fn check_version(
    client: &mut Client,
    schema: &str,
    table: &str,
    plan: &str,
    version_id: i32,
) -> Result<()> {
    let row = client.query_one(
        &format!(
            "SELECT EXISTS (SELECT 1 FROM {} WHERE version_id = $1)",
            qualified_name(schema, table)
        ),
        &[&version_id],
    )?;

    if row.get::<_, bool>(0) {
        bail!("Table {schema}.{table} already contains entries for cross-match plan {plan:?}.");
    }

    Ok(())
}

/// Reads the number of rows of Parquet files from their metadata.
fn read_row_counts(files: Vec<PathBuf>) -> Result<Vec<(PathBuf, usize)>> {
    files
        .into_par_iter()
        .map(|file| {
            let n_rows = std::fs::File::open(&file)
                .map_err(anyhow::Error::from)
                .and_then(|f| Ok(ParquetReader::new(f).num_rows()?))
                .with_context(|| format!("Failed reading {}", file.display()))?;
            Ok((file, n_rows))
        })
        .collect()
}

/// Groups consecutive files so that each group has at most `max_rows` rows. Files with more
/// rows are not split and have their own group.
///
/// Datasets can have thousands of files with a few rows each. Loading them one by one is
/// slow because each file needs its own scan and `COPY` command.
fn group_files(files: Vec<(PathBuf, usize)>, max_rows: usize) -> Vec<Vec<PathBuf>> {
    let mut groups: Vec<Vec<PathBuf>> = Vec::new();
    let mut group_rows: usize = 0;

    for (file, n_rows) in files {
        match groups.last_mut() {
            Some(group) if group_rows.saturating_add(n_rows) <= max_rows => {
                group.push(file);
                group_rows += n_rows;
            }
            _ => {
                groups.push(vec![file]);
                group_rows = n_rows;
            }
        }
    }

    groups
}

/// Describes a group of files in error messages.
fn describe_files(files: &[PathBuf]) -> String {
    match files {
        [] => "no files".to_string(),
        [file] => file.display().to_string(),
        [first, .., last] => format!(
            "{} files, from {} to {}",
            files.len(),
            first.display(),
            last.display()
        ),
    }
}

/// Creates a table, if needed, and loads the cross-match files into it. Returns the
/// connection.
fn write_table(
    table: &XMatchTable,
    mut client: Client,
    database_uri: &str,
    version_id: i32,
    options: &LoadXMatchOptions,
) -> Result<Client> {
    let quiet = options.quiet;
    let schema = options.schema.as_str();
    let qualified = format!("{schema}.{}", table.table_name);

    if !table.exists {
        client.batch_execute(&create_table_sql_with_serial(
            schema,
            &table.table_name,
            &table.db_schema,
            table.serial_column.as_deref(),
        )?)?;
        print_success(quiet, &format!("Created table {qualified}."));
    }

    let files = table.files()?;
    let n_files = files.len();
    let groups = group_files(read_row_counts(files)?, options.chunk_size);

    let dropped = if table.exists && options.rebuild_indices && n_files > 0 {
        drop_indices_with_status(&mut client, schema, &table.table_name, quiet)?
    } else {
        Vec::new()
    };

    if n_files == 0 {
        print_warning(quiet, &format!("No files to load into {qualified}."));
    } else {
        let t0 = Instant::now();
        let bar = if quiet {
            indicatif::ProgressBar::hidden()
        } else {
            crate::progress::progress_bar(&format!("Loading {qualified}"), n_files as u64)
        };

        let columns: Vec<Expr> = table
            .db_schema
            .iter_names()
            .map(|name| col(name.as_str()))
            .collect();

        let result = parallel_load(
            &groups,
            options.n_workers,
            database_uri,
            client,
            &bar,
            |client, group| {
                let paths: Vec<PlRefPath> = group.iter().map(to_pl_path).collect::<Result<_>>()?;
                let lf = LazyFrame::scan_parquet_files(
                    paths.into(),
                    ScanArgsParquet {
                        schema: Some(Arc::new(table.file_schema.clone())),
                        hive_options: HiveOptions::new_disabled(),
                        ..Default::default()
                    },
                )?
                .rename(["_healpix_29"], ["healpix_29"], false)
                .with_column(lit(version_id).alias("version_id"))
                .select(columns.clone());

                copy_lazyframe(
                    client,
                    lf,
                    schema,
                    &table.table_name,
                    options.chunk_size,
                    None,
                )
                .with_context(|| format!("Failed loading {}", describe_files(group)))?;

                // parallel_load increments the bar by one for each group.
                bar.inc(group.len() as u64 - 1);

                Ok(())
            },
        );
        bar.finish_and_clear();

        client = match result {
            Ok(mut clients) => clients.pop().unwrap(),
            Err(err) => {
                // The connections are closed when the load fails.
                if !dropped.is_empty() {
                    let restored = connect_for_loading(database_uri).and_then(|mut client| {
                        restore_indices_with_status(
                            &mut client,
                            schema,
                            &table.table_name,
                            &dropped,
                            quiet,
                        )
                    });
                    if let Err(restore_err) = restored {
                        log::error!("{restore_err:#}");
                    }
                }
                return Err(err);
            }
        };

        print_success(
            quiet,
            &format!(
                "Loaded {n_files} files into {qualified} in {:.1} seconds.",
                t0.elapsed().as_secs_f64()
            ),
        );
    }

    restore_indices_with_status(&mut client, schema, &table.table_name, &dropped, quiet)?;

    if !table.exists && options.create_indices {
        if let Some(primary_key) = &table.primary_key {
            create_primary_key_with_status(
                &mut client,
                schema,
                &table.table_name,
                primary_key,
                quiet,
            )?;
        }

        let indices: Vec<Vec<String>> = table
            .indices
            .iter()
            .map(|index| vec![index.clone()])
            .collect();
        create_indices_with_status(&mut client, schema, &table.table_name, &indices, quiet)?;
    }

    vacuum_analyze_with_status(
        &mut client,
        schema,
        &table.table_name,
        options.vacuum,
        options.analyze,
        quiet,
    )?;

    Ok(client)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_get_db_schema() {
        let file_schema = Schema::from_iter([
            Field::new("catalogid".into(), DataType::UInt64),
            Field::new("_healpix_29".into(), DataType::Int64),
            Field::new("plan".into(), DataType::String),
            Field::new("ra".into(), DataType::Float64),
        ]);

        let db_schema = get_db_schema(&file_schema).unwrap();
        let names: Vec<&str> = db_schema.iter_names().map(|n| n.as_str()).collect();
        assert_eq!(names, vec!["catalogid", "healpix_29", "version_id", "ra"]);
        assert_eq!(db_schema.get("version_id"), Some(&DataType::Int32));
    }

    #[test]
    fn test_get_db_schema_no_plan() {
        let file_schema = Schema::from_iter([Field::new("catalogid".into(), DataType::UInt64)]);
        assert!(get_db_schema(&file_schema).is_err());
    }

    /// Groups files with these numbers of rows and returns the indices of the files in each
    /// group.
    fn group_indices(rows: &[usize], max_rows: usize) -> Vec<Vec<usize>> {
        let files = rows
            .iter()
            .enumerate()
            .map(|(i, n)| (PathBuf::from(i.to_string()), *n))
            .collect();
        group_files(files, max_rows)
            .iter()
            .map(|group| {
                group
                    .iter()
                    .map(|file| file.to_str().unwrap().parse().unwrap())
                    .collect()
            })
            .collect()
    }

    #[test]
    fn test_group_files() {
        assert!(group_indices(&[], 10).is_empty());

        // Groups are filled up to exactly the maximum number of rows, in order.
        assert_eq!(
            group_indices(&[4, 6, 1, 0, 9, 1], 10),
            vec![vec![0, 1], vec![2, 3, 4], vec![5]]
        );

        // Files over the limit are loaded on their own.
        assert_eq!(
            group_indices(&[2, 25, 3, 10, 1], 10),
            vec![vec![0], vec![1], vec![2], vec![3], vec![4]]
        );
    }

    #[test]
    fn test_describe_files() {
        let files: Vec<PathBuf> = ["a", "b", "c"].iter().map(PathBuf::from).collect();
        assert_eq!(describe_files(&files[..1]), "a");
        assert_eq!(describe_files(&files), "3 files, from a to c");
    }

    #[test]
    fn test_normalise_sql_type() {
        assert_eq!(normalise_sql_type("REAL[3]"), "real[]");
        assert_eq!(normalise_sql_type(" BIGINT "), "bigint");
        assert_eq!(
            normalise_sql_type("TIMESTAMP WITH TIME ZONE"),
            "timestamp with time zone"
        );
    }
}

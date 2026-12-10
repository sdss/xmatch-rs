/*
 *  @Author: José Sánchez-Gallego (gallegoj@uw.edu)
 *  @Date: 2026-12-07
 *  @Filename: sdss_id.rs
 *  @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)
 */

//! Populates the `sdss_id_flat` and `sdss_id_to_catalog` tables from a cross-match product.

use std::io::{BufRead, BufReader};
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use num_format::{Locale, ToFormattedString};
use polars::prelude::*;
use postgres::{Client, GenericClient};

use super::load::{copy_lazyframe, scan_parquet_paths, status_spinner, vacuum_analyze_with_status};
use super::xmatch::get_version_id;
use super::{
    connect_for_loading, get_table_columns, now_utc, polars_to_sql_type, print_info, print_success,
    print_warning, qualified_name, quote_ident, table_exists,
};
use crate::polars_expressions::sdss_id_expr;
use crate::xmatch::XMatch;
use crate::xmatch::tools::RUN_ID_BIT_SHIFT;

/// Name of the `sdss_id_flat` table.
const SDSS_ID_FLAT_TABLE: &str = "sdss_id_flat";

/// Name of the `sdss_id_to_catalog` table.
const SDSS_ID_TO_CATALOG_TABLE: &str = "sdss_id_to_catalog";

/// Temporary table where the rows of `sdss_id_flat` are staged.
const SDSS_ID_FLAT_TEMP_TABLE: &str = "_xmatch_sdss_id_flat_new";

/// Columns of `sdss_id_flat` that are populated.
const SDSS_ID_FLAT_COLUMNS: &[&str] = &[
    "pk",
    "sdss_id",
    "catalogid",
    "version_id",
    "ra_sdss_id",
    "dec_sdss_id",
    "n_associated",
    "ra_catalogid",
    "dec_catalogid",
    "rank",
];

/// Prefix of the names of the sky cartons, whose targets are not loaded from `targetdb`.
pub const OPS_SKY_CARTON_PREFIX: &str = "ops_sky";

/// Columns of `sdss_id_to_catalog` that are populated, in addition to one
/// `<catalogue>__<primary_key>` column per catalogue.
const SDSS_ID_TO_CATALOG_COLUMNS: &[&str] = &["pk", "sdss_id", "catalogid", "version_id", "lead"];

/// The catalogids for which the sdss_id tables are populated.
#[derive(Debug, Clone)]
pub enum SdssIdSource {
    /// Parquet files, or directories of Parquet files, with a `catalogid` column.
    Parquet(Vec<PathBuf>),
    /// The `catalogid` column of a database table.
    Table { schema: String, table: String },
    /// The `catalogid` column of the `target` table of a `targetdb` schema, skipping the
    /// targets that are in a carton whose name starts with `ops_sky`.
    Targetdb { schema: String },
}

impl SdssIdSource {
    /// The `targetdb.target` table, without the sky targets.
    pub fn targetdb() -> Self {
        Self::Targetdb {
            schema: "targetdb".to_string(),
        }
    }

    fn description(&self) -> String {
        match self {
            Self::Parquet(paths) => paths
                .iter()
                .map(|path| path.display().to_string())
                .collect::<Vec<_>>()
                .join(", "),
            Self::Table { schema, table } => format!("{schema}.{table}"),
            Self::Targetdb { schema } => {
                format!("{schema}.target (excluding {OPS_SKY_CARTON_PREFIX}* cartons)")
            }
        }
    }
}

/// Options to populate the sdss_id tables.
#[derive(Debug, Clone)]
pub struct LoadSdssIdOptions {
    /// Database schema of the `catalog`, version, `sdss_id_flat`, and `sdss_id_to_catalog`
    /// tables.
    pub schema: String,
    /// Name of the `catalog` table.
    pub catalog_table: String,
    /// Name of the table, in `schema`, where the cross-match plans are stored.
    pub version_table: String,
    /// Maximum number of rows sent in each `COPY` command.
    pub chunk_size: usize,
    /// Run `VACUUM` on `sdss_id_flat` and `sdss_id_to_catalog` after loading.
    pub vacuum: bool,
    /// Run `ANALYZE` on `sdss_id_flat` and `sdss_id_to_catalog` after loading.
    pub analyze: bool,
    /// Do not print messages or show progress bars.
    pub quiet: bool,
}

impl Default for LoadSdssIdOptions {
    fn default() -> Self {
        Self {
            schema: "catalogdb".to_string(),
            catalog_table: "catalog".to_string(),
            version_table: "version".to_string(),
            chunk_size: 1_000_000,
            vacuum: false,
            analyze: false,
            quiet: false,
        }
    }
}

/// A `<catalogue>__<primary_key>` column of `sdss_id_to_catalog`.
#[derive(Debug, Clone)]
struct CatalogueColumn {
    catalogue: String,
    primary_key: String,
    column: String,
    dtype: DataType,
}

/// Populates the `sdss_id_flat` and `sdss_id_to_catalog` tables for a cross-match product.
///
/// One row per catalogid is added to each table, for the catalogids of the product that are
/// in `source`. Since the catalogid of a target is `run_id << 53 | sdss_id`, each catalogid
/// is associated with exactly one sdss_id, so `rank` and `n_associated` are 1. For sdss_ids
/// already in `sdss_id_flat` (inherited from a previous cross-match), `ra_sdss_id` and
/// `dec_sdss_id` are copied from the existing row with the lowest `pk`; otherwise they are
/// the coordinates of the catalogid. `sdss_id_flat` must have an index on `sdss_id`. `lead` is
/// the catalogue that added the catalogid. The `<catalogue>__<primary_key>` columns of
/// `sdss_id_to_catalog` are populated from the best match in each `catalog_to` dataset, and
/// columns for catalogues that are not yet in the table are added, without an index, unless
/// the catalogue has no best matches to the selected catalogids. The `pk` of the new rows
/// continues from the largest `pk` in each table.
///
/// Fails before writing anything if a catalogue is incomplete, the cross-match plan has not
/// been loaded into the database, or the sdss_id tables already contain catalogids with the
/// run_id of the product. The data is loaded in a single transaction, after which both tables
/// are vacuumed and analysed if `options.vacuum` and `options.analyze` are set.
pub fn load_sdss_id(
    xmatch: &XMatch,
    database_uri: &str,
    source: &SdssIdSource,
    options: &LoadSdssIdOptions,
) -> Result<()> {
    let quiet = options.quiet;
    let schema = options.schema.as_str();
    let plan = xmatch.plan();
    let run_id = xmatch.model.run_id;

    print_info(
        quiet,
        &format!("Starting sdss_id load process on {}.", now_utc()),
    );

    if xmatch.model.catalogues.is_empty() {
        bail!("Cross-match {plan:?} does not contain catalogues.");
    }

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

    let (min_catalogid, max_catalogid) = run_id_catalogid_range(run_id)?;

    // Run all the checks before writing anything to the database.
    let mut client = connect_for_loading(database_uri)?;

    let version_id =
        check_plan_loaded(&mut client, schema, options, plan).context("Plan check failed")?;

    for table in [SDSS_ID_FLAT_TABLE, SDSS_ID_TO_CATALOG_TABLE] {
        if !table_exists(&mut client, schema, table)? {
            bail!("Table {schema}.{table} does not exist.");
        }
    }

    let flat_columns = get_column_names(&mut client, schema, SDSS_ID_FLAT_TABLE)?;
    check_columns(
        schema,
        SDSS_ID_FLAT_TABLE,
        &flat_columns,
        SDSS_ID_FLAT_COLUMNS,
    )?;

    if !has_index_on_column(&mut client, schema, SDSS_ID_FLAT_TABLE, "sdss_id")? {
        bail!(
            "Table {schema}.{SDSS_ID_FLAT_TABLE} does not have an index on sdss_id, which is \
             needed to find the coordinates of inherited sdss_ids. Create it with \
             'CREATE INDEX ON {schema}.{SDSS_ID_FLAT_TABLE} (sdss_id)'."
        );
    }

    let to_catalog_columns = get_column_names(&mut client, schema, SDSS_ID_TO_CATALOG_TABLE)?;
    check_columns(
        schema,
        SDSS_ID_TO_CATALOG_TABLE,
        &to_catalog_columns,
        SDSS_ID_TO_CATALOG_COLUMNS,
    )?;

    for table in [SDSS_ID_TO_CATALOG_TABLE, SDSS_ID_FLAT_TABLE] {
        let spinner = status_spinner(quiet, &format!("Checking {schema}.{table}"));
        let result = check_run_id_not_loaded(
            &mut client,
            schema,
            table,
            run_id,
            min_catalogid,
            max_catalogid,
        );
        spinner.finish_and_clear();
        result?;
    }

    let mut catalogue_columns = get_catalogue_columns(xmatch)?;

    print_success(quiet, "Checks passed.");

    // Catalogids to load.
    let t0 = Instant::now();
    let spinner = status_spinner(
        quiet,
        &format!("Reading catalogids from {}", source.description()),
    );
    let selection = read_selection(&mut client, source, min_catalogid, max_catalogid);
    spinner.finish_and_clear();
    let selection = selection?;

    print_info(
        quiet,
        &format!(
            "Found {} catalogids with run_id {run_id} in {} ({:.1} s).",
            selection.height().to_formatted_string(&Locale::en),
            source.description(),
            t0.elapsed().as_secs_f64()
        ),
    );

    let t0 = Instant::now();
    let spinner = status_spinner(quiet, "Selecting catalogids from the cross-match product");
    let base = get_base_frame(xmatch, &selection);
    spinner.finish_and_clear();
    let base = base?;

    let n_missing = selection.height() - base.height();
    if n_missing > 0 {
        print_warning(
            quiet,
            &format!(
                "{} catalogids in {} are not in the cross-match product and will not be \
                 loaded.",
                n_missing.to_formatted_string(&Locale::en),
                source.description()
            ),
        );
    }
    drop(selection);

    if base.height() == 0 {
        print_warning(quiet, "No catalogids to load.");
        return Ok(());
    }

    print_info(
        quiet,
        &format!(
            "Selected {} catalogids from the cross-match product ({:.1} s).",
            base.height().to_formatted_string(&Locale::en),
            t0.elapsed().as_secs_f64()
        ),
    );

    // Columns are not added for catalogues without matches to the selected catalogids
    // (e.g., a catalogue of sky positions when the sky targets are skipped).
    let mut unmatched: Vec<String> = Vec::new();
    for column in &catalogue_columns {
        if to_catalog_columns.contains(&column.column) {
            continue;
        }

        let spinner = status_spinner(
            quiet,
            &format!("Checking matches in catalog_to_{}", column.catalogue),
        );
        let result = has_best_matches(xmatch, column, &base);
        spinner.finish_and_clear();

        if !result? {
            print_warning(
                quiet,
                &format!(
                    "Catalogue {:?} has no matches to the selected catalogids. Column {:?} \
                     will not be added to {schema}.{SDSS_ID_TO_CATALOG_TABLE}.",
                    column.catalogue, column.column
                ),
            );
            unmatched.push(column.column.clone());
        }
    }
    catalogue_columns.retain(|column| !unmatched.contains(&column.column));

    let new_columns: Vec<&CatalogueColumn> = catalogue_columns
        .iter()
        .filter(|column| !to_catalog_columns.contains(&column.column))
        .collect();

    // Load everything in a single transaction.
    let mut transaction = client.transaction()?;

    transaction.batch_execute(&format!(
        "LOCK TABLE {}, {} IN SHARE ROW EXCLUSIVE MODE",
        qualified_name(schema, SDSS_ID_FLAT_TABLE),
        qualified_name(schema, SDSS_ID_TO_CATALOG_TABLE)
    ))?;

    for column in &new_columns {
        print_warning(
            quiet,
            &format!(
                "Adding column {:?} to {schema}.{SDSS_ID_TO_CATALOG_TABLE} for catalogue {:?}.",
                column.column, column.catalogue
            ),
        );

        transaction.batch_execute(&format!(
            "ALTER TABLE {} ADD COLUMN {} {}",
            qualified_name(schema, SDSS_ID_TO_CATALOG_TABLE),
            quote_ident(&column.column),
            polars_to_sql_type(&column.dtype)?
        ))?;
    }

    let flat_pk = get_max_pk(&mut transaction, schema, SDSS_ID_FLAT_TABLE)?;
    let flat = sdss_id_flat_frame(&base, version_id, flat_pk);
    load_sdss_id_flat(&mut transaction, flat, schema, base.height(), options)?;

    let to_catalog_pk = get_max_pk(&mut transaction, schema, SDSS_ID_TO_CATALOG_TABLE)?;
    let to_catalog =
        sdss_id_to_catalog_frame(xmatch, &base, &catalogue_columns, version_id, to_catalog_pk)?;
    copy_with_status(
        &mut transaction,
        to_catalog,
        schema,
        SDSS_ID_TO_CATALOG_TABLE,
        &format!("{schema}.{SDSS_ID_TO_CATALOG_TABLE}"),
        base.height(),
        options,
    )?;

    let spinner = status_spinner(quiet, "Committing transaction");
    let result = transaction.commit();
    spinner.finish_and_clear();
    result?;

    print_success(
        quiet,
        &format!(
            "Loaded {} sdss_ids for cross-match {plan} (version_id={version_id}).",
            base.height().to_formatted_string(&Locale::en)
        ),
    );

    // VACUUM cannot run inside a transaction.
    for table in [SDSS_ID_FLAT_TABLE, SDSS_ID_TO_CATALOG_TABLE] {
        vacuum_analyze_with_status(
            &mut client,
            schema,
            table,
            options.vacuum,
            options.analyze,
            quiet,
        )?;
    }

    Ok(())
}

/// Returns the first and last catalogid with a run_id, as signed integers.
fn run_id_catalogid_range(run_id: i64) -> Result<(i64, i64)> {
    if !crate::xmatch::tools::is_valid_run_id(run_id as u64) || run_id < 0 {
        bail!("Invalid run_id {run_id}. It must be in the range 100-1023.");
    }

    let min = (run_id as u64) << RUN_ID_BIT_SHIFT;
    let max = ((run_id as u64 + 1) << RUN_ID_BIT_SHIFT) - 1;

    Ok((min as i64, max as i64))
}

/// Returns the version_id of a plan and checks that its catalogids have been loaded into the
/// catalog table.
fn check_plan_loaded(
    client: &mut Client,
    schema: &str,
    options: &LoadSdssIdOptions,
    plan: &str,
) -> Result<i32> {
    let Some(version_id) = get_version_id(client, schema, &options.version_table, plan)? else {
        bail!(
            "Cross-match plan {plan:?} is not in {schema}.{}. Load the cross-match with \
             'xmatch-rs database load-xmatch' first.",
            options.version_table
        );
    };

    if !table_exists(client, schema, &options.catalog_table)? {
        bail!("Table {schema}.{} does not exist.", options.catalog_table);
    }

    let row = client.query_one(
        &format!(
            "SELECT EXISTS (SELECT 1 FROM {} WHERE version_id = $1)",
            qualified_name(schema, &options.catalog_table)
        ),
        &[&version_id],
    )?;

    if !row.get::<_, bool>(0) {
        bail!(
            "Table {schema}.{} does not contain catalogids for cross-match plan {plan:?} \
             (version_id={version_id}). Load the cross-match with 'xmatch-rs database \
             load-xmatch' first.",
            options.catalog_table
        );
    }

    Ok(version_id)
}

fn get_column_names(client: &mut Client, schema: &str, table: &str) -> Result<Vec<String>> {
    Ok(get_table_columns(client, schema, table)?
        .into_iter()
        .map(|(name, _, _)| name)
        .collect())
}

/// Fails if a table does not have all the required columns.
fn check_columns(schema: &str, table: &str, columns: &[String], required: &[&str]) -> Result<()> {
    let missing: Vec<&str> = required
        .iter()
        .filter(|name| !columns.iter().any(|column| column == *name))
        .copied()
        .collect();

    if !missing.is_empty() {
        bail!("Table {schema}.{table} is missing columns {missing:?}.");
    }

    Ok(())
}

/// Fails if a table already contains catalogids with a run_id.
fn check_run_id_not_loaded(
    client: &mut Client,
    schema: &str,
    table: &str,
    run_id: i64,
    min_catalogid: i64,
    max_catalogid: i64,
) -> Result<()> {
    let row = client.query_one(
        &format!(
            "SELECT EXISTS (SELECT 1 FROM {} WHERE catalogid BETWEEN $1 AND $2)",
            qualified_name(schema, table)
        ),
        &[&min_catalogid, &max_catalogid],
    )?;

    if row.get::<_, bool>(0) {
        bail!("Table {schema}.{table} already contains catalogids with run_id {run_id}.");
    }

    Ok(())
}

/// Returns the `<catalogue>__<primary_key>` columns of `sdss_id_to_catalog` for the
/// catalogues of a product that have `catalog_to` entries. The data type is that of the
/// primary key in the `catalog_to` files.
fn get_catalogue_columns(xmatch: &XMatch) -> Result<Vec<CatalogueColumn>> {
    let mut columns = Vec::new();

    for cat in &xmatch.model.catalogues {
        let Some(lf) = xmatch.scan_catalog_to(&cat.name)? else {
            continue;
        };

        let file_schema = lf.clone().collect_schema()?;
        let Some(dtype) = file_schema.get(&cat.primary_key) else {
            bail!(
                "Column {:?} not found in the catalog_to_{} dataset.",
                cat.primary_key,
                cat.name
            );
        };

        columns.push(CatalogueColumn {
            catalogue: cat.name.clone(),
            primary_key: cat.primary_key.clone(),
            column: sdss_id_to_catalog_column(&cat.name, &cat.primary_key),
            dtype: dtype.clone(),
        });
    }

    Ok(columns)
}

/// Returns whether the `catalog_to` dataset of a catalogue has a best match for any of the
/// catalogids in `base`.
fn has_best_matches(xmatch: &XMatch, column: &CatalogueColumn, base: &DataFrame) -> Result<bool> {
    let Some(catalog_to) = xmatch.scan_catalog_to(&column.catalogue)? else {
        return Ok(false);
    };

    let matches = catalog_to
        .filter(col("best").eq(lit(true)))
        .select([col("catalogid")])
        .join(
            base.select(["catalogid"])?.lazy(),
            [col("catalogid")],
            [col("catalogid")],
            JoinArgs::new(JoinType::Semi),
        )
        .limit(1)
        .collect_with_engine(Engine::Streaming)
        .map_err(anyhow::Error::from)
        .with_context(|| {
            format!(
                "Failed checking the matches in the catalog_to_{} dataset",
                column.catalogue
            )
        })?;

    Ok(matches.unwrap_single().height() > 0)
}

/// Returns the name of the column of `sdss_id_to_catalog` with the primary key of a
/// catalogue.
pub fn sdss_id_to_catalog_column(catalogue: &str, primary_key: &str) -> String {
    format!("{catalogue}__{primary_key}")
}

/// Reads the unique catalogids with a run_id from the source, as a `UInt64` `catalogid`
/// column.
fn read_selection(
    client: &mut Client,
    source: &SdssIdSource,
    min_catalogid: i64,
    max_catalogid: i64,
) -> Result<DataFrame> {
    let catalogids: Series = match source {
        SdssIdSource::Parquet(paths) => {
            let lf = scan_parquet_paths(paths)?;
            if lf.clone().collect_schema()?.get("catalogid").is_none() {
                bail!("The Parquet files do not have a 'catalogid' column.");
            }

            lf.select([col("catalogid").strict_cast(DataType::Int64)])
                .filter(
                    col("catalogid")
                        .gt_eq(lit(min_catalogid))
                        .and(col("catalogid").lt_eq(lit(max_catalogid))),
                )
                .collect_with_engine(Engine::Streaming)
                .map_err(anyhow::Error::from)
                .context("Failed reading the catalogids from the Parquet files")?
                .unwrap_single()
                .column("catalogid")?
                .as_materialized_series()
                .clone()
        }
        SdssIdSource::Table { schema, table } => {
            if !table_exists(client, schema, table)? {
                bail!("Table {schema}.{table} does not exist.");
            }

            let query = format!(
                "SELECT catalogid FROM {} WHERE catalogid BETWEEN {min_catalogid} AND \
                 {max_catalogid}",
                qualified_name(schema, table)
            );

            copy_out_catalogids(client, &query)?
        }
        SdssIdSource::Targetdb { schema } => {
            for table in ["target", "carton_to_target", "carton"] {
                if !table_exists(client, schema, table)? {
                    bail!("Table {schema}.{table} does not exist.");
                }
            }

            copy_out_catalogids(
                client,
                &targetdb_query(schema, min_catalogid, max_catalogid),
            )?
        }
    };

    Ok(catalogids
        .cast(&DataType::UInt64)?
        .unique()?
        .with_name("catalogid".into())
        .into_frame())
}

/// Returns the query that selects the catalogids of the `target` table of a `targetdb`
/// schema, skipping the targets that are in a carton whose name starts with `ops_sky`, even
/// if they are also in other cartons. Targets that are not in any carton are kept.
fn targetdb_query(schema: &str, min_catalogid: i64, max_catalogid: i64) -> String {
    let target = qualified_name(schema, "target");
    let carton_to_target = qualified_name(schema, "carton_to_target");
    let carton = qualified_name(schema, "carton");

    format!(
        "SELECT t.catalogid FROM {target} AS t \
         WHERE t.catalogid BETWEEN {min_catalogid} AND {max_catalogid} \
         AND NOT EXISTS (SELECT 1 FROM {carton_to_target} AS c2t \
                         JOIN {carton} AS c ON c.pk = c2t.carton_pk \
                         WHERE c2t.catalogid = t.catalogid \
                         AND starts_with(c.carton, '{OPS_SKY_CARTON_PREFIX}'))"
    )
}

/// Streams the single `catalogid` column returned by `query` with `COPY`. `NULL` values are
/// skipped.
fn copy_out_catalogids(client: &mut Client, query: &str) -> Result<Series> {
    let reader = BufReader::new(client.copy_out(&format!("COPY ({query}) TO STDOUT"))?);
    let mut values: Vec<i64> = Vec::new();
    for line in reader.lines() {
        let line = line?;
        if line == "\\N" {
            continue;
        }
        let value: i64 = line
            .parse()
            .map_err(anyhow::Error::from)
            .with_context(|| format!("Invalid catalogid {line:?}"))?;
        values.push(value);
    }

    Ok(Series::new("catalogid".into(), values))
}

/// Returns the `catalog` rows of the product for the selected catalogids, sorted by
/// catalogid.
fn get_base_frame(xmatch: &XMatch, selection: &DataFrame) -> Result<DataFrame> {
    let base = xmatch
        .scan_catalog()?
        .select([col("catalogid"), col("ra"), col("dec"), col("added_by")])
        .join(
            selection.clone().lazy(),
            [col("catalogid")],
            [col("catalogid")],
            JoinArgs::new(JoinType::Semi),
        )
        .collect_with_engine(Engine::Streaming)?
        .unwrap_single()
        .sort(["catalogid"], Default::default())?;

    if base.column("catalogid")?.n_unique()? != base.height() {
        bail!("The catalog dataset of the cross-match product has duplicate catalogids.");
    }

    Ok(base)
}

/// Checks whether a table has an index whose first column is `column`.
fn has_index_on_column(
    client: &mut Client,
    schema: &str,
    table: &str,
    column: &str,
) -> Result<bool> {
    let row = client.query_one(
        "SELECT EXISTS (SELECT 1 FROM pg_index i \
         JOIN pg_attribute a ON a.attrelid = i.indrelid AND a.attnum = i.indkey[0] \
         WHERE i.indrelid = $1::text::regclass AND a.attname = $2)",
        &[&qualified_name(schema, table), &column],
    )?;

    Ok(row.get(0))
}

/// Loads the rows of `sdss_id_flat`.
///
/// The rows are copied to a temporary table, where `ra_sdss_id` and `dec_sdss_id` are
/// replaced with those of the existing row with the lowest `pk` for the same sdss_id, if
/// any. The rows are then inserted into `sdss_id_flat`.
fn load_sdss_id_flat<C: GenericClient>(
    client: &mut C,
    flat: LazyFrame,
    schema: &str,
    n_rows: usize,
    options: &LoadSdssIdOptions,
) -> Result<()> {
    let quiet = options.quiet;
    let table = qualified_name(schema, SDSS_ID_FLAT_TABLE);
    let temp_table = qualified_name("pg_temp", SDSS_ID_FLAT_TEMP_TABLE);

    client.batch_execute(&format!(
        "CREATE TEMPORARY TABLE {temp_table} (LIKE {table}) ON COMMIT DROP"
    ))?;

    copy_with_status(
        client,
        flat,
        "pg_temp",
        SDSS_ID_FLAT_TEMP_TABLE,
        &format!("{schema}.{SDSS_ID_FLAT_TABLE} (staging)"),
        n_rows,
        options,
    )?;

    let t0 = Instant::now();
    let spinner = status_spinner(quiet, "Looking up inherited sdss_ids");
    let result = client
        .batch_execute(&format!("ANALYZE {temp_table}"))
        .map_err(anyhow::Error::from)
        .and_then(|_| {
            Ok(client.execute(
                &format!(
                    "WITH existing AS ( \
                        SELECT new.sdss_id, old.ra_sdss_id, old.dec_sdss_id \
                        FROM {temp_table} AS new \
                        CROSS JOIN LATERAL ( \
                            SELECT f.ra_sdss_id, f.dec_sdss_id FROM {table} AS f \
                            WHERE f.sdss_id = new.sdss_id ORDER BY f.pk LIMIT 1 \
                        ) AS old \
                     ) \
                     UPDATE {temp_table} AS new \
                     SET ra_sdss_id = existing.ra_sdss_id, dec_sdss_id = existing.dec_sdss_id \
                     FROM existing WHERE new.sdss_id = existing.sdss_id"
                ),
                &[],
            )?)
        });
    spinner.finish_and_clear();
    let n_inherited = result.context("Failed looking up inherited sdss_ids")?;

    print_info(
        quiet,
        &format!(
            "Found {} inherited sdss_ids in {schema}.{SDSS_ID_FLAT_TABLE} ({:.1} s).",
            n_inherited.to_formatted_string(&Locale::en),
            t0.elapsed().as_secs_f64()
        ),
    );

    let t0 = Instant::now();
    let columns = SDSS_ID_FLAT_COLUMNS
        .iter()
        .map(|column| quote_ident(column))
        .collect::<Vec<_>>()
        .join(", ");

    let spinner = status_spinner(quiet, &format!("Loading {schema}.{SDSS_ID_FLAT_TABLE}"));
    let result = client.execute(
        &format!("INSERT INTO {table} ({columns}) SELECT {columns} FROM {temp_table}"),
        &[],
    );
    spinner.finish_and_clear();
    let n_loaded = result.context("Failed inserting the rows into sdss_id_flat")?;

    print_success(
        quiet,
        &format!(
            "Loaded {} rows into {schema}.{SDSS_ID_FLAT_TABLE} in {:.1} seconds.",
            n_loaded.to_formatted_string(&Locale::en),
            t0.elapsed().as_secs_f64()
        ),
    );

    Ok(())
}

/// Returns the largest `pk` of a table, or zero if the table is empty.
fn get_max_pk<C: GenericClient>(client: &mut C, schema: &str, table: &str) -> Result<i64> {
    let row = client.query_one(
        &format!(
            "SELECT COALESCE(MAX(pk), 0)::bigint FROM {}",
            qualified_name(schema, table)
        ),
        &[],
    )?;

    Ok(row.get(0))
}

/// Returns a `pk` column for the rows of a frame, starting at `max_pk + 1`.
fn pk_expr(max_pk: i64) -> Expr {
    (col("_row_index").cast(DataType::Int64) + lit(max_pk + 1)).alias("pk")
}

/// Returns the rows to load into `sdss_id_flat`.
fn sdss_id_flat_frame(base: &DataFrame, version_id: i32, max_pk: i64) -> LazyFrame {
    base.clone()
        .lazy()
        .with_row_index("_row_index", None)
        .select([
            pk_expr(max_pk),
            sdss_id_expr(col("catalogid"))
                .cast(DataType::Int64)
                .alias("sdss_id"),
            col("catalogid").cast(DataType::Int64),
            lit(version_id).cast(DataType::Int16).alias("version_id"),
            col("ra").alias("ra_sdss_id"),
            col("dec").alias("dec_sdss_id"),
            lit(1).cast(DataType::Int16).alias("n_associated"),
            col("ra").alias("ra_catalogid"),
            col("dec").alias("dec_catalogid"),
            lit(1).cast(DataType::Int32).alias("rank"),
        ])
}

/// Returns the rows to load into `sdss_id_to_catalog`. Each catalogue column has the
/// primary key of the best match of the catalogid in the catalogue. If a catalogid has more
/// than one best match, the one added in the earliest phase and with the smallest distance
/// is used.
fn sdss_id_to_catalog_frame(
    xmatch: &XMatch,
    base: &DataFrame,
    columns: &[CatalogueColumn],
    version_id: i32,
    max_pk: i64,
) -> Result<LazyFrame> {
    let catalogids = base.select(["catalogid"])?.lazy();

    let mut lf = base
        .clone()
        .lazy()
        .with_row_index("_row_index", None)
        .select([
            pk_expr(max_pk),
            sdss_id_expr(col("catalogid"))
                .cast(DataType::Int64)
                .alias("sdss_id"),
            col("catalogid"),
            lit(version_id).cast(DataType::Int32).alias("version_id"),
            col("added_by").alias("lead"),
        ]);

    for column in columns {
        let Some(catalog_to) = xmatch.scan_catalog_to(&column.catalogue)? else {
            continue;
        };

        let best = catalog_to
            .filter(col("best").eq(lit(true)))
            .select([
                col("catalogid"),
                col(column.primary_key.as_str()).alias(column.column.as_str()),
                col("added_by_phase"),
                col("distance"),
            ])
            .join(
                catalogids.clone(),
                [col("catalogid")],
                [col("catalogid")],
                JoinArgs::new(JoinType::Semi),
            )
            .sort_by_exprs(
                [col("catalogid"), col("added_by_phase"), col("distance")],
                SortMultipleOptions::default()
                    .with_nulls_last(false)
                    .with_maintain_order(true),
            )
            .unique_stable_generic(Some(vec![col("catalogid")]), UniqueKeepStrategy::First)
            .select([col("catalogid"), col(column.column.as_str())]);

        let mut join_args = JoinArgs::new(JoinType::Left);
        join_args.maintain_order = MaintainOrderJoin::Left;
        lf = lf.join(best, [col("catalogid")], [col("catalogid")], join_args);
    }

    Ok(lf.with_column(col("catalogid").cast(DataType::Int64)))
}

/// Copies a frame into a table with a progress bar. `label` is the name of the table shown
/// in the messages.
fn copy_with_status<C: GenericClient>(
    client: &mut C,
    lf: LazyFrame,
    schema: &str,
    table: &str,
    label: &str,
    n_rows: usize,
    options: &LoadSdssIdOptions,
) -> Result<()> {
    let quiet = options.quiet;
    let t0 = Instant::now();

    let bar = if quiet {
        indicatif::ProgressBar::hidden()
    } else {
        crate::progress::progress_bar(&format!("Loading {label}"), n_rows as u64)
    };

    let result = copy_lazyframe(client, lf, schema, table, options.chunk_size, Some(&bar));
    bar.finish_and_clear();
    let n_loaded = result.with_context(|| format!("Failed loading {label}"))?;

    print_success(
        quiet,
        &format!(
            "Loaded {} rows into {label} in {:.1} seconds.",
            n_loaded.to_formatted_string(&Locale::en),
            t0.elapsed().as_secs_f64()
        ),
    );

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_run_id_catalogid_range() {
        let (min, max) = run_id_catalogid_range(100).unwrap();
        assert_eq!(min, 100 << 53);
        assert_eq!(max, (101 << 53) - 1);
        assert_eq!(max >> 53, 100);

        let (_, max) = run_id_catalogid_range(1023).unwrap();
        assert!(max > 0);

        assert!(run_id_catalogid_range(99).is_err());
        assert!(run_id_catalogid_range(2047).is_err());
    }

    #[test]
    fn test_sdss_id_flat_frame() {
        let catalogid = 100_u64 << 53 | 12345;
        let base = df!(
            "catalogid" => [catalogid],
            "ra" => [10.0],
            "dec" => [-5.0],
            "added_by" => ["gaia"],
        )
        .unwrap();

        let flat = sdss_id_flat_frame(&base, 100, 41).collect().unwrap();
        let names: Vec<&str> = flat.get_column_names().iter().map(|n| n.as_str()).collect();
        assert_eq!(names, SDSS_ID_FLAT_COLUMNS);

        let row = |name: &str| flat.column(name).unwrap().get(0).unwrap().into_static();
        assert_eq!(row("pk"), AnyValue::Int64(42));
        assert_eq!(row("sdss_id"), AnyValue::Int64(12345));
        assert_eq!(row("catalogid"), AnyValue::Int64(catalogid as i64));
        assert_eq!(row("version_id"), AnyValue::Int16(100));
        assert_eq!(row("n_associated"), AnyValue::Int16(1));
        assert_eq!(row("rank"), AnyValue::Int32(1));
        assert_eq!(row("ra_sdss_id"), AnyValue::Float64(10.0));
        assert_eq!(row("dec_catalogid"), AnyValue::Float64(-5.0));
    }

    #[test]
    fn test_check_columns() {
        let columns = vec!["pk".to_string(), "sdss_id".to_string()];
        assert!(check_columns("s", "t", &columns, &["pk"]).is_ok());

        let err = check_columns("s", "t", &columns, &["pk", "rank"]).unwrap_err();
        assert!(err.to_string().contains("[\"rank\"]"), "{err}");
    }
    #[test]
    fn test_targetdb_source() {
        let source = SdssIdSource::targetdb();
        assert!(matches!(&source, SdssIdSource::Targetdb { schema } if schema == "targetdb"));
        assert_eq!(
            source.description(),
            "targetdb.target (excluding ops_sky* cartons)"
        );

        let query = targetdb_query("targetdb", 10, 20);
        assert!(query.contains("BETWEEN 10 AND 20"), "{query}");
        assert!(query.contains("NOT EXISTS"), "{query}");
        assert!(
            query.contains("starts_with(c.carton, 'ops_sky')"),
            "{query}"
        );
    }
}

/*
 *  @Author: José Sánchez-Gallego (gallegoj@uw.edu)
 *  @Date: 2026-12-01
 *  @Filename: mod.rs
 *  @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)
 */

//! Phase 4: stable catalogids.
//!
//! Phases 1-3 assign provisional catalogids (run_id `PROVISIONAL_RUN_ID`). Phase 4 finds the
//! previous sdss_id of each pending target through the links of its members, resolves
//! disappearances, splits and blends, mints HEALPix-based sdss_ids for the targets without
//! one, and rewrites every provisional catalogid to `run_id << 53 | sdss_id`.
//!
//! Phase 4 first writes everything it needs to a staging directory
//! (`phase_4_state/staging`). Once the staging is complete, the datasets are rewritten
//! and the lineage and minting state are committed. If phase 4 is interrupted after the
//! staging is complete, rerunning it only repeats the rewrite.

pub mod bounded;
pub mod bucketed;
pub mod invariants;
pub mod links;
pub mod mint;
pub mod relabel;
pub mod resolve;

pub use invariants::check_invariants;

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Result, bail};
use num_format::{Locale, ToFormattedString};
use polars::prelude::*;
use serde::{Deserialize, Serialize};

use crate::polars_expressions::{compose_catalogid_expr, run_id_expr, sdss_id_expr};
use crate::tools::{
    IsEmpty, create_pool, lf_row_count, sink_lf_to_partitioned_parquet, to_pl_path,
};
use crate::xmatch::models::{CATALOG_SCHEMA, Phase4Config, XMatchModel};
use crate::xmatch::tools::{
    ID_CELL_ORDER, MIN_PROVISIONAL_CATALOGID, get_xmatch_path_root, invalidate_run_id_cache,
    is_directory_empty, is_valid_run_id, sink_lazyframe_to_file,
};

use links::{
    build_links, explicit_links_path, links_exist, member_counts_path, scan_explicit_links,
    scan_links,
};
use mint::{IdCells, add_id_cell, assign_minted_ids, read_id_cells, write_id_cells};
use relabel::{
    file_pixel, has_provisional, leftover_mapping, list_dataset_files, pixel_dir, relabel_leftover,
    relabel_pixel,
};

/// Persistent state of the stable IDs, checked against the configuration on every run.
#[derive(Debug, Serialize, Deserialize, PartialEq)]
struct StateFile {
    id_epoch: f64,
    id_cell_order: u8,
}

pub(super) fn state_dir(root: &Path) -> PathBuf {
    root.join("phase_4_state")
}

fn staging_dir(root: &Path) -> PathBuf {
    state_dir(root).join("staging")
}

fn id_cells_path(root: &Path) -> PathBuf {
    state_dir(root).join("id_cells.parquet")
}

/// Returns the path of the sdss_id lineage dataset.
pub(crate) fn lineage_dataset_path(root: &Path) -> PathBuf {
    root.join("sdss_id_lineage/dataset")
}

pub(super) fn pending_expr() -> Expr {
    col("catalogid").gt_eq(crate::polars_expressions::lit_u64(
        MIN_PROVISIONAL_CATALOGID,
    ))
}

/// Scans a directory of Parquet files, if it has any.
pub(super) fn scan_dir(path: &Path) -> Result<Option<LazyFrame>> {
    if is_directory_empty(path) {
        return Ok(None);
    }

    Ok(Some(LazyFrame::scan_parquet(
        to_pl_path(path)?,
        ScanArgsParquet {
            hive_options: HiveOptions::new_disabled(),
            ..Default::default()
        },
    )?))
}

pub(super) fn scan_catalog(root: &Path) -> Result<LazyFrame> {
    let path = root.join("catalog/dataset");
    if is_directory_empty(&path) {
        return Ok(DataFrame::empty_with_schema(&CATALOG_SCHEMA).lazy());
    }

    Ok(LazyFrame::scan_parquet(
        to_pl_path(&path)?,
        ScanArgsParquet {
            schema: Some(Arc::new(CATALOG_SCHEMA.clone())),
            hive_options: HiveOptions::new_disabled(),
            ..Default::default()
        },
    )?)
}

pub(super) fn catalog_to_path(root: &Path, catalogue: &str) -> PathBuf {
    root.join(format!("catalog_to_{catalogue}/dataset"))
}

/// Logs the time taken by a step of phase 4.
pub(super) fn log_elapsed(step: &str, start: Instant) {
    log::info!(
        "Phase 4 - {step} took {:.1} s.",
        start.elapsed().as_secs_f64()
    );
}

/// Scans the existing lineage, if any.
pub(super) fn scan_lineage(root: &Path) -> Result<Option<LazyFrame>> {
    scan_dir(&lineage_dataset_path(root))
}

/// Returns `true` if the product has targets with provisional catalogids.
pub fn has_pending_targets(xmatch_path: PathBuf) -> Result<bool> {
    let root = get_xmatch_path_root(xmatch_path)?;
    Ok(!scan_catalog(&root)?
        .select([col("catalogid")])
        .filter(pending_expr())
        .is_empty())
}

/// Returns the expressions for the target key columns `tk_int` and `tk_str` from a primary
/// key column.
fn target_key_exprs(pk: &str, dtype: &DataType) -> [Expr; 2] {
    if dtype.is_integer() {
        [
            col(pk).cast(DataType::Int64).alias("tk_int"),
            lit(Null {}).cast(DataType::String).alias("tk_str"),
        ]
    } else {
        [
            lit(Null {}).cast(DataType::Int64).alias("tk_int"),
            col(pk).cast(DataType::String).alias("tk_str"),
        ]
    }
}

fn column_dtype(lf: &LazyFrame, column: &str) -> Result<DataType> {
    let schema = lf.clone().collect_schema()?;
    match schema.get(column) {
        Some(dtype) => Ok(dtype.clone()),
        None => bail!("Column {column} not found."),
    }
}

/// Returns the lead rows of the pending targets with their target key:
/// `catalogid, tk_prio, tk_int, tk_str, _healpix_29`.
pub(super) fn scan_targets(root: &Path, model: &XMatchModel) -> Result<Option<LazyFrame>> {
    let mut parts = Vec::new();

    for cat in &model.catalogues {
        let Some(lf) = scan_dir(&catalog_to_path(root, &cat.name))? else {
            continue;
        };
        let pk_dtype = column_dtype(&lf, &cat.primary_key)?;
        let priority = model.get_priority(&cat.name).unwrap();
        let [tk_int, tk_str] = target_key_exprs(&cat.primary_key, &pk_dtype);

        parts.push(
            lf.filter(col("added_by_phase").eq(lit(3_u8)).and(pending_expr()))
                .select([
                    col("catalogid"),
                    lit(priority).cast(DataType::UInt32).alias("tk_prio"),
                    tk_int,
                    tk_str,
                    col("_healpix_29"),
                ]),
        );
    }

    if parts.is_empty() {
        return Ok(None);
    }

    Ok(Some(concat(parts, UnionArgs::default())?))
}

/// Returns the sdss_ids that cannot be inherited by a pending target: those already used by
/// a stable target of the product and those retired by a previous phase 4.
pub(super) fn scan_taken(root: &Path, run_id: u64) -> Result<LazyFrame> {
    let used = scan_catalog(root)?
        .select([col("catalogid")])
        .filter(run_id_expr(col("catalogid")).eq(lit(run_id)))
        .select([sdss_id_expr(col("catalogid")).alias("prev_sdss_id")]);

    let taken = match scan_lineage(root)? {
        Some(lineage) => concat(
            [
                used,
                lineage
                    .filter(col("status").is_in(
                        lit(Series::new("s".into(), ["blended", "vanished"])).implode(false),
                        false,
                    ))
                    .select([col("sdss_id").alias("prev_sdss_id")]),
            ],
            UnionArgs::default(),
        )?,
        None => used,
    };

    Ok(taken)
}

pub(super) fn scan_member_counts(root: &Path) -> Result<Option<LazyFrame>> {
    scan_dir(&member_counts_path(root))
}

/// Returns the explicit links of a catalogue joined with the target of their row:
/// `pk, prev_sdss_id, catalogid`. Only the `best` rows of `catalog_to_<catalogue>` that pass
/// `rows_filter` are considered. Returns `None` if the catalogue has no explicit links.
pub(super) fn explicit_link_targets(
    root: &Path,
    model: &XMatchModel,
    catalogue: &str,
    rows_filter: Expr,
) -> Result<Option<DataFrame>> {
    let Some(explicit) = scan_explicit_links(root, catalogue)? else {
        return Ok(None);
    };
    let Some(catalog_to) = scan_dir(&catalog_to_path(root, catalogue))? else {
        return Ok(None);
    };
    let primary_key = &model.get_catalogue(catalogue).unwrap().primary_key;

    // Explicit links are normally few, so they are held in memory and used to filter the
    // rows of the catalogue.
    let pk_dtype = column_dtype(&catalog_to, primary_key)?;
    let explicit = explicit
        .with_column(col("pk").strict_cast(pk_dtype))
        .collect()?;
    let pks = explicit.column("pk")?.as_materialized_series().clone();

    let rows = catalog_to
        .filter(
            col("best")
                .and(rows_filter)
                .and(col(primary_key).is_in(lit(pks).implode(false), false)),
        )
        .select([col(primary_key).alias("pk"), col("catalogid")]);

    Ok(Some(
        explicit
            .lazy()
            .join(
                rows,
                [col("pk")],
                [col("pk")],
                JoinArgs::new(JoinType::Inner),
            )
            .collect()?,
    ))
}

/// Fails if a frame `pk, prev_sdss_id, sdss_id` has rows where the final sdss_id is not the
/// explicit one.
pub(super) fn ensure_explicit_honoured(df: DataFrame, catalogue: &str) -> Result<()> {
    let wrong = df
        .lazy()
        .filter(col("sdss_id").neq_missing(col("prev_sdss_id")))
        .sort(["pk"], Default::default())
        .collect()?;

    if wrong.height() > 0 {
        bail!(
            "{} explicit sdss_ids of {catalogue} were not honoured (e.g., primary key {} \
             should have sdss_id {} but got {}). Check that no two rows with the same \
             explicit sdss_id are in different targets and that no target has rows with \
             different explicit sdss_ids.",
            wrong.height().to_formatted_string(&Locale::en),
            wrong.column("pk")?.get(0)?,
            wrong.column("prev_sdss_id")?.get(0)?,
            wrong.column("sdss_id")?.get(0)?,
        );
    }

    Ok(())
}

/// Checks that the staged mapping gives each pending row with an explicit link its explicit
/// sdss_id.
fn check_staged_explicit_links(
    root: &Path,
    model: &XMatchModel,
    config: &Phase4Config,
    staging: &Path,
) -> Result<()> {
    for explicit in &config.explicit_links {
        let Some(targets) =
            explicit_link_targets(root, model, &explicit.catalogue, pending_expr())?
        else {
            continue;
        };
        if targets.height() == 0 {
            continue;
        }

        let catalogids = targets
            .column("catalogid")?
            .as_materialized_series()
            .clone();
        let mapping = match scan_dir(&staging.join("mapping"))? {
            Some(mapping) => mapping
                .filter(col("catalogid").is_in(lit(catalogids).implode(false), false))
                .select([col("catalogid"), col("new_catalogid")])
                .collect_with_engine(Engine::Streaming)?
                .unwrap_single(),
            None => DataFrame::empty_with_schema(&Schema::from_iter([
                Field::new("catalogid".into(), DataType::UInt64),
                Field::new("new_catalogid".into(), DataType::UInt64),
            ])),
        };

        let df = targets
            .lazy()
            .join(
                mapping.lazy(),
                [col("catalogid")],
                [col("catalogid")],
                JoinArgs::new(JoinType::Left),
            )
            .select([
                col("pk"),
                col("prev_sdss_id"),
                sdss_id_expr(col("new_catalogid")).alias("sdss_id"),
            ])
            .collect()?;

        ensure_explicit_honoured(df, &explicit.catalogue)?;
    }

    Ok(())
}

/// Builds a lineage frame with the columns of `LINEAGE_SCHEMA`.
pub(super) fn lineage_frame(lf: LazyFrame, run_id: u64, plan: &str, status: Expr) -> LazyFrame {
    lf.select([
        col("sdss_id").cast(DataType::UInt64),
        lit(run_id as u32).cast(DataType::UInt16).alias("run_id"),
        lit(plan).alias("plan"),
        status.alias("status"),
        col("related_sdss_id").cast(DataType::UInt64),
        col("catalogid").cast(DataType::UInt64),
        col("n_members_lost").cast(DataType::UInt32),
        col("_healpix_29").cast(DataType::UInt64),
    ])
}

/// Number of members of a previous sdss_id that are not in a target.
pub(super) fn members_lost(n_in_target: &str) -> Expr {
    when(col("n_members").is_null())
        .then(lit(Null {}).cast(DataType::UInt32))
        .otherwise({
            let diff =
                col("n_members").cast(DataType::Int64) - col(n_in_target).cast(DataType::Int64);
            when(diff.clone().lt(lit(0_i64)))
                .then(lit(0_i64))
                .otherwise(diff)
                .cast(DataType::UInt32)
        })
}

/// Logs a warning for each catalogue whose fraction of links to vanished sdss_ids exceeds
/// `vanished_warning_fraction`.
pub(super) fn warn_vanished(
    root: &Path,
    model: &XMatchModel,
    config: &Phase4Config,
    vanished: &DataFrame,
) -> Result<()> {
    for cat in &model.catalogues {
        let Some(links) = scan_links(root, &cat.name)? else {
            continue;
        };

        // Count links rather than distinct sdss_ids, so that the only hash table built is
        // the one of the vanished sdss_ids, which is normally small.
        let links = links.select([col("prev_sdss_id")]);
        let n = lf_row_count(&links)? as u64;
        let n_vanished = lf_row_count(&links.join(
            vanished.clone().lazy().select([col("prev_sdss_id")]),
            [col("prev_sdss_id")],
            [col("prev_sdss_id")],
            JoinArgs::new(JoinType::Semi),
        ))? as u64;

        if n > 0 && (n_vanished as f64 / n as f64) > config.vanished_warning_fraction {
            log::warn!(
                "Phase 4 - {} of {} links of {} point to vanished sdss_ids.",
                n_vanished.to_formatted_string(&Locale::en),
                n.to_formatted_string(&Locale::en),
                cat.name
            );
        }
    }

    Ok(())
}

/// Step 5, first pass, for one `catalog` pixel. Writes the mapping and lineage of the
/// targets that carry an sdss_id, and stages the targets that need a new one, partitioned by
/// the partition of their order-12 cell.
fn stage_pixel(
    root: &Path,
    model: &XMatchModel,
    config: &Phase4Config,
    staging: &Path,
    pixel: u64,
) -> Result<()> {
    let order = model.pixelation_order;
    let run_id = model.run_id as u64;

    let Some(catalog) = scan_dir(&pixel_dir(&root.join("catalog/dataset"), order, pixel))? else {
        return Ok(());
    };

    let targets = catalog.filter(pending_expr()).select([
        col("catalogid"),
        col("ra"),
        col("dec"),
        col("pmra"),
        col("pmdec"),
        col("epoch"),
        col("added_by"),
        col("_healpix_29"),
    ]);

    let assignments_dir = pixel_dir(&staging.join("assignments"), order, pixel);
    let targets = match scan_dir(&assignments_dir)? {
        Some(assignments) => targets.join(
            assignments.select([
                col("catalogid"),
                col("sdss_id"),
                col("status"),
                col("related_sdss_id"),
                col("n_members_lost"),
            ]),
            [col("catalogid")],
            [col("catalogid")],
            JoinArgs::new(JoinType::Left),
        ),
        None => targets.with_columns([
            lit(Null {}).cast(DataType::UInt64).alias("sdss_id"),
            lit(Null {}).cast(DataType::String).alias("status"),
            lit(Null {}).cast(DataType::UInt64).alias("related_sdss_id"),
            lit(Null {}).cast(DataType::UInt32).alias("n_members_lost"),
        ]),
    };

    let targets = targets.collect()?;
    if targets.height() == 0 {
        return Ok(());
    }

    // Targets that carry a previous sdss_id.
    let carried = targets
        .clone()
        .lazy()
        .filter(col("sdss_id").is_not_null())
        .with_column(compose_catalogid_expr(run_id, col("sdss_id")).alias("new_catalogid"))
        .collect()?;

    if carried.height() > 0 {
        write_mapping_and_lineage(staging, model, carried.lazy(), order, pixel, "carried")?;
    }

    // Targets that need a new sdss_id.
    let to_mint = targets
        .lazy()
        .filter(col("sdss_id").is_null())
        .with_column(col("status").fill_null(lit("new")))
        .collect()?;

    if to_mint.height() == 0 {
        return Ok(());
    }

    // Add the target key from the lead rows, which are in the same pixel.
    let added_by = to_mint.column("added_by")?.unique()?;
    let mut keys = Vec::new();
    for name in added_by.str()?.iter().flatten() {
        let Some(cat) = model.get_catalogue(name) else {
            bail!("Catalogue {name} in the catalog dataset is not in the xmatch model.");
        };
        let dir = pixel_dir(&catalog_to_path(root, name), order, pixel);
        let Some(lf) = scan_dir(&dir)? else {
            continue;
        };
        let pk_dtype = column_dtype(&lf, &cat.primary_key)?;
        let [tk_int, tk_str] = target_key_exprs(&cat.primary_key, &pk_dtype);
        keys.push(
            lf.filter(col("added_by_phase").eq(lit(3_u8)).and(pending_expr()))
                .select([
                    col("catalogid"),
                    lit(model.get_priority(name).unwrap())
                        .cast(DataType::UInt32)
                        .alias("tk_prio"),
                    tk_int,
                    tk_str,
                ]),
        );
    }

    if keys.is_empty() {
        bail!("No lead rows found for the pending targets in pixel {pixel}.");
    }

    let n_to_mint = to_mint.height();
    let to_mint = to_mint.lazy().join(
        concat(keys, UnionArgs::default())?,
        [col("catalogid")],
        [col("catalogid")],
        JoinArgs::new(JoinType::Inner),
    );

    let to_mint = add_id_cell(to_mint, config.id_epoch)?;
    if to_mint.height() != n_to_mint {
        bail!("Some pending targets in pixel {pixel} do not have a lead row.");
    }

    // Stage by the partition that contains the cell. A target near the edge of a partition
    // may move into a neighbouring partition when propagated to id_epoch.
    let shift = 4_u64.pow((ID_CELL_ORDER - order) as u32);
    let to_mint = to_mint
        .lazy()
        .with_columns([
            (col("id_cell") / crate::polars_expressions::lit_u64(shift)).alias("healpix_xmatch"),
            crate::polars_expressions::lit_u64(pixel).alias("target_pixel"),
        ])
        .select([
            col("catalogid"),
            col("id_cell"),
            col("id_h29"),
            col("tk_prio"),
            col("tk_int"),
            col("tk_str"),
            col("status"),
            col("related_sdss_id"),
            col("n_members_lost"),
            col("_healpix_29"),
            col("target_pixel"),
            col("healpix_xmatch"),
        ]);

    sink_lf_to_partitioned_parquet(
        to_mint,
        staging.join("mint").join(format!("Norder={order}")),
        vec!["healpix_xmatch".into()],
        Default::default(),
    )?;

    Ok(())
}

/// Writes the mapping and the lineage rows for a set of targets with a final sdss_id.
///
/// The frame must have the columns `catalogid, new_catalogid, sdss_id, status,
/// related_sdss_id, n_members_lost, _healpix_29`.
fn write_mapping_and_lineage(
    staging: &Path,
    model: &XMatchModel,
    lf: LazyFrame,
    order: u8,
    pixel: u64,
    label: &str,
) -> Result<()> {
    let mapping_dir = pixel_dir(&staging.join("mapping"), order, pixel);
    std::fs::create_dir_all(&mapping_dir)?;

    let uuid = uuid::Uuid::new_v4().simple().to_string();

    sink_lazyframe_to_file(
        lf.clone()
            .select([col("catalogid"), col("new_catalogid")])
            .sort(["catalogid"], Default::default()),
        &mapping_dir.join(format!("{label}-{uuid}.parquet")),
    )?;

    let lineage = lineage_frame(
        lf.with_column(col("new_catalogid").alias("catalogid")),
        model.run_id as u64,
        &model.plan,
        col("status"),
    );

    let lineage_dir = staging.join("lineage");
    std::fs::create_dir_all(&lineage_dir)?;
    sink_lazyframe_to_file(
        lineage,
        &lineage_dir.join(format!("{label}-{pixel}-{uuid}.parquet")),
    )?;

    Ok(())
}

/// Step 5, second pass, for one partition of order-12 cells. Assigns the minted sdss_ids and
/// writes their mapping and lineage. Returns the new high-water marks of the cells.
fn mint_partition(
    staging: &Path,
    model: &XMatchModel,
    cells: &IdCells,
    partition: u64,
) -> Result<IdCells> {
    let order = model.pixelation_order;
    let run_id = model.run_id as u64;

    let Some(lf) = scan_dir(&pixel_dir(&staging.join("mint"), order, partition))? else {
        return Ok(IdCells::new());
    };

    let (minted, updated) = assign_minted_ids(lf.collect()?, cells)?;

    let minted = minted
        .lazy()
        .with_column(compose_catalogid_expr(run_id, col("sdss_id")).alias("new_catalogid"))
        .collect()?;

    // The mapping is partitioned by the pixel of the target, which may differ from the
    // partition of the cell.
    let target_pixels = minted.column("target_pixel")?.unique()?;
    for target_pixel in target_pixels.u64()?.into_no_null_iter() {
        let part = minted
            .clone()
            .lazy()
            .filter(col("target_pixel").eq(lit(target_pixel)));
        write_mapping_and_lineage(staging, model, part, order, target_pixel, "minted")?;
    }

    Ok(updated)
}

/// Lists the pixels of a dataset partitioned as `Norder=/Dir=/Npix=` at a given order.
fn list_pixels(dataset_path: &Path, order: u8) -> Result<Vec<u64>> {
    let pattern = format!(
        "{}/Norder={order}/Dir=*/Npix=*",
        dataset_path.to_string_lossy()
    );

    let mut pixels: Vec<u64> = glob::glob(&pattern)?
        .filter_map(|p| p.ok())
        .filter_map(|p| p.file_name()?.to_str()?.strip_prefix("Npix=")?.parse().ok())
        .collect();

    pixels.sort();
    pixels.dedup();
    Ok(pixels)
}

/// Returns the pixels of a dataset partitioned as `Norder=/Dir=/Npix=` at a given order,
/// with their number of rows, read from the Parquet footers with `n_threads` threads.
fn partition_rows(n_threads: usize, dataset_path: &Path, order: u8) -> Result<Vec<(u64, u64)>> {
    let pixels = list_pixels(dataset_path, order)?
        .into_iter()
        .map(|pixel| (pixel, 0))
        .collect();

    // Counting is cheap: no row budget.
    bounded::for_each_bounded(n_threads, pixels, u64::MAX, |pixel| {
        let mut rows = 0_u64;
        for entry in std::fs::read_dir(pixel_dir(dataset_path, order, *pixel))? {
            let path = entry?.path();
            if path.extension().is_some_and(|ext| ext == "parquet") {
                rows += ParquetReader::new(std::fs::File::open(&path)?).num_rows()? as u64;
            }
        }
        Ok((*pixel, rows))
    })
}

/// Checks the `state.json` file against the configuration, creating it if needed.
fn check_state(root: &Path, config: &Phase4Config) -> Result<()> {
    let path = state_dir(root).join("state.json");
    let expected = StateFile {
        id_epoch: config.id_epoch,
        id_cell_order: ID_CELL_ORDER,
    };

    if path.exists() {
        let state: StateFile = serde_json::from_str(&std::fs::read_to_string(&path)?)?;
        if state != expected {
            bail!(
                "The stable ID state {:?} does not match the configuration {:?}. id_epoch \
                 cannot change once sdss_ids have been minted.",
                state,
                expected
            );
        }
    } else {
        std::fs::create_dir_all(state_dir(root))?;
        std::fs::write(&path, serde_json::to_string_pretty(&expected)?)?;
    }

    Ok(())
}

/// Validates the model before running phase 4.
fn validate_model(model: &XMatchModel) -> Result<Phase4Config> {
    if model.run_id < 0 || !is_valid_run_id(model.run_id as u64) {
        bail!(
            "Invalid run_id {}. It must be in the range 100-1023.",
            model.run_id
        );
    }

    if model.pixelation_order > ID_CELL_ORDER {
        bail!(
            "Phase 4 requires pixelation_order <= {ID_CELL_ORDER} (got {}).",
            model.pixelation_order
        );
    }

    let config = model.phase_4.clone().unwrap_or_default();
    config.validate(model)?;

    Ok(config)
}

/// Steps 1-5. Writes the staging directory.
fn stage(
    root: &Path,
    model: &XMatchModel,
    config: &Phase4Config,
    n_workers: Option<usize>,
) -> Result<()> {
    let staging = staging_dir(root);
    if staging.exists() {
        std::fs::remove_dir_all(&staging)?;
    }
    std::fs::create_dir_all(&staging)?;

    if config.has_links_source() && !links_exist(root) {
        log::info!("Phase 4 - Building links.");
        let start = Instant::now();
        build_links(root, model, false, n_workers)?;
        log_elapsed("Building links", start);
    }

    for explicit in &config.explicit_links {
        if !explicit_links_path(root, &explicit.catalogue).exists() {
            bail!(
                "The links were built without the explicit links of {}. Rebuild them with \
                 build-links --overwrite.",
                explicit.catalogue
            );
        }
    }

    let pool = create_pool(n_workers)?;
    let order = model.pixelation_order;

    bucketed::stage_resolution(root, model, config, &staging, &pool)?;

    // The per-partition steps run on plain threads (see `bounded`), as many as the pool.
    let n_threads = pool.current_num_threads();

    log::info!("Phase 4 - Staging targets per partition.");
    let start = Instant::now();
    let catalog_path = root.join("catalog/dataset");
    let pixels = partition_rows(n_threads, &catalog_path, order)?;
    bounded::for_each_bounded(n_threads, pixels, config.max_rows_in_flight, |pixel| {
        stage_pixel(root, model, config, &staging, *pixel)
    })?;

    log_elapsed("Staging targets", start);

    log::info!("Phase 4 - Minting new sdss_ids.");
    let start = Instant::now();
    let mut cells = read_id_cells(&id_cells_path(root))?;

    // Continue the minting counters of the previous product, so that sdss_ids it minted
    // (and which may be carried here) are never minted again.
    if let Some(previous_product) = &config.previous_product {
        let prev_root = get_xmatch_path_root(previous_product.clone())?;
        for (cell, next_index) in read_id_cells(&id_cells_path(&prev_root))? {
            let entry = cells.entry(cell).or_insert(next_index);
            *entry = (*entry).max(next_index);
        }
    }
    let partitions = partition_rows(n_threads, &staging.join("mint"), order)?;
    let updates: Vec<IdCells> = bounded::for_each_bounded(
        n_threads,
        partitions,
        config.max_rows_in_flight,
        |partition| mint_partition(&staging, model, &cells, *partition),
    )?;

    let mut n_cells = 0;
    for update in updates {
        n_cells += update.len();
        cells.extend(update);
    }
    write_id_cells(&staging.join("id_cells.parquet"), &cells)?;

    if !config.explicit_links.is_empty() {
        log::info!("Phase 4 - Checking the explicit links.");
        check_staged_explicit_links(root, model, config, &staging)?;
    }

    log::info!(
        "Phase 4 - Minted sdss_ids in {} cells.",
        n_cells.to_formatted_string(&Locale::en)
    );
    log_elapsed("Minting", start);

    std::fs::write(staging.join("READY"), "")?;

    Ok(())
}

/// Step 6. Rewrites the provisional catalogids in every dataset of the product.
fn apply(
    root: &Path,
    model: &XMatchModel,
    config: &Phase4Config,
    n_workers: Option<usize>,
) -> Result<()> {
    let mapping_path = staging_dir(root).join("mapping");
    let order = model.pixelation_order;

    let mut files = list_dataset_files(&root.join("catalog/dataset"))?;
    for cat in &model.catalogues {
        files.extend(list_dataset_files(&catalog_to_path(root, &cat.name))?);
    }

    log::info!(
        "Phase 4 - Rewriting catalogids in {} files.",
        files.len().to_formatted_string(&Locale::en)
    );

    let start = Instant::now();

    // Files are grouped by pixel, so that the mapping of each pixel is read once. Files
    // outside the partitioning are looked up in the whole mapping.
    let mut by_pixel: BTreeMap<u64, Vec<PathBuf>> = BTreeMap::new();
    let mut unpartitioned = Vec::new();
    for file in files {
        match file_pixel(&file) {
            Some((file_order, pixel)) if file_order == order => {
                by_pixel.entry(pixel).or_default().push(file)
            }
            _ => unpartitioned.push(file),
        }
    }

    // Each pixel holds its mapping in memory while its files are rewritten, so pixels take
    // a share of the row budget given by the size of their mapping.
    let n_threads =
        n_workers.unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get()));
    let mapping_rows: HashMap<u64, u64> = partition_rows(n_threads, &mapping_path, order)?
        .into_iter()
        .collect();
    let pixels = by_pixel
        .into_iter()
        .map(|(pixel, files)| {
            let rows = mapping_rows.get(&pixel).copied().unwrap_or(0);
            ((pixel, files), rows)
        })
        .collect();

    let outcomes = bounded::for_each_bounded(
        n_threads,
        pixels,
        config.max_rows_in_flight,
        |(pixel, files)| relabel_pixel(&mapping_path, order, *pixel, files),
    )?;

    let mut n_rewritten = 0;
    let mut leftovers = Vec::new();
    for outcome in outcomes {
        n_rewritten += outcome.n_rewritten;
        leftovers.extend(outcome.leftovers);
    }

    for file in unpartitioned {
        if has_provisional(&file)? {
            n_rewritten += 1;
            leftovers.push(file);
        }
    }

    log::info!(
        "Phase 4 - Rewrote {} files.",
        n_rewritten.to_formatted_string(&Locale::en)
    );
    log_elapsed("Rewriting catalogids", start);

    if !leftovers.is_empty() {
        log::info!(
            "Phase 4 - Looking up catalogids of {} files in the whole mapping.",
            leftovers.len().to_formatted_string(&Locale::en)
        );
        let start = Instant::now();
        let mapping = leftover_mapping(&mapping_path, &leftovers)?;
        let leftovers = leftovers.into_iter().map(|file| (file, 0)).collect();
        bounded::for_each_bounded(n_threads, leftovers, u64::MAX, |file| {
            relabel_leftover(file, &mapping)
        })?;
        log_elapsed("Looking up catalogids in the whole mapping", start);
    }

    Ok(())
}

/// Step 7. Commits the lineage and the minting state, and removes the staging directory.
fn commit(root: &Path, model: &XMatchModel) -> Result<()> {
    let staging = staging_dir(root);

    let lineage_dir = lineage_dataset_path(root);
    std::fs::create_dir_all(&lineage_dir)?;

    let staged_lineage = staging.join("lineage");
    if staged_lineage.exists() {
        for entry in std::fs::read_dir(&staged_lineage)? {
            let path = entry?.path();
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            let target = lineage_dir.join(format!("{}-{}-{}", model.run_id, model.plan, name));
            std::fs::rename(&path, target)?;
        }
    }

    let staged_cells = staging.join("id_cells.parquet");
    if staged_cells.exists() {
        std::fs::rename(staged_cells, id_cells_path(root))?;
    }

    std::fs::remove_dir_all(&staging)?;

    Ok(())
}

/// Runs phase 4 on an xmatch product.
pub fn run_phase_4(
    xmatch_path: PathBuf,
    model: XMatchModel,
    n_workers: Option<usize>,
    check: bool,
) -> Result<()> {
    let root = get_xmatch_path_root(xmatch_path)?;
    let config = validate_model(&model)?;
    check_state(&root, &config)?;

    let n_workers = config.resolve_n_workers(n_workers);

    let staging = staging_dir(&root);
    let ready = staging.join("READY").exists();

    if ready {
        log::info!("Phase 4 - Resuming from a complete staging directory.");
    } else {
        if !has_pending_targets(root.clone())? {
            log::info!("Phase 4 - No pending targets. Nothing to do.");
            if staging.exists() {
                std::fs::remove_dir_all(&staging)?;
            }
            return Ok(());
        }

        stage(&root, &model, &config, n_workers)?;
    }

    apply(&root, &model, &config, n_workers)?;

    log::info!("Phase 4 - Committing.");
    let start = Instant::now();
    commit(&root, &model)?;
    invalidate_run_id_cache(&root)?;
    log_elapsed("Committing", start);

    if check {
        log::info!("Phase 4 - Checking invariants.");
        let start = Instant::now();
        check_invariants(root.clone(), &model, n_workers)?;
        log_elapsed("Checking invariants", start);
    }

    log::info!("Phase 4 - Completed.");

    Ok(())
}

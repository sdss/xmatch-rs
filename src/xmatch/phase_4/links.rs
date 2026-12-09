/*
 *  @Author: José Sánchez-Gallego (gallegoj@uw.edu)
 *  @Date: 2026-12-01
 *  @Filename: links.rs
 *  @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)
 */

//! Builds the links between catalogue rows and the sdss_id they belonged to before.
//!
//! Links are built either from a previous xmatch-rs product or, for the first xmatch-rs run,
//! from a Parquet copy of `catalogdb.sdss_id_to_catalog`. Optional primary-key translations
//! rewrite links from an old catalogue to a catalogue in the run.
//!
//! Links are stored per catalogue in `links/<catalogue>/dataset`, partitioned like the
//! `catalog` dataset, with the columns in `LINKS_SCHEMA` plus a `pk` column with the primary
//! key of the row (in the dtype of the catalogue primary key). The number of members of each
//! previous sdss_id is stored in `links/member_counts`.
//!
//! Explicit links (`phase_4.explicit_links`) give the sdss_id of some rows of a catalogue in
//! the run. They are added to the links of the catalogue with `prev_was_lead = true` and
//! `source_rank = 0`, so that they win over the bootstrap links, and are also stored as
//! `pk, prev_sdss_id` in `links/_explicit/<catalogue>`, so that phase 4 can check that they
//! were honoured.
//!
//! Every step that groups or joins whole datasets (translations, the bootstrap lead,
//! deduplication, member counts) runs in hash buckets on disk, so memory stays bounded.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Result, bail};
use num_format::{Locale, ToFormattedString};
use polars::prelude::*;

use crate::hats::dataset::{AsDataset, Dataset};
use crate::polars_expressions::sdss_id_expr;
use rayon::ThreadPool;

use crate::tools::{IsEmpty, create_pool, lf_row_count, to_pl_path};
use crate::xmatch::models::{
    BootstrapConfig, CATALOG_SCHEMA, ExplicitLinks, PkTranslation, XMatchModel,
};
use crate::xmatch::tools::{
    MIN_PROVISIONAL_CATALOGID, MINTED_HEALPIX_FLAG, get_xmatch_path_root, is_directory_empty,
    sink_lazyframe_to_file,
};

use super::bucketed::{
    anti_join_bucket, for_each_bucket, n_buckets, scan_bucket, shuffle, write_bucket,
};
use super::{log_elapsed, scan_dir};

/// Returns the root directory of the links in an xmatch product.
pub(crate) fn links_root(xmatch_root: &Path) -> PathBuf {
    xmatch_root.join("links")
}

/// Returns the path of the links dataset for a catalogue.
pub(crate) fn links_dataset_path(xmatch_root: &Path, catalogue: &str) -> PathBuf {
    links_root(xmatch_root).join(catalogue).join("dataset")
}

/// Returns the path of the member counts directory.
pub(crate) fn member_counts_path(xmatch_root: &Path) -> PathBuf {
    links_root(xmatch_root).join("member_counts")
}

/// Returns the directory of the explicit links of a catalogue.
pub(crate) fn explicit_links_path(xmatch_root: &Path, catalogue: &str) -> PathBuf {
    links_root(xmatch_root).join("_explicit").join(catalogue)
}

/// Scans the explicit links (`pk, prev_sdss_id`) of a catalogue, if any.
pub(crate) fn scan_explicit_links(
    xmatch_root: &Path,
    catalogue: &str,
) -> Result<Option<LazyFrame>> {
    scan_dir(&explicit_links_path(xmatch_root, catalogue))
}

/// Returns `true` if the product has a links directory.
pub(crate) fn links_exist(xmatch_root: &Path) -> bool {
    !is_directory_empty(links_root(xmatch_root))
}

/// Scans the links of a catalogue, if any.
pub(crate) fn scan_links(xmatch_root: &Path, catalogue: &str) -> Result<Option<LazyFrame>> {
    let path = links_dataset_path(xmatch_root, catalogue);
    if is_directory_empty(&path) {
        return Ok(None);
    }

    Ok(Some(LazyFrame::scan_parquet(
        to_pl_path(&path)?,
        ScanArgsParquet {
            hive_options: HiveOptions::new_disabled(),
            ..Default::default()
        },
    )?))
}

/// Scans a Parquet file or a directory of Parquet files.
fn scan_parquet_path(path: &Path) -> Result<LazyFrame> {
    if !path.exists() {
        bail!("Path {} does not exist.", path.display());
    }

    Ok(LazyFrame::scan_parquet(
        to_pl_path(path)?,
        ScanArgsParquet {
            hive_options: HiveOptions::new_disabled(),
            ..Default::default()
        },
    )?)
}

/// Returns the primary key column and its dtype for a catalogue in the run, from its HATS
/// dataset.
fn run_catalogue_pk(model: &XMatchModel, catalogue: &str) -> Result<(String, DataType)> {
    let cat_model = model
        .get_catalogue(catalogue)
        .ok_or_else(|| anyhow::anyhow!("Catalogue {catalogue} is not in the xmatch model."))?;

    let mut frame = Dataset::new(cat_model.hats_path.clone(), true).get_frame()?;
    let schema = frame.collect_schema()?;
    let Some(dtype) = schema.get(&cat_model.primary_key) else {
        bail!(
            "Primary key {} not found in the HATS dataset of {}.",
            cat_model.primary_key,
            catalogue
        );
    };

    Ok((cat_model.primary_key.clone(), dtype.clone()))
}

/// Working context of the bucketed link building.
struct Ctx {
    work: PathBuf,
    rows_per_bucket: u64,
    pool: ThreadPool,
}

impl Ctx {
    fn buckets(&self, n_rows: u64) -> u64 {
        n_buckets(n_rows, self.rows_per_bucket)
    }
}

fn count_rows(lf: LazyFrame) -> Result<u64> {
    Ok(lf_row_count(&lf)? as u64)
}

fn pk_dtype(lf: &LazyFrame) -> Result<DataType> {
    let schema = lf.clone().collect_schema()?;
    match schema.get("pk") {
        Some(dtype) => Ok(dtype.clone()),
        None => bail!("Column pk not found in the links."),
    }
}

/// Applies the primary-key translations to a set of per-catalogue link frames.
///
/// Each translation takes the links of `from`, joins them with the translation table on the
/// old pk, and appends the translated rows (with `translated = true`) to the links of `to`.
/// The links of `from` are kept. Extra columns in the link frames are preserved. The table
/// and the links are joined in buckets of the old pk.
fn apply_pk_translations(
    mut frames: BTreeMap<String, LazyFrame>,
    translations: &[PkTranslation],
    model: &XMatchModel,
    ctx: &Ctx,
) -> Result<BTreeMap<String, LazyFrame>> {
    for (index, translation) in translations.iter().enumerate() {
        let Some(from_lf) = frames.get(&translation.from).cloned() else {
            log::warn!(
                "pk_translations: no links found for catalogue {:?}.",
                translation.from
            );
            continue;
        };

        let (_, to_dtype) = run_catalogue_pk(model, &translation.to)?;
        let from_dtype = pk_dtype(&from_lf)?;

        // The old pk in the table must have the dtype of the links, so that both hash to
        // the same bucket.
        let mut columns = vec![
            col(&translation.old_column)
                .strict_cast(from_dtype.clone())
                .alias("__old"),
            col(&translation.new_column).alias("__new"),
        ];
        if let Some(order_by) = &translation.order_by {
            columns.push(col(order_by).alias("__order"));
        }
        let table = scan_parquet_path(&translation.path)?
            .select(columns)
            .drop_nulls(Some(cols(["__old", "__new"])));

        let n_seen = count_rows(from_lf.clone())?;
        let n = ctx.buckets(n_seen.max(count_rows(table.clone())?));

        let dir = ctx.work.join(format!("translation_{index}"));
        let out = dir.join("out");
        shuffle(table, "__old", n, &dir.join("table"))?;
        shuffle(from_lf, "pk", n, &dir.join("from"))?;

        let results = for_each_bucket(&ctx.pool, n, |bucket| {
            let Some(table) = scan_bucket(&dir.join("table"), bucket)? else {
                return Ok((0_u64, 0_u64));
            };
            let table = table.collect()?;
            let n_table = table.height() as u64;

            // Several new pks for one old pk.
            let table = if translation.order_by.is_some() {
                let is_first = col("__old").neq_missing(col("__old").shift(lit(1)));
                table
                    .lazy()
                    .sort(
                        ["__old", "__order", "__new"],
                        SortMultipleOptions::default()
                            .with_nulls_last(true)
                            .with_maintain_order(true),
                    )
                    .filter(is_first)
                    .select([col("__old"), col("__new")])
                    .collect()?
            } else {
                let duplicates = table
                    .clone()
                    .lazy()
                    .group_by([col("__old")])
                    .agg([len().alias("__n")])
                    .filter(col("__n").gt(lit(1)))
                    .sort(["__old"], Default::default())
                    .limit(1)
                    .collect()?;

                if duplicates.height() > 0 {
                    bail!(
                        "pk_translations {} -> {}: old pk {} maps to several new pks and no \
                         order_by was provided.",
                        translation.from,
                        translation.to,
                        duplicates.column("__old")?.get(0)?
                    );
                }

                table
            };
            let n_dropped = n_table - table.height() as u64;

            let Some(from_lf) = scan_bucket(&dir.join("from"), bucket)? else {
                return Ok((0, n_dropped));
            };

            let joined = from_lf
                .join(
                    table.lazy(),
                    [col("pk")],
                    [col("__old")],
                    JoinArgs::new(JoinType::Inner),
                )
                .with_column(
                    col("__new")
                        .strict_cast(to_dtype.clone())
                        .alias("__new_cast"),
                )
                .collect()?;

            // Check that the cast to the pk dtype of the target catalogue is lossless.
            let n_bad_cast = joined.column("__new_cast")?.null_count();
            if n_bad_cast > 0 {
                bail!(
                    "pk_translations {} -> {}: {} values of {} cannot be cast to the primary \
                     key dtype of {} ({:?}).",
                    translation.from,
                    translation.to,
                    n_bad_cast,
                    translation.new_column,
                    translation.to,
                    to_dtype
                );
            }

            let n_translated = joined.height() as u64;
            let translated = joined
                .lazy()
                .with_columns([
                    col("__new_cast").alias("pk"),
                    lit(translation.to.as_str()).alias("catalogue"),
                    lit(true).alias("translated"),
                ])
                .drop(by_name(["__new", "__new_cast"], false, false));

            write_bucket(translated, &out, bucket)?;

            Ok((n_translated, n_dropped))
        })?;

        let n_translated: u64 = results.iter().map(|r| r.0).sum();
        let n_dropped: u64 = results.iter().map(|r| r.1).sum();

        log::info!(
            "pk_translations {} -> {}: {} rows seen, {} translated, {} unmatched, {} dropped \
             as one-to-many duplicates.",
            translation.from,
            translation.to,
            n_seen.to_formatted_string(&Locale::en),
            n_translated.to_formatted_string(&Locale::en),
            n_seen
                .saturating_sub(n_translated)
                .to_formatted_string(&Locale::en),
            n_dropped.to_formatted_string(&Locale::en),
        );

        // Append to the links of the target catalogue. The direct links are cast to the pk
        // dtype of the catalogue so that they can be concatenated.
        let Some(translated) = scan_dir(&out)? else {
            continue;
        };

        let merged = match frames.remove(&translation.to) {
            Some(direct) => {
                let direct = direct.with_column(col("pk").strict_cast(to_dtype.clone()));
                concat(
                    [direct, translated],
                    UnionArgs {
                        to_supertypes: true,
                        ..Default::default()
                    },
                )?
            }
            None => translated,
        };

        frames.insert(translation.to.clone(), merged);
    }

    Ok(frames)
}

/// Builds the raw link frames from a previous xmatch-rs product.
///
/// Returns one frame per catalogue in the previous product with the columns
/// `catalogue, pk, prev_sdss_id, prev_was_lead, source_rank, translated, _healpix_29`.
fn raw_links_from_previous_product(previous_product: &Path) -> Result<BTreeMap<String, LazyFrame>> {
    let prev_root = get_xmatch_path_root(previous_product.to_path_buf())?;
    let prev_model = XMatchModel::read(prev_root.join("xmatch.yaml"))?;

    // The previous product must be fully stabilised.
    let catalog_path = prev_root.join("catalog/dataset");
    if !is_directory_empty(&catalog_path) {
        let pending = LazyFrame::scan_parquet(
            to_pl_path(&catalog_path)?,
            ScanArgsParquet {
                schema: Some(Arc::new(CATALOG_SCHEMA.clone())),
                hive_options: HiveOptions::new_disabled(),
                ..Default::default()
            },
        )?
        .select([col("catalogid")])
        .filter(col("catalogid").gt_eq(crate::polars_expressions::lit_u64(
            MIN_PROVISIONAL_CATALOGID,
        )));

        if !pending.is_empty() {
            bail!(
                "The previous product {} has provisional catalogids. Run phase 4 on it first.",
                prev_root.display()
            );
        }
    }

    let mut frames = BTreeMap::new();

    for cat in &prev_model.catalogues {
        let path = prev_root.join(format!("catalog_to_{}/dataset", cat.name));
        if is_directory_empty(&path) {
            continue;
        }

        let lf = scan_parquet_path(&path)?.filter(col("best")).select([
            lit(cat.name.as_str()).alias("catalogue"),
            col(&cat.primary_key).alias("pk"),
            sdss_id_expr(col("catalogid")).alias("prev_sdss_id"),
            col("added_by_phase").eq(lit(3_u8)).alias("prev_was_lead"),
            lit(0_u8).alias("source_rank"),
            lit(false).alias("translated"),
            col("_healpix_29"),
        ]);

        frames.insert(cat.name.clone(), lf);
    }

    Ok(frames)
}

/// Maps a catalogdb `version_id` to a `source_rank`.
fn version_to_source_rank() -> Expr {
    when(col("version_id").eq(lit(31_i64)))
        .then(lit(1_u8))
        .when(col("version_id").eq(lit(25_i64)))
        .then(lit(2_u8))
        .when(col("version_id").eq(lit(21_i64)))
        .then(lit(3_u8))
        .otherwise(lit(Null {}).cast(DataType::UInt8))
}

/// Builds the raw link frames from a Parquet copy of `sdss_id_to_catalog`.
///
/// Returns one frame per catalogue named in `column_map` that is in the run or is the `from`
/// of a translation, with the columns `catalogue, pk, prev_sdss_id, old_catalogid,
/// version_id, is_lead_table, source_rank, translated`. Also returns the view frame,
/// restricted to the supported versions, to report unlinkable sdss_ids.
fn raw_links_from_bootstrap(
    config: &BootstrapConfig,
    model: &XMatchModel,
    translations: &[PkTranslation],
) -> Result<(BTreeMap<String, LazyFrame>, LazyFrame)> {
    let mut view = scan_parquet_path(&config.sdss_id_to_catalog)?;
    let view_schema = view.collect_schema()?;

    for required in ["sdss_id", "catalogid", "version_id", "lead"] {
        if !view_schema.contains(required) {
            bail!("Column {required} not found in the sdss_id_to_catalog file.");
        }
    }

    let view = view
        .with_columns([
            col("version_id").cast(DataType::Int64),
            col("sdss_id").cast(DataType::UInt64),
            col("catalogid").cast(DataType::UInt64),
        ])
        .filter(col("version_id").is_in(
            lit(Series::new("versions".into(), [21_i64, 25, 31])).implode(false),
            false,
        ));

    // Inherited sdss_ids must be below 2^52 so they never collide with minted ones.
    let max_sdss_id = view
        .clone()
        .select([col("sdss_id").max()])
        .collect_with_engine(Engine::Streaming)?
        .unwrap_single();
    if let Some(max_sdss_id) = max_sdss_id.column("sdss_id")?.u64()?.get(0)
        && max_sdss_id >= MINTED_HEALPIX_FLAG
    {
        bail!("The sdss_id_to_catalog file contains sdss_ids >= 2^52 ({max_sdss_id}).");
    }

    let froms: Vec<&str> = translations.iter().map(|tr| tr.from.as_str()).collect();

    let mut frames: BTreeMap<String, LazyFrame> = BTreeMap::new();

    for (alias, catalogue) in &config.column_map {
        let in_run = model.get_catalogue(catalogue).is_some();
        if !in_run && !froms.contains(&catalogue.as_str()) {
            log::debug!("Bootstrap: ignoring column {alias} ({catalogue} is not in the run).");
            continue;
        }

        if !view_schema.contains(alias) {
            bail!("Column {alias} not found in the sdss_id_to_catalog file.");
        }

        let parent_table = alias.split("__").next().unwrap_or(alias.as_str());

        let part = view.clone().filter(col(alias).is_not_null()).select([
            lit(catalogue.as_str()).alias("catalogue"),
            col(alias).alias("pk"),
            col("sdss_id").alias("prev_sdss_id"),
            col("catalogid").alias("old_catalogid"),
            col("version_id"),
            col("lead")
                .eq(lit(parent_table))
                .fill_null(lit(false))
                .alias("is_lead_table"),
            version_to_source_rank().alias("source_rank"),
            lit(false).alias("translated"),
        ]);

        let part = match frames.remove(catalogue) {
            Some(existing) => {
                let dtype = existing
                    .clone()
                    .collect_schema()?
                    .get("pk")
                    .cloned()
                    .unwrap();
                concat(
                    [existing, part.with_column(col("pk").strict_cast(dtype))],
                    UnionArgs::default(),
                )?
            }
            None => part,
        };

        frames.insert(catalogue.clone(), part);
    }

    Ok((frames, view))
}

/// Columns of the link frames written by `write_catalogue_links`.
fn link_columns(with_healpix: bool) -> Vec<Expr> {
    let mut columns = vec![
        col("catalogue"),
        col("pk"),
        col("prev_sdss_id"),
        col("prev_was_lead"),
        col("source_rank").cast(DataType::UInt8),
        col("translated"),
    ];
    if with_healpix {
        columns.push(col("_healpix_29").cast(DataType::UInt64));
    }
    columns
}

/// Reads the explicit links of a catalogue, checks them, and stores them in
/// `links/_explicit/<catalogue>`.
///
/// Rows with a null sdss_id are ignored. Fails if a primary key appears more than once or
/// an sdss_id is not an inherited one (`< 2^52`). Rows whose primary key is not in the HATS
/// dataset of the catalogue are dropped with a warning. Returns the links, with the columns
/// of `link_columns(true)`, or `None` if there are none.
fn build_explicit_links(
    xmatch_root: &Path,
    explicit: &ExplicitLinks,
    model: &XMatchModel,
    ctx: &Ctx,
) -> Result<Option<LazyFrame>> {
    let catalogue = explicit.catalogue.as_str();
    let (pk_col, pk_dtype) = run_catalogue_pk(model, catalogue)?;
    let cat_model = model.get_catalogue(catalogue).unwrap();
    let hats = Dataset::new(cat_model.hats_path.clone(), true).get_frame()?;

    let (mut table, pk_column, positions) = match &explicit.path {
        Some(path) => {
            let pk_column = explicit.pk_column.clone().unwrap_or_default();
            let positions = hats.select([col(&pk_col).alias("pk"), col("_healpix_29")]);
            (scan_parquet_path(path)?, pk_column, Some(positions))
        }
        None => (hats, pk_col.clone(), None),
    };

    let schema = table.collect_schema()?;
    for column in [&pk_column, &explicit.sdss_id_column] {
        if !schema.contains(column) {
            bail!("explicit_links: column {column} not found for catalogue {catalogue}.");
        }
    }

    let mut columns = vec![
        col(&pk_column).strict_cast(pk_dtype.clone()).alias("pk"),
        col(&explicit.sdss_id_column)
            .strict_cast(DataType::UInt64)
            .alias("prev_sdss_id"),
    ];
    if positions.is_none() {
        columns.push(col("_healpix_29"));
    }
    let table = table
        .select(columns)
        .filter(col("prev_sdss_id").is_not_null());

    // Explicit sdss_ids are inherited, so they must be below 2^52.
    let max_sdss_id = table
        .clone()
        .select([col("prev_sdss_id").max()])
        .collect_with_engine(Engine::Streaming)?
        .unwrap_single();
    if let Some(max_sdss_id) = max_sdss_id.column("prev_sdss_id")?.u64()?.get(0)
        && max_sdss_id >= MINTED_HEALPIX_FLAG
    {
        bail!("explicit_links: {catalogue} has sdss_ids >= 2^52 ({max_sdss_id}).");
    }

    let n_rows = count_rows(table.clone())?;
    let out = explicit_links_path(xmatch_root, catalogue);
    std::fs::create_dir_all(&out)?;

    if n_rows == 0 {
        log::warn!("explicit_links: no explicit sdss_ids found for {catalogue}.");
        return Ok(None);
    }

    if !table.clone().filter(col("pk").is_null()).is_empty() {
        bail!("explicit_links: {catalogue} has rows with a null primary key.");
    }

    let n = ctx.buckets(n_rows);
    let dir = ctx.work.join("explicit").join(catalogue);
    shuffle(table, "pk", n, &dir.join("table"))?;
    if let Some(positions) = positions {
        shuffle(positions, "pk", n, &dir.join("positions"))?;
    }

    let counts = for_each_bucket(&ctx.pool, n, |bucket| {
        let Some(table) = scan_bucket(&dir.join("table"), bucket)? else {
            return Ok(0_u64);
        };
        let table = table.collect()?;

        let duplicated = table
            .clone()
            .lazy()
            .group_by([col("pk")])
            .agg([len().alias("__n")])
            .filter(col("__n").gt(lit(1)))
            .sort(["pk"], Default::default())
            .limit(1)
            .collect()?;
        if duplicated.height() > 0 {
            bail!(
                "explicit_links: primary key {} of {catalogue} has more than one sdss_id.",
                duplicated.column("pk")?.get(0)?
            );
        }

        let lf = if dir.join("positions").exists() {
            let Some(positions) = scan_bucket(&dir.join("positions"), bucket)? else {
                return Ok(0);
            };
            table.lazy().join(
                positions,
                [col("pk")],
                [col("pk")],
                JoinArgs::new(JoinType::Inner),
            )
        } else {
            table.lazy()
        };

        let df = lf.collect()?;
        let height = df.height() as u64;
        if height == 0 {
            return Ok(0);
        }

        sink_lazyframe_to_file(
            df.clone()
                .lazy()
                .select([col("pk"), col("prev_sdss_id")])
                .sort(["pk"], Default::default()),
            &out.join(format!("bucket-{bucket}.parquet")),
        )?;

        write_bucket(
            df.lazy().select([
                lit(catalogue).alias("catalogue"),
                col("pk"),
                col("prev_sdss_id"),
                lit(true).alias("prev_was_lead"),
                lit(0_u8).alias("source_rank"),
                lit(false).alias("translated"),
                col("_healpix_29").cast(DataType::UInt64),
            ]),
            &dir.join("out"),
            bucket,
        )?;

        Ok(height)
    })?;

    let n_written: u64 = counts.into_iter().sum();
    if n_written < n_rows {
        log::warn!(
            "explicit_links: {} primary keys of {catalogue} are not in its HATS dataset.",
            (n_rows - n_written).to_formatted_string(&Locale::en)
        );
    }
    log::info!(
        "explicit_links: {} explicit sdss_ids for {catalogue}.",
        n_written.to_formatted_string(&Locale::en)
    );

    scan_dir(&dir.join("out"))
}

/// Builds the explicit links of every catalogue in `phase_4.explicit_links`.
fn build_all_explicit_links(
    xmatch_root: &Path,
    explicit_links: &[ExplicitLinks],
    model: &XMatchModel,
    ctx: &Ctx,
) -> Result<BTreeMap<String, LazyFrame>> {
    let mut frames = BTreeMap::new();
    for explicit in explicit_links {
        if let Some(lf) = build_explicit_links(xmatch_root, explicit, model, ctx)? {
            frames.insert(explicit.catalogue.clone(), lf);
        }
    }
    Ok(frames)
}

/// Adds the explicit links to the link frames of their catalogues. The frames are reduced to
/// `link_columns(with_healpix)`, with the primary key in the dtype of the catalogue.
fn merge_explicit_links(
    mut frames: BTreeMap<String, LazyFrame>,
    explicit: &BTreeMap<String, LazyFrame>,
    model: &XMatchModel,
    with_healpix: bool,
) -> Result<BTreeMap<String, LazyFrame>> {
    for (catalogue, lf) in explicit {
        let explicit_lf = lf.clone().select(link_columns(with_healpix));
        let merged = match frames.remove(catalogue) {
            Some(existing) => {
                let (_, pk_dtype) = run_catalogue_pk(model, catalogue)?;
                let existing = existing
                    .select(link_columns(with_healpix))
                    .with_column(col("pk").strict_cast(pk_dtype));
                concat(
                    [existing, explicit_lf],
                    UnionArgs {
                        to_supertypes: true,
                        ..Default::default()
                    },
                )?
            }
            None => explicit_lf,
        };
        frames.insert(catalogue.clone(), merged);
    }
    Ok(frames)
}

/// Adds the explicit links to the raw links used for the member counts. Only `pk`,
/// `prev_sdss_id` and `_healpix_29` are kept.
fn member_count_frames(
    raw: &BTreeMap<String, LazyFrame>,
    explicit: &BTreeMap<String, LazyFrame>,
) -> Result<BTreeMap<String, LazyFrame>> {
    let mut frames = raw.clone();
    for (catalogue, lf) in explicit {
        let explicit_lf = lf
            .clone()
            .select([col("pk"), col("prev_sdss_id"), col("_healpix_29")]);
        let merged = match frames.remove(catalogue) {
            Some(mut existing) => {
                let schema = existing.collect_schema()?;
                let pk_dtype = schema.get("pk").cloned().unwrap();
                let healpix = if schema.contains("_healpix_29") {
                    col("_healpix_29").cast(DataType::UInt64)
                } else {
                    lit(Null {}).cast(DataType::UInt64).alias("_healpix_29")
                };
                concat(
                    [
                        existing.select([col("pk"), col("prev_sdss_id"), healpix]),
                        explicit_lf.with_column(col("pk").strict_cast(pk_dtype)),
                    ],
                    UnionArgs::default(),
                )?
            }
            None => explicit_lf,
        };
        frames.insert(catalogue.clone(), merged);
    }
    Ok(frames)
}

/// Sets `prev_was_lead` in the bootstrap links, in buckets of the old catalogid.
///
/// Within each `(version_id, old_catalogid)`, the lead is the row from the `lead` table. If
/// the lead table is not in the run or its column is null, the lead is the member whose
/// catalogue has the highest priority, ties broken by the lowest pk.
fn set_bootstrap_lead(
    frames: BTreeMap<String, LazyFrame>,
    model: &XMatchModel,
    ctx: &Ctx,
) -> Result<BTreeMap<String, LazyFrame>> {
    if frames.is_empty() {
        return Ok(frames);
    }

    let keys = [col("version_id"), col("old_catalogid")];

    let mut n_rows = 0;
    for lf in frames.values() {
        n_rows += count_rows(lf.clone())?;
    }
    let n = ctx.buckets(n_rows);

    let dir = ctx.work.join("lead");
    for (catalogue, lf) in &frames {
        shuffle(
            lf.clone(),
            "old_catalogid",
            n,
            &dir.join("in").join(catalogue),
        )?;
    }

    for_each_bucket(&ctx.pool, n, |bucket| {
        let mut parts = Vec::new();
        for catalogue in frames.keys() {
            if let Some(lf) = scan_bucket(&dir.join("in").join(catalogue), bucket)? {
                parts.push((catalogue, lf.collect()?));
            }
        }

        if parts.is_empty() {
            return Ok(());
        }

        // Per old catalogid and catalogue, whether the catalogue holds the lead table row.
        let mut narrow = Vec::new();
        for (catalogue, df) in &parts {
            let priority = model.get_priority(catalogue).unwrap();
            narrow.push(
                df.clone()
                    .lazy()
                    .group_by(keys.clone())
                    .agg([col("is_lead_table")
                        .cast(DataType::UInt8)
                        .max()
                        .alias("any_lead")])
                    .with_column(lit(priority).cast(DataType::UInt32).alias("priority")),
            );
        }

        let decision = concat(narrow, UnionArgs::default())?
            .group_by(keys.clone())
            .agg([
                col("priority")
                    .filter(col("any_lead").eq(lit(1_u8)))
                    .min()
                    .alias("lead_priority_table"),
                col("priority").min().alias("lead_priority_any"),
            ])
            .select([
                col("version_id"),
                col("old_catalogid"),
                col("lead_priority_table")
                    .is_not_null()
                    .alias("lead_from_table"),
                coalesce(&[col("lead_priority_table"), col("lead_priority_any")])
                    .alias("lead_priority"),
            ])
            .collect()?;

        for (catalogue, df) in parts {
            let priority = model.get_priority(catalogue).unwrap();

            let lf = df
                .lazy()
                .join(
                    decision.clone().lazy(),
                    keys.clone(),
                    keys.clone(),
                    JoinArgs::new(JoinType::Left),
                )
                .with_column(
                    col("lead_priority")
                        .eq(lit(priority).cast(DataType::UInt32))
                        .and(col("lead_from_table").not().or(col("is_lead_table")))
                        .fill_null(lit(false))
                        .alias("__eligible"),
                );

            // Lowest eligible pk per old catalogid.
            let min_pk = lf
                .clone()
                .filter(col("__eligible"))
                .group_by(keys.clone())
                .agg([col("pk").min().alias("__min_pk")]);

            let lf = lf
                .join(
                    min_pk,
                    keys.clone(),
                    keys.clone(),
                    JoinArgs::new(JoinType::Left),
                )
                .with_column(
                    col("__eligible")
                        .and(col("pk").eq(col("__min_pk")))
                        .fill_null(lit(false))
                        .alias("prev_was_lead"),
                )
                .drop(by_name(
                    ["__eligible", "__min_pk", "lead_priority", "lead_from_table"],
                    false,
                    false,
                ));

            write_bucket(lf, &dir.join("out").join(catalogue), bucket)?;
        }

        Ok(())
    })?;

    let mut out = BTreeMap::new();
    for catalogue in frames.keys() {
        if let Some(lf) = scan_dir(&dir.join("out").join(catalogue))? {
            out.insert(catalogue.clone(), lf);
        }
    }

    Ok(out)
}

/// Computes the number of distinct members `(catalogue, pk)` of each previous sdss_id, and
/// the lowest position of its members, in buckets of `prev_sdss_id`. Writes the result to
/// the `member_counts` directory.
fn write_member_counts(
    xmatch_root: &Path,
    frames: &BTreeMap<String, LazyFrame>,
    ctx: &Ctx,
) -> Result<()> {
    if frames.is_empty() {
        return Ok(());
    }

    let mut n_rows = 0;
    for lf in frames.values() {
        n_rows += count_rows(lf.clone())?;
    }
    let n = ctx.buckets(n_rows);

    let dir = ctx.work.join("member_counts");
    for (catalogue, lf) in frames {
        let mut lf = lf.clone();
        let healpix = if lf.collect_schema()?.contains("_healpix_29") {
            col("_healpix_29").cast(DataType::UInt64)
        } else {
            lit(Null {}).cast(DataType::UInt64)
        };

        shuffle(
            lf.select([col("pk"), col("prev_sdss_id"), healpix.alias("_healpix_29")]),
            "prev_sdss_id",
            n,
            &dir.join(catalogue),
        )?;
    }

    let out = member_counts_path(xmatch_root);
    std::fs::create_dir_all(&out)?;

    for_each_bucket(&ctx.pool, n, |bucket| {
        let mut parts = Vec::new();
        for catalogue in frames.keys() {
            if let Some(lf) = scan_bucket(&dir.join(catalogue), bucket)? {
                parts.push(
                    lf.group_by([col("pk"), col("prev_sdss_id")])
                        .agg([col("_healpix_29").min()])
                        .group_by([col("prev_sdss_id")])
                        .agg([
                            len().cast(DataType::UInt32).alias("n_members"),
                            col("_healpix_29").min(),
                        ]),
                );
            }
        }

        if parts.is_empty() {
            return Ok(());
        }

        let counts = concat(parts, UnionArgs::default())?
            .group_by([col("prev_sdss_id")])
            .agg([
                col("n_members").sum().cast(DataType::UInt32),
                col("_healpix_29").min(),
            ])
            .sort(["prev_sdss_id"], Default::default());

        sink_lazyframe_to_file(counts, &out.join(format!("bucket-{bucket}.parquet")))
    })?;

    std::fs::remove_dir_all(&dir)?;

    Ok(())
}

/// Deduplicates links on `(pk, prev_sdss_id)`, keeping the best `source_rank`, a lead flag if
/// any row had it, and `translated = false` if any row was a direct link.
fn deduplicate_links(lf: LazyFrame, has_healpix: bool) -> LazyFrame {
    let mut aggs = vec![
        col("catalogue").first(),
        col("source_rank").min(),
        col("prev_was_lead")
            .cast(DataType::UInt8)
            .max()
            .cast(DataType::Boolean),
        col("translated")
            .cast(DataType::UInt8)
            .min()
            .cast(DataType::Boolean),
    ];
    if has_healpix {
        aggs.push(col("_healpix_29").min());
    }

    lf.group_by([col("pk"), col("prev_sdss_id")]).agg(aggs)
}

/// Deduplicates and writes the links of a catalogue, in buckets of the pk.
///
/// If `positions` (`pk, _healpix_29`) is given, the position of each link is taken from it
/// and links whose pk is not in it are dropped. Otherwise the links must have a
/// `_healpix_29` column. The links are written as one file per bucket, sorted by
/// `prev_sdss_id`. They are not partitioned by sky position: the buckets are not spatial,
/// so every bucket would write a file to almost every pixel.
fn write_catalogue_links(
    xmatch_root: &Path,
    catalogue: &str,
    lf: LazyFrame,
    positions: Option<LazyFrame>,
    pk_dtype: &DataType,
    ctx: &Ctx,
) -> Result<u64> {
    let mut lf = lf.with_column(col("pk").strict_cast(pk_dtype.clone()));
    let has_healpix = positions.is_none();

    let mut columns = vec![
        col("pk"),
        col("prev_sdss_id"),
        col("catalogue"),
        col("source_rank"),
        col("prev_was_lead"),
        col("translated"),
    ];
    if has_healpix {
        columns.push(col("_healpix_29"));
    }
    lf = lf.select(columns);

    let mut n_rows = count_rows(lf.clone())?;
    if let Some(positions) = &positions {
        n_rows = n_rows.max(count_rows(positions.clone())?);
    }
    let n = ctx.buckets(n_rows);

    let dir = ctx.work.join("dedup").join(catalogue);
    shuffle(lf, "pk", n, &dir.join("links"))?;
    if let Some(positions) = positions {
        shuffle(
            positions.with_column(col("pk").strict_cast(pk_dtype.clone())),
            "pk",
            n,
            &dir.join("positions"),
        )?;
    }

    let path = links_dataset_path(xmatch_root, catalogue);
    std::fs::create_dir_all(&path)?;

    let counts = for_each_bucket(&ctx.pool, n, |bucket| {
        let Some(lf) = scan_bucket(&dir.join("links"), bucket)? else {
            return Ok(0_u64);
        };

        let lf = deduplicate_links(lf, has_healpix);
        let lf = if has_healpix {
            lf
        } else {
            let Some(positions) = scan_bucket(&dir.join("positions"), bucket)? else {
                return Ok(0);
            };
            lf.join(
                positions,
                [col("pk")],
                [col("pk")],
                JoinArgs::new(JoinType::Inner),
            )
        };

        let mut columns = vec![col("catalogue").cast(DataType::String), col("pk")];
        columns.extend([
            col("prev_sdss_id").cast(DataType::UInt64),
            col("prev_was_lead"),
            col("source_rank").cast(DataType::UInt8),
            col("translated"),
            col("_healpix_29").cast(DataType::UInt64),
        ]);

        let df = lf
            .select(columns)
            .sort(["prev_sdss_id"], Default::default())
            .collect()?;
        let height = df.height() as u64;

        if height > 0 {
            sink_lazyframe_to_file(df.lazy(), &path.join(format!("bucket-{bucket}.parquet")))?;
        }

        Ok(height)
    })?;

    std::fs::remove_dir_all(&dir)?;

    Ok(counts.into_iter().sum())
}

/// Builds the links for an xmatch product from its `phase_4` configuration.
///
/// Every step that groups or joins whole datasets runs in hash buckets on disk (see
/// `bucketed`), so memory stays bounded for all-sky products. Returns `false` if the
/// configuration does not define a source of links.
pub(crate) fn build_links(
    xmatch_path: &Path,
    model: &XMatchModel,
    overwrite: bool,
    n_workers: Option<usize>,
) -> Result<bool> {
    let xmatch_root = get_xmatch_path_root(xmatch_path.to_path_buf())?;

    let config = model.phase_4.clone().unwrap_or_default();
    config.validate(model)?;

    let n_workers = config.resolve_n_workers(n_workers);

    if !config.has_links_source() {
        log::info!(
            "No bootstrap, previous product or explicit links configured. No links will be built."
        );
        return Ok(false);
    }

    let root = links_root(&xmatch_root);
    if root.exists() {
        if overwrite {
            std::fs::remove_dir_all(&root)?;
        } else if !is_directory_empty(&root) {
            bail!(
                "Links already exist in {}. Use overwrite to rebuild them.",
                root.display()
            );
        }
    }
    std::fs::create_dir_all(&root)?;

    let ctx = Ctx {
        work: root.join("_work"),
        rows_per_bucket: config.rows_per_bucket,
        pool: create_pool(n_workers)?,
    };

    let explicit = if config.explicit_links.is_empty() {
        BTreeMap::new()
    } else {
        let start = Instant::now();
        let explicit = build_all_explicit_links(&xmatch_root, &config.explicit_links, model, &ctx)?;
        log_elapsed("Building explicit links", start);
        explicit
    };

    if let Some(previous_product) = &config.previous_product {
        log::info!(
            "Building links from previous product {}.",
            previous_product.display()
        );

        let raw = raw_links_from_previous_product(previous_product)?;
        let start = Instant::now();
        write_member_counts(&xmatch_root, &member_count_frames(&raw, &explicit)?, &ctx)?;
        log_elapsed("Writing member counts", start);

        let start = Instant::now();
        let frames = apply_pk_translations(raw, &config.pk_translations, model, &ctx)?;
        log_elapsed("Applying pk translations", start);

        let frames = merge_explicit_links(frames, &explicit, model, true)?;

        for (catalogue, lf) in frames {
            if model.get_catalogue(&catalogue).is_none() {
                continue;
            }
            let (_, pk_dtype) = run_catalogue_pk(model, &catalogue)?;
            let start = Instant::now();
            let n = write_catalogue_links(&xmatch_root, &catalogue, lf, None, &pk_dtype, &ctx)?;
            log::info!(
                "Wrote {} links for catalogue {} in {:.1} s.",
                n.to_formatted_string(&Locale::en),
                catalogue,
                start.elapsed().as_secs_f64()
            );
        }
    } else if let Some(bootstrap) = &config.bootstrap {
        log::info!(
            "Building bootstrap links from {}.",
            bootstrap.sdss_id_to_catalog.display()
        );

        let (raw, view) = raw_links_from_bootstrap(bootstrap, model, &config.pk_translations)?;
        let start = Instant::now();
        write_member_counts(&xmatch_root, &member_count_frames(&raw, &explicit)?, &ctx)?;
        log_elapsed("Writing member counts", start);

        let start = Instant::now();
        let frames = apply_pk_translations(raw, &config.pk_translations, model, &ctx)?;
        log_elapsed("Applying pk translations", start);

        // Keep only the catalogues in the run.
        let frames: BTreeMap<String, LazyFrame> = frames
            .into_iter()
            .filter(|(catalogue, _)| model.get_catalogue(catalogue).is_some())
            .collect();

        let start = Instant::now();
        let frames = set_bootstrap_lead(frames, model, &ctx)?;
        log_elapsed("Setting the bootstrap lead", start);

        // Explicit links bypass the lead selection; they are always leads.
        let frames = merge_explicit_links(frames, &explicit, model, false)?;

        for (catalogue, lf) in frames {
            let (pk_col, pk_dtype) = run_catalogue_pk(model, &catalogue)?;
            let start = Instant::now();

            // The position of each row comes from the HATS input. Rows whose pk is not in
            // the input are dropped.
            let cat_model = model.get_catalogue(&catalogue).unwrap();
            let positions = Dataset::new(cat_model.hats_path.clone(), true)
                .get_frame()?
                .select([col(&pk_col).alias("pk"), col("_healpix_29")]);

            let n = write_catalogue_links(
                &xmatch_root,
                &catalogue,
                lf,
                Some(positions),
                &pk_dtype,
                &ctx,
            )?;
            log::info!(
                "Wrote {} links for catalogue {} in {:.1} s.",
                n.to_formatted_string(&Locale::en),
                catalogue,
                start.elapsed().as_secs_f64()
            );
        }

        let start = Instant::now();
        report_unlinkable(&xmatch_root, model, view, &ctx)?;
        log_elapsed("Reporting unlinkable sdss_ids", start);
    } else {
        log::info!("Building links from the explicit links only.");

        let start = Instant::now();
        write_member_counts(&xmatch_root, &explicit, &ctx)?;
        log_elapsed("Writing member counts", start);

        for (catalogue, lf) in explicit {
            let (_, pk_dtype) = run_catalogue_pk(model, &catalogue)?;
            let n = write_catalogue_links(&xmatch_root, &catalogue, lf, None, &pk_dtype, &ctx)?;
            log::info!(
                "Wrote {} links for catalogue {}.",
                n.to_formatted_string(&Locale::en),
                catalogue
            );
        }
    }

    if ctx.work.exists() {
        std::fs::remove_dir_all(&ctx.work)?;
    }

    Ok(true)
}

/// Logs the number of sdss_ids per version that cannot be linked to any catalogue row, in
/// buckets of the sdss_id.
fn report_unlinkable(
    xmatch_root: &Path,
    model: &XMatchModel,
    view: LazyFrame,
    ctx: &Ctx,
) -> Result<()> {
    let view = view.select([col("version_id"), col("sdss_id")]);
    let n = ctx.buckets(count_rows(view.clone())?);

    let dir = ctx.work.join("unlinkable");
    shuffle(view, "sdss_id", n, &dir.join("view"))?;
    for cat in &model.catalogues {
        if let Some(links) = scan_links(xmatch_root, &cat.name)? {
            shuffle(
                links.select([col("prev_sdss_id").alias("sdss_id")]),
                "sdss_id",
                n,
                &dir.join("linked"),
            )?;
        }
    }

    let reports = for_each_bucket(&ctx.pool, n, |bucket| {
        let Some(view) = scan_bucket(&dir.join("view"), bucket)? else {
            return Ok(None);
        };
        let ids = view.unique(None, UniqueKeepStrategy::Any);
        let ids = anti_join_bucket(ids, &dir.join("linked"), bucket, "sdss_id")?;
        Ok(Some(
            ids.group_by([col("version_id")])
                .agg([len().cast(DataType::UInt64).alias("n")]),
        ))
    })?;

    let reports: Vec<LazyFrame> = reports.into_iter().flatten().collect();
    if reports.is_empty() {
        return Ok(());
    }

    let report = concat(reports, UnionArgs::default())?
        .group_by([col("version_id")])
        .agg([col("n").sum()])
        .sort(["version_id"], Default::default())
        .collect()?;

    let versions = report.column("version_id")?.i64()?;
    let counts = report.column("n")?.u64()?;
    for (version, n) in versions.iter().zip(counts.iter()) {
        if let (Some(version), Some(n)) = (version, n)
            && n > 0
        {
            log::warn!(
                "Bootstrap: {} sdss_ids from version_id={} cannot be linked to any \
                     catalogue in the run.",
                n.to_formatted_string(&Locale::en),
                version
            );
        }
    }

    Ok(())
}

/*
 *  @Author: José Sánchez-Gallego (gallegoj@uw.edu)
 *  @Date: 2026-12-01
 *  @Filename: invariants.rs
 *  @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)
 */

//! Invariants of a product after phase 4.
//!
//! The checks that need a join or a group-by over a whole dataset are run in hash buckets
//! (see `bucketed`) so that memory stays bounded for all-sky products. The others are
//! streaming filters.

use std::path::PathBuf;

use anyhow::{Result, bail};
use polars::prelude::*;

use crate::polars_expressions::{lit_u64, run_id_expr, sdss_id_expr};
use crate::tools::{IsEmpty, create_pool};
use crate::xmatch::models::XMatchModel;
use crate::xmatch::tools::{
    ID_CELL_ORDER, ID_INDEX_BITS, MINTED_HEALPIX_FLAG, get_xmatch_path_root,
};

use super::bucketed::{anti_join_bucket, for_each_bucket, n_buckets, scan_bucket, shuffle};
use super::{
    catalog_to_path, ensure_explicit_honoured, explicit_link_targets, pending_expr, scan_catalog,
    scan_dir, scan_lineage, scan_member_counts, state_dir,
};

fn ensure_empty(lf: LazyFrame, message: &str) -> Result<()> {
    if !lf.is_empty() {
        bail!("Phase 4 invariant failed: {message}");
    }
    Ok(())
}

/// Fails if any bucket check returns `true`.
fn ensure_buckets(results: Vec<bool>, message: &str) -> Result<()> {
    if results.into_iter().any(|failed| failed) {
        bail!("Phase 4 invariant failed: {message}");
    }
    Ok(())
}

fn has_rows(lf: LazyFrame) -> Result<bool> {
    Ok(!lf.is_empty())
}

/// Checks the invariants of a product after phase 4.
///
/// `n_workers` overrides `phase_4.n_workers`; if neither is set, one worker per CPU is used.
pub fn check_invariants(
    xmatch_path: PathBuf,
    model: &XMatchModel,
    n_workers: Option<usize>,
) -> Result<()> {
    let root = get_xmatch_path_root(xmatch_path)?;
    let run_id = model.run_id as u64;
    let config = model.phase_4.clone().unwrap_or_default();
    let pool = create_pool(config.resolve_n_workers(n_workers))?;

    let catalog = scan_catalog(&root)?.select([col("catalogid")]);

    // 2, 3. Every catalogid has the product run_id (so none is provisional).
    let wrong_run_id = run_id_expr(col("catalogid")).neq(lit_u64(run_id));

    // 5. Inherited sdss_ids are below 2^52; minted ones have a valid cell.
    let sdss_id = sdss_id_expr(col("catalogid"));
    let max_cell = 12 * 4_u64.pow(ID_CELL_ORDER as u32);
    let invalid_cell = sdss_id.clone().gt_eq(lit_u64(MINTED_HEALPIX_FLAG)).and(
        ((sdss_id - lit_u64(MINTED_HEALPIX_FLAG)) / lit_u64(1_u64 << ID_INDEX_BITS))
            .gt_eq(lit_u64(max_cell)),
    );

    // Both checks and the row count share one scan of catalog.
    log::debug!("Phase 4 - Invariants: run_id and minted cells of the catalogids.");
    let stats = catalog
        .clone()
        .select([
            len().cast(DataType::UInt64).alias("n_rows"),
            wrong_run_id
                .clone()
                .sum()
                .cast(DataType::UInt64)
                .alias("wrong_run_id"),
            invalid_cell
                .sum()
                .cast(DataType::UInt64)
                .alias("invalid_cell"),
        ])
        .collect_with_engine(Engine::Streaming)?
        .unwrap_single();
    let stat = |name: &str| -> Result<u64> { Ok(stats.column(name)?.u64()?.get(0).unwrap_or(0)) };
    if stat("wrong_run_id")? > 0 {
        bail!(
            "Phase 4 invariant failed: catalog has catalogids with a run_id different from the \
             product run_id."
        );
    }
    if stat("invalid_cell")? > 0 {
        bail!("Phase 4 invariant failed: minted sdss_id with an invalid cell.");
    }
    let n_rows = stat("n_rows")?;

    let mut catalog_tos = Vec::new();
    for cat in &model.catalogues {
        if let Some(catalog_to) = scan_dir(&catalog_to_path(&root, &cat.name))? {
            let catalog_to = catalog_to.select([col("catalogid")]);
            ensure_empty(
                catalog_to.clone().filter(wrong_run_id.clone()),
                &format!(
                    "catalog_to_{} has catalogids from another run_id.",
                    cat.name
                ),
            )?;
            catalog_tos.push((cat.name.clone(), catalog_to));
        }
    }

    let sdss_ids = catalog
        .clone()
        .select([sdss_id_expr(col("catalogid")).alias("sdss_id")]);

    // The rest of the checks are run in buckets.
    let work = state_dir(&root).join("invariants");
    if work.exists() {
        std::fs::remove_dir_all(&work)?;
    }

    let n = n_buckets(n_rows, config.rows_per_bucket);

    let catalog_t = work.join("catalog_t");
    let catalog_s = work.join("catalog_s");
    shuffle(catalog.clone(), "catalogid", n, &catalog_t)?;
    shuffle(sdss_ids, "sdss_id", n, &catalog_s)?;

    log::debug!("Phase 4 - Invariants: unique catalogids.");
    // 1. Unique catalogids (and so unique sdss_ids, since they share a run_id).
    let duplicates = for_each_bucket(&pool, n, |bucket| {
        let Some(lf) = scan_bucket(&catalog_t, bucket)? else {
            return Ok(false);
        };
        has_rows(
            lf.group_by([col("catalogid")])
                .agg([len().alias("n")])
                .filter(col("n").gt(lit(1))),
        )
    })?;
    ensure_buckets(duplicates, "duplicate catalogids in catalog.")?;

    // 4. Every catalog_to catalogid exists in catalog.
    for (name, catalog_to) in catalog_tos {
        log::debug!("Phase 4 - Invariants: catalog_to_{name} catalogids in catalog.");
        let catalog_to_t = work.join(format!("catalog_to_{name}"));
        shuffle(catalog_to, "catalogid", n, &catalog_to_t)?;

        let missing = for_each_bucket(&pool, n, |bucket| {
            let Some(lf) = scan_bucket(&catalog_to_t, bucket)? else {
                return Ok(false);
            };
            has_rows(anti_join_bucket(lf, &catalog_t, bucket, "catalogid")?)
        })?;
        ensure_buckets(
            missing,
            &format!("catalog_to_{name} has catalogids not in catalog."),
        )?;
    }

    if let Some(lineage) = scan_lineage(&root)? {
        let retired = lineage
            .filter(col("status").is_in(
                lit(Series::new("s".into(), ["blended", "vanished"])).implode(false),
                false,
            ))
            .select([col("sdss_id")]);

        log::debug!("Phase 4 - Invariants: retired sdss_ids.");
        let retired_s = work.join("retired_s");
        shuffle(retired, "sdss_id", n, &retired_s)?;

        // 7. No retired sdss_id appears in a catalogid, and none is retired twice.
        let failed = for_each_bucket(&pool, n, |bucket| {
            let Some(retired) = scan_bucket(&retired_s, bucket)? else {
                return Ok(false);
            };

            let duplicated = has_rows(
                retired
                    .clone()
                    .group_by([col("sdss_id")])
                    .agg([len().alias("n")])
                    .filter(col("n").gt(lit(1))),
            )?;

            let used = match scan_bucket(&catalog_s, bucket)? {
                Some(used) => has_rows(retired.join(
                    used,
                    [col("sdss_id")],
                    [col("sdss_id")],
                    JoinArgs::new(JoinType::Semi),
                ))?,
                None => false,
            };

            Ok(duplicated || used)
        })?;
        ensure_buckets(
            failed,
            "a retired sdss_id is used by a catalogid or retired more than once.",
        )?;

        // 6. Each previous sdss_id from a previous xmatch-rs product is carried or retired.
        // The member counts have one row per previous sdss_id, so they are much smaller than
        // the links (one row per member, in many files). Bootstrapped sdss_ids are not
        // checked: they need not be linkable to a catalogue of the run.
        let member_counts = match &config.previous_product {
            Some(_) => scan_member_counts(&root)?,
            None => None,
        };
        if let Some(member_counts) = member_counts {
            log::debug!("Phase 4 - Invariants: previous sdss_ids carried or retired.");
            let previous_s = work.join("previous_s");
            shuffle(
                member_counts.select([col("prev_sdss_id").alias("sdss_id")]),
                "sdss_id",
                n,
                &previous_s,
            )?;

            let missing = for_each_bucket(&pool, n, |bucket| {
                let Some(previous) = scan_bucket(&previous_s, bucket)? else {
                    return Ok(false);
                };
                let lf = anti_join_bucket(previous, &catalog_s, bucket, "sdss_id")?;
                has_rows(anti_join_bucket(lf, &retired_s, bucket, "sdss_id")?)
            })?;
            ensure_buckets(
                missing,
                "a previous sdss_id is neither carried nor retired.",
            )?;
        }
    }

    // 7. Every row with an explicit link has its explicit sdss_id.
    for cat in &model.catalogues {
        let Some(targets) = explicit_link_targets(&root, model, &cat.name, pending_expr().not())?
        else {
            continue;
        };
        log::debug!("Phase 4 - Invariants: explicit sdss_ids of {}.", cat.name);
        let df = targets
            .lazy()
            .select([
                col("pk"),
                col("prev_sdss_id"),
                sdss_id_expr(col("catalogid")).alias("sdss_id"),
            ])
            .collect()?;
        if let Err(err) = ensure_explicit_honoured(df, &cat.name) {
            bail!("Phase 4 invariant failed: {err}");
        }
    }

    std::fs::remove_dir_all(&work)?;

    Ok(())
}

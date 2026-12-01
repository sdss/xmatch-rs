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
use crate::tools::{IsEmpty, create_pool, lf_row_count};
use crate::xmatch::models::XMatchModel;
use crate::xmatch::tools::{
    ID_CELL_ORDER, ID_INDEX_BITS, MINTED_HEALPIX_FLAG, get_xmatch_path_root,
};

use super::bucketed::{anti_join_bucket, for_each_bucket, n_buckets, scan_bucket, shuffle};
use super::links::scan_links;
use super::{catalog_to_path, scan_catalog, scan_dir, scan_lineage, state_dir};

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
pub fn check_invariants(xmatch_path: PathBuf, model: &XMatchModel) -> Result<()> {
    let root = get_xmatch_path_root(xmatch_path)?;
    let run_id = model.run_id as u64;
    let config = model.phase_4.clone().unwrap_or_default();
    let pool = create_pool(None)?;

    let catalog = scan_catalog(&root)?.select([col("catalogid")]);

    // 2, 3. Every catalogid has the product run_id (so none is provisional).
    let wrong_run_id = run_id_expr(col("catalogid")).neq(lit_u64(run_id));
    ensure_empty(
        catalog.clone().filter(wrong_run_id.clone()),
        "catalog has catalogids with a run_id different from the product run_id.",
    )?;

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

    // 5. Inherited sdss_ids are below 2^52; minted ones have a valid cell.
    let sdss_ids = catalog
        .clone()
        .select([sdss_id_expr(col("catalogid")).alias("sdss_id")]);
    let max_cell = 12 * 4_u64.pow(ID_CELL_ORDER as u32);
    ensure_empty(
        sdss_ids.clone().filter(
            col("sdss_id").gt_eq(lit_u64(MINTED_HEALPIX_FLAG)).and(
                ((col("sdss_id") - lit_u64(MINTED_HEALPIX_FLAG)) / lit_u64(1_u64 << ID_INDEX_BITS))
                    .gt_eq(lit_u64(max_cell)),
            ),
        ),
        "minted sdss_id with an invalid cell.",
    )?;

    // The rest of the checks are run in buckets.
    let work = state_dir(&root).join("invariants");
    if work.exists() {
        std::fs::remove_dir_all(&work)?;
    }

    let n = n_buckets(lf_row_count(&catalog)? as u64, config.rows_per_bucket);

    let catalog_t = work.join("catalog_t");
    let catalog_s = work.join("catalog_s");
    shuffle(catalog.clone(), "catalogid", n, &catalog_t)?;
    shuffle(sdss_ids, "sdss_id", n, &catalog_s)?;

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
        let rank_0_s = work.join("rank_0_s");
        for cat in &model.catalogues {
            if let Some(links) = scan_links(&root, &cat.name)? {
                shuffle(
                    links
                        .filter(col("source_rank").eq(lit(0_u8)))
                        .select([col("prev_sdss_id").alias("sdss_id")]),
                    "sdss_id",
                    n,
                    &rank_0_s,
                )?;
            }
        }

        let missing = for_each_bucket(&pool, n, |bucket| {
            let Some(rank_0) = scan_bucket(&rank_0_s, bucket)? else {
                return Ok(false);
            };
            let lf = anti_join_bucket(rank_0, &catalog_s, bucket, "sdss_id")?;
            has_rows(anti_join_bucket(lf, &retired_s, bucket, "sdss_id")?)
        })?;
        ensure_buckets(
            missing,
            "a previous sdss_id is neither carried nor retired.",
        )?;
    }

    std::fs::remove_dir_all(&work)?;

    Ok(())
}

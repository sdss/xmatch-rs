/*
 *  @Author: José Sánchez-Gallego (gallegoj@uw.edu)
 *  @Date: 2026-12-01
 *  @Filename: bucketed.rs
 *  @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)
 */

//! Memory-bounded implementation of phase 4, steps 1-4 (candidates, scoring and resolution).
//!
//! The candidate pairs of an all-sky product do not fit in memory, and the resolution is not
//! spatially local in general (a previous sdss_id and the targets that hold its members can
//! be in different partitions). Instead of partitioning by sky position, every step shuffles
//! its input to disk in hash buckets of the key it groups by, and then processes one bucket at
//! a time:
//!
//! - Candidates are built by joining `catalog_to_<name>` and the links in buckets of the
//!   primary key.
//! - Pairs are scored, and step 4.1 (best target per sdss_id) is run, in buckets of
//!   `prev_sdss_id`.
//! - Step 4.2 (best sdss_id per target) is run in buckets of `catalogid`.
//! - Each resolution round shuffles the remaining pairs between the two.
//!
//! The result is identical to `resolve::resolve()`, which keeps everything in memory and is
//! used as the reference implementation in the tests.

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Result, bail};
use num_format::{Locale, ToFormattedString};
use polars::prelude::*;
use rayon::ThreadPool;

use crate::polars_expressions::lit_u64;
use crate::tools::{lf_row_count, sink_lf_to_partitioned_parquet};
use crate::xmatch::models::{Phase4Config, XMatchModel};
use crate::xmatch::tools::{add_healpix_xmatch_column, sink_lazyframe_to_file};

use super::bounded::for_each_bounded;
use super::links::scan_links;
use super::relabel::pixel_dir;
use super::resolve::{MAX_RESOLVE_ROUNDS, anti_join, flag_best, score_pairs};
use super::{
    catalog_to_path, lineage_frame, log_elapsed, members_lost, pending_expr, scan_dir,
    scan_member_counts, scan_taken, scan_targets, warn_vanished,
};

/// Name of the column with the bucket of a row.
const BUCKET_COLUMN: &str = "__bucket";

/// Returns the number of buckets for a number of rows.
pub(crate) fn n_buckets(n_rows: u64, rows_per_bucket: u64) -> u64 {
    n_rows.div_ceil(rows_per_bucket.max(1)).max(1)
}

/// Expression with the bucket of a key column. The hash seeds are fixed so that the same
/// value always goes to the same bucket, whatever frame it is in.
fn bucket_expr(key: &str, n: u64) -> Expr {
    (col(key).hash(0x005d_551d, 0x6e7, 0x1d5, 0x4) % lit_u64(n)).alias(BUCKET_COLUMN)
}

/// Returns the directory of a bucket.
fn bucket_dir(dir: &Path, bucket: u64) -> PathBuf {
    pixel_dir(dir, 0, bucket)
}

/// Writes a frame to the buckets of `dir` by the hash of `key`. Several frames can be
/// shuffled into the same directory; each writes its own files.
pub(super) fn shuffle(lf: LazyFrame, key: &str, n: u64, dir: &Path) -> Result<()> {
    if n == 1 {
        return write_bucket(lf, dir, 0);
    }

    sink_lf_to_partitioned_parquet(
        lf.with_column(bucket_expr(key, n)),
        dir.join("Norder=0"),
        vec![BUCKET_COLUMN.into()],
        Default::default(),
    )
}

/// Writes a frame to one bucket of `dir`. Empty frames are not written.
pub(super) fn write_bucket(lf: LazyFrame, dir: &Path, bucket: u64) -> Result<()> {
    let df = lf.collect()?;
    if df.height() == 0 {
        return Ok(());
    }

    let path = bucket_dir(dir, bucket);
    std::fs::create_dir_all(&path)?;
    let uuid = uuid::Uuid::new_v4().simple().to_string();
    sink_lazyframe_to_file(df.lazy(), &path.join(format!("{uuid}.parquet")))
}

/// Scans one bucket of a directory, if it has any file.
pub(super) fn scan_bucket(dir: &Path, bucket: u64) -> Result<Option<LazyFrame>> {
    scan_dir(&bucket_dir(dir, bucket))
}

/// Runs a function for each bucket in parallel, with as many threads as `pool`, and returns
/// the results in bucket order.
///
/// The buckets run on plain threads rather than on the pool itself: each bucket runs Polars
/// queries, and a rayon worker waiting for the Polars pool would start other buckets on top
/// of its stack (see `bounded`).
pub(super) fn for_each_bucket<T, F>(pool: &ThreadPool, n: u64, f: F) -> Result<Vec<T>>
where
    T: Send,
    F: Fn(u64) -> Result<T> + Sync + Send,
{
    let buckets = (0..n).map(|bucket| (bucket, 0)).collect();
    let mut results = for_each_bounded(pool.current_num_threads(), buckets, u64::MAX, |bucket| {
        f(*bucket).map(|value| (*bucket, value))
    })?;

    results.sort_by_key(|(bucket, _)| *bucket);
    Ok(results.into_iter().map(|(_, value)| value).collect())
}

/// Anti-joins a frame with the bucket of another directory, if it has one.
pub(super) fn anti_join_bucket(
    lf: LazyFrame,
    dir: &Path,
    bucket: u64,
    on: &str,
) -> Result<LazyFrame> {
    Ok(match scan_bucket(dir, bucket)? {
        Some(other) => anti_join(lf, other, on),
        None => lf,
    })
}

/// Directories with the results of the bucketed resolution.
pub(crate) struct BucketedResolution {
    /// Assigned pairs `catalogid, prev_sdss_id, n`, in buckets of `catalogid`.
    pub assigned_t: PathBuf,
    /// Assigned pairs `catalogid, prev_sdss_id, n`, in buckets of `prev_sdss_id`.
    pub assigned_s: PathBuf,
    /// Winner of each `prev_sdss_id` in the first round, `prev_sdss_id, survivor_catalogid`,
    /// in buckets of `prev_sdss_id`.
    pub winners_s: PathBuf,
}

/// Resolves the scored pairs in `pairs_s` (in `n` buckets of `prev_sdss_id`), writing the
/// intermediate and final results to `work`. Equivalent to `resolve::resolve()`.
pub(crate) fn resolve_bucketed(
    pairs_s: &Path,
    work: &Path,
    n: u64,
    pool: &ThreadPool,
) -> Result<BucketedResolution> {
    let assigned_t = work.join("assigned_t");
    let assigned_s = work.join("assigned_s");
    let winners_s = work.join("winners_s");

    let mut remaining_s = pairs_s.to_path_buf();
    let mut round = 0;

    loop {
        round += 1;
        let start = Instant::now();
        if round > MAX_RESOLVE_ROUNDS {
            bail!("Phase 4 resolution did not converge after {MAX_RESOLVE_ROUNDS} rounds.");
        }

        let round_dir = work.join(format!("round_{round}"));
        let won_t = round_dir.join("won_t");
        let remaining_t = round_dir.join("remaining_t");
        let next_s = round_dir.join("remaining_s");

        // 4.1. Each prev_sdss_id goes to its best-ranked target.
        for_each_bucket(pool, n, |bucket| {
            let Some(lf) = scan_bucket(&remaining_s, bucket)? else {
                return Ok(());
            };

            let won = flag_best(lf, "prev_sdss_id", "__win")
                .filter(col("__win"))
                .drop(by_name(["__win"], true, false))
                .collect()?;

            if round == 1 {
                write_bucket(
                    won.clone().lazy().select([
                        col("prev_sdss_id"),
                        col("catalogid").alias("survivor_catalogid"),
                    ]),
                    &winners_s,
                    bucket,
                )?;
            }

            shuffle(won.lazy(), "catalogid", n, &won_t)
        })?;

        // 4.2. Each target keeps its best-ranked won prev_sdss_id.
        for_each_bucket(pool, n, |bucket| {
            let Some(lf) = scan_bucket(&won_t, bucket)? else {
                return Ok(());
            };

            let kept = flag_best(lf, "catalogid", "__keep")
                .filter(col("__keep"))
                .select([col("catalogid"), col("prev_sdss_id"), col("n")])
                .collect()?;

            write_bucket(kept.clone().lazy(), &assigned_t, bucket)?;
            shuffle(kept.lazy(), "prev_sdss_id", n, &assigned_s)
        })?;

        // 4.3. The released prev_sdss_ids are offered to the targets that still have no ID:
        // remove the assigned prev_sdss_ids and targets from the remaining pairs.
        for_each_bucket(pool, n, |bucket| {
            let Some(lf) = scan_bucket(&remaining_s, bucket)? else {
                return Ok(());
            };
            let lf = anti_join_bucket(lf, &assigned_s, bucket, "prev_sdss_id")?;
            shuffle(lf, "catalogid", n, &remaining_t)
        })?;

        let counts = for_each_bucket(pool, n, |bucket| {
            let Some(lf) = scan_bucket(&remaining_t, bucket)? else {
                return Ok(0_usize);
            };
            let df = anti_join_bucket(lf, &assigned_t, bucket, "catalogid")?.collect()?;
            let height = df.height();
            if height > 0 {
                shuffle(df.lazy(), "prev_sdss_id", n, &next_s)?;
            }
            Ok(height)
        })?;

        let n_remaining: usize = counts.into_iter().sum();
        log::info!(
            "Phase 4 - Resolution round {round}: {} pairs remaining ({:.1} s).",
            n_remaining.to_formatted_string(&Locale::en),
            start.elapsed().as_secs_f64()
        );

        if n_remaining == 0 {
            break;
        }

        remaining_s = next_s;
    }

    Ok(BucketedResolution {
        assigned_t,
        assigned_s,
        winners_s,
    })
}

/// Counts the rows of a frame.
fn count(lf: LazyFrame) -> Result<u64> {
    Ok(lf_row_count(&lf)? as u64)
}

/// Steps 1-4: candidates, scoring and resolution, one bucket at a time. Writes the
/// assignments of the targets with candidates to `staging/assignments`, partitioned by the
/// target partition, and the lineage of the retired sdss_ids to `staging/lineage`.
pub(crate) fn stage_resolution(
    root: &Path,
    model: &XMatchModel,
    config: &Phase4Config,
    staging: &Path,
    pool: &ThreadPool,
) -> Result<()> {
    let run_id = model.run_id as u64;
    let order = model.pixelation_order;
    let rows_per_bucket = config.rows_per_bucket;
    let work = staging.join("resolution");

    // The member rows of the pending targets, per catalogue with links.
    let mut members = Vec::new();
    let mut n_members_total = 0_u64;
    for cat in &model.catalogues {
        let Some(links) = scan_links(root, &cat.name)? else {
            continue;
        };
        let Some(catalog_to) = scan_dir(&catalog_to_path(root, &cat.name))? else {
            continue;
        };

        let rows = catalog_to
            .filter(col("best").and(pending_expr()))
            .select([col("catalogid"), col(&cat.primary_key).alias("pk")]);

        let n_rows = count(rows.clone())?;
        if n_rows == 0 {
            continue;
        }

        n_members_total += n_rows;
        members.push((cat, rows, links));
    }

    let Some(targets) = scan_targets(root, model)? else {
        return Ok(());
    };

    if members.is_empty() {
        log::info!("Phase 4 - No links for the pending targets. All targets get new sdss_ids.");
        return Ok(());
    }

    let n = n_buckets(n_members_total, rows_per_bucket);
    log::info!(
        "Phase 4 - Building candidates for {} member rows in {} buckets.",
        n_members_total.to_formatted_string(&Locale::en),
        n
    );

    let start = Instant::now();

    // Step 1. Candidates, joined in buckets of the primary key and written in buckets of
    // prev_sdss_id.
    let candidates_s = work.join("candidates_s");
    for (cat, rows, links) in members {
        let priority = model.get_priority(&cat.name).unwrap();
        let links = links.select([
            col("pk"),
            col("prev_sdss_id"),
            col("prev_was_lead"),
            col("source_rank"),
            col("translated"),
        ]);

        let n_links = count(links.clone())?;
        let n_pk = n_buckets(n_links.max(count(rows.clone())?), rows_per_bucket);

        let cat_dir = work.join("by_pk").join(&cat.name);
        shuffle(links, "pk", n_pk, &cat_dir.join("links"))?;
        shuffle(rows, "pk", n_pk, &cat_dir.join("rows"))?;

        for_each_bucket(pool, n_pk, |bucket| {
            let (Some(rows), Some(links)) = (
                scan_bucket(&cat_dir.join("rows"), bucket)?,
                scan_bucket(&cat_dir.join("links"), bucket)?,
            ) else {
                return Ok(());
            };

            let candidates = rows
                .join(
                    links,
                    [col("pk")],
                    [col("pk")],
                    JoinArgs::new(JoinType::Inner),
                )
                .select([
                    col("catalogid"),
                    col("prev_sdss_id"),
                    col("prev_was_lead"),
                    col("source_rank"),
                    col("translated"),
                    lit(priority).cast(DataType::UInt32).alias("priority"),
                ]);

            shuffle(candidates, "prev_sdss_id", n, &candidates_s)
        })?;

        std::fs::remove_dir_all(&cat_dir)?;
    }

    log_elapsed("Building candidates", start);

    log::info!("Phase 4 - Scoring candidate pairs.");
    let start = Instant::now();

    // The sdss_ids that cannot be inherited, the member counts, and the targets.
    let taken_s = work.join("taken_s");
    shuffle(scan_taken(root, run_id)?, "prev_sdss_id", n, &taken_s)?;

    let member_counts = scan_member_counts(root)?;
    let counts_s = work.join("counts_s");
    if let Some(counts) = &member_counts {
        shuffle(counts.clone(), "prev_sdss_id", n, &counts_s)?;
    }

    let targets_t = work.join("targets_t");
    shuffle(targets, "catalogid", n, &targets_t)?;

    // Steps 2 and 3. Drop the taken sdss_ids and score the pairs.
    let scored_t = work.join("scored_t");
    for_each_bucket(pool, n, |bucket| {
        let Some(candidates) = scan_bucket(&candidates_s, bucket)? else {
            return Ok(());
        };
        let candidates = anti_join_bucket(candidates, &taken_s, bucket, "prev_sdss_id")?;
        let pairs = score_pairs(candidates)?;

        let pairs = match scan_bucket(&counts_s, bucket)? {
            Some(counts) => pairs.join(
                counts.select([col("prev_sdss_id"), col("n_members")]),
                [col("prev_sdss_id")],
                [col("prev_sdss_id")],
                JoinArgs::new(JoinType::Left),
            ),
            None => pairs.with_column(lit(Null {}).cast(DataType::UInt32).alias("n_members")),
        };

        shuffle(pairs, "catalogid", n, &scored_t)
    })?;

    // Add the target key and position.
    let pairs_t = work.join("pairs_t");
    let pairs_s = work.join("pairs_s");
    let n_pairs = for_each_bucket(pool, n, |bucket| {
        let (Some(pairs), Some(targets)) = (
            scan_bucket(&scored_t, bucket)?,
            scan_bucket(&targets_t, bucket)?,
        ) else {
            return Ok(0_usize);
        };

        let pairs = pairs
            .join(
                targets,
                [col("catalogid")],
                [col("catalogid")],
                JoinArgs::new(JoinType::Inner),
            )
            .collect()?;

        let height = pairs.height();
        write_bucket(pairs.clone().lazy(), &pairs_t, bucket)?;
        shuffle(pairs.lazy(), "prev_sdss_id", n, &pairs_s)?;

        Ok(height)
    })?
    .into_iter()
    .sum::<usize>();

    log_elapsed("Scoring", start);

    log::info!(
        "Phase 4 - Resolving {} candidate pairs.",
        n_pairs.to_formatted_string(&Locale::en)
    );

    // Step 4.
    let start = Instant::now();
    let resolution = resolve_bucketed(&pairs_s, &work.join("rounds"), n, pool)?;
    log_elapsed("Resolution", start);

    log::info!("Phase 4 - Writing assignments and lineage.");
    let start = Instant::now();

    // Assignments of the targets with candidates: carried and split pieces.
    let assignments_path = staging.join("assignments").join(format!("Norder={order}"));
    let counts = for_each_bucket(pool, n, |bucket| {
        let Some(pairs) = scan_bucket(&pairs_t, bucket)? else {
            return Ok((0, 0));
        };

        let assigned = scan_bucket(&resolution.assigned_t, bucket)?;

        let carried = match &assigned {
            Some(assigned) => assigned
                .clone()
                .join(
                    pairs.clone().select([
                        col("catalogid"),
                        col("prev_sdss_id"),
                        col("n_members"),
                        col("_healpix_29"),
                    ]),
                    [col("catalogid"), col("prev_sdss_id")],
                    [col("catalogid"), col("prev_sdss_id")],
                    JoinArgs::new(JoinType::Inner),
                )
                .select([
                    col("catalogid"),
                    col("prev_sdss_id").alias("sdss_id"),
                    lit("carried").alias("status"),
                    lit(Null {}).cast(DataType::UInt64).alias("related_sdss_id"),
                    members_lost("n").alias("n_members_lost"),
                    col("_healpix_29"),
                ])
                .collect()?,
            None => DataFrame::empty(),
        };

        let unassigned = match &assigned {
            Some(assigned) => anti_join(pairs, assigned.clone(), "catalogid"),
            None => pairs,
        };

        let split = flag_best(unassigned, "catalogid", "__best")
            .filter(col("__best"))
            .select([
                col("catalogid"),
                lit(Null {}).cast(DataType::UInt64).alias("sdss_id"),
                lit("split_new").alias("status"),
                col("prev_sdss_id").alias("related_sdss_id"),
                lit(Null {}).cast(DataType::UInt32).alias("n_members_lost"),
                col("_healpix_29"),
            ])
            .collect()?;

        let (n_carried, n_split) = (carried.height(), split.height());

        let mut parts = vec![split.lazy()];
        if n_carried > 0 {
            parts.push(carried.lazy());
        }

        let assignments = concat(
            parts,
            UnionArgs {
                to_supertypes: true,
                ..Default::default()
            },
        )?
        .with_columns([
            col("catalogid").cast(DataType::UInt64),
            col("sdss_id").cast(DataType::UInt64),
            col("related_sdss_id").cast(DataType::UInt64),
            col("n_members_lost").cast(DataType::UInt32),
        ]);

        if n_carried + n_split > 0 {
            sink_lf_to_partitioned_parquet(
                add_healpix_xmatch_column(assignments, order)?,
                &assignments_path,
                vec!["healpix_xmatch".into()],
                Default::default(),
            )?;
        }

        Ok((n_carried, n_split))
    })?;

    let n_carried: usize = counts.iter().map(|c| c.0).sum();
    let n_split: usize = counts.iter().map(|c| c.1).sum();

    // Blended sdss_ids: those that had candidates but were not assigned. They are blended
    // into the sdss_id of the target that won them in the first round.
    let blended_t = work.join("blended_t");
    for_each_bucket(pool, n, |bucket| {
        let Some(winners) = scan_bucket(&resolution.winners_s, bucket)? else {
            return Ok(());
        };
        let pairs = scan_bucket(&pairs_s, bucket)?.unwrap();

        let blended = anti_join_bucket(winners, &resolution.assigned_s, bucket, "prev_sdss_id")?
            .join(
                pairs.select([
                    col("catalogid").alias("survivor_catalogid"),
                    col("prev_sdss_id"),
                    col("n").alias("n_in_survivor"),
                    col("n_members"),
                    col("_healpix_29"),
                ]),
                [col("survivor_catalogid"), col("prev_sdss_id")],
                [col("survivor_catalogid"), col("prev_sdss_id")],
                JoinArgs::new(JoinType::Inner),
            );

        shuffle(blended, "survivor_catalogid", n, &blended_t)
    })?;

    let lineage_dir = staging.join("lineage");
    std::fs::create_dir_all(&lineage_dir)?;

    let n_blended = for_each_bucket(pool, n, |bucket| {
        let (Some(blended), Some(assigned)) = (
            scan_bucket(&blended_t, bucket)?,
            scan_bucket(&resolution.assigned_t, bucket)?,
        ) else {
            return Ok(0_usize);
        };

        let blended = blended
            .join(
                assigned.select([
                    col("catalogid").alias("survivor_catalogid"),
                    col("prev_sdss_id").alias("related_sdss_id"),
                ]),
                [col("survivor_catalogid")],
                [col("survivor_catalogid")],
                JoinArgs::new(JoinType::Inner),
            )
            .with_columns([
                col("prev_sdss_id").alias("sdss_id"),
                lit(Null {}).cast(DataType::UInt64).alias("catalogid"),
                members_lost("n_in_survivor").alias("n_members_lost"),
            ]);

        let df = lineage_frame(blended, run_id, &model.version, lit("blended")).collect()?;
        let height = df.height();
        write_lineage(df, &lineage_dir, "blended", bucket)?;
        Ok(height)
    })?
    .into_iter()
    .sum::<usize>();

    // Vanished sdss_ids: previous sdss_ids without candidates.
    let mut n_vanished = 0;
    if member_counts.is_some() {
        let vanished = for_each_bucket(pool, n, |bucket| {
            let Some(counts) = scan_bucket(&counts_s, bucket)? else {
                return Ok(DataFrame::empty());
            };

            let lf = anti_join_bucket(counts, &taken_s, bucket, "prev_sdss_id")?;
            let lf = anti_join_bucket(lf, &pairs_s, bucket, "prev_sdss_id")?;

            let df = lineage_frame(
                lf.with_columns([
                    col("prev_sdss_id").alias("sdss_id"),
                    lit(Null {}).cast(DataType::UInt64).alias("related_sdss_id"),
                    lit(Null {}).cast(DataType::UInt64).alias("catalogid"),
                    lit(Null {}).cast(DataType::UInt32).alias("n_members_lost"),
                ]),
                run_id,
                &model.version,
                lit("vanished"),
            )
            .collect()?;

            write_lineage(df.clone(), &lineage_dir, "vanished", bucket)?;
            Ok(df.select(["sdss_id"])?)
        })?;

        let vanished: Vec<DataFrame> = vanished.into_iter().filter(|df| df.height() > 0).collect();
        if !vanished.is_empty() {
            let vanished = concat(
                vanished.into_iter().map(|df| df.lazy()).collect::<Vec<_>>(),
                UnionArgs::default(),
            )?
            .select([col("sdss_id").alias("prev_sdss_id")])
            .collect()?;

            n_vanished = vanished.height();
            warn_vanished(root, model, config, &vanished)?;
        }
    }

    log::info!(
        "Phase 4 - {} targets carry a previous sdss_id, {} are split pieces, {} sdss_ids are \
         blended and {} have vanished.",
        n_carried.to_formatted_string(&Locale::en),
        n_split.to_formatted_string(&Locale::en),
        n_blended.to_formatted_string(&Locale::en),
        n_vanished.to_formatted_string(&Locale::en),
    );

    std::fs::remove_dir_all(&work)?;
    log_elapsed("Writing assignments and lineage", start);

    Ok(())
}

fn write_lineage(df: DataFrame, dir: &Path, label: &str, bucket: u64) -> Result<()> {
    if df.height() == 0 {
        return Ok(());
    }
    let uuid = uuid::Uuid::new_v4().simple().to_string();
    sink_lazyframe_to_file(
        df.lazy().sort(["sdss_id"], Default::default()),
        &dir.join(format!("{label}-{bucket}-{uuid}.parquet")),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::create_pool;
    use crate::xmatch::phase_4::resolve::resolve;

    /// Random pairs with a few targets and sdss_ids, so that there are splits, blends and
    /// several resolution rounds.
    fn random_pairs(seed: u64, n_rows: usize) -> DataFrame {
        let mut state = seed;
        let mut next = |modulo: u64| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) % modulo
        };

        let mut rows = Vec::new();
        for _ in 0..n_rows {
            let target = next(40);
            let sdss = next(30) + 1;
            rows.push((target, sdss, next(4) == 0, next(3) as u8, next(5) as u32));
        }
        rows.sort();
        rows.dedup_by_key(|r| (r.0, r.1));

        let tk: Vec<i64> = rows.iter().map(|r| r.0 as i64).collect();
        let n = rows.len();

        df!(
            "catalogid" => rows.iter().map(|r| 1000 + r.0).collect::<Vec<u64>>(),
            "prev_sdss_id" => rows.iter().map(|r| r.1).collect::<Vec<u64>>(),
            "lead" => rows.iter().map(|r| r.2).collect::<Vec<bool>>(),
            "src" => rows.iter().map(|r| r.3).collect::<Vec<u8>>(),
            "translated" => vec![false; n],
            "prio" => rows.iter().map(|r| r.4).collect::<Vec<u32>>(),
            "n" => vec![1_u32; n],
            "tk_prio" => vec![0_u32; n],
            "tk_int" => tk,
            "tk_str" => vec![None::<&str>; n],
        )
        .unwrap()
    }

    fn sorted_assigned(df: DataFrame) -> Vec<(u64, u64)> {
        let df = df
            .lazy()
            .sort(["catalogid"], Default::default())
            .collect()
            .unwrap();
        df.column("catalogid")
            .unwrap()
            .u64()
            .unwrap()
            .into_no_null_iter()
            .zip(
                df.column("prev_sdss_id")
                    .unwrap()
                    .u64()
                    .unwrap()
                    .into_no_null_iter(),
            )
            .collect()
    }

    #[test]
    fn test_resolve_bucketed_matches_resolve() {
        let pool = create_pool(Some(4)).unwrap();

        for seed in 0..5 {
            let pairs = random_pairs(seed, 120);
            let expected = resolve(pairs.clone()).unwrap();

            let tmp = std::env::temp_dir().join(format!(
                "xmatch_rs_bucketed_{}",
                uuid::Uuid::new_v4().simple()
            ));

            let n = 7;
            let pairs_s = tmp.join("pairs_s");
            shuffle(pairs.lazy(), "prev_sdss_id", n, &pairs_s).unwrap();

            let result = resolve_bucketed(&pairs_s, &tmp.join("work"), n, &pool).unwrap();

            let assigned = scan_dir(&result.assigned_t.join("Norder=0"))
                .unwrap()
                .unwrap()
                .collect()
                .unwrap();

            let expected_assigned = expected
                .assigned
                .clone()
                .lazy()
                .select([col("catalogid"), col("sdss_id").alias("prev_sdss_id")])
                .collect()
                .unwrap();

            assert_eq!(
                sorted_assigned(assigned),
                sorted_assigned(expected_assigned),
                "seed {seed}"
            );

            std::fs::remove_dir_all(&tmp).unwrap();
        }
    }
}

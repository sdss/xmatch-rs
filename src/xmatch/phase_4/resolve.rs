/*
 *  @Author: José Sánchez-Gallego (gallegoj@uw.edu)
 *  @Date: 2026-12-01
 *  @Filename: resolve.rs
 *  @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)
 */

//! Scoring and resolution of the candidate sdss_ids of each pending target (phase 4, steps
//! 3 and 4). These are pure functions on data frames so they can be tested without files.
//!
//! A target is identified by its provisional `catalogid`, which is only used as a join key.
//! Every ordering uses the target key `(tk_prio, tk_int, tk_str)`: the priority of the
//! catalogue of the lead row and the lead primary key (as an integer or, for non-integer
//! keys, as a string).

use anyhow::{Result, bail};
use polars::prelude::*;

use crate::xmatch::tools::flag_best_per_group;

/// Maximum number of resolution rounds.
pub(crate) const MAX_RESOLVE_ROUNDS: usize = 5;

/// Ranking of `(target, prev_sdss_id)` pairs, best first.
const RANK_ORDER: [(&str, bool); 9] = [
    ("lead", true),
    ("src", false),
    ("translated", false),
    ("prio", false),
    ("n", true),
    ("tk_prio", false),
    ("tk_int", false),
    ("tk_str", false),
    ("prev_sdss_id", false),
];

/// Result of the resolution.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) struct Resolution {
    /// Targets that carry a previous sdss_id: `catalogid, sdss_id, n`.
    pub assigned: DataFrame,
    /// Targets with candidates that did not get any: `catalogid, related_sdss_id`. The related
    /// sdss_id is the best-ranked candidate of the target, which went to another target.
    pub split: DataFrame,
    /// Previous sdss_ids that had candidates but were not assigned:
    /// `sdss_id, related_sdss_id, survivor_catalogid, n_in_survivor`.
    pub blended: DataFrame,
}

/// Scores the candidate links (step 3).
///
/// `candidates` has one row per link between a member of a pending target and a previous
/// sdss_id, with the columns `catalogid, prev_sdss_id, prev_was_lead, source_rank,
/// translated, priority` and the target key and position `tk_prio, tk_int, tk_str,
/// _healpix_29`. Returns one row per `(catalogid, prev_sdss_id)` with the scores `lead, src,
/// translated, prio, n` and the target key.
pub(crate) fn score_pairs(candidates: LazyFrame) -> Result<LazyFrame> {
    let mut candidates = candidates;
    let schema = candidates.collect_schema()?;

    let mut aggs = vec![
        col("prev_was_lead")
            .cast(DataType::UInt8)
            .max()
            .cast(DataType::Boolean)
            .alias("lead"),
        col("source_rank").min().alias("src"),
        col("translated")
            .cast(DataType::UInt8)
            .min()
            .cast(DataType::Boolean)
            .alias("translated"),
        col("priority").min().alias("prio"),
        len().cast(DataType::UInt32).alias("n"),
    ];

    // The target key and position are constant per target, if present.
    for column in ["tk_prio", "tk_int", "tk_str", "_healpix_29"] {
        if schema.contains(column) {
            aggs.push(col(column).first());
        }
    }

    Ok(candidates
        .group_by([col("catalogid"), col("prev_sdss_id")])
        .agg(aggs))
}

pub(crate) fn flag_best(lf: LazyFrame, group: &str, alias: &str) -> LazyFrame {
    flag_best_per_group(lf, group, &RANK_ORDER, alias)
}

pub(crate) fn anti_join(lf: LazyFrame, other: LazyFrame, on: &str) -> LazyFrame {
    lf.join(
        other.select([col(on)]),
        [col(on)],
        [col(on)],
        JoinArgs::new(JoinType::Anti),
    )
}

/// Resolves the scored pairs (step 4) in memory.
///
/// This is the reference implementation of the resolution. Phase 4 runs the equivalent,
/// memory-bounded `bucketed::resolve_bucketed()`; the tests check that both agree.
///
/// 1. Each `prev_sdss_id` goes to its best-ranked target.
/// 2. Each target keeps its best-ranked won `prev_sdss_id` and releases the others.
/// 3. Released `prev_sdss_id`s are offered to their next-best target that still has no ID,
///    until nothing changes.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn resolve(pairs: DataFrame) -> Result<Resolution> {
    let mut remaining = pairs.clone();
    let mut assigned_parts: Vec<LazyFrame> = Vec::new();
    let mut round_1_winners: Option<DataFrame> = None;

    let mut round = 0;
    while remaining.height() > 0 {
        round += 1;
        if round > MAX_RESOLVE_ROUNDS {
            bail!(
                "Phase 4 resolution did not converge after {MAX_RESOLVE_ROUNDS} rounds \
                 ({} candidate pairs left).",
                remaining.height()
            );
        }

        let won = flag_best(remaining.clone().lazy(), "prev_sdss_id", "__win")
            .filter(col("__win"))
            .drop(by_name(["__win"], true, false));

        if round == 1 {
            round_1_winners = Some(
                won.clone()
                    .select([
                        col("prev_sdss_id"),
                        col("catalogid").alias("survivor_catalogid"),
                    ])
                    .collect()?,
            );
        }

        let kept = flag_best(won, "catalogid", "__keep")
            .filter(col("__keep"))
            .select([col("catalogid"), col("prev_sdss_id"), col("n")])
            .collect()?;

        remaining = anti_join(
            anti_join(remaining.lazy(), kept.clone().lazy(), "catalogid"),
            kept.clone().lazy(),
            "prev_sdss_id",
        )
        .collect()?;

        assigned_parts.push(kept.lazy());
    }

    let assigned = if assigned_parts.is_empty() {
        DataFrame::empty_with_schema(&Schema::from_iter(vec![
            Field::new("catalogid".into(), DataType::UInt64),
            Field::new("sdss_id".into(), DataType::UInt64),
            Field::new("n".into(), DataType::UInt32),
        ]))
    } else {
        concat(assigned_parts, UnionArgs::default())?
            .select([
                col("catalogid").cast(DataType::UInt64),
                col("prev_sdss_id").cast(DataType::UInt64).alias("sdss_id"),
                col("n").cast(DataType::UInt32),
            ])
            .sort(["sdss_id"], Default::default())
            .collect()?
    };

    // Targets with candidates but no sdss_id are split pieces. Their related sdss_id is their
    // best-ranked candidate.
    let split = flag_best(
        anti_join(pairs.clone().lazy(), assigned.clone().lazy(), "catalogid"),
        "catalogid",
        "__best",
    )
    .filter(col("__best"))
    .select([
        col("catalogid").cast(DataType::UInt64),
        col("prev_sdss_id")
            .cast(DataType::UInt64)
            .alias("related_sdss_id"),
    ])
    .collect()?;

    // Previous sdss_ids with candidates that were not assigned are blended into the sdss_id
    // of the target that won them in the first round. That target always keeps an sdss_id.
    let assigned_ids = assigned
        .clone()
        .lazy()
        .select([col("sdss_id").alias("prev_sdss_id")]);

    let blended = match round_1_winners {
        None => DataFrame::empty_with_schema(&Schema::from_iter(vec![
            Field::new("sdss_id".into(), DataType::UInt64),
            Field::new("related_sdss_id".into(), DataType::UInt64),
            Field::new("survivor_catalogid".into(), DataType::UInt64),
            Field::new("n_in_survivor".into(), DataType::UInt32),
        ])),
        Some(winners) => anti_join(winners.lazy(), assigned_ids, "prev_sdss_id")
            .join(
                assigned.clone().lazy().select([
                    col("catalogid").alias("survivor_catalogid"),
                    col("sdss_id").alias("related_sdss_id"),
                ]),
                [col("survivor_catalogid")],
                [col("survivor_catalogid")],
                JoinArgs::new(JoinType::Left),
            )
            .join(
                pairs.clone().lazy().select([
                    col("catalogid").alias("survivor_catalogid"),
                    col("prev_sdss_id"),
                    col("n").alias("n_in_survivor"),
                ]),
                [col("survivor_catalogid"), col("prev_sdss_id")],
                [col("survivor_catalogid"), col("prev_sdss_id")],
                JoinArgs::new(JoinType::Left),
            )
            .select([
                col("prev_sdss_id").cast(DataType::UInt64).alias("sdss_id"),
                col("related_sdss_id").cast(DataType::UInt64),
                col("survivor_catalogid").cast(DataType::UInt64),
                col("n_in_survivor").cast(DataType::UInt32),
            ])
            .sort(["sdss_id"], Default::default())
            .collect()?,
    };

    Ok(Resolution {
        assigned,
        split,
        blended,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A candidate link: (target, prev_sdss_id, prev_was_lead, source_rank, priority).
    /// The target is identified by an integer used for both the catalogid and the target key.
    type Link = (u64, u64, bool, u8, u32);

    fn candidates(links: &[Link]) -> LazyFrame {
        let catalogid: Vec<u64> = links.iter().map(|l| 1000 + l.0).collect();
        let sdss: Vec<u64> = links.iter().map(|l| l.1).collect();
        let lead: Vec<bool> = links.iter().map(|l| l.2).collect();
        let src: Vec<u8> = links.iter().map(|l| l.3).collect();
        let prio: Vec<u32> = links.iter().map(|l| l.4).collect();
        let tk: Vec<i64> = links.iter().map(|l| l.0 as i64).collect();
        let n = links.len();

        df!(
            "catalogid" => catalogid,
            "prev_sdss_id" => sdss,
            "prev_was_lead" => lead,
            "source_rank" => src,
            "translated" => vec![false; n],
            "priority" => prio,
            "tk_prio" => vec![0_u32; n],
            "tk_int" => tk,
            "tk_str" => vec![None::<&str>; n],
            "_healpix_29" => vec![0_u64; n],
        )
        .unwrap()
        .lazy()
    }

    fn run(links: &[Link]) -> Resolution {
        let pairs = score_pairs(candidates(links)).unwrap().collect().unwrap();
        resolve(pairs).unwrap()
    }

    fn assigned(res: &Resolution) -> Vec<(u64, u64)> {
        let df = res
            .assigned
            .clone()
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
                df.column("sdss_id")
                    .unwrap()
                    .u64()
                    .unwrap()
                    .into_no_null_iter(),
            )
            .map(|(cid, sid)| (cid - 1000, sid))
            .collect()
    }

    fn split(res: &Resolution) -> Vec<(u64, u64)> {
        let df = res
            .split
            .clone()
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
                df.column("related_sdss_id")
                    .unwrap()
                    .u64()
                    .unwrap()
                    .into_no_null_iter(),
            )
            .map(|(cid, sid)| (cid - 1000, sid))
            .collect()
    }

    fn blended(res: &Resolution) -> Vec<(u64, u64)> {
        let df = &res.blended;
        df.column("sdss_id")
            .unwrap()
            .u64()
            .unwrap()
            .into_no_null_iter()
            .zip(
                df.column("related_sdss_id")
                    .unwrap()
                    .u64()
                    .unwrap()
                    .into_no_null_iter(),
            )
            .collect()
    }

    #[test]
    fn test_partial_disappearance() {
        // S = {a*, b}; T = {b}; a gone.
        let res = run(&[(1, 10, false, 0, 1)]);
        assert_eq!(assigned(&res), vec![(1, 10)]);
        assert!(split(&res).is_empty());
        assert!(blended(&res).is_empty());
    }

    #[test]
    fn test_split() {
        // S = {a*, b}; T1 = {a, c}, T2 = {b}. T1 holds the lead.
        let res = run(&[(1, 10, true, 0, 1), (2, 10, false, 0, 0)]);
        assert_eq!(assigned(&res), vec![(1, 10)]);
        assert_eq!(split(&res), vec![(2, 10)]);
    }

    #[test]
    fn test_three_way_split() {
        let res = run(&[
            (1, 10, false, 0, 0),
            (2, 10, true, 0, 2),
            (3, 10, false, 0, 1),
        ]);
        assert_eq!(assigned(&res), vec![(2, 10)]);
        assert_eq!(split(&res), vec![(1, 10), (3, 10)]);
    }

    #[test]
    fn test_blend() {
        // S1 = {a*}, S2 = {b*}; a has higher priority. T = {a, b}.
        let res = run(&[(1, 10, true, 0, 0), (1, 20, true, 0, 1)]);
        assert_eq!(assigned(&res), vec![(1, 10)]);
        assert_eq!(blended(&res), vec![(20, 10)]);
    }

    #[test]
    fn test_partial_blend() {
        // S1 = {a*}, S2 = {b*, c}; T = {a, b}, T2 = {c}.
        let res = run(&[
            (1, 10, true, 0, 0),
            (1, 20, true, 0, 1),
            (2, 20, false, 0, 2),
        ]);
        assert_eq!(assigned(&res), vec![(1, 10), (2, 20)]);
        assert!(blended(&res).is_empty());
        assert!(split(&res).is_empty());
    }

    #[test]
    fn test_source_rank_beats_priority() {
        // Two sdss_ids for the same target, neither from a lead row. The one from a better
        // source wins even if its member has a lower priority.
        let res = run(&[(1, 10, false, 2, 0), (1, 20, false, 1, 5)]);
        assert_eq!(assigned(&res), vec![(1, 20)]);
        assert_eq!(blended(&res), vec![(10, 20)]);
    }

    #[test]
    fn test_tie_lowest_sdss_id() {
        // A catalogid with n_associated > 1: both sdss_ids tie on every key.
        let res = run(&[(1, 30, true, 1, 0), (1, 20, true, 1, 0)]);
        assert_eq!(assigned(&res), vec![(1, 20)]);
        assert_eq!(blended(&res), vec![(30, 20)]);
    }

    #[test]
    fn test_shuffle_invariance() {
        let links = vec![
            (1, 10, true, 0, 0),
            (1, 20, true, 0, 1),
            (2, 20, false, 0, 2),
            (3, 10, false, 0, 1),
            (4, 30, false, 1, 0),
            (5, 30, false, 1, 0),
            (5, 40, false, 2, 0),
            (6, 40, false, 2, 0),
        ];

        let expected = run(&links);
        let mut shuffled = links.clone();
        shuffled.reverse();
        shuffled.rotate_left(3);
        let result = run(&shuffled);

        assert_eq!(assigned(&expected), assigned(&result));
        assert_eq!(split(&expected), split(&result));
        assert_eq!(blended(&expected), blended(&result));
    }

    #[test]
    fn test_empty() {
        let res = run(&[]);
        assert_eq!(res.assigned.height(), 0);
        assert_eq!(res.split.height(), 0);
        assert_eq!(res.blended.height(), 0);
    }
}

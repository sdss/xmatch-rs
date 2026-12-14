/*
 *  @Author: José Sánchez-Gallego (gallegoj@uw.edu)
 *  @Date: 2026-12-05
 *  @Filename: xmatch.rs
 *  @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)
 */

//! End-to-end tests for the cross-match phases on synthetic catalogues.

use std::path::Path;

use polars::prelude::*;
use serde_json::json;
use tempfile::TempDir;
use xmatch_rs::healpix::ra_dec_to_healpix;
use xmatch_rs::xmatch::XMatch;
use xmatch_rs::xmatch::models::JoinPathModel;
use xmatch_rs::xmatch::product::AddCatalogueOptions;

use crate::common::*;
// Explicit import: shadows polars::prelude::arange, which rust-analyzer sees as enabled.
use crate::common::arange;

/// Options to add a catalogue with a name.
fn named(name: &str) -> AddCatalogueOptions {
    AddCatalogueOptions {
        name: Some(name.to_string()),
        ..Default::default()
    }
}

/// Options to add a catalogue with a name, skipped phases and join paths.
fn with_phases(
    name: &str,
    skip_phases: &[i64],
    join_paths: Vec<serde_json::Value>,
) -> AddCatalogueOptions {
    AddCatalogueOptions {
        name: Some(name.to_string()),
        skip_phases: skip_phases.to_vec(),
        join_paths: join_paths
            .into_iter()
            .map(|jp| serde_json::from_value::<JoinPathModel>(jp).unwrap())
            .collect(),
        query_radius: 1.0,
        ..Default::default()
    }
}

fn add(xm: &mut XMatch, hats: &Path, options: AddCatalogueOptions) {
    xm.add_catalogue(hats, options).unwrap();
}

#[test]
fn test_first_catalogue_phase_3() {
    // The first catalogue only runs phase 3 and gets one catalogid per row.
    let tmp = TempDir::new().unwrap();

    let (ra, dec) = patch(200, 10.0, 10.0);
    let cat_a = coords_df("a_id", arange(0, 200), ra, dec);
    let hats_a = make_hats(tmp.path(), "cat_a", &cat_a, "a_id");

    let mut xm = make_xmatch(tmp.path(), "xmatch");
    add(&mut xm, &hats_a, named("cat_a"));
    run(&mut xm);

    let phases: Vec<i64> = xm
        .catalogue("cat_a")
        .unwrap()
        .phases
        .iter()
        .map(|p| p.phase)
        .collect();
    assert_eq!(phases, vec![3]);

    let catalog = read_catalog(&xm);
    assert_eq!(catalog.height(), 200);
    assert_eq!(n_unique(&catalog, "catalogid"), 200);
    assert_eq!(
        run_ids(&catalog).into_iter().collect::<Vec<_>>(),
        vec![xm.model.run_id as u64]
    );

    let catalog_to_a = read_catalog_to(&xm, "cat_a");
    assert_eq!(catalog_to_a.height(), 200);
    assert!(bools(&catalog_to_a, "best").into_iter().all(|b| b));
    assert_eq!(i64_set(&catalog_to_a, "a_id"), range_set(0, 200));
}

#[test]
fn test_phase_2_matches() {
    // Phase 2 matches a second catalogue spatially; phase 3 adds the rest.
    let tmp = TempDir::new().unwrap();

    let (ra, dec) = patch(200, 10.0, 10.0);
    let cat_a = coords_df("a_id", arange(0, 200), ra.clone(), dec.clone());

    // The first 100 targets in B are counterparts of A offset by 0.3 arcsec. The other
    // 100 are in the same patch but far from any A target.
    let (mut ra_b, mut dec_b) = offset_coords(&ra[..100], &dec[..100], 0.3);
    let (ra_new, dec_new) = random_patch(100, 10.0, 10.0, 1.0, 1);
    let (ra_new, dec_new) = offset_coords(&ra_new, &dec_new, 30.0);
    ra_b.extend(ra_new);
    dec_b.extend(dec_new);
    let cat_b = coords_df("b_id", arange(0, 200), ra_b, dec_b);

    let hats_a = make_hats(tmp.path(), "cat_a", &cat_a, "a_id");
    let hats_b = make_hats(tmp.path(), "cat_b", &cat_b, "b_id");

    let mut xm = make_xmatch(tmp.path(), "xmatch");
    add(&mut xm, &hats_a, named("cat_a"));
    add(&mut xm, &hats_b, named("cat_b"));
    run(&mut xm);

    let catalog_to_b = read_catalog_to(&xm, "cat_b");

    let phase_2 = filter(&catalog_to_b, col("added_by_phase").eq(lit(2)));
    assert_eq!(i64_set(&phase_2, "b_id"), range_set(0, 100));
    let max_distance = f64s(&phase_2, "distance")
        .into_iter()
        .fold(f64::MIN, f64::max);
    assert!(max_distance * 3600.0 < 0.31);

    let phase_3 = filter(&catalog_to_b, col("added_by_phase").eq(lit(3)));
    assert_eq!(i64_set(&phase_3, "b_id"), range_set(100, 200));

    let catalog = read_catalog(&xm);
    assert_eq!(catalog.height(), 300);
    assert_eq!(n_unique(&catalog, "catalogid"), 300);
}

#[test]
fn test_phase_2_new_sky_area() {
    // Phase 2 does not fail for catalogue pixels with no xmatch data around them.
    let tmp = TempDir::new().unwrap();

    let (ra, dec) = patch(100, 10.0, 10.0);
    let cat_a = coords_df("a_id", arange(0, 100), ra.clone(), dec.clone());

    // B has counterparts of all of A plus 100 targets in a far patch of sky that no
    // previous catalogue covers.
    let (mut ra_b, mut dec_b) = offset_coords(&ra, &dec, 0.3);
    let (ra_far, dec_far) = random_patch(100, 200.0, -30.0, 1.0, 2);
    ra_b.extend(ra_far);
    dec_b.extend(dec_far);
    let cat_b = coords_df("b_id", arange(0, 200), ra_b, dec_b);

    let hats_a = make_hats(tmp.path(), "cat_a", &cat_a, "a_id");
    let hats_b = make_hats(tmp.path(), "cat_b", &cat_b, "b_id");

    let mut xm = make_xmatch(tmp.path(), "xmatch");
    add(&mut xm, &hats_a, named("cat_a"));
    add(&mut xm, &hats_b, with_phases("cat_b", &[3], vec![]));
    run(&mut xm);

    let catalog_to_b = read_catalog_to(&xm, "cat_b");
    assert_eq!(i64_set(&catalog_to_b, "b_id"), range_set(0, 100));
    assert!(
        i64s(&catalog_to_b, "added_by_phase")
            .into_iter()
            .all(|p| p == 2)
    );
}

#[test]
fn test_phase_3_new_sky_area() {
    // Phase 3 adds targets in pixels where nothing matched in phases 1 or 2.
    let tmp = TempDir::new().unwrap();

    let (ra, dec) = patch(100, 10.0, 10.0);
    let cat_a = coords_df("a_id", arange(0, 100), ra.clone(), dec.clone());

    // B links to all of A through a column join, and has 100 extra targets in a far
    // patch of sky that has no catalog_to_cat_b entries after phase 1.
    let (ra_far, dec_far) = random_patch(100, 200.0, -30.0, 1.0, 2);
    let mut a_ref = arange(0, 100);
    a_ref.extend(vec![-1; 100]);
    let mut cat_b = coords_df(
        "b_id",
        arange(0, 200),
        [ra, ra_far].concat(),
        [dec, dec_far].concat(),
    );
    cat_b
        .with_column(Column::new("a_ref".into(), a_ref))
        .unwrap();

    let hats_a = make_hats(tmp.path(), "cat_a", &cat_a, "a_id");
    let hats_b = make_hats(tmp.path(), "cat_b", &cat_b, "b_id");

    let mut xm = make_xmatch(tmp.path(), "xmatch");
    add(&mut xm, &hats_a, named("cat_a"));
    add(
        &mut xm,
        &hats_b,
        with_phases(
            "cat_b",
            &[2],
            vec![json!({"left_catalogue": "cat_a", "left_on": "a_id", "right_on": "a_ref"})],
        ),
    );
    run(&mut xm);

    let catalog_to_b = read_catalog_to(&xm, "cat_b");
    assert_eq!(i64_set(&catalog_to_b, "b_id"), range_set(0, 200));

    let phase_1 = filter(&catalog_to_b, col("added_by_phase").eq(lit(1)));
    assert_eq!(i64_set(&phase_1, "b_id"), range_set(0, 100));

    let phase_3 = filter(&catalog_to_b, col("added_by_phase").eq(lit(3)));
    assert_eq!(i64_set(&phase_3, "b_id"), range_set(100, 200));

    let catalog = read_catalog(&xm);
    assert_eq!(
        filter(&catalog, col("added_by").eq(lit("cat_b"))).height(),
        100
    );
}

#[test]
fn test_phase_3_proper_motions() {
    // Phase 3 propagates coordinates and _healpix_29 for catalogues with pm.
    let tmp = TempDir::new().unwrap();

    let (ra, dec) = patch(100, 10.0, 10.0);
    let mut cat_a = coords_df("a_id", arange(0, 100), ra.clone(), dec.clone());
    cat_a
        .with_column(Column::new("pmra".into(), vec![0.0f64; 100]))
        .unwrap();
    cat_a
        .with_column(Column::new("pmdec".into(), vec![100.0f64; 100]))
        .unwrap();

    let opts = SchemaOptions {
        pm: true,
        epoch: 2000.0,
        ..Default::default()
    };
    let hats_a = make_hats_with(tmp.path(), "cat_a", &cat_a, "a_id", &opts);

    let mut xm = make_xmatch(tmp.path(), "xmatch");
    add(&mut xm, &hats_a, named("cat_a"));
    run(&mut xm);

    let catalog_to_a = read_catalog_to(&xm, "cat_a")
        .select(["catalogid", "a_id"])
        .unwrap();
    let catalog = sort(
        &join(&read_catalog(&xm), &catalog_to_a, "catalogid"),
        "a_id",
    );
    assert_eq!(catalog.height(), 100);

    // 15.5 years at 100 mas/yr in Dec.
    let expected_dec: Vec<f64> = dec
        .iter()
        .map(|d| d + 15.5 * 100.0 / 1000.0 / 3600.0)
        .collect();
    assert_allclose(&f64s(&catalog, "dec"), &expected_dec, 1e-9, 0.0);
    assert_allclose(&f64s(&catalog, "ra"), &ra, 1e-9, 0.0);

    // _healpix_29 must correspond to the propagated coordinates.
    let order_29_size = 0.0004 / 3600.0; // ~0.4 mas in deg.
    let healpix_29 = u64s(&catalog, "_healpix_29");
    let cat_dec = f64s(&catalog, "dec");
    for ii in 0..10 {
        let (_, lat) = cdshealpix::nested::center(29, healpix_29[ii]);
        assert!((lat.to_degrees() - cat_dec[ii]).abs() < order_29_size);
    }
}

#[test]
fn test_phase_1_multiple_join_paths() {
    // Associations from a later join path are not duplicated.
    let tmp = TempDir::new().unwrap();

    let (ra, dec) = patch(100, 10.0, 10.0);
    let cat_a = coords_df("a_id", arange(0, 100), ra.clone(), dec.clone());

    // B links to A through a column and through a join table with the same pairs.
    let mut cat_b = coords_df("b_id", arange(1000, 1100), ra, dec);
    cat_b
        .with_column(Column::new("a_ref".into(), arange(0, 100)))
        .unwrap();
    cat_b
        .with_column(Column::new("b_ref".into(), arange(1000, 1100)))
        .unwrap();

    let join_table_path = tmp.path().join("join_a_b");
    write_parquet(
        &df!("jt_a_id" => arange(0, 100), "jt_b_id" => arange(1000, 1100)).unwrap(),
        &join_table_path.join("join.parquet"),
    );

    let hats_a = make_hats(tmp.path(), "cat_a", &cat_a, "a_id");
    let hats_b = make_hats(tmp.path(), "cat_b", &cat_b, "b_id");

    let mut xm = make_xmatch(tmp.path(), "xmatch");
    add(&mut xm, &hats_a, named("cat_a"));
    add(
        &mut xm,
        &hats_b,
        with_phases(
            "cat_b",
            &[2, 3],
            vec![
                json!({"left_catalogue": "cat_a", "left_on": "a_id", "right_on": "a_ref"}),
                json!({
                    "join_type": "join_table",
                    "left_catalogue": "cat_a",
                    "left_on": "a_id",
                    "right_on": "b_ref",
                    "join_table_path": join_table_path,
                    "join_table_left_on": "jt_a_id",
                    "join_table_right_on": "jt_b_id",
                }),
            ],
        ),
    );
    run(&mut xm);

    let catalog_to_b = read_catalog_to(&xm, "cat_b");
    let phase_1 = filter(&catalog_to_b, col("added_by_phase").eq(lit(1)));

    assert_eq!(phase_1.height(), 100);
    let pairs = phase_1.select(["catalogid", "b_id"]).unwrap();
    assert_eq!(pairs.is_duplicated().unwrap().sum(), Some(0));
    assert_eq!(i64_set(&phase_1, "b_id"), range_set(1000, 1100));
}

#[test]
fn test_delete_catalogue_with_dependents() {
    // Deleting a catalogue that later catalogues depend on requires force.
    let tmp = TempDir::new().unwrap();

    let (ra, dec) = patch(100, 10.0, 10.0);
    let cat_a = coords_df("a_id", arange(0, 100), ra.clone(), dec.clone());

    // Even B targets match A in phase 2. Odd ones are new.
    let (ra_b, dec_b) = even_match_odd_far(&ra, &dec);
    let cat_b = coords_df("b_id", arange(0, 100), ra_b, dec_b);

    let hats_a = make_hats(tmp.path(), "cat_a", &cat_a, "a_id");
    let hats_b = make_hats(tmp.path(), "cat_b", &cat_b, "b_id");

    let mut xm = make_xmatch(tmp.path(), "xmatch");
    add(&mut xm, &hats_a, named("cat_a"));
    add(&mut xm, &hats_b, named("cat_b"));
    run(&mut xm);

    // catalog_to_cat_b points to catalogids added by cat_a, so cat_a cannot be deleted
    // while cat_b is there.
    let err = xm
        .delete_catalogue_data("cat_a", None, false, false)
        .unwrap_err();
    assert!(err.to_string().contains("processed after it"), "{err}");

    let added_by = |xm: &XMatch, name: &str| {
        filter(&read_catalog(xm), col("added_by").eq(lit(name.to_string()))).height()
    };
    assert_eq!(added_by(&xm, "cat_a"), 100);

    // Phase 1 and 2 deletions do not touch catalog and are allowed.
    xm.delete_catalogue_data("cat_a", Some(1), false, false)
        .unwrap();

    // Deleting the last catalogue is allowed, and then cat_a can be deleted.
    xm.delete_catalogue_data("cat_b", None, true, false)
        .unwrap();
    assert_eq!(added_by(&xm, "cat_b"), 0);

    xm.delete_catalogue_data("cat_a", None, false, false)
        .unwrap();
    assert_eq!(added_by(&xm, "cat_a"), 0);
}

#[test]
fn test_delete_catalogue_force() {
    // force keeps the previous behaviour.
    let tmp = TempDir::new().unwrap();

    let (ra, dec) = patch(50, 10.0, 10.0);
    let cat_a = coords_df("a_id", arange(0, 50), ra.clone(), dec.clone());
    let (ra_b, dec_b) = offset_coords(&ra, &dec, 0.3);
    let cat_b = coords_df("b_id", arange(0, 50), ra_b, dec_b);

    let hats_a = make_hats(tmp.path(), "cat_a", &cat_a, "a_id");
    let hats_b = make_hats(tmp.path(), "cat_b", &cat_b, "b_id");

    let mut xm = make_xmatch(tmp.path(), "xmatch");
    add(&mut xm, &hats_a, named("cat_a"));
    add(&mut xm, &hats_b, with_phases("cat_b", &[3], vec![]));
    run(&mut xm);

    xm.delete_catalogue_data("cat_a", None, false, true)
        .unwrap();
    assert_eq!(
        filter(&read_catalog(&xm), col("added_by").eq(lit("cat_a"))).height(),
        0
    );
    assert!(!xm.catalogue("cat_a").unwrap().complete);
}

#[test]
fn test_phase_1_left_catalogue_partial_footprint() {
    // Phase 1 works when the left catalogue does not cover all the xmatch pixels.
    let tmp = TempDir::new().unwrap();

    let (ra_a, dec_a) = patch(100, 10.0, 10.0);
    let cat_a = coords_df("a_id", arange(0, 100), ra_a.clone(), dec_a.clone());

    // B covers a different patch, so the catalog dataset has pixels with no
    // catalog_to_cat_a entries.
    let (ra_b, dec_b) = random_patch(100, 200.0, -30.0, 1.0, 2);
    let cat_b = coords_df("b_id", arange(0, 100), ra_b.clone(), dec_b.clone());

    // C links to A through a column. It also has unlinked targets in B's patch, where
    // there are no catalog_to_cat_a entries.
    let mut a_ref = arange(0, 100);
    a_ref.extend(vec![-1; 100]);
    let mut cat_c = coords_df(
        "c_id",
        arange(0, 200),
        [ra_a, ra_b].concat(),
        [dec_a, dec_b].concat(),
    );
    cat_c
        .with_column(Column::new("a_ref".into(), a_ref))
        .unwrap();

    let hats_a = make_hats(tmp.path(), "cat_a", &cat_a, "a_id");
    let hats_b = make_hats(tmp.path(), "cat_b", &cat_b, "b_id");
    let hats_c = make_hats(tmp.path(), "cat_c", &cat_c, "c_id");

    let mut xm = make_xmatch(tmp.path(), "xmatch");
    add(&mut xm, &hats_a, named("cat_a"));
    add(&mut xm, &hats_b, with_phases("cat_b", &[2], vec![]));
    add(
        &mut xm,
        &hats_c,
        with_phases(
            "cat_c",
            &[2, 3],
            vec![json!({"left_catalogue": "cat_a", "left_on": "a_id", "right_on": "a_ref"})],
        ),
    );
    run(&mut xm);

    let catalog_to_c = read_catalog_to(&xm, "cat_c");
    assert_eq!(i64_set(&catalog_to_c, "c_id"), range_set(0, 100));
    assert!(
        i64s(&catalog_to_c, "added_by_phase")
            .into_iter()
            .all(|p| p == 1)
    );
}

#[test]
fn test_phase_1_gaia_neighbourhood_best() {
    // Only the highest-score neighbour of each target is marked as best.
    let tmp = TempDir::new().unwrap();

    let (ra, dec) = patch(100, 10.0, 10.0);

    // Pairs of A targets 5 arcsec apart. A[2i] and A[2i+1] are both neighbours of C[i].
    let ra_a: Vec<f64> = ra.iter().flat_map(|&r| [r, r]).collect();
    let dec_a: Vec<f64> = dec.iter().flat_map(|&d| [d, d + 5.0 / 3600.0]).collect();
    let cat_a = coords_df("a_id", arange(0, 200), ra_a, dec_a);

    let mut cat_c = coords_df("c_id", arange(0, 100), ra, dec);
    cat_c
        .with_column(Column::new("c_ref".into(), arange(0, 100)))
        .unwrap();

    let join_table_path = tmp.path().join("neighbourhood");
    let jt_c_id: Vec<i64> = (0..100).flat_map(|i| [i, i]).collect();
    let score: Vec<f64> = (0..100).flat_map(|_| [0.5, 0.9]).collect();
    write_parquet(
        &df!("jt_a_id" => arange(0, 200), "jt_c_id" => jt_c_id, "score" => score).unwrap(),
        &join_table_path.join("join.parquet"),
    );

    let hats_a = make_hats(tmp.path(), "cat_a", &cat_a, "a_id");
    let hats_c = make_hats(tmp.path(), "cat_c", &cat_c, "c_id");

    let mut xm = make_xmatch(tmp.path(), "xmatch");
    add(&mut xm, &hats_a, named("cat_a"));
    add(
        &mut xm,
        &hats_c,
        with_phases(
            "cat_c",
            &[2, 3],
            vec![json!({
                "join_type": "join_table",
                "join_table_type": "gaia_neighbourhood",
                "left_catalogue": "cat_a",
                "left_on": "a_id",
                "right_on": "c_ref",
                "join_table_path": join_table_path,
                "join_table_left_on": "jt_a_id",
                "join_table_right_on": "jt_c_id",
            })],
        ),
    );
    run(&mut xm);

    // Both neighbours are kept but only one is best for each C target.
    let catalog_to_c = read_catalog_to(&xm, "cat_c");
    assert_eq!(catalog_to_c.height(), 200);

    let best = filter(&catalog_to_c, col("best"));
    assert_eq!(best.height(), 100);
    assert_eq!(i64_set(&best, "c_id"), range_set(0, 100));

    // The best neighbour is the one with the highest score (A[2i+1]).
    let catalog_to_a = read_catalog_to(&xm, "cat_a")
        .select(["catalogid", "a_id"])
        .unwrap();
    let joined = sort(&join(&best, &catalog_to_a, "catalogid"), "c_id");
    let expected: Vec<i64> = (0..100).map(|i| 2 * i + 1).collect();
    assert_eq!(i64s(&joined, "a_id"), expected);
}

fn gaia_join_table_best_across_pixels(
    join_table_type: &str,
    ranking_column: &str,
    ranking_values: [f64; 2],
) {
    // The best candidate is unique when candidates are in different xmatch pixels.
    let tmp = TempDir::new().unwrap();

    // C targets along a line of constant Dec, each with two A neighbours 10 arcsec apart
    // in Dec. Keep only targets whose neighbours fall in different xmatch pixels.
    let n_all = 20000;
    let mut ra = Vec::new();
    let mut dec_lo = Vec::new();
    let mut dec_hi = Vec::new();
    for ii in 0..n_all {
        let r = 5.0 + 10.0 * ii as f64 / (n_all - 1) as f64;
        let lo = 10.0 - 5.0 / 3600.0;
        let hi = 10.0 + 5.0 / 3600.0;
        if ra_dec_to_healpix(r, lo, XMATCH_ORDER) != ra_dec_to_healpix(r, hi, XMATCH_ORDER) {
            ra.push(r);
            dec_lo.push(lo);
            dec_hi.push(hi);
        }
    }
    let n_c = ra.len() as i64;
    assert!(n_c >= 5);

    // A[2i] is below and A[2i+1] above C[i]. A[2i+1] has the best ranking value.
    let ra_a: Vec<f64> = ra.iter().flat_map(|&r| [r, r]).collect();
    let dec_a: Vec<f64> = dec_lo
        .iter()
        .zip(dec_hi.iter())
        .flat_map(|(&lo, &hi)| [lo, hi])
        .collect();
    let cat_a = coords_df("a_id", arange(0, 2 * n_c), ra_a, dec_a);

    let dec_c: Vec<f64> = dec_lo.iter().map(|lo| lo + 5.0 / 3600.0).collect();
    let mut cat_c = coords_df("c_id", arange(0, n_c), ra, dec_c);
    cat_c
        .with_column(Column::new("c_ref".into(), arange(0, n_c)))
        .unwrap();

    let join_table_path = tmp.path().join("neighbourhood");
    let jt_c_id: Vec<i64> = (0..n_c).flat_map(|i| [i, i]).collect();
    let ranking: Vec<f64> = (0..n_c).flat_map(|_| ranking_values).collect();
    write_parquet(
        &DataFrame::new_infer_height(vec![
            Column::new("jt_a_id".into(), arange(0, 2 * n_c)),
            Column::new("jt_c_id".into(), jt_c_id),
            Column::new(ranking_column.into(), ranking),
        ])
        .unwrap(),
        &join_table_path.join("join.parquet"),
    );

    let hats_a = make_hats(tmp.path(), "cat_a", &cat_a, "a_id");
    let hats_c = make_hats(tmp.path(), "cat_c", &cat_c, "c_id");

    let mut xm = make_xmatch(tmp.path(), "xmatch");
    add(&mut xm, &hats_a, named("cat_a"));
    add(
        &mut xm,
        &hats_c,
        with_phases(
            "cat_c",
            &[2, 3],
            vec![json!({
                "join_type": "join_table",
                "join_table_type": join_table_type,
                "left_catalogue": "cat_a",
                "left_on": "a_id",
                "right_on": "c_ref",
                "join_table_path": join_table_path,
                "join_table_left_on": "jt_a_id",
                "join_table_right_on": "jt_c_id",
            })],
        ),
    );
    run(&mut xm);

    // Each candidate is written once and only one of them is best for each C target.
    let catalog_to_c = read_catalog_to(&xm, "cat_c");
    assert_eq!(catalog_to_c.height() as i64, 2 * n_c);
    assert_eq!(n_unique(&catalog_to_c, "catalogid") as i64, 2 * n_c);

    let best = filter(&catalog_to_c, col("best"));
    assert_eq!(best.height() as i64, n_c);
    assert_eq!(i64_set(&best, "c_id"), range_set(0, n_c));

    let catalog_to_a = read_catalog_to(&xm, "cat_a")
        .select(["catalogid", "a_id"])
        .unwrap();
    let joined = sort(&join(&best, &catalog_to_a, "catalogid"), "c_id");
    let expected: Vec<i64> = (0..n_c).map(|i| 2 * i + 1).collect();
    assert_eq!(i64s(&joined, "a_id"), expected);
}

#[test]
fn test_phase_1_gaia_join_table_best_across_pixels_neighbourhood() {
    gaia_join_table_best_across_pixels("gaia_neighbourhood", "score", [0.5, 0.9]);
}

#[test]
fn test_phase_1_gaia_join_table_best_across_pixels_best_neighbour() {
    gaia_join_table_best_across_pixels("gaia_best_neighbour", "angular_distance", [2.0, 1.0]);
}

#[test]
fn test_phase_1_join_table_left_on_not_pk() {
    // A join table can join on a left catalogue column that is not the primary key.
    let tmp = TempDir::new().unwrap();

    let (ra, dec) = patch(100, 10.0, 10.0);
    let mut cat_a = coords_df("a_id", arange(0, 100), ra.clone(), dec.clone());
    cat_a
        .with_column(Column::new("a_name".into(), arange(5000, 5100)))
        .unwrap();

    let mut cat_c = coords_df("c_id", arange(0, 100), ra, dec);
    cat_c
        .with_column(Column::new("c_ref".into(), arange(0, 100)))
        .unwrap();

    // The join table maps the A non-pk column a_name to C.
    let join_table_path = tmp.path().join("join_a_c");
    write_parquet(
        &df!("jt_a_name" => arange(5000, 5100), "jt_c_ref" => arange(0, 100)).unwrap(),
        &join_table_path.join("join.parquet"),
    );

    let hats_a = make_hats(tmp.path(), "cat_a", &cat_a, "a_id");
    let hats_c = make_hats(tmp.path(), "cat_c", &cat_c, "c_id");

    let mut xm = make_xmatch(tmp.path(), "xmatch");
    add(&mut xm, &hats_a, named("cat_a"));
    add(
        &mut xm,
        &hats_c,
        with_phases(
            "cat_c",
            &[2, 3],
            vec![json!({
                "join_type": "join_table",
                "left_catalogue": "cat_a",
                "left_on": "a_name",
                "right_on": "c_ref",
                "join_table_path": join_table_path,
                "join_table_left_on": "jt_a_name",
                "join_table_right_on": "jt_c_ref",
            })],
        ),
    );
    run(&mut xm);

    let catalog_to_c = read_catalog_to(&xm, "cat_c");
    assert_eq!(catalog_to_c.height(), 100);

    // Each C target is linked to the catalogid of the A target with the same index.
    let catalog_to_a = read_catalog_to(&xm, "cat_a")
        .select(["catalogid", "a_id"])
        .unwrap();
    let joined = join(&catalog_to_c, &catalog_to_a, "catalogid");
    assert_eq!(joined.height(), 100);
    assert_eq!(i64s(&joined, "c_id"), i64s(&joined, "a_id"));
}

#[test]
fn test_parallax_column() {
    // The parallax column of the catalogue is copied to catalog.
    let tmp = TempDir::new().unwrap();

    let (ra, dec) = patch(100, 10.0, 10.0);
    let parallax: Vec<f64> = (0..100).map(|i| 0.1 + 9.9 * i as f64 / 99.0).collect();
    let mut cat_a = coords_df("a_id", arange(0, 100), ra, dec);
    cat_a
        .with_column(Column::new("parallax".into(), parallax.clone()))
        .unwrap();

    let opts = SchemaOptions {
        parallax: true,
        ..Default::default()
    };
    let hats_a = make_hats_with(tmp.path(), "cat_a", &cat_a, "a_id", &opts);

    let mut xm = make_xmatch(tmp.path(), "xmatch");
    add(&mut xm, &hats_a, named("cat_a"));
    assert_eq!(
        xm.catalogue("cat_a").unwrap().parallax_column.as_deref(),
        Some("parallax")
    );

    run(&mut xm);

    let catalog_to_a = read_catalog_to(&xm, "cat_a")
        .select(["catalogid", "a_id"])
        .unwrap();
    let catalog = sort(
        &join(&read_catalog(&xm), &catalog_to_a, "catalogid"),
        "a_id",
    );

    assert_eq!(catalog.column("parallax").unwrap().null_count(), 0);
    assert_allclose(&f64s(&catalog, "parallax"), &parallax, 0.0, 1e-6);
}

#[test]
fn test_scan_catalog() {
    // scan_catalog() and scan_catalog_to() read the datasets written by the cross-match.
    // Ported from test_get_as_lazyframe.
    let tmp = TempDir::new().unwrap();

    let (ra, dec) = patch(100, 10.0, 10.0);
    let mut cat_a = coords_df("a_id", arange(0, 100), ra, dec);
    cat_a
        .with_column(Column::new("pmra".into(), vec![0.0f64; 100]))
        .unwrap();
    cat_a
        .with_column(Column::new("pmdec".into(), vec![0.0f64; 100]))
        .unwrap();
    let hats_a = make_hats(tmp.path(), "cat_a", &cat_a, "a_id");

    let mut xm = make_xmatch(tmp.path(), "xmatch");
    add(&mut xm, &hats_a, named("cat_a"));

    // Before running, the catalog frame is empty but has the right columns, and there is
    // no catalog_to frame.
    let empty = xm.scan_catalog().unwrap().collect().unwrap();
    assert_eq!(empty.height(), 0);
    assert!(empty.schema().contains("catalogid"));
    assert!(xm.scan_catalog_to("cat_a").unwrap().is_none());

    run(&mut xm);

    let catalog = xm.scan_catalog().unwrap().collect().unwrap();
    assert_eq!(catalog.height(), 100);
    let names: Vec<&str> = catalog
        .get_column_names()
        .iter()
        .map(|n| n.as_str())
        .collect();
    assert!(names.contains(&"plan") && !names.contains(&"version"));
    let expected = read_catalog(&xm).select(names).unwrap();
    assert!(catalog.equals_missing(&expected));

    let catalog_to_a = xm
        .scan_catalog_to("cat_a")
        .unwrap()
        .unwrap()
        .collect()
        .unwrap();
    assert_eq!(catalog_to_a.height(), 100);
    let names: Vec<&str> = catalog_to_a
        .get_column_names()
        .iter()
        .map(|n| n.as_str())
        .collect();
    assert_eq!(names[..2], ["catalogid", "a_id"]);
    assert!(names.contains(&"plan") && !names.contains(&"version"));
    assert_eq!(i64_set(&catalog_to_a, "a_id"), range_set(0, 100));
}

#[test]
fn test_phase_3_catalog_and_catalog_to_consistent() {
    // catalog and catalog_to_<cat> agree on the catalogid of each new target.
    let tmp = TempDir::new().unwrap();

    let (ra, dec) = random_patch(400, 10.0, 10.0, 2.0, 42);
    let cat_a = coords_df("a_id", arange(0, 400), ra.clone(), dec.clone());

    // Even B targets match A in phase 2. Odd ones are new and added in phase 3.
    let (ra_b, dec_b) = even_match_odd_far(&ra, &dec);
    let cat_b = coords_df("b_id", arange(0, 400), ra_b, dec_b);

    let hats_a = make_hats(tmp.path(), "cat_a", &cat_a, "a_id");
    let hats_b = make_hats(tmp.path(), "cat_b", &cat_b, "b_id");

    let mut xm = make_xmatch(tmp.path(), "xmatch");
    add(&mut xm, &hats_a, named("cat_a"));
    add(&mut xm, &hats_b, named("cat_b"));
    run(&mut xm);

    let catalog = filter(&read_catalog(&xm), col("added_by").eq(lit("cat_b")));
    let catalog_to_b = filter(
        &read_catalog_to(&xm, "cat_b"),
        col("added_by_phase").eq(lit(3)),
    );
    assert_eq!(catalog.height(), 200);
    assert_eq!(
        i64_set(&catalog_to_b, "b_id"),
        (1..400).step_by(2).collect()
    );

    // The coordinates in catalog for each catalogid are those of the B target that
    // catalog_to_cat_b associates with it.
    let joined = join(
        &catalog,
        &catalog_to_b.select(["catalogid", "b_id"]).unwrap(),
        "catalogid",
    );
    assert_eq!(joined.height(), 200);

    let cat_b_renamed = cat_b
        .clone()
        .lazy()
        .rename(["ra", "dec"], ["ra_b", "dec_b"], true)
        .collect()
        .unwrap();
    let joined = join(&joined, &cat_b_renamed, "b_id");
    assert_allclose(&f64s(&joined, "ra"), &f64s(&joined, "ra_b"), 1e-9, 0.0);
    assert_allclose(&f64s(&joined, "dec"), &f64s(&joined, "dec_b"), 1e-9, 0.0);
}

#[test]
fn test_phase_2_best_per_catalogid() {
    // In phase 2, each catalogid has a single best match: the closest target.
    let tmp = TempDir::new().unwrap();

    let (ra, dec) = patch(100, 10.0, 10.0);
    let cat_a = coords_df("a_id", arange(0, 100), ra.clone(), dec.clone());

    // Two B targets near each A target, at 0.2 and 0.5 arcsec. Both match the same
    // catalogid. B[2i] is the closest.
    let ra_b: Vec<f64> = ra.iter().flat_map(|&r| [r, r]).collect();
    let dec_b: Vec<f64> = dec
        .iter()
        .flat_map(|&d| [d + 0.2 / 3600.0, d + 0.5 / 3600.0])
        .collect();
    let cat_b = coords_df("b_id", arange(0, 200), ra_b, dec_b);

    let hats_a = make_hats(tmp.path(), "cat_a", &cat_a, "a_id");
    let hats_b = make_hats(tmp.path(), "cat_b", &cat_b, "b_id");

    let mut xm = make_xmatch(tmp.path(), "xmatch");
    add(&mut xm, &hats_a, named("cat_a"));
    add(&mut xm, &hats_b, with_phases("cat_b", &[3], vec![]));
    run(&mut xm);

    let catalog_to_b = read_catalog_to(&xm, "cat_b");
    assert_eq!(catalog_to_b.height(), 200);
    assert_eq!(n_unique(&catalog_to_b, "catalogid"), 100);

    let best = filter(&catalog_to_b, col("best"));
    assert_eq!(best.height(), 100);
    assert_eq!(n_unique(&best, "catalogid"), 100);
    assert!(i64s(&best, "b_id").into_iter().all(|b| b % 2 == 0));
}

#[test]
fn test_phase_1_join_table_uses_best() {
    // Join-table paths only follow the best associations of the left catalogue.
    let tmp = TempDir::new().unwrap();

    let (ra, dec) = patch(50, 10.0, 10.0);

    // Pairs of A targets 0.8 arcsec apart: A[2i] at P and A[2i+1] at P + 0.8".
    let ra_a: Vec<f64> = ra.iter().flat_map(|&r| [r, r]).collect();
    let dec_a: Vec<f64> = dec.iter().flat_map(|&d| [d, d + 0.8 / 3600.0]).collect();
    let cat_a = coords_df("a_id", arange(0, 100), ra_a.clone(), dec_a);

    // L[2i] at P + 0.2" matches A[2i] (0.2") and A[2i+1] (0.6"). L[2i+1] at P + 0.9" is
    // the closest to A[2i+1]. The L[2i] -> A[2i+1] association is not best regardless of
    // whether best is defined per target or per catalogid.
    let dec_l: Vec<f64> = dec
        .iter()
        .flat_map(|&d| [d + 0.2 / 3600.0, d + 0.9 / 3600.0])
        .collect();
    let cat_l = coords_df("l_id", arange(0, 100), ra_a, dec_l);

    // C links to L[2i] through a join table.
    let mut cat_c = coords_df("c_id", arange(0, 50), ra, dec);
    cat_c
        .with_column(Column::new("c_ref".into(), arange(0, 50)))
        .unwrap();

    let join_table_path = tmp.path().join("join_l_c");
    let jt_l_id: Vec<i64> = (0..100).step_by(2).collect();
    write_parquet(
        &df!("jt_l_id" => jt_l_id, "jt_c_ref" => arange(0, 50)).unwrap(),
        &join_table_path.join("join.parquet"),
    );

    let hats_a = make_hats(tmp.path(), "cat_a", &cat_a, "a_id");
    let hats_l = make_hats(tmp.path(), "cat_l", &cat_l, "l_id");
    let hats_c = make_hats(tmp.path(), "cat_c", &cat_c, "c_id");

    let mut xm = make_xmatch(tmp.path(), "xmatch");
    add(&mut xm, &hats_a, named("cat_a"));
    add(&mut xm, &hats_l, with_phases("cat_l", &[3], vec![]));
    add(
        &mut xm,
        &hats_c,
        with_phases(
            "cat_c",
            &[2, 3],
            vec![json!({
                "join_type": "join_table",
                "left_catalogue": "cat_l",
                "left_on": "l_id",
                "right_on": "c_ref",
                "join_table_path": join_table_path,
                "join_table_left_on": "jt_l_id",
                "join_table_right_on": "jt_c_ref",
            })],
        ),
    );
    run(&mut xm);

    // Sanity check: L[2i] has a non-best association.
    let catalog_to_l = read_catalog_to(&xm, "cat_l");
    let non_best = filter(
        &catalog_to_l,
        col("best").not().and((col("l_id") % lit(2)).eq(lit(0))),
    );
    assert!(non_best.height() > 0);

    // Each C target is only linked to the catalogid of A[2i].
    let catalog_to_c = read_catalog_to(&xm, "cat_c");
    assert_eq!(catalog_to_c.height(), 50);

    let catalog_to_a = read_catalog_to(&xm, "cat_a")
        .select(["catalogid", "a_id"])
        .unwrap();
    let joined = join(&catalog_to_c, &catalog_to_a, "catalogid");
    assert_eq!(joined.height(), 50);
    let expected: Vec<i64> = i64s(&joined, "c_id").into_iter().map(|c| 2 * c).collect();
    assert_eq!(i64s(&joined, "a_id"), expected);
}

#[test]
fn test_phase_1_join_table_same_pk_names() {
    // The right primary key is correct when both catalogues use the same pk name.
    let tmp = TempDir::new().unwrap();

    let (ra, dec) = patch(100, 10.0, 10.0);

    // Like Gaia DR3 -> DR2: both primary keys are called source_id and the join table
    // maps one to the other. The right catalogue is joined on its pk.
    let cat_l = coords_df("source_id", arange(0, 100), ra.clone(), dec.clone());
    let cat_r = coords_df("source_id", arange(1000, 1100), ra, dec);

    let join_table_path = tmp.path().join("neighbourhood");
    write_parquet(
        &df!("dr3_source_id" => arange(0, 100), "dr2_source_id" => arange(1000, 1100)).unwrap(),
        &join_table_path.join("join.parquet"),
    );

    let hats_l = make_hats(tmp.path(), "cat_l", &cat_l, "source_id");
    let hats_r = make_hats(tmp.path(), "cat_r", &cat_r, "source_id");

    let mut xm = make_xmatch(tmp.path(), "xmatch");
    add(&mut xm, &hats_l, named("cat_l"));
    add(
        &mut xm,
        &hats_r,
        with_phases(
            "cat_r",
            &[2, 3],
            vec![json!({
                "join_type": "join_table",
                "left_catalogue": "cat_l",
                "left_on": "source_id",
                "right_on": "source_id",
                "join_table_path": join_table_path,
                "join_table_left_on": "dr3_source_id",
                "join_table_right_on": "dr2_source_id",
            })],
        ),
    );
    run(&mut xm);

    let catalog_to_r = read_catalog_to(&xm, "cat_r");
    assert_eq!(catalog_to_r.height(), 100);
    assert_eq!(i64_set(&catalog_to_r, "source_id"), range_set(1000, 1100));

    let catalog_to_l = read_catalog_to(&xm, "cat_l")
        .lazy()
        .select([col("catalogid"), col("source_id").alias("l_id")])
        .collect()
        .unwrap();
    let joined = join(&catalog_to_r, &catalog_to_l, "catalogid");
    assert_eq!(joined.height(), 100);
    let expected: Vec<i64> = i64s(&joined, "l_id")
        .into_iter()
        .map(|l| l + 1000)
        .collect();
    assert_eq!(i64s(&joined, "source_id"), expected);
}

#[test]
fn test_phase_1_column_right_on_pk() {
    // A column join can use the right primary key as the join column.
    let tmp = TempDir::new().unwrap();

    let (ra, dec) = patch(100, 10.0, 10.0);

    // A has a column with the pk of R. The column join is A.r_ref -> R.r_id.
    let mut cat_a = coords_df("a_id", arange(0, 100), ra.clone(), dec.clone());
    cat_a
        .with_column(Column::new("r_ref".into(), arange(2000, 2100)))
        .unwrap();
    let cat_r = coords_df("r_id", arange(2000, 2100), ra, dec);

    let hats_a = make_hats(tmp.path(), "cat_a", &cat_a, "a_id");
    let hats_r = make_hats(tmp.path(), "cat_r", &cat_r, "r_id");

    let mut xm = make_xmatch(tmp.path(), "xmatch");
    add(&mut xm, &hats_a, named("cat_a"));
    add(
        &mut xm,
        &hats_r,
        with_phases(
            "cat_r",
            &[2, 3],
            vec![json!({"left_catalogue": "cat_a", "left_on": "r_ref", "right_on": "r_id"})],
        ),
    );
    run(&mut xm);

    let catalog_to_r = read_catalog_to(&xm, "cat_r");
    assert_eq!(catalog_to_r.height(), 100);

    let catalog_to_a = read_catalog_to(&xm, "cat_a")
        .select(["catalogid", "a_id"])
        .unwrap();
    let joined = join(&catalog_to_r, &catalog_to_a, "catalogid");
    assert_eq!(joined.height(), 100);
    let expected: Vec<i64> = i64s(&joined, "a_id")
        .into_iter()
        .map(|a| a + 2000)
        .collect();
    assert_eq!(i64s(&joined, "r_id"), expected);
}

#[test]
fn test_propagation_wraps_coordinates() {
    // Propagated coordinates are wrapped to the valid RA/Dec range.
    let tmp = TempDir::new().unwrap();

    // Targets near RA=0, RA=360 and the poles, with large proper motions that move them
    // across those boundaries between epoch 2000 and 2015.5.
    let cat_a = df!(
        "a_id" => arange(0, 4),
        "ra" => [0.0001, 359.9999, 10.0, 200.0],
        "dec" => [0.0, 0.0, 89.9999, -89.9999],
        "pmra" => [-100_000.0, 100_000.0, 0.0, 0.0],
        "pmdec" => [0.0, 0.0, 100_000.0, -100_000.0],
    )
    .unwrap();
    let opts = SchemaOptions {
        pm: true,
        epoch: 2000.0,
        ..Default::default()
    };
    let hats_a = make_hats_with(tmp.path(), "cat_a", &cat_a, "a_id", &opts);

    let mut xm = make_xmatch(tmp.path(), "xmatch");
    add(&mut xm, &hats_a, named("cat_a"));
    run(&mut xm);

    let catalog_to_a = read_catalog_to(&xm, "cat_a")
        .select(["catalogid", "a_id"])
        .unwrap();
    let catalog = sort(
        &join(&read_catalog(&xm), &catalog_to_a, "catalogid"),
        "a_id",
    );
    assert_eq!(catalog.height(), 4);

    let ra = f64s(&catalog, "ra");
    let dec = f64s(&catalog, "dec");

    assert!(ra.iter().all(|&r| (0.0..360.0).contains(&r)));
    assert!(dec.iter().all(|&d| (-90.0..=90.0).contains(&d)));

    // Crossed RA=0 westwards and RA=360 eastwards.
    assert!(ra[0] > 359.0);
    assert!(ra[1] < 1.0);

    // Crossed the poles: RA is rotated by 180 degrees.
    assert!(dec[2] > 89.0 && (ra[2] - 190.0).abs() < 1e-6);
    assert!(dec[3] < -89.0 && (ra[3] - 20.0).abs() < 1e-6);
}

/// Asserts that each Parquet file under `path` is sorted by catalogid.
fn assert_files_sorted_by_catalogid(path: &Path) {
    let files = parquet_files(path);
    assert!(!files.is_empty());

    for file in files {
        let catalogid = u64s(&read_parquet(&file), "catalogid");
        assert!(
            catalogid.is_sorted(),
            "{} is not sorted by catalogid.",
            file.display()
        );
    }
}

#[test]
fn test_phase_3_files_sorted_by_catalogid() {
    // The catalog and catalog_to files written in phase 3 are sorted by catalogid.
    let tmp = TempDir::new().unwrap();

    let (ra, dec) = random_patch(400, 10.0, 10.0, 2.0, 42);
    let cat_a = coords_df("a_id", arange(0, 400), ra.clone(), dec.clone());

    // Odd B targets are new and are added in phase 3 using the per-pixel path.
    let (ra_b, dec_b) = even_match_odd_far(&ra, &dec);
    let cat_b = coords_df("b_id", arange(0, 400), ra_b, dec_b);

    let hats_a = make_hats(tmp.path(), "cat_a", &cat_a, "a_id");
    let hats_b = make_hats(tmp.path(), "cat_b", &cat_b, "b_id");

    let mut xm = make_xmatch(tmp.path(), "xmatch");
    add(&mut xm, &hats_a, named("cat_a"));
    add(&mut xm, &hats_b, named("cat_b"));
    run(&mut xm);

    assert_files_sorted_by_catalogid(&xm.path.join("catalog").join("dataset"));
    assert_files_sorted_by_catalogid(&xm.path.join("catalog_to_cat_a").join("dataset"));

    // catalog_to_cat_b also has the phase 2 files, which are sorted separately.
    let catalog_to_b = filter(
        &read_catalog_to(&xm, "cat_b"),
        col("added_by_phase").eq(lit(3)),
    );
    assert_eq!(catalog_to_b.height(), 200);
    for file in parquet_files(&xm.path.join("catalog_to_cat_b").join("dataset")) {
        let df = filter(&read_parquet(&file), col("added_by_phase").eq(lit(3)));
        assert!(u64s(&df, "catalogid").is_sorted());
    }
}

#[test]
fn test_phase_3_pixel_columns() {
    // Phase 3 on a second catalogue uses the pm, epoch and parallax columns.
    let tmp = TempDir::new().unwrap();

    let (ra, dec) = patch(200, 10.0, 10.0);
    let cat_a = coords_df("a_id", arange(0, 200), ra.clone(), dec.clone());

    // B targets are all far from A, so all are added in phase 3. B has a per-row epoch
    // and extra columns that phase 3 does not need.
    let (ra_b, dec_b) = offset_coords(&ra, &dec, 30.0);
    let epoch_b: Vec<f64> = (0..200)
        .map(|i| if i % 2 == 0 { 2000.0 } else { 2010.0 })
        .collect();
    let parallax_b: Vec<f64> = (0..200).map(|i| 0.1 + 9.9 * i as f64 / 199.0).collect();
    let cat_b = df!(
        "b_id" => arange(0, 200),
        "ra" => ra_b.clone(),
        "dec" => dec_b.clone(),
        "pmra" => vec![0.0f64; 200],
        "pmdec" => vec![100.0f64; 200],
        "ref_epoch" => epoch_b.clone(),
        "parallax" => parallax_b.clone(),
        "extra_float" => (0..200).map(|i| i as f64 * 1.5).collect::<Vec<_>>(),
        "extra_str" => (0..200).map(|i| format!("target_{i}")).collect::<Vec<_>>(),
    )
    .unwrap();

    let hats_a = make_hats(tmp.path(), "cat_a", &cat_a, "a_id");
    let opts = SchemaOptions {
        pm: true,
        epoch_column: Some("ref_epoch".into()),
        parallax: true,
        ..Default::default()
    };
    let hats_b = make_hats_with(tmp.path(), "cat_b", &cat_b, "b_id", &opts);

    let mut xm = make_xmatch(tmp.path(), "xmatch");
    add(&mut xm, &hats_a, named("cat_a"));
    add(&mut xm, &hats_b, named("cat_b"));
    run(&mut xm);

    let catalog = filter(&read_catalog(&xm), col("added_by").eq(lit("cat_b")));
    let catalog_to_b = read_catalog_to(&xm, "cat_b")
        .select(["catalogid", "b_id"])
        .unwrap();
    let catalog = sort(&join(&catalog, &catalog_to_b, "catalogid"), "b_id");
    assert_eq!(catalog.height(), 200);

    // Propagation uses the per-row epoch: 15.5 or 5.5 years at 100 mas/yr in Dec.
    let expected_dec: Vec<f64> = dec_b
        .iter()
        .zip(epoch_b.iter())
        .map(|(d, e)| d + (XMATCH_EPOCH as f64 - e) * 100.0 / 1000.0 / 3600.0)
        .collect();
    assert_allclose(&f64s(&catalog, "dec"), &expected_dec, 1e-9, 0.0);
    assert_allclose(&f64s(&catalog, "ra"), &ra_b, 1e-9, 0.0);

    assert_allclose(&f64s(&catalog, "pmdec"), &[100.0; 200], 0.0, 1e-6);
    assert_allclose(&f64s(&catalog, "parallax"), &parallax_b, 0.0, 1e-6);
}

#[test]
fn test_phase_1_missing_left_catalog_to() {
    // A join path is skipped if catalog_to_<left> does not exist.
    let tmp = TempDir::new().unwrap();

    let (ra, dec) = patch(100, 10.0, 10.0);
    let mut cat_a = coords_df("a_id", arange(0, 100), ra.clone(), dec.clone());
    cat_a
        .with_column(Column::new("r_ref".into(), arange(2000, 2100)))
        .unwrap();
    let cat_r = coords_df("r_id", arange(2000, 2100), ra, dec);

    let hats_a = make_hats(tmp.path(), "cat_a", &cat_a, "a_id");
    let hats_r = make_hats(tmp.path(), "cat_r", &cat_r, "r_id");

    let mut xm = make_xmatch(tmp.path(), "xmatch");
    add(&mut xm, &hats_a, named("cat_a"));
    run(&mut xm);

    std::fs::remove_dir_all(xm.path.join("catalog_to_cat_a")).unwrap();

    add(
        &mut xm,
        &hats_r,
        with_phases(
            "cat_r",
            &[2, 3],
            vec![json!({"left_catalogue": "cat_a", "left_on": "r_ref", "right_on": "r_id"})],
        ),
    );
    run(&mut xm);

    assert_eq!(read_catalog_to(&xm, "cat_r").height(), 0);
}

#[test]
fn test_describe() {
    // describe() counts the entries and matches of each catalogue and phase.
    let tmp = TempDir::new().unwrap();

    let (ra, dec) = patch(200, 10.0, 10.0);
    let cat_a = coords_df("a_id", arange(0, 200), ra.clone(), dec.clone());

    let (ra_b, dec_b) = offset_coords(&ra[..100], &dec[..100], 0.3);
    let cat_b = coords_df("b_id", arange(0, 100), ra_b, dec_b);

    let mut xm = make_xmatch(tmp.path(), "xmatch");
    let hats_a = make_hats(tmp.path(), "cat_a", &cat_a, "a_id");
    let hats_b = make_hats(tmp.path(), "cat_b", &cat_b, "b_id");
    add(&mut xm, &hats_a, named("cat_a"));
    add(&mut xm, &hats_b, named("cat_b"));
    run(&mut xm);

    let describe = xm.describe().unwrap();
    assert_eq!(strs(&describe, "catalogue"), vec!["cat_a", "cat_b"]);
    assert_eq!(u64s(&describe, "n_rows"), vec![200, 100]);

    for (name, pk) in [("cat_a", "a_id"), ("cat_b", "b_id")] {
        let catalog_to = read_catalog_to(&xm, name);
        let row = filter(&describe, col("catalogue").eq(lit(name)));
        let phases: std::collections::BTreeSet<i64> = i64_set(&catalog_to, "added_by_phase");
        for phase in phases {
            let in_phase = filter(&catalog_to, col("added_by_phase").eq(lit(phase)));
            let matched = i64_set(&filter(&in_phase, col("best")), pk).len() as u64;
            assert_eq!(
                u64s(&row, &format!("phase_{phase}_entries")),
                vec![in_phase.height() as u64]
            );
            assert_eq!(u64s(&row, &format!("phase_{phase}_matched")), vec![matched]);
        }
    }
}

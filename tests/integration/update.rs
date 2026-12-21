/*
 *  @Author: José Sánchez-Gallego (gallegoj@uw.edu)
 *  @Date: 2026-12-06
 *  @Filename: update.rs
 *  @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)
 */

//! Tests for updating the last catalogue of a product with new rows.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use polars::prelude::*;
use serde_json::json;
use tempfile::TempDir;
use xmatch_rs::xmatch::XMatch;
use xmatch_rs::xmatch::models::JoinPathModel;
use xmatch_rs::xmatch::product::{AddCatalogueOptions, RunOptions, UpdateCatalogueOptions};

use crate::common::*;

/// Options to add a catalogue with a name.
fn named(name: &str) -> AddCatalogueOptions {
    AddCatalogueOptions {
        name: Some(name.to_string()),
        ..Default::default()
    }
}

/// Options to update a catalogue from a new HATS collection.
fn from_hats(hats_path: &Path) -> UpdateCatalogueOptions {
    UpdateCatalogueOptions {
        hats_path: Some(hats_path.to_path_buf()),
        ..Default::default()
    }
}

/// Catalogue A (100 rows) and catalogue B (100 rows). Even B rows match A; odd ones are
/// 30 arcsec away and are new targets.
struct Catalogues {
    ra: Vec<f64>,
    dec: Vec<f64>,
    cat_b: DataFrame,
    hats_a: PathBuf,
    hats_b: PathBuf,
}

fn catalogues(root: &Path) -> Catalogues {
    let (ra, dec) = patch(100, 10.0, 10.0);
    let cat_a = coords_df("a_id", arange(0, 100), ra.clone(), dec.clone());

    let (ra_b, dec_b) = even_match_odd_far(&ra, &dec);
    let cat_b = coords_df("b_id", arange(0, 100), ra_b, dec_b);

    Catalogues {
        hats_a: make_hats(root, "cat_a", &cat_a, "a_id"),
        hats_b: make_hats(root, "cat_b", &cat_b, "b_id"),
        ra,
        dec,
        cat_b,
    }
}

/// Returns catalogue B with 50 new rows (`b_id` 100-149). The first 25 match the odd rows
/// 1-49 of A, which no B row matched. The last 25 are 60 arcsec away from the odd rows
/// 51-99 of A (30 arcsec away from the B rows there) and are new targets.
fn updated_b(cats: &Catalogues) -> DataFrame {
    let mut ra_new = Vec::new();
    let mut dec_new = Vec::new();
    for (ii, idx) in (1..100).step_by(2).enumerate() {
        let offset = if ii < 25 { 0.3 } else { 60.0 };
        ra_new.push(cats.ra[idx]);
        dec_new.push(cats.dec[idx] + offset / 3600.0);
    }

    let new_rows = coords_df("b_id", arange(100, 150), ra_new, dec_new);
    cats.cat_b.vstack(&new_rows).unwrap()
}

/// Creates and runs a product with catalogues A and B.
fn build(root: &Path, cats: &Catalogues) -> XMatch {
    let mut xm = make_xmatch(root, "xmatch");
    xm.add_catalogue(&cats.hats_a, named("cat_a")).unwrap();
    xm.add_catalogue(&cats.hats_b, named("cat_b")).unwrap();
    run(&mut xm);
    xm
}

/// Reads all the rows in a list of files.
fn read_files(files: &[PathBuf]) -> DataFrame {
    let frames: Vec<DataFrame> = files.iter().map(|file| read_parquet(file)).collect();
    let mut frames = frames.into_iter();
    let mut df = frames.next().unwrap();
    for frame in frames {
        df.vstack_mut(&frame).unwrap();
    }
    df
}

#[test]
fn test_update_catalogue() {
    let tmp = TempDir::new().unwrap();
    let cats = catalogues(tmp.path());
    let mut xm = build(tmp.path(), &cats);

    assert_eq!(read_catalog(&xm).height(), 150);
    let a_before = sdss_ids_by_member(&xm, "cat_a", "a_id");
    let b_before = sdss_ids_by_member(&xm, "cat_b", "b_id");

    let hats_b2 = make_hats(tmp.path(), "cat_b_v2", &updated_b(&cats), "b_id");
    let update = xm
        .update_catalogue("cat_b", from_hats(&hats_b2))
        .unwrap()
        .clone();

    assert_eq!(update.update, 1);
    assert_eq!(
        update.previous_hats_path,
        cats.hats_b.canonicalize().unwrap()
    );
    assert!(xm.path.join(&update.files_snapshot).exists());

    // The update is persisted and the phases are marked as incomplete.
    let xm_read = XMatch::open(&xm.path).unwrap();
    let cat_b = xm_read.catalogue("cat_b").unwrap();
    assert!(!cat_b.complete);
    assert!(cat_b.phases.iter().all(|phase| !phase.complete));
    assert_eq!(cat_b.hats_path, hats_b2.canonicalize().unwrap());
    assert_eq!(cat_b.updates, vec![update]);
    assert!(xm_read.catalogue("cat_a").unwrap().complete);

    run(&mut xm);
    assert!(xm.catalogue("cat_b").unwrap().complete);
    assert!(!xm.has_pending_targets().unwrap());

    // 25 new targets.
    let catalog = read_catalog(&xm);
    assert_eq!(catalog.height(), 175);
    assert_eq!(n_unique(&catalog, "catalogid"), 175);

    // Existing targets keep their catalogids.
    assert_eq!(sdss_ids_by_member(&xm, "cat_a", "a_id"), a_before);
    let b_after = sdss_ids_by_member(&xm, "cat_b", "b_id");
    let b_old: BTreeMap<i64, u64> = b_after
        .iter()
        .filter(|(b_id, _)| **b_id < 100)
        .map(|(b_id, sdss_id)| (*b_id, *sdss_id))
        .collect();
    assert_eq!(b_old, b_before);

    // The first 25 new rows are associated with the odd rows of A.
    for (ii, a_id) in (1..50).step_by(2).enumerate() {
        assert_eq!(b_after[&(100 + ii as i64)], a_before[&a_id]);
    }

    // Each B row is associated once.
    let catalog_to_b = read_catalog_to(&xm, "cat_b");
    assert_eq!(catalog_to_b.height(), 150);
    assert_eq!(i64_set(&catalog_to_b, "b_id"), range_set(0, 150));

    // The lineage has the new targets.
    let lineage = read_lineage(&xm);
    assert_eq!(lineage.height(), 175);

    xm.check_phase_4(None).unwrap();

    // The files of the update only contain the new rows.
    let files = xm.update_files("cat_b", 1).unwrap();
    let new_catalog = read_files(&files.catalog);
    assert_eq!(new_catalog.height(), 25);
    assert_eq!(strs(&new_catalog, "added_by"), vec!["cat_b"; 25]);

    let new_catalog_to = read_files(&files.catalog_to);
    assert_eq!(i64_set(&new_catalog_to, "b_id"), range_set(100, 150));
    assert_eq!(new_catalog_to.height(), 50);

    // Running again does nothing.
    run(&mut xm);
    assert_eq!(read_catalog(&xm).height(), 175);
}

#[test]
fn test_update_phase_1_not_duplicated() {
    // Associations from phase 1 before the update are not added again.
    let tmp = TempDir::new().unwrap();

    let (ra, dec) = patch(100, 10.0, 10.0);
    let cat_a = coords_df("a_id", arange(0, 100), ra.clone(), dec.clone());

    let make_b = |n: usize| {
        let mut cat_b = coords_df(
            "b_id",
            arange(1000, 1000 + n as i64),
            ra[..n].to_vec(),
            dec[..n].to_vec(),
        );
        cat_b
            .with_column(Column::new("a_ref".into(), arange(0, n as i64)))
            .unwrap();
        cat_b
    };

    let hats_a = make_hats(tmp.path(), "cat_a", &cat_a, "a_id");
    let hats_b = make_hats(tmp.path(), "cat_b", &make_b(50), "b_id");
    let hats_b2 = make_hats(tmp.path(), "cat_b_v2", &make_b(100), "b_id");

    let mut xm = make_xmatch(tmp.path(), "xmatch");
    xm.add_catalogue(&hats_a, named("cat_a")).unwrap();
    xm.add_catalogue(
        &hats_b,
        AddCatalogueOptions {
            name: Some("cat_b".into()),
            skip_phases: vec![2, 3],
            join_paths: vec![
                serde_json::from_value::<JoinPathModel>(
                    json!({"left_catalogue": "cat_a", "left_on": "a_id", "right_on": "a_ref"}),
                )
                .unwrap(),
            ],
            ..Default::default()
        },
    )
    .unwrap();
    run(&mut xm);
    assert_eq!(read_catalog_to(&xm, "cat_b").height(), 50);

    xm.update_catalogue("cat_b", from_hats(&hats_b2)).unwrap();
    run(&mut xm);

    let catalog_to_b = read_catalog_to(&xm, "cat_b");
    assert_eq!(catalog_to_b.height(), 100);
    assert_eq!(i64_set(&catalog_to_b, "b_id"), range_set(1000, 1100));
    assert_eq!(n_unique(&catalog_to_b, "catalogid"), 100);

    xm.check_phase_4(None).unwrap();
}

#[test]
fn test_update_only_last_catalogue() {
    let tmp = TempDir::new().unwrap();
    let cats = catalogues(tmp.path());
    let mut xm = build(tmp.path(), &cats);

    let err = xm
        .update_catalogue("cat_a", UpdateCatalogueOptions::default())
        .unwrap_err();
    assert!(
        err.to_string()
            .contains("Only the last catalogue in the product (\"cat_b\")"),
        "{err:#}"
    );

    let err = xm
        .update_catalogue("cat_c", UpdateCatalogueOptions::default())
        .unwrap_err();
    assert!(err.to_string().contains("not found"), "{err:#}");

    // Nothing changed.
    let xm = XMatch::open(&xm.path).unwrap();
    assert!(xm.model.catalogues.iter().all(|cat| cat.complete));
    assert!(xm.model.catalogues.iter().all(|cat| cat.updates.is_empty()));
    assert!(!xm.path.join("updates").exists());
}

#[test]
fn test_update_requires_complete_and_phase_4() {
    let tmp = TempDir::new().unwrap();
    let cats = catalogues(tmp.path());

    let mut xm = make_xmatch(tmp.path(), "xmatch");
    xm.add_catalogue(&cats.hats_a, named("cat_a")).unwrap();
    xm.add_catalogue(&cats.hats_b, named("cat_b")).unwrap();

    let err = xm
        .update_catalogue("cat_b", UpdateCatalogueOptions::default())
        .unwrap_err();
    assert!(err.to_string().contains("is not complete"), "{err:#}");

    xm.run(&RunOptions {
        run_phase_4: false,
        ..run_options()
    })
    .unwrap();

    let err = xm
        .update_catalogue("cat_b", UpdateCatalogueOptions::default())
        .unwrap_err();
    assert!(
        err.to_string().contains("provisional catalogids"),
        "{err:#}"
    );

    xm.run_phase_4(None, false).unwrap();
    xm.update_catalogue("cat_b", UpdateCatalogueOptions::default())
        .unwrap();
}

#[test]
fn test_update_schema_changed() {
    let tmp = TempDir::new().unwrap();
    let cats = catalogues(tmp.path());
    let mut xm = build(tmp.path(), &cats);

    let mut cat_b2 = updated_b(&cats);
    let n_rows = cat_b2.height();
    cat_b2
        .with_column(Column::new("pmra".into(), vec![0.0; n_rows]))
        .unwrap();
    cat_b2
        .with_column(Column::new("pmdec".into(), vec![0.0; n_rows]))
        .unwrap();
    let hats_b2 = make_hats_with(
        tmp.path(),
        "cat_b_v2",
        &cat_b2,
        "b_id",
        &SchemaOptions {
            pm: true,
            ..Default::default()
        },
    );

    let err = xm
        .update_catalogue("cat_b", from_hats(&hats_b2))
        .unwrap_err();
    assert!(err.to_string().contains("pmra_column"), "{err:#}");

    let xm = XMatch::open(&xm.path).unwrap();
    let cat_b = xm.catalogue("cat_b").unwrap();
    assert!(cat_b.complete);
    assert!(cat_b.updates.is_empty());
    assert_eq!(cat_b.hats_path, cats.hats_b.canonicalize().unwrap());
}

#[test]
fn test_update_files_multiple_updates() {
    let tmp = TempDir::new().unwrap();
    let cats = catalogues(tmp.path());
    let mut xm = build(tmp.path(), &cats);

    // First update: the rows that match A. Second update: the new targets.
    let cat_b2 = updated_b(&cats);
    let hats_b2 = make_hats(tmp.path(), "cat_b_v2", &cat_b2.head(Some(125)), "b_id");
    let hats_b3 = make_hats(tmp.path(), "cat_b_v3", &cat_b2, "b_id");

    xm.update_catalogue("cat_b", from_hats(&hats_b2)).unwrap();
    run(&mut xm);
    xm.update_catalogue("cat_b", from_hats(&hats_b3)).unwrap();
    run(&mut xm);

    assert_eq!(read_catalog(&xm).height(), 175);
    assert_eq!(xm.catalogue("cat_b").unwrap().updates.len(), 2);

    let files_1 = xm.update_files("cat_b", 1).unwrap();
    assert!(files_1.catalog.is_empty());
    assert_eq!(
        i64_set(&read_files(&files_1.catalog_to), "b_id"),
        range_set(100, 125)
    );

    let files_2 = xm.update_files("cat_b", 2).unwrap();
    assert_eq!(read_files(&files_2.catalog).height(), 25);
    assert_eq!(
        i64_set(&read_files(&files_2.catalog_to), "b_id"),
        range_set(125, 150)
    );

    let err = xm.update_files("cat_b", 3).unwrap_err();
    assert!(
        err.to_string().contains("does not have an update 3"),
        "{err:#}"
    );

    xm.check_phase_4(None).unwrap();

    // After adding a catalogue, the files of the updates cannot be separated.
    let (ra_c, dec_c) = random_patch(10, 30.0, 30.0, 1.0, 7);
    let cat_c = coords_df("c_id", arange(0, 10), ra_c, dec_c);
    let hats_c = make_hats(tmp.path(), "cat_c", &cat_c, "c_id");
    xm.add_catalogue(&hats_c, named("cat_c")).unwrap();

    let err = xm.update_files("cat_b", 1).unwrap_err();
    assert!(
        err.to_string().contains("not the last catalogue"),
        "{err:#}"
    );

    // Deleting all the data of a catalogue clears its updates.
    xm.delete_catalogue_data("cat_c", None, true, false)
        .unwrap();
    xm.delete_catalogue_data("cat_b", None, false, true)
        .unwrap();
    assert!(xm.catalogue("cat_b").unwrap().updates.is_empty());
}

/// Catalogue C, with 20 rows. The first 10 match A and the last 10 are new targets.
fn catalogue_c(root: &Path, cats: &Catalogues) -> PathBuf {
    let (mut ra_c, mut dec_c) = random_patch(10, 30.0, 30.0, 1.0, 7);
    ra_c.splice(0..0, cats.ra[..10].iter().copied());
    dec_c.splice(0..0, cats.dec[..10].iter().map(|dec| dec + 0.3 / 3600.0));
    make_hats(
        root,
        "cat_c",
        &coords_df("c_id", arange(0, 20), ra_c, dec_c),
        "c_id",
    )
}

/// Checks that update 1 of catalogue C has all its rows and nothing else.
fn check_c_files(xm: &XMatch) {
    let files = xm.update_files("cat_c", 1).unwrap();
    let new_catalog = read_files(&files.catalog);
    assert_eq!(strs(&new_catalog, "added_by"), vec!["cat_c"; 10]);

    let new_catalog_to = read_files(&files.catalog_to);
    assert_eq!(new_catalog_to.height(), 20);
    assert_eq!(i64_set(&new_catalog_to, "c_id"), range_set(0, 20));
}

#[test]
fn test_add_to_finished_product() {
    let tmp = TempDir::new().unwrap();
    let cats = catalogues(tmp.path());
    let mut xm = build(tmp.path(), &cats);

    // Catalogues in the initial run are not recorded as updates.
    assert!(xm.model.catalogues.iter().all(|cat| cat.updates.is_empty()));
    let a_before = sdss_ids_by_member(&xm, "cat_a", "a_id");

    let hats_c = catalogue_c(tmp.path(), &cats);
    xm.add_catalogue(&hats_c, named("cat_c")).unwrap();
    run(&mut xm);

    let updates = XMatch::open(&xm.path)
        .unwrap()
        .catalogue("cat_c")
        .unwrap()
        .updates
        .clone();
    assert_eq!(updates.len(), 1);
    assert_eq!(updates[0].update, 1);
    assert!(updates[0].added);

    assert_eq!(read_catalog(&xm).height(), 160);
    assert_eq!(sdss_ids_by_member(&xm, "cat_a", "a_id"), a_before);
    check_c_files(&xm);
    xm.check_phase_4(None).unwrap();

    // Updating the catalogue is now update 2, and the files of the addition do not change.
    xm.update_catalogue("cat_c", UpdateCatalogueOptions::default())
        .unwrap();
    let updates = &xm.catalogue("cat_c").unwrap().updates;
    assert_eq!(updates[1].update, 2);
    assert!(!updates[1].added);
    run(&mut xm);
    check_c_files(&xm);
    assert!(xm.update_files("cat_c", 2).unwrap().catalog_to.is_empty());

    // The addition is recorded again if the data is deleted and the catalogue run again.
    xm.delete_catalogue_data("cat_c", None, false, false)
        .unwrap();
    assert!(xm.catalogue("cat_c").unwrap().updates.is_empty());
    run(&mut xm);
    assert_eq!(xm.catalogue("cat_c").unwrap().updates.len(), 1);
    check_c_files(&xm);
}

#[test]
fn test_add_to_finished_product_resumed() {
    // The snapshot is not taken again if the run is resumed after some phases are complete.
    let tmp = TempDir::new().unwrap();
    let cats = catalogues(tmp.path());
    let mut xm = build(tmp.path(), &cats);

    let hats_c = catalogue_c(tmp.path(), &cats);
    xm.add_catalogue(&hats_c, named("cat_c")).unwrap();
    run(&mut xm);

    xm.delete_catalogue_data("cat_c", Some(3), false, false)
        .unwrap();
    run(&mut xm);
    assert_eq!(xm.catalogue("cat_c").unwrap().updates.len(), 1);
    check_c_files(&xm);
}

#[test]
fn test_add_several_or_unfinished_not_recorded() {
    let tmp = TempDir::new().unwrap();
    let cats = catalogues(tmp.path());
    let hats_c = catalogue_c(tmp.path(), &cats);

    // Two catalogues added to a finished product.
    let mut xm = make_xmatch(tmp.path(), "several");
    xm.add_catalogue(&cats.hats_a, named("cat_a")).unwrap();
    run(&mut xm);
    xm.add_catalogue(&cats.hats_b, named("cat_b")).unwrap();
    xm.add_catalogue(&hats_c, named("cat_c")).unwrap();
    run(&mut xm);
    assert!(xm.model.catalogues.iter().all(|cat| cat.updates.is_empty()));

    // Phase 4 had not run when the catalogue was added.
    let mut xm = make_xmatch(tmp.path(), "unfinished");
    xm.add_catalogue(&cats.hats_a, named("cat_a")).unwrap();
    xm.run(&RunOptions {
        run_phase_4: false,
        ..run_options()
    })
    .unwrap();
    xm.add_catalogue(&hats_c, named("cat_c")).unwrap();
    run(&mut xm);
    assert!(xm.model.catalogues.iter().all(|cat| cat.updates.is_empty()));
}

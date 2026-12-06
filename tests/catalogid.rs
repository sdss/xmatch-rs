/*
 *  @Author: José Sánchez-Gallego (gallegoj@uw.edu)
 *  @Date: 2026-12-05
 *  @Filename: catalogid.rs
 *  @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)
 */

//! Tests for the assignment of catalogids.

mod common;

use std::process::Command;

use polars::prelude::*;
use tempfile::TempDir;
use xmatch_rs::xmatch::XMatch;
use xmatch_rs::xmatch::models::CATALOG_SCHEMA;
use xmatch_rs::xmatch::product::AddCatalogueOptions;
use xmatch_rs::xmatch::tools::{
    PROVISIONAL_RUN_ID, RUN_ID_BIT_SHIFT, compose_catalogid, get_max_catalogid, is_valid_run_id,
    run_id_from_catalogid, sdss_id_from_catalogid,
};

use common::*;

/// Writes a catalog dataset with the given catalogids in a single file.
fn write_catalog(xm: &XMatch, catalogids: Vec<u64>) {
    let n = catalogids.len();
    let now = chrono::Utc::now().timestamp_millis();

    let df = df!(
        "catalogid" => catalogids,
        "_healpix_29" => vec![0u64; n],
        "ra" => vec![0.0f64; n],
        "dec" => vec![0.0f64; n],
        "pmra" => vec![None::<f32>; n],
        "pmdec" => vec![None::<f32>; n],
        "epoch" => vec![2015.5f32; n],
        "parallax" => vec![None::<f32>; n],
        "added_by" => vec!["test"; n],
        "added_on" => vec![now; n],
        "version" => vec!["test"; n],
    )
    .unwrap()
    .lazy()
    .cast(
        CATALOG_SCHEMA
            .iter()
            .map(|(name, dtype)| (name.as_str(), dtype.clone()))
            .collect(),
        true,
    )
    .collect()
    .unwrap();

    write_parquet(
        &df,
        &xm.path
            .join("catalog/dataset/Norder=5/Dir=0/Npix=0/part-00.parquet"),
    );
}

#[test]
fn test_get_max_catalogid_provisional() {
    // The maximum catalogid only considers provisional catalogids.
    let tmp = TempDir::new().unwrap();

    let base = PROVISIONAL_RUN_ID << RUN_ID_BIT_SHIFT;
    let stable = (100 << RUN_ID_BIT_SHIFT) + 1_000_000;

    let xm = make_xmatch(tmp.path(), "xmatch");
    write_catalog(&xm, vec![base + 5, stable, base + 9, base + 3]);

    assert_eq!(get_max_catalogid(xm.path.clone(), false).unwrap(), base + 9);
}

#[test]
fn test_get_max_catalogid_no_provisional() {
    // Without provisional catalogids, numbering starts at the provisional base.
    let tmp = TempDir::new().unwrap();

    let xm = make_xmatch(tmp.path(), "xmatch");
    write_catalog(&xm, vec![(100 << RUN_ID_BIT_SHIFT) + 1]);

    assert_eq!(
        get_max_catalogid(xm.path.clone(), false).unwrap(),
        PROVISIONAL_RUN_ID << RUN_ID_BIT_SHIFT
    );
}

#[test]
fn test_catalogid_helpers() {
    let sdss_id = (1u64 << 52) - 1;
    let catalogid = compose_catalogid(100, sdss_id);
    assert_eq!(catalogid, (100 << 53) | sdss_id);
    assert_eq!(sdss_id_from_catalogid(catalogid), sdss_id);
    assert_eq!(run_id_from_catalogid(catalogid), 100);

    assert!(!is_valid_run_id(99));
    assert!(is_valid_run_id(100));
    assert!(is_valid_run_id(1023));
    assert!(!is_valid_run_id(1024));
    assert!(!is_valid_run_id(PROVISIONAL_RUN_ID));
}

#[test]
fn test_catalogid_cache_two_products() {
    // Catalogids are unique when two xmatch products are run in one process.
    let tmp = TempDir::new().unwrap();

    let (ra, dec) = patch(200, 10.0, 10.0);
    let cat_a = coords_df("a_id", arange(0, 200), ra.clone(), dec.clone());
    let hats_a = make_hats(tmp.path(), "cat_a", &cat_a, "a_id");

    // A small catalogue for the first product.
    let cat_s = coords_df("s_id", arange(0, 50), ra[..50].to_vec(), dec[..50].to_vec());
    let hats_s = make_hats(tmp.path(), "cat_s", &cat_s, "s_id");

    // Even B targets are 0.3 arcsec from A and match in phase 2. Odd ones are 30 arcsec
    // away and are added in phase 3.
    let (ra_b, dec_b) = even_match_odd_far(&ra, &dec);
    let cat_b = coords_df("b_id", arange(0, 200), ra_b, dec_b);
    let hats_b = make_hats(tmp.path(), "cat_b", &cat_b, "b_id");

    // Product 2 is created in a different process so that this process does not know
    // about its catalogids.
    let path_2 = tmp.path().join("xmatch_2");
    let bin = env!("CARGO_BIN_EXE_xmatch-rs");

    let output = Command::new(bin)
        .arg("add")
        .arg(&path_2)
        .arg(&hats_a)
        .args(["--name", "cat_a", "--version", "test", "--epoch", "2015.5"])
        .args(["--pixelation-order", "5", "--run-id", "100"])
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");

    let output = Command::new(bin)
        .arg("run")
        .arg(&path_2)
        .args(["--quiet", "--no-log-file"])
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");

    // Product 1 uses the same run_id in this process.
    let mut xm_1 = make_xmatch(tmp.path(), "xmatch_1");
    xm_1.add_catalogue(
        &hats_s,
        AddCatalogueOptions {
            name: Some("cat_s".into()),
            ..Default::default()
        },
    )
    .unwrap();
    run(&mut xm_1);
    assert_eq!(read_catalog(&xm_1).height(), 50);

    // Now add B to product 2 in this process.
    let mut xm_2 = XMatch::open(&path_2).unwrap();
    xm_2.add_catalogue(
        &hats_b,
        AddCatalogueOptions {
            name: Some("cat_b".into()),
            query_radius: 1.0,
            ..Default::default()
        },
    )
    .unwrap();
    run(&mut xm_2);

    let catalog_2 = read_catalog(&xm_2);
    assert_eq!(catalog_2.height(), 300);
    assert_eq!(n_unique(&catalog_2, "catalogid"), 300);
}

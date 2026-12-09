/*
 *  @Author: José Sánchez-Gallego (gallegoj@uw.edu)
 *  @Date: 2026-12-05
 *  @Filename: phase_4.rs
 *  @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)
 */

//! Tests for phase 4 (stable catalogids).

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use polars::prelude::*;
use tempfile::TempDir;
use xmatch_rs::database::load::{LoadTableOptions, check_no_provisional_catalogids, load_table};
use xmatch_rs::healpix::ra_dec_to_healpix;
use xmatch_rs::xmatch::XMatch;
use xmatch_rs::xmatch::models::{
    BootstrapConfig, ExplicitLinks, Phase4Config, PkTranslation, XMatchModel,
};
use xmatch_rs::xmatch::product::{AddCatalogueOptions, NewProduct, RunOptions};
use xmatch_rs::xmatch::tools::{
    MINTED_HEALPIX_FLAG, PROVISIONAL_RUN_ID, compose_catalogid, sdss_id_from_catalogid,
};

use crate::common::*;

/// Options to build a product.
struct Build {
    run_id: i64,
    phase_4: Option<Phase4Config>,
    query_radius: f64,
    n_workers: Option<usize>,
}

impl Default for Build {
    fn default() -> Self {
        Self {
            run_id: XMATCH_RUN_ID,
            phase_4: None,
            query_radius: 1.0,
            n_workers: None,
        }
    }
}

/// Creates an empty product with a phase 4 configuration.
fn create_product(path: &Path, run_id: i64, phase_4: Option<Phase4Config>) -> XMatch {
    let mut xm = XMatch::create(
        path,
        NewProduct {
            plan: "test".into(),
            epoch: XMATCH_EPOCH,
            pixelation_order: XMATCH_ORDER,
            run_id,
        },
    )
    .unwrap();

    if phase_4.is_some() {
        xm.model.phase_4 = phase_4;
        xm.write().unwrap();
    }

    xm
}

/// Options to add a catalogue that skips phase 1.
fn skip_phase_1(name: &str, query_radius: f64, n_workers: Option<usize>) -> AddCatalogueOptions {
    AddCatalogueOptions {
        name: Some(name.into()),
        skip_phases: vec![1],
        query_radius,
        n_workers,
        ..Default::default()
    }
}

/// Creates and runs a cross-match product. `catalogues` are in priority order.
fn build_product(path: &Path, catalogues: &[(&str, &PathBuf)], build: Build) -> XMatch {
    let mut xm = create_product(path, build.run_id, build.phase_4);

    for (name, hats) in catalogues {
        xm.add_catalogue(
            hats,
            skip_phase_1(name, build.query_radius, build.n_workers),
        )
        .unwrap();
    }

    run(&mut xm);
    xm
}

/// Phase 4 configuration inheriting from a previous product.
fn from_previous(previous: &XMatch) -> Phase4Config {
    Phase4Config {
        previous_product: Some(previous.path.clone()),
        rows_per_bucket: 20,
        ..Default::default()
    }
}

/// Catalogue A and catalogue B. Even B rows match A; odd ones are new targets.
struct TwoCatalogues {
    cat_a: DataFrame,
    cat_b: DataFrame,
    hats_a: PathBuf,
    hats_b: PathBuf,
}

fn two_catalogues(root: &Path) -> TwoCatalogues {
    let (ra, dec) = patch(100, 10.0, 10.0);
    let cat_a = coords_df("a_id", arange(0, 100), ra.clone(), dec.clone());

    let (ra_b, dec_b) = even_match_odd_far(&ra, &dec);
    let cat_b = coords_df("b_id", arange(0, 100), ra_b, dec_b);

    let hats_a = make_hats(root, "cat_a", &cat_a, "a_id");
    let hats_b = make_hats(root, "cat_b", &cat_b, "b_id");

    TwoCatalogues {
        cat_a,
        cat_b,
        hats_a,
        hats_b,
    }
}

/// Returns a copy of a catalogue with the coordinates offset in Dec.
fn offset_df(df: &DataFrame, arcsec: f64) -> DataFrame {
    df.clone()
        .lazy()
        .with_column(col("dec") + lit(arcsec / 3600.0))
        .collect()
        .unwrap()
}

/// Returns the lineage rows with a status.
fn lineage_status(xm: &XMatch, status: &str) -> DataFrame {
    filter(&read_lineage(xm), col("status").eq(lit(status)))
}

/// Returns the unique values of a string column.
fn unique_strs(df: &DataFrame, name: &str) -> Vec<String> {
    strs(df, name)
        .into_iter()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}

/// Returns a translation of the primary keys of cat_b to cat_b2.
fn translation(path: &Path, order_by: Option<&str>) -> PkTranslation {
    PkTranslation {
        from: "cat_b".into(),
        to: "cat_b2".into(),
        path: path.to_path_buf(),
        old_column: "old".into(),
        new_column: "new".into(),
        order_by: order_by.map(String::from),
    }
}

/// Returns cat_b with the primary keys shifted by 1000.
fn rekey(cat_b: &DataFrame) -> DataFrame {
    cat_b
        .clone()
        .lazy()
        .with_column(col("b_id") + lit(1000i64))
        .collect()
        .unwrap()
}

/// Returns a model with catalogues b and c, read from YAML.
fn model_with_catalogues(names: &[&str]) -> XMatchModel {
    let catalogues: String = names
        .iter()
        .map(|name| {
            format!(
                "  - {{name: {name}, complete: false, hats_path: /{name}, primary_key: id, \
                 ra_column: ra, dec_column: dec}}\n"
            )
        })
        .collect();
    XMatchModel::from_yaml(&format!(
        "plan: test\nrun_id: 100\nepoch: 2016.0\npixelation_order: 5\ncatalogues:\n{catalogues}"
    ))
    .unwrap()
}

#[test]
fn test_model_migrates_run_id() {
    let tmp = TempDir::new().unwrap();
    let path = tmp.path().join("xmatch.yaml");

    let yaml = |run_id_b: i64| {
        format!(
            "plan: test\nepoch: 2016.0\npixelation_order: 5\ncatalogues:\n\
             - {{name: a, run_id: 120, complete: false, hats_path: /a, primary_key: id, \
             ra_column: ra, dec_column: dec}}\n\
             - {{name: b, run_id: {run_id_b}, complete: false, hats_path: /b, \
             primary_key: id, ra_column: ra, dec_column: dec}}\n"
        )
    };

    std::fs::write(&path, yaml(120)).unwrap();

    let model = XMatchModel::read(&path).unwrap();
    assert_eq!(model.run_id, 120);

    model.write(&path).unwrap();
    let written: serde_yaml::Value =
        serde_yaml::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    assert_eq!(written["run_id"].as_i64(), Some(120));
    for cat in written["catalogues"].as_sequence().unwrap() {
        assert!(cat.get("run_id").is_none());
    }

    std::fs::write(&path, yaml(121)).unwrap();
    let err = XMatchModel::read(&path).unwrap_err();
    assert!(format!("{err:#}").contains("different run_ids"), "{err:#}");
}

#[test]
fn test_invalid_run_id() {
    let tmp = TempDir::new().unwrap();

    for run_id in [99, 1024, 2047] {
        let result = XMatch::create(
            tmp.path().join(format!("xmatch_{run_id}")),
            NewProduct {
                plan: "test".into(),
                epoch: XMATCH_EPOCH,
                pixelation_order: XMATCH_ORDER,
                run_id,
            },
        );
        let err = result.unwrap_err();
        assert!(err.to_string().contains("Invalid run_id"), "{err}");
    }
}

#[test]
fn test_phase_4_config_rejects_chains() {
    let translation = |from: &str, to: &str| PkTranslation {
        from: from.into(),
        to: to.into(),
        path: "/x".into(),
        old_column: "a".into(),
        new_column: "b".into(),
        order_by: None,
    };

    let config = Phase4Config {
        pk_translations: vec![translation("a", "b"), translation("b", "c")],
        ..Default::default()
    };

    let err = config
        .validate(&model_with_catalogues(&["b", "c"]))
        .unwrap_err();
    assert!(err.to_string().contains("chained"), "{err}");
}

#[test]
fn test_phase_4_config_n_workers() {
    // Zero values are rejected by Phase4Config::validate (unit test in src/xmatch/models.rs).
    let tmp = TempDir::new().unwrap();
    let cats = two_catalogues(tmp.path());

    let xm = build_product(
        &tmp.path().join("v1"),
        &[("cat_a", &cats.hats_a), ("cat_b", &cats.hats_b)],
        Build {
            phase_4: Some(Phase4Config {
                n_workers: Some(2),
                ..Default::default()
            }),
            ..Default::default()
        },
    );
    assert!(!xm.has_pending_targets().unwrap());

    // The value is written to and read back from the YAML file.
    let yaml_path = xm.path.join("xmatch.yaml");
    let data: serde_yaml::Value =
        serde_yaml::from_str(&std::fs::read_to_string(&yaml_path).unwrap()).unwrap();
    assert_eq!(data["phase_4"]["n_workers"].as_i64(), Some(2));
    assert_eq!(
        XMatchModel::read(&yaml_path)
            .unwrap()
            .phase_4
            .unwrap()
            .n_workers,
        Some(2)
    );
}

#[test]
fn test_phase_4_new_product() {
    // Without links, every target gets a minted sdss_id.
    let tmp = TempDir::new().unwrap();
    let cats = two_catalogues(tmp.path());

    let xm = build_product(
        &tmp.path().join("v1"),
        &[("cat_a", &cats.hats_a), ("cat_b", &cats.hats_b)],
        Build::default(),
    );

    let catalog = read_catalog(&xm);
    assert_eq!(catalog.height(), 150);
    assert_eq!(run_ids(&catalog), BTreeSet::from([XMATCH_RUN_ID as u64]));
    assert!(!xm.has_pending_targets().unwrap());

    let sdss_ids: Vec<u64> = u64s(&catalog, "catalogid")
        .into_iter()
        .map(|c| c % RUN_ID_FACTOR)
        .collect();
    assert!(sdss_ids.iter().all(|&s| s >= MINTED_HEALPIX_FLAG));
    assert_eq!(sdss_ids.iter().collect::<BTreeSet<_>>().len(), 150);

    // The cell is the order-12 pixel of the position at id_epoch (no proper motions).
    let ra = f64s(&catalog, "ra");
    let dec = f64s(&catalog, "dec");
    for ii in 0..catalog.height() {
        let cell = (sdss_ids[ii] - MINTED_HEALPIX_FLAG) >> 24;
        assert_eq!(cell, ra_dec_to_healpix(ra[ii], dec[ii], 12));
    }

    // catalog_to tables point to the final catalogids.
    let catalogids: BTreeSet<u64> = u64s(&catalog, "catalogid").into_iter().collect();
    for name in ["cat_a", "cat_b"] {
        let catalog_to = read_catalog_to(&xm, name);
        assert_eq!(run_ids(&catalog_to), BTreeSet::from([XMATCH_RUN_ID as u64]));
        let ids: BTreeSet<u64> = u64s(&catalog_to, "catalogid").into_iter().collect();
        assert!(ids.is_subset(&catalogids));
    }

    let lineage = read_lineage(&xm);
    assert_eq!(lineage.height(), 150);
    assert_eq!(unique_strs(&lineage, "status"), vec!["new"]);
    assert_eq!(unique_strs(&lineage, "plan"), vec!["test"]);
    let lin_ids: BTreeSet<u64> = u64s(&lineage, "catalogid").into_iter().collect();
    assert_eq!(lin_ids, catalogids);

    xm.check_phase_4(None).unwrap();

    // Files are sorted by catalogid.
    for file in parquet_files(&xm.path.join("catalog_to_cat_b").join("dataset")) {
        assert!(u64s(&read_parquet(&file), "catalogid").is_sorted());
    }
}

#[test]
fn test_phase_4_deterministic() {
    // Final catalogids do not depend on the number of phase 3 workers.
    let tmp = TempDir::new().unwrap();
    let cats = two_catalogues(tmp.path());
    let list = [("cat_a", &cats.hats_a), ("cat_b", &cats.hats_b)];

    let xm_1 = build_product(
        &tmp.path().join("w1"),
        &list,
        Build {
            n_workers: Some(1),
            ..Default::default()
        },
    );
    let xm_8 = build_product(
        &tmp.path().join("w8"),
        &list,
        Build {
            n_workers: Some(8),
            ..Default::default()
        },
    );

    for (name, pk) in [("cat_a", "a_id"), ("cat_b", "b_id")] {
        assert_eq!(
            sdss_ids_by_member(&xm_1, name, pk),
            sdss_ids_by_member(&xm_8, name, pk)
        );
    }
}

#[test]
fn test_phase_4_max_rows_in_flight() {
    // Final catalogids do not depend on the row budget of the staging.
    let tmp = TempDir::new().unwrap();
    let cats = two_catalogues(tmp.path());
    let list = [("cat_a", &cats.hats_a), ("cat_b", &cats.hats_b)];

    let xm_default = build_product(&tmp.path().join("default"), &list, Build::default());
    let xm_small = build_product(
        &tmp.path().join("small"),
        &list,
        Build {
            phase_4: Some(Phase4Config {
                max_rows_in_flight: 1,
                ..Default::default()
            }),
            ..Default::default()
        },
    );

    for (name, pk) in [("cat_a", "a_id"), ("cat_b", "b_id")] {
        assert_eq!(
            sdss_ids_by_member(&xm_default, name, pk),
            sdss_ids_by_member(&xm_small, name, pk)
        );
    }

    xm_small.check_phase_4(None).unwrap();
}

#[test]
fn test_phase_4_idempotent() {
    // Rerunning on identical inputs keeps every sdss_id.
    let tmp = TempDir::new().unwrap();
    let cats = two_catalogues(tmp.path());
    let list = [("cat_a", &cats.hats_a), ("cat_b", &cats.hats_b)];

    let xm_1 = build_product(&tmp.path().join("v1"), &list, Build::default());
    let xm_2 = build_product(
        &tmp.path().join("v2"),
        &list,
        Build {
            run_id: 101,
            phase_4: Some(from_previous(&xm_1)),
            ..Default::default()
        },
    );

    for (name, pk) in [("cat_a", "a_id"), ("cat_b", "b_id")] {
        assert_eq!(
            sdss_ids_by_member(&xm_1, name, pk),
            sdss_ids_by_member(&xm_2, name, pk)
        );
    }

    assert_eq!(run_ids(&read_catalog(&xm_2)), BTreeSet::from([101]));

    let lineage = read_lineage(&xm_2);
    assert_eq!(unique_strs(&lineage, "status"), vec!["carried"]);
    assert_eq!(lineage.height(), 150);
    assert!(i64s(&lineage, "n_members_lost").into_iter().all(|n| n == 0));

    xm_2.check_phase_4(None).unwrap();

    // A previous sdss_id that is neither carried nor retired breaks the invariants.
    let counts_path = xm_2.path.join("links").join("member_counts");
    let counts = read_dataset(&counts_path);
    let max_prev = u64s(&counts, "prev_sdss_id").into_iter().max().unwrap();
    let orphan = counts
        .head(Some(1))
        .lazy()
        .with_column(
            lit(Scalar::new(
                DataType::UInt64,
                AnyValue::UInt64(max_prev + 1),
            ))
            .alias("prev_sdss_id"),
        )
        .collect()
        .unwrap();
    write_parquet(&orphan, &counts_path.join("orphan.parquet"));

    let err = xm_2.check_phase_4(Some(2)).unwrap_err();
    assert!(
        format!("{err:#}").contains("neither carried nor retired"),
        "{err:#}"
    );
}

#[test]
fn test_phase_4_coordinate_shift() {
    // Inheritance goes through members, so a small shift keeps every sdss_id.
    let tmp = TempDir::new().unwrap();
    let cats = two_catalogues(tmp.path());

    let xm_1 = build_product(
        &tmp.path().join("v1"),
        &[("cat_a", &cats.hats_a), ("cat_b", &cats.hats_b)],
        Build::default(),
    );

    let hats_a2 = make_hats(tmp.path(), "cat_a2", &offset_df(&cats.cat_a, 0.1), "a_id");

    let xm_2 = build_product(
        &tmp.path().join("v2"),
        &[("cat_a", &hats_a2), ("cat_b", &cats.hats_b)],
        Build {
            run_id: 101,
            phase_4: Some(from_previous(&xm_1)),
            ..Default::default()
        },
    );

    for (name, pk) in [("cat_a", "a_id"), ("cat_b", "b_id")] {
        assert_eq!(
            sdss_ids_by_member(&xm_1, name, pk),
            sdss_ids_by_member(&xm_2, name, pk)
        );
    }
}

#[test]
fn test_phase_4_new_top_priority_catalogue() {
    // A new top-priority catalogue inherits through the members that join it.
    let tmp = TempDir::new().unwrap();
    let cats = two_catalogues(tmp.path());

    let xm_1 = build_product(
        &tmp.path().join("v1"),
        &[("cat_a", &cats.hats_a), ("cat_b", &cats.hats_b)],
        Build::default(),
    );

    // The new catalogue shares the positions of A, offset by 0.2 arcsec.
    let (ra, dec) = offset_coords(&f64s(&cats.cat_a, "ra"), &f64s(&cats.cat_a, "dec"), 0.2);
    let cat_n = coords_df("n_id", arange(5000, 5100), ra, dec);
    let hats_n = make_hats(tmp.path(), "cat_n", &cat_n, "n_id");

    let xm_2 = build_product(
        &tmp.path().join("v2"),
        &[
            ("cat_n", &hats_n),
            ("cat_a", &cats.hats_a),
            ("cat_b", &cats.hats_b),
        ],
        Build {
            run_id: 101,
            phase_4: Some(from_previous(&xm_1)),
            ..Default::default()
        },
    );

    let mut prev: BTreeSet<u64> = sdss_ids_by_member(&xm_1, "cat_a", "a_id")
        .into_values()
        .collect();
    prev.extend(sdss_ids_by_member(&xm_1, "cat_b", "b_id").into_values());

    let current: BTreeSet<u64> = u64s(&read_catalog(&xm_2), "catalogid")
        .into_iter()
        .map(|c| c % RUN_ID_FACTOR)
        .collect();
    let kept = prev.intersection(&current).count();
    assert!(kept as f64 / prev.len() as f64 >= 0.99);

    // Targets led by the new catalogue carry the sdss_id of their A member.
    assert_eq!(
        sdss_ids_by_member(&xm_1, "cat_a", "a_id"),
        sdss_ids_by_member(&xm_2, "cat_a", "a_id")
    );

    xm_2.check_phase_4(None).unwrap();
}

#[test]
fn test_phase_4_blend() {
    // A larger match radius blends B targets into A targets.
    let tmp = TempDir::new().unwrap();
    let cats = two_catalogues(tmp.path());
    let list = [("cat_a", &cats.hats_a), ("cat_b", &cats.hats_b)];

    let xm_1 = build_product(&tmp.path().join("v1"), &list, Build::default());

    let xm_2 = build_product(
        &tmp.path().join("v2"),
        &list,
        Build {
            run_id: 101,
            query_radius: 40.0,
            phase_4: Some(from_previous(&xm_1)),
            ..Default::default()
        },
    );

    let sdss_a_1 = sdss_ids_by_member(&xm_1, "cat_a", "a_id");
    let sdss_b_1 = sdss_ids_by_member(&xm_1, "cat_b", "b_id");

    assert_eq!(read_catalog(&xm_2).height(), 100);
    assert_eq!(sdss_ids_by_member(&xm_2, "cat_a", "a_id"), sdss_a_1);

    let blended = lineage_status(&xm_2, "blended");
    assert_eq!(blended.height(), 50);

    // Each odd B target is blended into the A target it now belongs to.
    let related: BTreeMap<u64, u64> = u64s(&blended, "sdss_id")
        .into_iter()
        .zip(u64s(&blended, "related_sdss_id"))
        .collect();
    for b_id in (1..100).step_by(2) {
        assert_eq!(related.get(&sdss_b_1[&b_id]), Some(&sdss_a_1[&b_id]));
    }

    xm_2.check_phase_4(None).unwrap();
}

#[test]
fn test_phase_4_rekeyed_catalogue() {
    // A re-keyed catalogue loses its sdss_ids unless a pk translation is given.
    let tmp = TempDir::new().unwrap();
    let cats = two_catalogues(tmp.path());

    let xm_1 = build_product(
        &tmp.path().join("v1"),
        &[("cat_a", &cats.hats_a), ("cat_b", &cats.hats_b)],
        Build::default(),
    );
    let sdss_b_1 = sdss_ids_by_member(&xm_1, "cat_b", "b_id");

    let hats_b2 = make_hats(tmp.path(), "cat_b2", &rekey(&cats.cat_b), "b_id");
    let list = [("cat_a", &cats.hats_a), ("cat_b2", &hats_b2)];

    // Without a translation the B-led targets vanish.
    let xm_2 = build_product(
        &tmp.path().join("v2"),
        &list,
        Build {
            run_id: 101,
            phase_4: Some(from_previous(&xm_1)),
            ..Default::default()
        },
    );

    let vanished: BTreeSet<u64> = u64s(&lineage_status(&xm_2, "vanished"), "sdss_id")
        .into_iter()
        .collect();
    let expected: BTreeSet<u64> = (1..100).step_by(2).map(|b| sdss_b_1[&b]).collect();
    assert_eq!(vanished, expected);

    // With a translation they are carried. The extra row makes the table one-to-many,
    // resolved with order_by.
    let mut old = arange(0, 100);
    old.push(1);
    let mut new = arange(1000, 1100);
    new.push(999_999);
    let mut dist = vec![0.1f64; 100];
    dist.push(5.0);
    let table_path = tmp.path().join("translation.parquet");
    write_parquet(
        &df!("old" => old, "new" => new, "dist" => dist).unwrap(),
        &table_path,
    );

    let xm_3 = build_product(
        &tmp.path().join("v3"),
        &list,
        Build {
            run_id: 102,
            phase_4: Some(Phase4Config {
                pk_translations: vec![translation(&table_path, Some("dist"))],
                ..from_previous(&xm_1)
            }),
            ..Default::default()
        },
    );

    let sdss_b_3: BTreeMap<i64, u64> = sdss_ids_by_member(&xm_3, "cat_b2", "b_id")
        .into_iter()
        .map(|(b_id, s)| (b_id - 1000, s))
        .collect();
    assert_eq!(sdss_b_3, sdss_b_1);
    assert_eq!(lineage_status(&xm_3, "vanished").height(), 0);

    // The links of the translated rows are flagged and the lead stays the lead.
    let links = read_dataset(&xm_3.path.join("links").join("cat_b2").join("dataset"));
    assert!(bools(&links, "translated").into_iter().all(|t| t));
    let odd = filter(&links, (col("pk") % lit(2)).eq(lit(1)));
    assert!(odd.height() > 0);
    assert!(bools(&odd, "prev_was_lead").into_iter().all(|l| l));

    // Without order_by the one-to-many table is an error.
    let mut xm_4 = create_product(&tmp.path().join("v4"), 103, None);
    xm_4.model.phase_4 = Some(Phase4Config {
        pk_translations: vec![translation(&table_path, None)],
        ..from_previous(&xm_1)
    });
    xm_4.add_catalogue(
        &cats.hats_a,
        AddCatalogueOptions {
            name: Some("cat_a".into()),
            ..Default::default()
        },
    )
    .unwrap();
    xm_4.add_catalogue(&hats_b2, skip_phase_1("cat_b2", 1.0, None))
        .unwrap();

    let err = xm_4.build_links(false, None).unwrap_err();
    assert!(
        format!("{err:#}").contains("maps to several new pks"),
        "{err:#}"
    );
}

#[test]
fn test_phase_4_incremental() {
    // Adding a catalogue to a stabilised product does not change existing IDs.
    let tmp = TempDir::new().unwrap();
    let cats = two_catalogues(tmp.path());

    let mut xm = build_product(
        &tmp.path().join("v1"),
        &[("cat_a", &cats.hats_a)],
        Build::default(),
    );
    let before = sdss_ids_by_member(&xm, "cat_a", "a_id");
    let cells_path = xm.path.join("phase_4_state").join("id_cells.parquet");
    let cells_before = read_parquet(&cells_path);

    xm.add_catalogue(&cats.hats_b, skip_phase_1("cat_b", 1.0, None))
        .unwrap();
    run(&mut xm);

    assert_eq!(sdss_ids_by_member(&xm, "cat_a", "a_id"), before);

    let catalog = read_catalog(&xm);
    assert_eq!(catalog.height(), 150);
    assert_eq!(n_unique(&catalog, "catalogid"), 150);

    let cells_after = read_parquet(&cells_path);
    let sum = |df: &DataFrame| u64s(df, "next_index").into_iter().sum::<u64>();
    assert_eq!(sum(&cells_after), 150);
    assert_eq!(sum(&cells_before), 100);

    xm.check_phase_4(None).unwrap();
}

#[test]
fn test_phase_4_bootstrap() {
    // Bootstrap links from a copy of sdss_id_to_catalog.
    let tmp = TempDir::new().unwrap();

    let (ra, dec) = patch(10, 10.0, 10.0);
    let cat_a = coords_df("a_id", arange(0, 10), ra.clone(), dec.clone());
    let (ra_b, dec_b) = offset_coords(&ra, &dec, 0.3);
    let cat_b = coords_df("b_id", arange(0, 10), ra_b, dec_b);
    let hats_a = make_hats(tmp.path(), "cat_a", &cat_a, "a_id");
    let hats_b = make_hats(tmp.path(), "cat_b", &cat_b, "b_id");

    // Rows:
    //  - sdss_id 1 through v1 and v0.5.
    //  - sdss_id 2: the lead table is not in the run, the lead falls back to priority.
    //  - sdss_ids 3 and 4: n_associated = 2.
    //  - sdss_id 6: the lead is the 2MASS row.
    //  - sdss_id 7: only known through a catalogue not in the run.
    let view = df!(
        "sdss_id" => [1i64, 1, 2, 3, 4, 6, 7],
        "catalogid" => [5001i64, 3001, 5002, 5003, 5003, 5006, 5007],
        "version_id" => [31i16, 25, 31, 31, 31, 31, 31],
        "lead" => ["gaia", "gaia", "tic_v8", "gaia", "gaia", "twomass", "tic_v8"],
        "gaia__a_id" => [Some(0i64), Some(0), Some(1), Some(2), Some(2), Some(3), None],
        "twomass__b_id" => [Some(0i64), None, Some(1), None, None, Some(3), None],
        "tic_v8__id" => [None, None, Some(77i64), None, None, None, Some(78)],
    )
    .unwrap();
    let view_path = tmp.path().join("sdss_id_to_catalog.parquet");
    write_parquet(&view, &view_path);

    let config = Phase4Config {
        bootstrap: Some(BootstrapConfig {
            sdss_id_to_catalog: view_path,
            column_map: BTreeMap::from([
                ("gaia__a_id".into(), "cat_a".into()),
                ("twomass__b_id".into(), "cat_b".into()),
                ("tic_v8__id".into(), "tic_v8".into()),
            ]),
        }),
        rows_per_bucket: 3,
        ..Default::default()
    };

    let xm = build_product(
        &tmp.path().join("xmatch"),
        &[("cat_a", &hats_a), ("cat_b", &hats_b)],
        Build {
            phase_4: Some(config),
            ..Default::default()
        },
    );

    let links_a = read_dataset(&xm.path.join("links").join("cat_a").join("dataset"));
    let links_b = read_dataset(&xm.path.join("links").join("cat_b").join("dataset"));
    let pk_row = |links: &DataFrame, pk: i64| filter(links, col("pk").eq(lit(pk)));

    // One row per (pk, sdss_id), with the best source_rank.
    let row = pk_row(&links_a, 0);
    assert_eq!(row.height(), 1);
    assert_eq!(i64s(&row, "source_rank"), vec![1]);
    assert!(bools(&row, "prev_was_lead")[0]);

    // Lead fallback to the highest priority catalogue in the run.
    assert!(bools(&pk_row(&links_a, 1), "prev_was_lead")[0]);
    assert!(!bools(&pk_row(&links_b, 1), "prev_was_lead")[0]);

    // Lead from the lead table.
    assert!(!bools(&pk_row(&links_a, 3), "prev_was_lead")[0]);
    assert!(bools(&pk_row(&links_b, 3), "prev_was_lead")[0]);

    let sdss_a = sdss_ids_by_member(&xm, "cat_a", "a_id");
    assert_eq!(sdss_a[&0], 1);
    assert_eq!(sdss_a[&1], 2);
    assert_eq!(sdss_a[&2], 3);
    assert_eq!(sdss_a[&3], 6);
    assert!((4..10).all(|i| sdss_a[&i] >= MINTED_HEALPIX_FLAG));

    let lineage = read_lineage(&xm);
    let blended = lineage_status(&xm, "blended");
    assert_eq!(u64s(&blended, "sdss_id"), vec![4]);
    assert_eq!(u64s(&blended, "related_sdss_id"), vec![3]);
    assert!(!u64s(&lineage, "sdss_id").contains(&7));

    let mut carried = u64s(&lineage_status(&xm, "carried"), "sdss_id");
    carried.sort();
    assert_eq!(carried, vec![1, 2, 3, 6]);

    xm.check_phase_4(None).unwrap();
}

/// Catalogues A and B and a copy of sdss_id_to_catalog for the explicit links tests.
///
/// The bootstrap gives a0 sdss_id 1, a1 sdss_id 2, a2 sdss_id 3 (4 is blended into it), and
/// a3 and b3 sdss_id 6 (lead in B).
struct ExplicitSetup {
    ra: Vec<f64>,
    dec: Vec<f64>,
    hats_a: PathBuf,
    hats_b: PathBuf,
    bootstrap: BootstrapConfig,
}

fn explicit_setup(root: &Path) -> ExplicitSetup {
    let (ra, dec) = patch(10, 10.0, 10.0);
    let cat_a = coords_df("a_id", arange(0, 10), ra.clone(), dec.clone());
    let (ra_b, dec_b) = offset_coords(&ra, &dec, 0.3);
    let cat_b = coords_df("b_id", arange(0, 10), ra_b, dec_b);
    let hats_a = make_hats(root, "cat_a", &cat_a, "a_id");
    let hats_b = make_hats(root, "cat_b", &cat_b, "b_id");

    let view = df!(
        "sdss_id" => [1i64, 2, 3, 4, 6],
        "catalogid" => [5001i64, 5002, 5003, 5003, 5006],
        "version_id" => [31i16, 31, 31, 31, 31],
        "lead" => ["gaia", "gaia", "gaia", "gaia", "twomass"],
        "gaia__a_id" => [0i64, 1, 2, 2, 3],
        "twomass__b_id" => [Some(0i64), Some(1), None, None, Some(3)],
    )
    .unwrap();
    let view_path = root.join("sdss_id_to_catalog.parquet");
    write_parquet(&view, &view_path);

    ExplicitSetup {
        ra,
        dec,
        hats_a,
        hats_b,
        bootstrap: BootstrapConfig {
            sdss_id_to_catalog: view_path,
            column_map: BTreeMap::from([
                ("gaia__a_id".into(), "cat_a".into()),
                ("twomass__b_id".into(), "cat_b".into()),
            ]),
        },
    }
}

/// Returns a catalogue C with one row per `(index, arcsec)`: the row is at the position of
/// row `index` of A offset by `arcsec` in Dec.
fn cat_c(setup: &ExplicitSetup, rows: &[(usize, f64)]) -> DataFrame {
    let ra = rows.iter().map(|(ii, _)| setup.ra[*ii]).collect();
    let dec = rows
        .iter()
        .map(|(ii, arcsec)| setup.dec[*ii] + arcsec / 3600.0)
        .collect();
    coords_df("c_id", arange(0, rows.len() as i64), ra, dec)
}

#[test]
fn test_phase_4_explicit_links_file() {
    // Explicit sdss_ids from an ad-hoc file take precedence over the bootstrap links.
    let tmp = TempDir::new().unwrap();
    let setup = explicit_setup(tmp.path());

    // c0 is in the target of a2. c1-c4 are new targets.
    let cat_c = cat_c(
        &setup,
        &[(2, 0.3), (0, 30.0), (1, 30.0), (3, 30.0), (4, 30.0)],
    );
    let hats_c = make_hats(tmp.path(), "cat_c", &cat_c, "c_id");

    // c3 has no explicit sdss_id; c4 takes sdss_id 6 from a3. The pk 999 is not in C.
    let explicit = df!(
        "pk" => [0i64, 1, 2, 3, 4, 999],
        "sdss_id" => [Some(100i64), Some(200), Some(300), None, Some(6), Some(400)],
    )
    .unwrap();
    let explicit_path = tmp.path().join("explicit.parquet");
    write_parquet(&explicit, &explicit_path);

    let config = Phase4Config {
        bootstrap: Some(setup.bootstrap.clone()),
        explicit_links: vec![ExplicitLinks {
            catalogue: "cat_c".into(),
            path: Some(explicit_path),
            pk_column: Some("pk".into()),
            sdss_id_column: "sdss_id".into(),
        }],
        rows_per_bucket: 3,
        ..Default::default()
    };

    let xm = build_product(
        &tmp.path().join("xmatch"),
        &[
            ("cat_a", &setup.hats_a),
            ("cat_b", &setup.hats_b),
            ("cat_c", &hats_c),
        ],
        Build {
            phase_4: Some(config),
            ..Default::default()
        },
    );

    // The explicit links are stored, without the unknown pk and the null sdss_id.
    let stored = sort(
        &read_dataset(&xm.path.join("links").join("_explicit").join("cat_c")),
        "pk",
    );
    assert_eq!(i64s(&stored, "pk"), vec![0, 1, 2, 4]);
    assert_eq!(u64s(&stored, "prev_sdss_id"), vec![100, 200, 300, 6]);

    let links_c = read_dataset(&xm.path.join("links").join("cat_c").join("dataset"));
    assert!(
        bools(&links_c, "prev_was_lead")
            .into_iter()
            .all(|lead| lead)
    );
    assert!(
        i64s(&links_c, "source_rank")
            .into_iter()
            .all(|rank| rank == 0)
    );

    let sdss_a = sdss_ids_by_member(&xm, "cat_a", "a_id");
    let sdss_c = sdss_ids_by_member(&xm, "cat_c", "c_id");
    assert_eq!(sdss_a[&0], 1);
    assert_eq!(sdss_a[&1], 2);
    assert_eq!(sdss_a[&2], 100);
    assert_eq!(sdss_c[&0], 100);
    assert_eq!(sdss_c[&1], 200);
    assert_eq!(sdss_c[&2], 300);
    assert!(sdss_c[&3] >= MINTED_HEALPIX_FLAG);
    assert_eq!(sdss_c[&4], 6);
    assert!(sdss_a[&3] >= MINTED_HEALPIX_FLAG);

    // The bootstrap sdss_ids of the target of a2 are blended into the explicit one.
    let mut blended = u64s(&lineage_status(&xm, "blended"), "sdss_id");
    blended.sort();
    assert_eq!(blended, vec![3, 4]);

    let mut carried = u64s(&lineage_status(&xm, "carried"), "sdss_id");
    carried.sort();
    assert_eq!(carried, vec![1, 2, 6, 100, 200, 300]);

    xm.check_phase_4(None).unwrap();
}

#[test]
fn test_phase_4_explicit_links_hats_column() {
    // Explicit sdss_ids from a column of the HATS dataset, without a bootstrap.
    let tmp = TempDir::new().unwrap();
    let setup = explicit_setup(tmp.path());

    let mut cat_c = cat_c(&setup, &[(2, 0.3), (0, 30.0), (1, 30.0)]);
    cat_c
        .with_column(Column::new(
            "sdss_id".into(),
            [Some(100i64), None, Some(300)],
        ))
        .unwrap();
    let hats_c = make_hats(tmp.path(), "cat_c", &cat_c, "c_id");

    let config = Phase4Config {
        explicit_links: vec![ExplicitLinks {
            catalogue: "cat_c".into(),
            path: None,
            pk_column: None,
            sdss_id_column: "sdss_id".into(),
        }],
        ..Default::default()
    };

    let xm = build_product(
        &tmp.path().join("xmatch"),
        &[("cat_a", &setup.hats_a), ("cat_c", &hats_c)],
        Build {
            phase_4: Some(config),
            ..Default::default()
        },
    );

    let sdss_a = sdss_ids_by_member(&xm, "cat_a", "a_id");
    let sdss_c = sdss_ids_by_member(&xm, "cat_c", "c_id");
    assert_eq!(sdss_a[&2], 100);
    assert_eq!(sdss_c[&0], 100);
    assert!(sdss_c[&1] >= MINTED_HEALPIX_FLAG);
    assert_eq!(sdss_c[&2], 300);
    assert!(
        (0..10)
            .filter(|ii| *ii != 2)
            .all(|ii| sdss_a[&ii] >= MINTED_HEALPIX_FLAG)
    );

    xm.check_phase_4(None).unwrap();

    // The configuration is written to and read back from the YAML file.
    let model = XMatchModel::read(xm.path.join("xmatch.yaml")).unwrap();
    let explicit = &model.phase_4.unwrap().explicit_links[0];
    assert_eq!(explicit.catalogue, "cat_c");
    assert!(explicit.path.is_none());
}

#[test]
fn test_phase_4_explicit_links_not_honoured() {
    // Two rows in different targets with the same explicit sdss_id fail phase 4.
    let tmp = TempDir::new().unwrap();
    let setup = explicit_setup(tmp.path());

    let mut cat_c = cat_c(&setup, &[(0, 30.0), (1, 30.0)]);
    cat_c
        .with_column(Column::new("sdss_id".into(), [100i64, 100]))
        .unwrap();
    let hats_c = make_hats(tmp.path(), "cat_c", &cat_c, "c_id");

    let config = Phase4Config {
        explicit_links: vec![ExplicitLinks {
            catalogue: "cat_c".into(),
            path: None,
            pk_column: None,
            sdss_id_column: "sdss_id".into(),
        }],
        ..Default::default()
    };

    let mut xm = create_product(&tmp.path().join("xmatch"), XMATCH_RUN_ID, Some(config));
    xm.add_catalogue(&hats_c, skip_phase_1("cat_c", 1.0, None))
        .unwrap();

    let err = xm.run(&run_options()).unwrap_err();
    assert!(format!("{err:#}").contains("not honoured"), "{err:#}");

    // Nothing was committed.
    assert!(xm.has_pending_targets().unwrap());
}

#[test]
fn test_phase_4_explicit_links_invalid() {
    let tmp = TempDir::new().unwrap();
    let setup = explicit_setup(tmp.path());
    let hats_c = make_hats(
        tmp.path(),
        "cat_c",
        &cat_c(&setup, &[(0, 30.0), (1, 30.0)]),
        "c_id",
    );

    let explicit = |path: Option<PathBuf>, pk_column: Option<&str>| ExplicitLinks {
        catalogue: "cat_c".into(),
        path,
        pk_column: pk_column.map(String::from),
        sdss_id_column: "sdss_id".into(),
    };

    // Configuration errors.
    let model = model_with_catalogues(&["cat_c"]);
    for (explicit_links, message) in [
        (vec![explicit(Some("/x".into()), None)], "no pk_column"),
        (vec![explicit(None, Some("pk"))], "no path"),
        (
            vec![explicit(None, None), explicit(None, None)],
            "more than one entry",
        ),
        (
            vec![ExplicitLinks {
                catalogue: "cat_z".into(),
                ..explicit(None, None)
            }],
            "not a catalogue in this run",
        ),
    ] {
        let config = Phase4Config {
            explicit_links,
            ..Default::default()
        };
        let err = config.validate(&model).unwrap_err();
        assert!(err.to_string().contains(message), "{err}");
    }

    // Data errors, found when building the links.
    for (ii, (df, message)) in [
        (
            df!("pk" => [0i64, 0], "sdss_id" => [1i64, 2]).unwrap(),
            "more than one sdss_id",
        ),
        (
            df!("pk" => [0i64], "sdss_id" => [MINTED_HEALPIX_FLAG]).unwrap(),
            ">= 2^52",
        ),
        (
            df!("pk" => [0i64], "other" => [1i64]).unwrap(),
            "column sdss_id not found",
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let path = tmp.path().join(format!("explicit_{ii}.parquet"));
        write_parquet(&df, &path);

        let mut xm = create_product(
            &tmp.path().join(format!("xmatch_{ii}")),
            XMATCH_RUN_ID,
            Some(Phase4Config {
                explicit_links: vec![explicit(Some(path), Some("pk"))],
                ..Default::default()
            }),
        );
        xm.add_catalogue(&hats_c, skip_phase_1("cat_c", 1.0, None))
            .unwrap();

        let err = xm.build_links(false, None).unwrap_err();
        assert!(format!("{err:#}").contains(message), "{err:#}");
    }
}

#[test]
fn test_run_phase_4_resumes() {
    // Phase 4 can be run on its own after the catalogues are processed.
    let tmp = TempDir::new().unwrap();
    let cats = two_catalogues(tmp.path());

    let mut xm = create_product(&tmp.path().join("xmatch"), XMATCH_RUN_ID, None);
    xm.add_catalogue(
        &cats.hats_a,
        AddCatalogueOptions {
            name: Some("cat_a".into()),
            ..Default::default()
        },
    )
    .unwrap();
    xm.add_catalogue(&cats.hats_b, skip_phase_1("cat_b", 1.0, None))
        .unwrap();

    // Run the catalogues without phase 4.
    xm.run(&RunOptions {
        run_phase_4: false,
        show_progress: false,
        ..Default::default()
    })
    .unwrap();

    assert!(xm.has_pending_targets().unwrap());
    assert_eq!(
        run_ids(&read_catalog(&xm)),
        BTreeSet::from([PROVISIONAL_RUN_ID])
    );

    xm.run_phase_4(None, true).unwrap();
    assert!(!xm.has_pending_targets().unwrap());
    xm.check_phase_4(None).unwrap();

    // Running it again does nothing.
    xm.run_phase_4(None, true).unwrap();
    assert_eq!(read_lineage(&xm).height(), 150);
}

#[test]
fn test_sdss_id_from_catalogid() {
    let catalogid = compose_catalogid(100, 12345);
    assert_eq!(sdss_id_from_catalogid(catalogid), 12345);
}

#[test]
fn test_load_refuses_provisional_catalogids() {
    let tmp = TempDir::new().unwrap();

    let provisional = (PROVISIONAL_RUN_ID << 53) + 1;
    let df = df!("catalogid" => [(100u64 << 53) + 1, provisional]).unwrap();
    let path = tmp.path().join("catalog.parquet");
    write_parquet(&df, &path);

    // The check runs before connecting to the database.
    let err = load_table(
        std::slice::from_ref(&path),
        "postgresql://localhost:1/none",
        "catalog",
        &LoadTableOptions {
            quiet: true,
            ..Default::default()
        },
    )
    .unwrap_err();
    assert!(err.to_string().contains("provisional catalogids"), "{err}");

    // As a signed integer a provisional catalogid is negative.
    let signed_ids: Vec<i64> = u64s(&df, "catalogid")
        .into_iter()
        .map(|c| c as i64)
        .collect();
    let signed = df!("catalogid" => signed_ids).unwrap();
    let err = check_no_provisional_catalogids(&signed.lazy()).unwrap_err();
    assert!(err.to_string().contains("provisional catalogids"), "{err}");

    check_no_provisional_catalogids(&df.head(Some(1)).lazy()).unwrap();
    check_no_provisional_catalogids(&df!("other" => [1i64]).unwrap().lazy()).unwrap();
}

#[test]
fn test_links_independent_of_buckets() {
    // The links and member counts do not depend on the number of buckets.
    let tmp = TempDir::new().unwrap();
    let cats = two_catalogues(tmp.path());

    let xm_1 = build_product(
        &tmp.path().join("v1"),
        &[("cat_a", &cats.hats_a), ("cat_b", &cats.hats_b)],
        Build::default(),
    );

    let hats_b2 = make_hats(tmp.path(), "cat_b2", &rekey(&cats.cat_b), "b_id");

    let table_path = tmp.path().join("translation.parquet");
    write_parquet(
        &df!("old" => arange(0, 100), "new" => arange(1000, 1100)).unwrap(),
        &table_path,
    );

    let mut xm = create_product(&tmp.path().join("v2"), 101, None);
    xm.add_catalogue(
        &cats.hats_a,
        AddCatalogueOptions {
            name: Some("cat_a".into()),
            ..Default::default()
        },
    )
    .unwrap();
    xm.add_catalogue(&hats_b2, skip_phase_1("cat_b2", 1.0, None))
        .unwrap();

    let mut read_links = |rows_per_bucket: u64| {
        xm.model.phase_4 = Some(Phase4Config {
            previous_product: Some(xm_1.path.clone()),
            pk_translations: vec![translation(&table_path, None)],
            rows_per_bucket,
            ..Default::default()
        });
        assert!(xm.build_links(true, Some(4)).unwrap());

        let mut frames = BTreeMap::new();
        for name in ["cat_a", "cat_b2"] {
            let dataset = xm.path.join("links").join(name).join("dataset");
            let df = read_dataset(&dataset)
                .sort(["pk", "prev_sdss_id"], SortMultipleOptions::default())
                .unwrap();

            // The links are written as one flat file per bucket, not one file per bucket
            // and pixel.
            let files: Vec<_> = std::fs::read_dir(&dataset)
                .unwrap()
                .map(|entry| entry.unwrap().path())
                .collect();
            assert!(files.iter().all(|path| {
                path.is_file()
                    && path.extension().is_some_and(|ext| ext == "parquet")
                    && path
                        .file_name()
                        .unwrap()
                        .to_string_lossy()
                        .starts_with("bucket-")
            }));
            assert!(!files.is_empty());
            assert!(files.len() <= df.height());
            if rows_per_bucket >= df.height() as u64 {
                assert_eq!(files.len(), 1);
            }

            frames.insert(name.to_string(), df);
        }
        let counts = sort(
            &read_dataset(&xm.path.join("links").join("member_counts")),
            "prev_sdss_id",
        );
        frames.insert("counts".to_string(), counts);
        assert!(!xm.path.join("links").join("_work").exists());
        frames
    };

    let one = read_links(10_000_000);
    let many = read_links(7);

    for (key, df) in &one {
        assert!(df.equals_missing(&many[key]), "{key}");
    }

    assert_eq!(one["cat_b2"].height(), 100);
    assert_eq!(one["counts"].height(), 150);
}

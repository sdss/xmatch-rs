/*
 *  @Author: José Sánchez-Gallego (gallegoj@uw.edu)
 *  @Date: 2026-12-05
 *  @Filename: cli.rs
 *  @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)
 */

//! Tests for the `xmatch-rs` command line interface.

use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use polars::prelude::*;
use tempfile::TempDir;
use xmatch_rs::xmatch::XMatch;
use xmatch_rs::xmatch::models::XMatchModel;

use crate::common::*;

/// Options to create a new product.
fn new_product_options() -> Vec<String> {
    vec![
        "--plan".into(),
        "test".into(),
        "--epoch".into(),
        XMATCH_EPOCH.to_string(),
        "--pixelation-order".into(),
        XMATCH_ORDER.to_string(),
        "--run-id".into(),
        XMATCH_RUN_ID.to_string(),
    ]
}

/// Returns a command for the `xmatch-rs` binary.
fn cli() -> Command {
    Command::new(env!("CARGO_BIN_EXE_xmatch-rs"))
}

/// Runs the binary with some arguments.
fn run_cli<I, S>(args: I) -> Output
where
    I: IntoIterator<Item = S>,
    S: AsRef<OsStr>,
{
    cli().args(args).output().unwrap()
}

/// Returns the stdout and stderr of a command.
fn output_text(output: &Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
}

/// Asserts that a command succeeded.
fn assert_success(output: &Output) {
    assert!(output.status.success(), "{}", output_text(output));
}

/// Runs `xmatch-rs add`.
fn add(xmatch_path: &Path, hats_path: &Path, options: &[String]) -> Output {
    let mut args: Vec<&OsStr> = vec![
        OsStr::new("add"),
        xmatch_path.as_os_str(),
        hats_path.as_os_str(),
    ];
    args.extend(options.iter().map(OsStr::new));
    run_cli(args)
}

/// Builds a single small catalogue.
fn small_catalogue(root: &Path, name: &str, pk: &str) -> PathBuf {
    let (ra, dec) = patch(10, 10.0, 10.0);
    let df = coords_df(pk, arange(0, 10), ra, dec);
    make_hats(root, name, &df, pk)
}

/// Builds catalogues A (100 rows) and B (50 rows matching the first 50 of A).
fn two_catalogues(root: &Path) -> (PathBuf, PathBuf) {
    let (ra, dec) = patch(100, 10.0, 10.0);
    let cat_a = coords_df("a_id", arange(0, 100), ra.clone(), dec.clone());

    let (ra_b, dec_b) = offset_coords(&ra[..50], &dec[..50], 0.3);
    let cat_b = coords_df("b_id", arange(0, 50), ra_b, dec_b);

    (
        make_hats(root, "cat_a", &cat_a, "a_id"),
        make_hats(root, "cat_b", &cat_b, "b_id"),
    )
}

#[test]
fn test_cli_add_and_run() {
    let tmp = TempDir::new().unwrap();
    let (hats_a, hats_b) = two_catalogues(tmp.path());
    let xmatch_path = tmp.path().join("xmatch");

    let output = add(&xmatch_path, &hats_a, &new_product_options());
    assert_success(&output);
    assert!(output_text(&output).contains("Added catalogue cat_a"));

    let options: Vec<String> = ["--query-radius", "1.5", "--skip-phase", "1"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    assert_success(&add(&xmatch_path, &hats_b, &options));

    let model = XMatchModel::read(xmatch_path.join("xmatch.yaml")).unwrap();
    let names: Vec<&str> = model.catalogues.iter().map(|c| c.name.as_str()).collect();
    assert_eq!(names, ["cat_a", "cat_b"]);

    let cat_b_model = model.get_catalogue("cat_b").unwrap();
    assert_eq!(model.run_id, XMATCH_RUN_ID);
    let phases: Vec<i64> = cat_b_model.phases.iter().map(|p| p.phase).collect();
    assert_eq!(phases, [2, 3]);
    assert_eq!(cat_b_model.phases[0].query_radius, Some(1.5));

    let log_file = tmp.path().join("logs").join("run.log");
    let output = cli()
        .arg("run")
        .arg(&xmatch_path)
        .arg("--quiet")
        .arg("--log-file")
        .arg(&log_file)
        .output()
        .unwrap();
    assert_success(&output);
    assert!(log_file.exists());

    let model = XMatchModel::read(xmatch_path.join("xmatch.yaml")).unwrap();
    assert!(model.catalogues.iter().all(|cat| cat.complete));

    let catalog_to_b = read_dataset(&xmatch_path.join("catalog_to_cat_b").join("dataset"));
    assert_eq!(
        filter(&catalog_to_b, col("added_by_phase").eq(lit(2))).height(),
        50
    );
}

#[test]
fn test_cli_run_dot_relative_path() {
    // Regression test: running with the product path given as "./" left the phase outputs
    // in the temporary directory instead of moving them to the product.
    let tmp = TempDir::new().unwrap();
    let (hats_a, hats_b) = two_catalogues(tmp.path());
    let xmatch_path = tmp.path().join("xmatch");

    assert_success(&add(&xmatch_path, &hats_a, &new_product_options()));
    assert_success(&add(&xmatch_path, &hats_b, &[]));

    let output = cli()
        .current_dir(&xmatch_path)
        .args(["run", "./", "--quiet", "--no-log-file"])
        .output()
        .unwrap();
    assert_success(&output);

    assert!(!has_parquet(&xmatch_path.join("tmp")));

    let catalog = read_dataset(&xmatch_path.join("catalog").join("dataset"));
    assert_eq!(catalog.height(), 100);

    let catalog_to_a = read_dataset(&xmatch_path.join("catalog_to_cat_a").join("dataset"));
    assert_eq!(catalog_to_a.height(), 100);

    let catalog_to_b = read_dataset(&xmatch_path.join("catalog_to_cat_b").join("dataset"));
    assert_eq!(
        filter(&catalog_to_b, col("added_by_phase").eq(lit(2))).height(),
        50
    );
}

#[test]
fn test_cli_add_new_product_missing_options() {
    let tmp = TempDir::new().unwrap();
    let hats_a = small_catalogue(tmp.path(), "cat_a", "a_id");
    let xmatch_path = tmp.path().join("xmatch");

    let output = add(&xmatch_path, &hats_a, &["--epoch".into(), "1".into()]);

    assert_eq!(output.status.code(), Some(1));
    assert!(output_text(&output).contains("--plan, --pixelation-order, --run-id"));
    assert!(!xmatch_path.exists());
}

#[test]
fn test_cli_add_duplicate_catalogue() {
    let tmp = TempDir::new().unwrap();
    let hats_a = small_catalogue(tmp.path(), "cat_a", "a_id");
    let xmatch_path = tmp.path().join("xmatch");

    let mut options = vec!["--name".to_string(), "cat_a".to_string()];
    options.extend(new_product_options());

    assert_success(&add(&xmatch_path, &hats_a, &options));

    let output = add(&xmatch_path, &hats_a, &options);
    assert_eq!(output.status.code(), Some(1));
    assert!(output_text(&output).contains("already in the cross-match file"));
}

#[test]
fn test_cli_run_no_product() {
    let tmp = TempDir::new().unwrap();

    let output = cli()
        .arg("run")
        .arg(tmp.path())
        .arg("--no-log-file")
        .output()
        .unwrap();

    assert_eq!(output.status.code(), Some(1));
    assert!(output_text(&output).contains("does not contain a cross-match product"));
}

#[test]
fn test_cli_run_log_file_exclusive() {
    let tmp = TempDir::new().unwrap();
    std::fs::write(tmp.path().join("xmatch.yaml"), "").unwrap();

    let output = cli()
        .arg("run")
        .arg(tmp.path())
        .args(["--log-file", "a.log", "--no-log-file"])
        .output()
        .unwrap();

    // Usage error from clap.
    assert_eq!(output.status.code(), Some(2));
    assert!(output_text(&output).contains("cannot be used with"));
}

#[test]
fn test_cli_add_conflicting_run_id() {
    let tmp = TempDir::new().unwrap();
    let hats_a = small_catalogue(tmp.path(), "cat_a", "a_id");
    let hats_b = small_catalogue(tmp.path(), "cat_b", "b_id");
    let xmatch_path = tmp.path().join("xmatch");

    assert_success(&add(&xmatch_path, &hats_a, &new_product_options()));

    let output = add(&xmatch_path, &hats_b, &["--run-id".into(), "101".into()]);
    assert_eq!(output.status.code(), Some(1));
    assert!(output_text(&output).contains("does not match the run ID of the product"));

    // The same run ID is accepted.
    let output = add(
        &xmatch_path,
        &hats_b,
        &["--run-id".into(), XMATCH_RUN_ID.to_string()],
    );
    assert_success(&output);
}

#[test]
fn test_cli_add_invalid_run_id() {
    let tmp = TempDir::new().unwrap();
    let hats_a = small_catalogue(tmp.path(), "cat_a", "a_id");

    let mut options = new_product_options();
    *options.last_mut().unwrap() = "99".into();

    let output = add(&tmp.path().join("xmatch"), &hats_a, &options);
    assert_eq!(output.status.code(), Some(1));
    assert!(output_text(&output).contains("Invalid run_id 99"));
}

#[test]
fn test_cli_run_n_workers() {
    // The Python test checked that --n-workers was passed to phase 4 by mocking it. Here
    // we check that phase 4 runs with the option.
    let tmp = TempDir::new().unwrap();
    let hats_a = small_catalogue(tmp.path(), "cat_a", "a_id");
    let xmatch_path = tmp.path().join("xmatch");

    assert_success(&add(&xmatch_path, &hats_a, &new_product_options()));

    let output = cli()
        .arg("run")
        .arg(&xmatch_path)
        .args(["--quiet", "--no-log-file", "--n-workers", "3"])
        .output()
        .unwrap();
    assert_success(&output);

    let xm = XMatch::open(&xmatch_path).unwrap();
    assert!(!xm.has_pending_targets().unwrap());

    // Zero workers is a usage error.
    let output = cli()
        .arg("run")
        .arg(&xmatch_path)
        .args(["--quiet", "--no-log-file", "--n-workers", "0"])
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(2));
}

#[test]
fn test_cli_run_skip_phase_4() {
    let tmp = TempDir::new().unwrap();
    let hats_a = small_catalogue(tmp.path(), "cat_a", "a_id");
    let xmatch_path = tmp.path().join("xmatch");

    assert_success(&add(&xmatch_path, &hats_a, &new_product_options()));

    let output = cli()
        .arg("run")
        .arg(&xmatch_path)
        .args(["--quiet", "--no-log-file", "--skip-phase-4"])
        .output()
        .unwrap();
    assert_success(&output);

    let xm = XMatch::open(&xmatch_path).unwrap();
    assert!(xm.model.catalogues.iter().all(|cat| cat.complete));
    assert!(xm.has_pending_targets().unwrap());

    // Provisional catalogids break the invariants.
    let output = cli()
        .arg("check-phase-4")
        .arg(&xmatch_path)
        .arg("-q")
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1));
    assert!(output_text(&output).contains("run_id different from the product run_id"));

    let output = cli()
        .arg("run-phase-4")
        .arg(&xmatch_path)
        .args(["-q", "--no-log-file"])
        .output()
        .unwrap();
    assert_success(&output);
    assert!(!xm.has_pending_targets().unwrap());

    let output = cli()
        .arg("check-phase-4")
        .arg(&xmatch_path)
        .args(["-q", "-w", "2"])
        .output()
        .unwrap();
    assert_success(&output);
    assert!(output_text(&output).contains("All phase 4 invariants hold."));
}

#[test]
fn test_cli_no_check() {
    let tmp = TempDir::new().unwrap();
    let hats_a = small_catalogue(tmp.path(), "cat_a", "a_id");

    // Runs a new product and returns the console output of the command that runs phase 4.
    let run_product = |name: &str, separate_phase_4: bool, no_check: bool| {
        let xmatch_path = tmp.path().join(name);
        assert_success(&add(&xmatch_path, &hats_a, &new_product_options()));

        let (mut command, mut flag) = ("run", "--no-check-invariants");
        if separate_phase_4 {
            let output = cli()
                .arg("run")
                .arg(&xmatch_path)
                .args(["--quiet", "--no-log-file", "--skip-phase-4"])
                .output()
                .unwrap();
            assert_success(&output);
            (command, flag) = ("run-phase-4", "--no-check");
        }

        let output = cli()
            .arg(command)
            .arg(&xmatch_path)
            .arg("--no-log-file")
            .args(no_check.then_some(flag))
            .output()
            .unwrap();
        assert_success(&output);

        let xm = XMatch::open(&xmatch_path).unwrap();
        assert!(!xm.has_pending_targets().unwrap());

        output_text(&output)
    };

    let message = "Checking invariants";
    assert!(run_product("run", false, false).contains(message));
    assert!(!run_product("run_no_check", false, true).contains(message));
    assert!(run_product("phase_4", true, false).contains(message));
    assert!(!run_product("phase_4_no_check", true, true).contains(message));
}

#[test]
fn test_cli_describe_and_delete() {
    let tmp = TempDir::new().unwrap();
    let (hats_a, hats_b) = two_catalogues(tmp.path());
    let xmatch_path = tmp.path().join("xmatch");

    assert_success(&add(&xmatch_path, &hats_a, &new_product_options()));
    assert_success(&add(&xmatch_path, &hats_b, &[]));
    assert_success(
        &cli()
            .arg("run")
            .arg(&xmatch_path)
            .args(["--quiet", "--no-log-file"])
            .output()
            .unwrap(),
    );

    let output = cli().arg("describe").arg(&xmatch_path).output().unwrap();
    assert_success(&output);
    let text = output_text(&output);
    assert!(text.contains("cat_a") && text.contains("cat_b"), "{text}");

    // cat_a cannot be deleted while cat_b depends on it.
    let output = cli()
        .arg("delete")
        .arg(&xmatch_path)
        .arg("cat_a")
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1));
    assert!(output_text(&output).contains("processed after it"));

    let output = cli()
        .arg("delete")
        .arg(&xmatch_path)
        .args(["cat_b", "--remove"])
        .output()
        .unwrap();
    assert_success(&output);

    let xm = XMatch::open(&xmatch_path).unwrap();
    assert_eq!(xm.catalogue_names(), ["cat_a"]);
    assert_eq!(
        filter(&read_catalog(&xm), col("added_by").eq(lit("cat_b"))).height(),
        0
    );
    assert!(!has_parquet(
        &xmatch_path.join("catalog_to_cat_b").join("dataset")
    ));
}

#[test]
fn test_polars_blocking_thread_warning_hidden() {
    // The POLARS_MAX_BLOCKING_THREAD_COUNT warning is not printed.
    let tmp = TempDir::new().unwrap();
    let (ra, dec) = patch(50, 10.0, 10.0);
    let cat_a = coords_df("a_id", arange(0, 50), ra, dec);
    let hats_a = make_hats(tmp.path(), "cat_a", &cat_a, "a_id");
    let xmatch_path = tmp.path().join("xmatch");

    assert_success(&add(&xmatch_path, &hats_a, &new_product_options()));

    // A tiny limit so that Polars warns as soon as its async runtime starts.
    let output = cli()
        .env("POLARS_MAX_BLOCKING_THREAD_COUNT", "1")
        .arg("run")
        .arg(&xmatch_path)
        .arg("--no-log-file")
        .output()
        .unwrap();

    assert_success(&output);
    assert!(!output_text(&output).contains("POLARS_MAX_BLOCKING_THREAD_COUNT"));
}

#[test]
fn test_cli_update() {
    let tmp = TempDir::new().unwrap();
    let (hats_a, hats_b) = two_catalogues(tmp.path());
    let xmatch_path = tmp.path().join("xmatch");

    let run_xmatch = || {
        cli()
            .arg("run")
            .arg(&xmatch_path)
            .args(["--quiet", "--no-log-file"])
            .output()
            .unwrap()
    };

    assert_success(&add(&xmatch_path, &hats_a, &new_product_options()));
    assert_success(&add(&xmatch_path, &hats_b, &[]));
    assert_success(&run_xmatch());

    // B with 10 new rows far from A.
    let (ra, dec) = patch(100, 10.0, 10.0);
    let (ra_b, mut dec_b) = offset_coords(&ra[..60], &dec[..60], 0.3);
    for dec in dec_b.iter_mut().skip(50) {
        *dec += 60.0 / 3600.0;
    }
    let cat_b2 = coords_df("b_id", arange(0, 60), ra_b, dec_b);
    let hats_b2 = make_hats(tmp.path(), "cat_b_v2", &cat_b2, "b_id");

    // Only the last catalogue can be updated.
    let output = cli()
        .arg("update")
        .arg(&xmatch_path)
        .arg("cat_a")
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1));
    assert!(output_text(&output).contains("Only the last catalogue"));

    let output = cli()
        .arg("update")
        .arg(&xmatch_path)
        .arg("cat_b")
        .arg("--hats-path")
        .arg(&hats_b2)
        .output()
        .unwrap();
    assert_success(&output);
    assert!(output_text(&output).contains("for update 1"));

    assert_success(&run_xmatch());

    let xm = XMatch::open(&xmatch_path).unwrap();
    assert!(xm.catalogue("cat_b").unwrap().complete);
    assert_eq!(read_catalog(&xm).height(), 110);
    assert_eq!(read_catalog_to(&xm, "cat_b").height(), 60);
    xm.check_phase_4(None).unwrap();
}

#[test]
fn test_cli_console_log_time() {
    let tmp = TempDir::new().unwrap();
    let hats_a = small_catalogue(tmp.path(), "cat_a", "a_id");
    let xmatch_path = tmp.path().join("xmatch");
    assert_success(&add(&xmatch_path, &hats_a, &new_product_options()));

    let output = cli()
        .arg("run")
        .arg(&xmatch_path)
        .arg("--no-log-file")
        .output()
        .unwrap();
    assert_success(&output);

    let text = output_text(&output);
    let messages: Vec<&str> = text.lines().filter(|l| l.contains("[INFO]")).collect();
    assert!(!messages.is_empty(), "{text}");
    for message in messages {
        let (time, rest) = message.split_once(' ').unwrap();
        assert!(
            chrono::NaiveTime::parse_from_str(time, "%H:%M:%S").is_ok(),
            "{message}"
        );
        assert!(rest.starts_with("[INFO]: "), "{message}");
    }
}

#[test]
fn test_cli_log_file_complete() {
    // All the messages are in the log file when the command finishes, including the last ones.
    let tmp = TempDir::new().unwrap();
    let hats_a = small_catalogue(tmp.path(), "cat_a", "a_id");
    let xmatch_path = tmp.path().join("xmatch");
    assert_success(&add(&xmatch_path, &hats_a, &new_product_options()));

    let log_file = tmp.path().join("run.log");
    let output = cli()
        .arg("run")
        .arg(&xmatch_path)
        .arg("--log-file")
        .arg(&log_file)
        .output()
        .unwrap();
    assert_success(&output);

    let log = std::fs::read_to_string(&log_file).unwrap();
    assert!(log.contains("Processing catalogue \"cat_a\""), "{log}");
    assert!(
        log.lines().last().unwrap().contains("Phase 4 completed in"),
        "{log}"
    );
}

/*
 *  @Author: José Sánchez-Gallego (gallegoj@uw.edu)
 *  @Date: 2026-12-05
 *  @Filename: xmatch.rs
 *  @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)
 */

use std::path::Path;

use anyhow::{Context, Result, bail};
use console::style;
use xmatch_rs::xmatch::XMatch;
use xmatch_rs::xmatch::models::JoinPathModel;
use xmatch_rs::xmatch::product::{
    AddCatalogueOptions, NewProduct, RunOptions, UpdateCatalogueOptions,
};

use crate::Commands;
use crate::tools::{init_console_logging, init_xmatch_logging};

/// Runs a cross-match command.
pub fn run(command: Commands) -> Result<()> {
    match command {
        Commands::Add {
            xmatch_path,
            hats_path,
            name,
            schema,
            skip_phases,
            join_paths,
            query_radius,
            n_workers,
            xmatch_version,
            epoch,
            pixelation_order,
            run_id,
        } => {
            init_console_logging(false)?;

            let mut xm = if XMatch::exists(&xmatch_path) {
                let xm = XMatch::open(&xmatch_path)?;
                check_matches(
                    &xm,
                    xmatch_version.as_deref(),
                    epoch,
                    pixelation_order,
                    run_id,
                )?;
                xm
            } else {
                let missing: Vec<&str> = [
                    ("--version", xmatch_version.is_none()),
                    ("--epoch", epoch.is_none()),
                    ("--pixelation-order", pixelation_order.is_none()),
                    ("--run-id", run_id.is_none()),
                ]
                .into_iter()
                .filter_map(|(option, missing)| missing.then_some(option))
                .collect();

                if !missing.is_empty() {
                    bail!(
                        "{} does not contain a cross-match product. Missing options to create \
                         it: {}.",
                        xmatch_path.display(),
                        missing.join(", ")
                    );
                }

                XMatch::create(
                    &xmatch_path,
                    NewProduct {
                        version: xmatch_version.unwrap(),
                        epoch: epoch.unwrap(),
                        pixelation_order: pixelation_order.unwrap(),
                        run_id: run_id.unwrap(),
                    },
                )?
            };

            let product_run_id = xm.model.run_id;

            let join_paths = match join_paths {
                Some(path) => read_join_paths(&path)?,
                None => Vec::new(),
            };

            let cat_model = xm.add_catalogue(
                &hats_path,
                AddCatalogueOptions {
                    name,
                    schema_path: schema,
                    skip_phases,
                    join_paths,
                    query_radius,
                    n_workers: n_workers.map(|n| n.get()),
                },
            )?;

            let phases = cat_model
                .phases
                .iter()
                .map(|phase| phase.phase.to_string())
                .collect::<Vec<_>>()
                .join(", ");

            println!(
                "{} Added catalogue {} to {} (run_id={}, phases: {phases}).",
                style("✔").green(),
                style(&cat_model.name).blue(),
                xmatch_path.display(),
                product_run_id,
            );
        }

        Commands::Update {
            xmatch_path,
            catalogue,
            hats_path,
            schema,
        } => {
            init_console_logging(false)?;
            let mut xm = XMatch::open(&xmatch_path)?;

            let update = xm.update_catalogue(
                &catalogue,
                UpdateCatalogueOptions {
                    hats_path,
                    schema_path: schema,
                },
            )?;

            println!(
                "{} Marked catalogue {} for update {}. Run 'xmatch-rs run' to cross-match the \
                 new rows.",
                style("✔").green(),
                style(&catalogue).blue(),
                update.update,
            );
        }

        Commands::Run {
            xmatch_path,
            delete_temporary,
            skip_checks,
            n_workers,
            skip_phase_4,
            logging,
        } => {
            let mut xm = XMatch::open(&xmatch_path)?;
            init_xmatch_logging(&logging, &xmatch_path, xm.version())?;

            xm.run(&RunOptions {
                delete_temporary,
                skip_checks,
                n_workers_phase_4: n_workers.map(|n| n.get()),
                run_phase_4: !skip_phase_4,
                show_progress: !logging.quiet,
            })?;
        }

        Commands::RunPhase4 {
            xmatch_path,
            n_workers,
            no_check,
            logging,
        } => {
            let xm = XMatch::open(&xmatch_path)?;
            init_xmatch_logging(&logging, &xmatch_path, xm.version())?;

            if !xm.model.catalogues.iter().all(|cat| cat.complete) {
                bail!("Not all catalogues are complete. Run 'xmatch-rs run' first.");
            }

            xm.run_phase_4(n_workers.map(|n| n.get()), !no_check)?;
        }

        Commands::CheckPhase4 {
            xmatch_path,
            n_workers,
            quiet,
        } => {
            init_console_logging(quiet)?;
            let xm = XMatch::open(&xmatch_path)?;

            xm.check_phase_4(n_workers.map(|n| n.get()))?;
            println!("{} All phase 4 invariants hold.", style("✔").green());
        }

        Commands::BuildLinks {
            xmatch_path,
            overwrite,
            n_workers,
            quiet,
        } => {
            init_console_logging(quiet)?;
            let xm = XMatch::open(&xmatch_path)?;

            if !xm.build_links(overwrite, n_workers.map(|n| n.get()))? {
                bail!("The product does not define phase_4.bootstrap or phase_4.previous_product.");
            }

            println!(
                "{} Links written to {}.",
                style("✔").green(),
                xmatch_path.join("links").display()
            );
        }

        Commands::Delete {
            xmatch_path,
            catalogue,
            phase,
            remove,
            force,
        } => {
            init_console_logging(false)?;
            let mut xm = XMatch::open(&xmatch_path)?;

            xm.delete_catalogue_data(&catalogue, phase, remove, force)?;

            let what = match phase {
                Some(phase) => format!("phase {phase} data"),
                None => "data".to_string(),
            };
            println!(
                "{} Deleted {what} for catalogue {}.",
                style("✔").green(),
                style(&catalogue).blue()
            );
        }

        Commands::Describe { xmatch_path } => {
            init_console_logging(false)?;
            let xm = XMatch::open(&xmatch_path)?;

            let spinner = xmatch_rs::progress::spinner("Collecting statistics");
            let df = xm.describe();
            spinner.finish_and_clear();

            // Show all the columns and rows.
            unsafe {
                std::env::set_var("POLARS_FMT_MAX_COLS", "-1");
                std::env::set_var("POLARS_FMT_MAX_ROWS", "-1");
            }
            println!("{}", df?);
        }

        Commands::Database(_) => unreachable!(),
    }

    Ok(())
}

/// Checks that the options passed to `add` match an existing product.
fn check_matches(
    xm: &XMatch,
    version: Option<&str>,
    epoch: Option<f32>,
    pixelation_order: Option<u8>,
    run_id: Option<i64>,
) -> Result<()> {
    let model = &xm.model;

    if let Some(version) = version
        && version != model.version
    {
        bail!(
            "--version {version} does not match the version of the product ({}).",
            model.version
        );
    }

    if let Some(epoch) = epoch
        && epoch != model.epoch
    {
        bail!(
            "--epoch {epoch} does not match the epoch of the product ({}).",
            model.epoch
        );
    }

    if let Some(order) = pixelation_order
        && order != model.pixelation_order
    {
        bail!(
            "--pixelation-order {order} does not match the pixelation order of the \
                 product ({}).",
            model.pixelation_order
        );
    }

    if let Some(run_id) = run_id
        && run_id != model.run_id
    {
        bail!(
            "--run-id {run_id} does not match the run ID of the product ({}).",
            model.run_id
        );
    }

    Ok(())
}

/// Reads a YAML or JSON file with a list of join paths.
fn read_join_paths(path: &Path) -> Result<Vec<JoinPathModel>> {
    let data = std::fs::read_to_string(path)
        .with_context(|| format!("Cannot read join paths file {}.", path.display()))?;

    let value: serde_yaml::Value = serde_yaml::from_str(&data)
        .with_context(|| format!("Invalid join paths file {}.", path.display()))?;

    match value {
        serde_yaml::Value::Null => Ok(Vec::new()),
        serde_yaml::Value::Sequence(_) => Ok(serde_yaml::from_value(value)
            .with_context(|| format!("Invalid join paths in {}.", path.display()))?),
        _ => bail!("Join paths file must contain a list."),
    }
}

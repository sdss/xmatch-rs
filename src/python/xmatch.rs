/*
 *  @Author: José Sánchez-Gallego (gallegoj@uw.edu)
 *  @Date: 2026-06-15
 *  @Filename: xmatch.rs
 *  @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)
 */

#[pyo3::pymodule(name = "xmatch")]
pub(crate) mod py_xmatch {

    use anyhow::Result;
    use log::LevelFilter;
    use pyo3::prelude::*;
    use pyo3_log::{Caching, Logger};
    use std::sync::LazyLock;
    use std::{path::PathBuf, sync::Mutex};

    use crate::xmatch;
    use crate::xmatch::models::{XMatchData, XMatchModel, XMatchOptions};
    use crate::xmatch::tools::{move_temp_files, test_progress_tracker};

    // Prevent setting the pyo3_log logger more than once as that fails.
    static LOGGER_SET: LazyLock<Mutex<bool>> = LazyLock::new(|| Mutex::new(false));

    #[pyfunction(name = "init_logger")]
    pub fn py_init_logger(py: Python, name: String, use_trace: bool) -> Result<()> {
        // The log crate uses :: instead of .
        let target = name.replace(".", "::");

        // Install a new logger if it has not yet been installed.
        // Note that this sets the target but when we call log::info!() and similar, the
        // target is set to the current module. The Python code ensures that the target is
        // always "xmatch_rs" so that any submodule is also captured by the logger.
        let mut is_logger_set = LOGGER_SET.lock().unwrap();
        if !*is_logger_set {
            Logger::new(py, Caching::LoggersAndLevels)?
                .filter_target(
                    target.clone(),
                    if use_trace {
                        LevelFilter::Trace
                    } else {
                        LevelFilter::Debug
                    },
                )
                .install()
                .expect("Someone installed a logger before us.");
            *is_logger_set = true;
        }

        log::set_max_level(if use_trace {
            LevelFilter::Trace
        } else {
            LevelFilter::Debug
        });

        log::info!(
            "Logger initialized for target '{}', use_trace={}.",
            target,
            use_trace
        );

        Ok(())
    }

    #[pyfunction(name = "get_max_catalogid")]
    pub fn py_get_max_catalogid(xmatch_path: PathBuf) -> Result<u64> {
        let max_catalogid = xmatch::tools::get_max_catalogid(xmatch_path, true)?;
        Ok(max_catalogid)
    }

    #[pyfunction(name = "delete_catalogue_from_dataset")]
    pub fn py_delete_catalogue_from_dataset(
        xmatch_path: PathBuf,
        catalogue_name: &str,
        version: &str,
        phase: Option<usize>,
    ) -> Result<()> {
        xmatch::tools::delete_catalogue_from_dataset(xmatch_path, catalogue_name, version, phase)?;

        Ok(())
    }

    #[pyfunction(name = "run_phase_1")]
    pub fn py_run_xmatch_phase_1(
        py: Python<'_>,
        xmatch_path: PathBuf,
        xmatch_model_data: String,
        catalogue_name: String,
        move_files: bool,
        progress_file: Option<PathBuf>,
    ) -> Result<()> {
        let xmatch_model: XMatchModel = serde_json::from_str(&xmatch_model_data)?;

        let xmatch_options = XMatchOptions {
            move_files,
            progress_file,
        };

        let xmatch_data = XMatchData {
            path: xmatch_path.clone(),
            catalogue_name: catalogue_name.clone(),
            model: xmatch_model,
            options: xmatch_options,
        };

        let phase_1_cl = || xmatch::phase_1::run_phase_1(xmatch_data);

        // We need to detach the Python GIL to allow logging inside the Rayon threads.
        log::trace!("Detaching GIL for phase 1 with trace logging.");
        py.detach(phase_1_cl)
    }

    #[pyfunction(name = "run_phase_2")]
    pub fn py_run_xmatch_phase_2(
        py: Python<'_>,
        xmatch_path: PathBuf,
        xmatch_model_data: String,
        catalogue_name: String,
        move_files: bool,
        progress_file: Option<PathBuf>,
    ) -> Result<()> {
        let xmatch_model: XMatchModel = serde_json::from_str(&xmatch_model_data)?;

        let xmatch_options = XMatchOptions {
            move_files,
            progress_file,
        };

        let xmatch_data = XMatchData {
            path: xmatch_path.clone(),
            catalogue_name: catalogue_name.clone(),
            model: xmatch_model,
            options: xmatch_options,
        };

        let phase_2_cl = || xmatch::phase_2::run_phase_2(xmatch_data);

        // We need to detach the Python GIL to allow logging inside the Rayon threads.
        log::trace!("Detaching GIL for phase 2 with trace logging.");
        py.detach(phase_2_cl)
    }

    #[pyfunction(name = "run_phase_3")]
    pub fn py_run_xmatch_phase_3(
        py: Python<'_>,
        xmatch_path: PathBuf,
        xmatch_model_data: String,
        catalogue_name: String,
        move_files: bool,
        progress_file: Option<PathBuf>,
    ) -> Result<()> {
        let xmatch_model: XMatchModel = serde_json::from_str(&xmatch_model_data)?;
        let xmatch_options = XMatchOptions {
            move_files,
            progress_file,
        };

        let xmatch_data = XMatchData {
            path: xmatch_path.clone(),
            catalogue_name: catalogue_name.clone(),
            model: xmatch_model,
            options: xmatch_options,
        };

        let phase_3_cl = || xmatch::phase_3::run_phase_3(xmatch_data);

        // We need to detach the Python GIL to allow logging inside the Rayon threads.
        log::trace!("Detaching GIL for phase 3 with trace logging.");
        py.detach(phase_3_cl)
    }

    #[pyfunction(name = "run_phase_4")]
    #[pyo3(signature = (xmatch_path, xmatch_model_data, n_workers=None, check=true))]
    pub fn py_run_phase_4(
        py: Python<'_>,
        xmatch_path: PathBuf,
        xmatch_model_data: String,
        n_workers: Option<usize>,
        check: bool,
    ) -> Result<()> {
        let xmatch_model: XMatchModel = serde_json::from_str(&xmatch_model_data)?;
        py.detach(|| xmatch::phase_4::run_phase_4(xmatch_path, xmatch_model, n_workers, check))
    }

    #[pyfunction(name = "build_links")]
    #[pyo3(signature = (xmatch_path, xmatch_model_data, overwrite=false, n_workers=None))]
    pub fn py_build_links(
        py: Python<'_>,
        xmatch_path: PathBuf,
        xmatch_model_data: String,
        overwrite: bool,
        n_workers: Option<usize>,
    ) -> Result<bool> {
        let xmatch_model: XMatchModel = serde_json::from_str(&xmatch_model_data)?;
        py.detach(|| {
            xmatch::phase_4::links::build_links(&xmatch_path, &xmatch_model, overwrite, n_workers)
        })
    }

    #[pyfunction(name = "check_phase_4")]
    #[pyo3(signature = (xmatch_path, xmatch_model_data, n_workers=None))]
    pub fn py_check_phase_4(
        py: Python<'_>,
        xmatch_path: PathBuf,
        xmatch_model_data: String,
        n_workers: Option<usize>,
    ) -> Result<()> {
        let xmatch_model: XMatchModel = serde_json::from_str(&xmatch_model_data)?;
        py.detach(|| xmatch::phase_4::check_invariants(xmatch_path, &xmatch_model, n_workers))
    }

    #[pyfunction(name = "has_pending_targets")]
    pub fn py_has_pending_targets(xmatch_path: PathBuf) -> Result<bool> {
        xmatch::phase_4::has_pending_targets(xmatch_path)
    }

    #[pyfunction(name = "sdss_id_from_catalogid")]
    pub fn py_sdss_id_from_catalogid(catalogid: u64) -> u64 {
        xmatch::tools::sdss_id_from_catalogid(catalogid)
    }

    #[pyfunction(name = "run_id_from_catalogid")]
    pub fn py_run_id_from_catalogid(catalogid: u64) -> u64 {
        xmatch::tools::run_id_from_catalogid(catalogid)
    }

    #[pyfunction(name = "compose_catalogid")]
    pub fn py_compose_catalogid(run_id: u64, sdss_id: u64) -> Result<u64> {
        if run_id >= 2048 || sdss_id > xmatch::tools::SDSS_ID_MASK {
            anyhow::bail!("run_id or sdss_id out of range.");
        }
        Ok(xmatch::tools::compose_catalogid(run_id, sdss_id))
    }

    #[pyfunction(name = "is_valid_run_id")]
    pub fn py_is_valid_run_id(run_id: u64) -> bool {
        xmatch::tools::is_valid_run_id(run_id)
    }

    #[pyfunction(name = "move_temporary_files")]
    pub fn py_move_temporary_files(
        temp_path: PathBuf,
        final_path: PathBuf,
        suffix: Option<String>,
    ) -> Result<()> {
        move_temp_files(temp_path, final_path, suffix)?;
        Ok(())
    }

    #[pyfunction(name = "test_progress_tracker")]
    pub fn py_test_progress_tracker(
        py: Python<'_>,
        progress_file: PathBuf,
        log_messages: bool,
    ) -> Result<()> {
        py.detach(|| test_progress_tracker(progress_file, log_messages))
    }

    #[pymodule_init]
    fn init(m: &Bound<'_, PyModule>) -> Result<()> {
        // Add the submodule to the sys.path.
        let py = m.py();
        py.import("sys")?
            .getattr("modules")?
            .set_item("xmatch_rs._xmatch_rs_lib.xmatch", m)?;
        Ok(())
    }
}

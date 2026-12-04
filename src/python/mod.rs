/*
 *  @Author: José Sánchez-Gallego (gallegoj@uw.edu)
 *  @Date: 2026-05-18
 *  @Filename: mod.rs
 *  @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)
 */

mod hats;
mod healpix;
mod knn;
mod xmatch;

use polars::error::PolarsWarning;

/// Handles the warnings emitted by Polars with `polars_warn!`.
///
/// Polars warns once per process that `POLARS_MAX_BLOCKING_THREAD_COUNT` was reached when
/// many workers scan Parquet files in parallel, as the cross-match phases do. The blocking
/// work is queued, not lost, so the warning is dropped. Every other warning is printed to
/// stderr, as Polars does by default. Warnings are not sent to the Python logger because
/// they can be emitted from Polars threads while the main thread holds the GIL.
fn handle_polars_warning(message: &str, warning: PolarsWarning) {
    if message.contains("POLARS_MAX_BLOCKING_THREAD_COUNT") {
        return;
    }

    eprintln!("{warning:?}: {message}");
}

// Define the Python module
#[pyo3::pymodule(name = "_xmatch_rs_lib")]
mod xmatch_rs_pymodule {
    #[pymodule_export]
    use super::xmatch::py_xmatch;

    #[pymodule_export]
    use super::hats::py_hats;

    #[pymodule_export]
    use super::healpix::py_healpix;

    #[pymodule_export]
    use super::knn::py_knn;

    #[pymodule_init]
    fn init(_m: &pyo3::Bound<'_, pyo3::types::PyModule>) -> pyo3::PyResult<()> {
        polars::error::set_warning_function(super::handle_polars_warning);
        Ok(())
    }
}

/*
 *  @Author: José Sánchez-Gallego (gallegoj@uw.edu)
 *  @Date: 2026-03-18
 *  @Filename: polars_extensions.rs
 *  @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)
 */

use super::healpix;
use pyo3_polars::derive::polars_expr;
use pyo3_polars::export::polars_core::prelude::arity::broadcast_binary_elementwise;
use pyo3_polars::export::polars_core::prelude::*;
use serde::Deserialize;

#[derive(Deserialize)]
struct GetHEALPixKwargs {
    order: u8,
}

/// Polars expression to compute HEALPix index from RA and Dec for a given order.
#[polars_expr(output_type=UInt64)]
fn get_healpix(inputs: &[Series], kwargs: GetHEALPixKwargs) -> PolarsResult<Series> {
    let ra: &Float64Chunked = inputs[0].f64()?;
    let dec: &Float64Chunked = inputs[1].f64()?;

    let out: UInt64Chunked =
        broadcast_binary_elementwise(ra, dec, |ra: Option<f64>, dec: Option<f64>| {
            match (ra, dec) {
                (Some(ra), Some(dec)) => {
                    Some(healpix::ra_dec_to_healpix(ra, dec, kwargs.order) as u64)
                }
                _ => None,
            }
        });

    Ok(out.into_series())
}

/// A `UInt64` literal. `lit()` cannot represent values above `i64::MAX`, such as
/// provisional catalogids, without the `dtype-i128` feature.
pub fn lit_u64(value: u64) -> polars::prelude::Expr {
    use polars::prelude::*;
    Expr::Literal(LiteralValue::Scalar(Scalar::new(
        DataType::UInt64,
        AnyValue::UInt64(value),
    )))
}

/// Native Polars expression that extracts the sdss_id from a catalogid column.
pub fn sdss_id_expr(catalogid: polars::prelude::Expr) -> polars::prelude::Expr {
    use polars::prelude::*;
    catalogid
        .cast(DataType::UInt64)
        .and(lit_u64(crate::xmatch::tools::SDSS_ID_MASK))
}

/// Native Polars expression that extracts the run_id from a catalogid column.
pub fn run_id_expr(catalogid: polars::prelude::Expr) -> polars::prelude::Expr {
    use polars::prelude::*;
    catalogid.cast(DataType::UInt64) / lit_u64(1_u64 << crate::xmatch::tools::RUN_ID_BIT_SHIFT)
}

/// Native Polars expression that composes a catalogid from a run_id and an sdss_id column.
pub fn compose_catalogid_expr(
    run_id: u64,
    sdss_id: polars::prelude::Expr,
) -> polars::prelude::Expr {
    use polars::prelude::*;
    sdss_id
        .cast(DataType::UInt64)
        .or(lit_u64(run_id << crate::xmatch::tools::RUN_ID_BIT_SHIFT))
}

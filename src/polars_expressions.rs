/*
 *  @Author: José Sánchez-Gallego (gallegoj@uw.edu)
 *  @Date: 2026-03-18
 *  @Filename: polars_expressions.rs
 *  @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)
 */

//! Native Polars expressions used by the cross-match.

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

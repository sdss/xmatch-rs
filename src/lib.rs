/*
 *  @Author: José Sánchez-Gallego (gallegoj@uw.edu)
 *  @Date: 2026-03-18
 *  @Filename: lib.rs
 *  @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)
 */

//! Astronomical catalogue cross-matching for SDSS.
//!
//! The cross-match reads catalogues stored as HATS collections (see `hats-rs`) and produces
//! a cross-match product with the `catalog` and `catalog_to_<catalogue>` datasets. The
//! [`database`] module loads products and HATS collections into PostgreSQL.

pub mod database;
pub mod hats;
pub mod healpix;
pub mod knn;
pub mod logging;
pub mod polars_expressions;
pub mod progress;
pub mod schema;
pub mod tools;
pub mod xmatch;

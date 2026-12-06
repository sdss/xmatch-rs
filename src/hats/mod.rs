/*
 *  @Author: José Sánchez-Gallego (gallegoj@uw.edu)
 *  @Date: 2026-05-17
 *  @Filename: mod.rs
 *  @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)
 */

//! Read-only access to HATS collections. Use `hats-rs` to create and modify them.

pub mod dataset;
pub mod margin;
pub mod tools;

pub(crate) mod path_providers;

/*
 *  @Author: José Sánchez-Gallego (gallegoj@uw.edu)
 *  @Date: 2026-10-26
 *  @Filename: mod.rs
 *  @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)
 */

#[allow(clippy::module_inception)]
mod phase_1;
mod phase_1_column;
mod phase_1_join_table;

pub(crate) use phase_1::run_phase_1;

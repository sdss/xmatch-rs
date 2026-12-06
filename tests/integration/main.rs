/*
 *  @Author: José Sánchez-Gallego (gallegoj@uw.edu)
 *  @Date: 2026-12-05
 *  @Filename: main.rs
 *  @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)
 */

//! Integration tests.
//!
//! All the integration tests are compiled into a single binary to avoid linking
//! the library and its dependencies once per test file. Run a single group with,
//! e.g., `cargo test --test integration cli::`.

mod common;

mod catalogid;
mod cli;
mod database;
mod phase_4;
mod update;
mod xmatch;

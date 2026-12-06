# AGENTS.md

## Mission

This repository implements astronomical catalogue cross-matching for SDSS in Rust. It cross-matches catalogues stored as [HATS](https://www.ivoa.net/documents/Notes/HATS/20250822/NOTE-hats-ivoa-1.0-20250822.html) collections and loads cross-match products, HATS collections, and Parquet files into PostgreSQL. It is a Rust-only project with a command line interface.

Converting catalogues to HATS collections and handling them (indices, margins, catalogue schemas) is done by the separate `hats-rs` project, which has a Python interface. This project only reads HATS collections.

Keep changes small, correct, and consistent with the existing architecture. Prefer the least invasive fix that preserves the public API and behaviour of the library and the CLI.

## Project structure

- `src/xmatch/` — The cross-matching engine: phases 1-4, the configuration models (`models.rs`), and the cross-match product (`product.rs`), which adds catalogues and runs the phases.
- `src/database/` — Loading and handling database tables (`load-xmatch`, `load-hats`, `load-table`, `download-table`, `copy-table`), using the `postgres` crate and `COPY`.
- `src/hats/` — Read-only access to HATS collections.
- `src/schema.rs` — Read-only access to the catalogue schemas (`_schema.yaml`) created by `hats-rs`.
- `src/logging.rs`, `src/progress.rs` — Console and file logging, and `indicatif` progress bars and spinners.
- `src/bin/cli/` — The `xmatch-rs` command line interface (`clap`).
- `tests/` — Integration tests.
- `Cargo.toml` — Crate configuration.

## Working rules

- Preserve backwards compatibility of `xmatch.yaml` files and cross-match products unless a task explicitly requires a breaking change.
- Keep the CLI behaviour stable unless the issue requires otherwise.
- Avoid unrelated refactors or broad cleanup in the same patch.
- Add or update tests for any bug fix or feature change that affects runtime behaviour.
- Match the surrounding style and naming conventions of the file being edited.
- Use `log` for messages from the library and `crate::progress` for progress bars and spinners, so that log messages do not garble active progress bars.

## Validation commands

Run the smallest relevant validation for the scope of the change. Typical commands:

- `cargo test --all-targets`
- `cargo clippy --all-targets -- -D warnings`
- `cargo fmt --all -- --check`

The database tests only run if `XMATCH_RS_TEST_DATABASE_URI` points to a PostgreSQL database where the user can create schemas.

## Before finishing

- Verify the relevant checks pass before claiming completion.
- Summarise the verification commands and outcomes in the final response.
- Keep commit messages and PR summaries focused on the behaviour that changed.

## Communication expectations

- Be explicit about assumptions when something is ambiguous.
- Call out risk or edge cases when a fix changes observable behaviour.
- If a task is blocked by missing context, ask for the required information instead of guessing.

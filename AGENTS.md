# AGENTS.md

## Mission

This repository implements astronomical catalogue cross-matching for SDSS in Rust. It cross-matches catalogues stored as [HATS](https://www.ivoa.net/documents/Notes/HATS/20250822/NOTE-hats-ivoa-1.0-20250822.html) collections and loads cross-match products and Parquet files into PostgreSQL. It is a Rust-only project with a command line interface.

Converting catalogues to HATS collections and handling them (indices, margins, catalogue schemas, loading them into the database) is done by the separate `hats-rs` project, which has a Python interface. This project only reads HATS collections.

Keep changes small, correct, and consistent with the existing architecture. Prefer the least invasive fix that preserves the public API and behaviour of the library and the CLI.

## Project structure

- `src/xmatch/` — The cross-matching engine: phases 1-4, the configuration models (`models.rs`), and the cross-match product (`product.rs`), which adds catalogues and runs the phases.
- `src/database/` — Loading and handling database tables (`load-xmatch`, `load-sdss-id`, `load-table`, `download-table`, `copy-table`), using the `postgres` crate and `COPY`.
- `src/hats/` — Read-only access to HATS collections.
- `src/schema.rs` — Read-only access to the catalogue schemas (`_schema.yaml`) created by `hats-rs`.
- `src/logging.rs`, `src/progress.rs` — Console and file logging, and `indicatif` progress bars and spinners.
- `src/bin/cli/` — The `xmatch-rs` command line interface (`clap`).
- `tests/integration/` — Integration tests, compiled into a single binary. Add new test files as modules in `tests/integration/main.rs`.
- `Cargo.toml` — Crate configuration.

## Working rules

- Preserve backwards compatibility of `xmatch.yaml` files and cross-match products unless a task explicitly requires a breaking change.
- Keep the CLI behaviour stable unless the issue requires otherwise.
- Avoid unrelated refactors or broad cleanup in the same patch.
- Add or update tests for any bug fix or feature change that affects runtime behaviour.
- Match the surrounding style and naming conventions of the file being edited.
- Use `log` for messages from the library and `crate::progress` for progress bars and spinners, so that log messages do not garble active progress bars.

### Maintaining the CHANGELOG.md file

- The CHANGELOG file is a Markdown file in which the second level header is the release version, in the format `## <tag-without-v> - <release-date>`. Possible subsections are:
  - `### 🚀 New` for new features.
  - `### ✨ Improved` for improvements on existing features.
  - `### 🔧 Fixed` for bug fixes.
  - `### 💥 Breaking changes` for breaking changes.
  - `### ⚙️ Engineering` for behind-the-scenes changes that do not affect the user (packaging, linting, build system, etc.)
- Changes to the currently untagged version go under `## Next release`.
- When opening a PR for a change, the change must be preceded by a link to the PR in the format `- #<PR-number>: <text describing the change>`.
- If a PR has multiple changes in the same subsection, list the PR once, as `- #<PR-number>:`, followed by a nested list with one sub-item per change, instead of repeating the PR for each change.
- Keep items with PR numbers on top and ordered by PR.
- Always keep the Markdown files properly formatted and linted.

### Tagging

- When asked to task, always confirm with the user if you do not receive a tag version or a semantic part to update (for example `Tag a new minor version`). The tag name should NOT be prefixed by a `v`. Update the `CHANGELOG.md` by converting the `Next release` section to the released format.
- After tagging and pushing, bump the version to the next alpha release (e.g., from `0.2.3` bump to `0.2.4-alpha.1`). Do not add the `Next release` header in the `CHANGELOG` until the first change.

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

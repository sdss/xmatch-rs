<!-- markdownlint-disable MD033 MD041 -->
<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/xmatch-rs_logo.png" />
    <source media="(prefers-color-scheme: light)" srcset="assets/xmatch-rs_logo_light.png" />
    <img src="assets/xmatch-rs_logo_light.png" alt="xmatch-rs" width="300" />
  </picture>
</p>
<!-- markdownlint-enable MD033 MD041 -->

# xmatch-rs

Astronomical catalogue cross-matching for SDSS, written in Rust.

`xmatch-rs` cross-matches catalogues stored as [HATS](https://www.ivoa.net/documents/Notes/HATS/20250822/NOTE-hats-ivoa-1.0-20250822.html) collections into a single cross-match product (the `catalog` and `catalog_to_<catalogue>` datasets) and loads cross-match products and Parquet files into PostgreSQL.

Catalogues are converted to HATS collections with [hats-rs](https://github.com/sdss/hats-rs), which was split from this project and contains all the Python tools for conversion and for handling HATS collections, including loading a HATS collection into the database (`hats-rs load-hats`).

## Installation

Prebuilt binaries are available for Linux and macOS (x86_64 and aarch64). To install the latest release to `~/.local/bin`:

```console
curl -fsSL https://raw.githubusercontent.com/sdss/xmatch-rs/main/install.sh | bash
```

To install a specific version or to a different directory:

```console
curl -fsSL https://raw.githubusercontent.com/sdss/xmatch-rs/main/install.sh | bash -s -- --version 0.1.0 --dir /usr/local/bin
```

The version and installation directory can also be set with the `XMATCH_RS_VERSION` and `XMATCH_RS_INSTALL_DIR` environment variables. Binaries can also be downloaded manually from the [releases page](https://github.com/sdss/xmatch-rs/releases).

### Building from source

To build and install from source with a Rust toolchain:

```console
cargo install --git https://github.com/sdss/xmatch-rs --features performant
```

Use `--tag <tag>` to install a specific version, or `--branch <branch>` to install a branch.

## Cross-matching

A cross-match product is a directory with an `xmatch.yaml` configuration file. Catalogues are added in priority order; the first `add` creates the product:

```console
xmatch-rs add my_xmatch hats/gaia_dr3 --plan 1.0.0 --epoch 2016.0 --pixelation-order 5 --run-id 100
xmatch-rs add my_xmatch hats/twomass_psc --query-radius 1.0
xmatch-rs add my_xmatch hats/tic_v8 --join-paths tic_join_paths.yaml
```

Then run all the incomplete catalogues. After the last catalogue, phase 4 replaces the provisional `catalogids` with stable ones:

```console
xmatch-rs run my_xmatch
xmatch-rs describe my_xmatch
```

Phase 4 can inherit `sdss_ids` from the SDSS-V cross-matches, a previous product, or explicit lists, configured in the `phase_4` section of `xmatch.yaml`. See [docs/phase_4.md](docs/phase_4.md) for the options and the workflow of phase 4.

Other commands:

| Command | Description |
| --- | --- |
| `update` | Updates the last catalogue with new rows (see [Updating a catalogue](#updating-a-catalogue)). |
| `run-phase-4` | Runs phase 4 (stable `catalogids`) alone, e.g., to resume after a failure. |
| `check-phase-4` | Checks the invariants of a product after phase 4. |
| `build-links` | Builds the links to previous `sdss_ids` from the `phase_4` configuration. |
| `delete` | Deletes the data added by a catalogue so that it can be run again. |
| `describe` | Shows the number of rows, entries, and matches per catalogue and phase. |

`run` writes a log file to `~/.local/share/xmatch_rs/logs/xmatch_<plan>.log` by default (see `--log-file`, `--no-log-file`, and `--trace`).

### Adding a catalogue to a finished product

A catalogue can be added to a product after phase 4 has run. `run` cross-matches only the new catalogue and existing `catalogids` do not change. The addition is recorded as update 1 of the catalogue, so that only its rows are loaded if the cross-match is already in the database:

```console
xmatch-rs add my_xmatch hats/my_targets
xmatch-rs run my_xmatch
xmatch-rs database load-xmatch postgresql://sdss@db/sdss5db my_xmatch --update 1
```

Only the rows of the last catalogue can be loaded separately. To add several catalogues, add, run, and load them one at a time.

### Updating a catalogue

The last catalogue of a product can be updated with new rows, e.g., after its HATS collection is rebuilt with `hats-rs`. `update` marks its phases as incomplete, keeping their options, and `run` cross-matches only the rows that are not yet in the product and runs phase 4 on the new targets. Existing `catalogids` do not change:

```console
xmatch-rs update my_xmatch tic_v8 --hats-path hats/tic_v8_new
xmatch-rs run my_xmatch
xmatch-rs database load-xmatch postgresql://sdss@db/sdss5db my_xmatch --update 1
```

Rows are identified by their primary key: rows that changed or were removed from the catalogue are not updated in the product. Only the last catalogue can be updated (catalogues processed after it would not be cross-matched against the new rows), phase 4 must have run, and the catalogue parameters in its schema (primary key, coordinates, proper motions, epoch) must not change. `load-xmatch --update <N>` loads only the rows added by update `N` into a version that is already in the database. If the catalogue was itself added to a finished product, its addition is update 1 and later updates start at 2.

## Loading the database

Database commands take a database URI (`postgresql://user:password@host:port/database`) and stream the data with `COPY`. If the URI does not include a password, it is read from the PostgreSQL password file (`$PGPASSFILE` or `~/.pgpass`):

```console
# Load a cross-match product into catalogdb.catalog and catalogdb.catalog_to_<catalogue>.
xmatch-rs database load-xmatch postgresql://sdss@db/sdss5db my_xmatch -w 8

# Populate catalogdb.sdss_id_flat and catalogdb.sdss_id_to_catalog for the catalogids in
# targetdb.target (or in a Parquet file with a catalogid column, with --catalogids).
xmatch-rs database load-sdss-id postgresql://sdss@db/sdss5db my_xmatch --targetdb

# Load Parquet files into a table.
xmatch-rs database load-table postgresql://sdss@db/sdss5db my_table data/ --schema catalogdb --primary-key id

# Download a table to Parquet files, and copy a table between databases.
xmatch-rs database download-table postgresql://sdss@db/sdss5db sdss_id_to_catalog output/ --schema catalogdb
xmatch-rs database copy-table postgresql://sdss@db1/sdss5db postgresql://sdss@db2/sdss5db gaia_dr3_source --source-schema catalogdb
```

Run `xmatch-rs <command> --help` for all the options.

## Development

```console
cargo build
cargo test --all-targets
cargo clippy --all-targets -- -D warnings
```

The database tests run only if `XMATCH_RS_TEST_DATABASE_URI` points to a PostgreSQL database where the user can create schemas.

# xmatch-rs

Astronomical catalogue cross-matching for SDSS, written in Rust.

`xmatch-rs` cross-matches catalogues stored as [HATS](https://www.ivoa.net/documents/Notes/HATS/20250822/NOTE-hats-ivoa-1.0-20250822.html) collections into a single cross-match product (the `catalog` and `catalog_to_<catalogue>` datasets) and loads products, HATS collections, and Parquet files into PostgreSQL.

Catalogues are converted to HATS collections with [hats-rs](https://github.com/sdss/hats-rs), which was split from this project and contains all the Python tools for conversion and for handling HATS collections.

## Installation

Download a binary for your platform from the [releases page](https://github.com/sdss/xmatch-rs/releases), or build it from source with a Rust toolchain:

```console
cargo install --git https://github.com/sdss/xmatch-rs --features performant
```

## Cross-matching

A cross-match product is a directory with an `xmatch.yaml` configuration file. Catalogues are added in priority order; the first `add` creates the product:

```console
xmatch-rs add my_xmatch hats/gaia_dr3 --version 1.0.0 --epoch 2016.0 --pixelation-order 5 --run-id 100
xmatch-rs add my_xmatch hats/twomass_psc --query-radius 1.0
xmatch-rs add my_xmatch hats/tic_v8 --join-paths tic_join_paths.yaml
```

Then run all the incomplete catalogues. After the last catalogue, phase 4 replaces the provisional catalogids with stable ones:

```console
xmatch-rs run my_xmatch
xmatch-rs describe my_xmatch
```

Other commands:

| Command | Description |
| --- | --- |
| `run-phase-4` | Runs phase 4 (stable catalogids) alone, e.g., to resume after a failure. |
| `check-phase-4` | Checks the invariants of a product after phase 4. |
| `build-links` | Builds the links to previous sdss_ids from the `phase_4` configuration. |
| `delete` | Deletes the data added by a catalogue so that it can be run again. |
| `describe` | Shows the number of rows, entries, and matches per catalogue and phase. |

`run` writes a log file to `~/.local/share/xmatch_rs/logs/xmatch_<version>.log` by default (see `--log-file`, `--no-log-file`, and `--trace`).

## Loading the database

Database commands take a database URI (`postgresql://user:password@host:port/database`) and stream the data with `COPY`:

```console
# Load a cross-match product into catalogdb.catalog and catalogdb.catalog_to_<catalogue>.
xmatch-rs database load-xmatch postgresql://sdss@db/sdss5db my_xmatch -w 8

# Load the object catalogue of a HATS collection, using the table and indices in its schema.
xmatch-rs database load-hats postgresql://sdss@db/sdss5db hats/gaia_dr3 -w 8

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

# Change Log

This document records the main changes to the `xmatch-rs` code.

## 0.3.0 - 2026-12-21

### 🚀 New

- [#43](https://github.com/sdss/xmatch-rs/pull/43): `run` records the addition of a catalogue to a finished product as update 1 of the catalogue. `database load-xmatch --update 1` then loads only the rows of the new catalogue into a cross-match plan that is already in the database. Later updates of the catalogue start at 2.
- `run` accepts `--no-check-invariants` to skip checking the invariants of the product after phase 4, equivalent to `--no-check` in `run-phase-4`.

### ✨ Improved

- Log messages printed to the console start with the UTC time, to the second.

### 🔧 Fixed

- [#43](https://github.com/sdss/xmatch-rs/pull/43):
  - `delete` removes the pixel and dataset directories that become empty. Previously, running the catalogue again could fail when reading them.
  - `update` no longer fails with a "Snapshot already exists" error if the data of the catalogue was deleted after a previous update.
- The last messages of a run that finished successfully were not written to the log file.

## 0.2.1 - 2026-12-20

### 🚀 New

- `database load-xmatch` creates the version table with a `run_id` column and populates it with the `run_id` of the cross-match. Existing version tables without a `run_id` column are not modified; a warning is shown and the `run_id` is not recorded.
- `database load-sdss-id --update` loads the selected catalogids of a cross-match whose sdss_ids were already loaded, skipping those already in `sdss_id_flat`. This can be used to add new targets in `targetdb.target` without reloading the whole cross-match.

### ✨ Improved

- [#42](https://github.com/sdss/xmatch-rs/pull/42): `database load-xmatch` combines small files up to `--chunk-size` rows and loads them with a single `COPY`, instead of using one `COPY` per file. This makes loading datasets with many small files several times faster.
- `database load-xmatch` creates the version table with a unique constraint on `plan`. Existing version tables are not modified.
- `database load-sdss-id` sets `ra_sdss_id` and `dec_sdss_id` to the coordinates of the catalogid, instead of copying them from the existing rows of inherited sdss_ids. The rows are copied directly into `sdss_id_flat`, without a staging table and lookup, which makes loading significantly faster, and `sdss_id_flat` no longer needs an index on `sdss_id`.

### 🔧 Fixed

- Draw progress bars one column narrower than the terminal, so they are not printed on a new line at every redraw when the terminal is narrower than the width it reports.

## 0.2.0 - 2026-12-13

### 💥 Breaking changes

- [#32](https://github.com/sdss/xmatch-rs/pull/32):
  - `xmatch-rs` is now a Rust-only project. The Python package and its PyO3 bindings were removed, and the CLI was rewritten in Rust with `clap`. Binaries for Linux and macOS are published with each release instead of a Python package.
  - The HATS conversion and handling tools (`hats convert`, `hats create-index`, `hats create-margin`, `database load-hats`, and the `schema` commands) and the corresponding Python and Rust code were moved to the new [hats-rs](https://github.com/sdss/hats-rs) project. `xmatch-rs` reads HATS collections and their `_schema.yaml` but does not create them.
  - The cross-match commands are now at the top level: `xmatch-rs add`, `run`, `run-phase-4`, `check-phase-4`, and `build-links` (previously `xmatch-rs xmatch <command>`). Boolean toggles such as `--create-table/--no-create-table` are now only the negative flags (`--no-create-table`), keeping the same defaults.
  - `database download-table` always streams the table with `COPY` and splits it into Parquet files in memory; the `--use-copy` and `--skip-existing` options were removed and the GNU `split` command is no longer needed. Use `--overwrite` to replace existing files.
  - `database load-hats` was removed. Loading a HATS collection into the database is done with `hats-rs load-hats`.
  - The Python-only `XMatch.create_density_map()` was removed.
- [#36](https://github.com/sdss/xmatch-rs/pull/36): The `version` of a cross-match product was renamed to `plan`. The `xmatch.yaml` field is now `plan`, the `--version` option of `xmatch-rs add` is now `--plan`, and the `catalog`, `catalog_to_<catalogue>`, and lineage Parquet datasets have a `plan` column instead of `version`. `database load-xmatch` reads the `plan` column to populate `version_id`. Existing products and `xmatch.yaml` files that use `version` are not compatible.
- [#40](https://github.com/sdss/xmatch-rs/pull/40):
  - `database load-xmatch` no longer creates a foreign key from `version_id` to the version table, since the per-row foreign key checks slow down loading into existing tables. Foreign keys created by previous versions are kept.
  - The database load commands no longer run `VACUUM ANALYZE` by default, and `VACUUM` and `ANALYZE` are now separate options. `--vacuum` in `load-xmatch`, `load-table`, and `copy-table` only runs `VACUUM`; use `--vacuum --analyze` for the previous behaviour. `load-sdss-id` accepts `--vacuum` and `--analyze` instead of `--no-vacuum`. In the library, `LoadTableOptions` and `LoadSdssIdOptions` no longer vacuum by default.

### 🚀 New

- [#29](https://github.com/sdss/xmatch-rs/pull/29): Added the `xmatch-rs database load-xmatch` CLI command to load a cross-match product into the database. The `catalog` and `catalog_to_<catalogue>` tables are created if they do not exist or appended to otherwise, and `_healpix_29` is renamed to `healpix_29`. The load fails before writing anything if a catalogue is incomplete, the version is already in the database, or the datamodel of the existing tables does not match the files.
- [#31](https://github.com/sdss/xmatch-rs/pull/31): Loading a cross-match into the database now adds the version to the `version` table (`plan` is the cross-match version, `tag` the `xmatch-rs` version), or reuses an existing row with the same `plan`. The `catalog` and `catalog_to_<catalogue>` tables have a `version_id` column referencing `version.id` instead of a `version` column. A legacy `version` column in existing tables is ignored. Added the `--version-table` CLI option.
- [#32](https://github.com/sdss/xmatch-rs/pull/32):
  - Added the `xmatch-rs delete` command to delete the data added by a catalogue, and `xmatch-rs describe` to show the number of rows, entries, and matches per catalogue and phase.
  - Added an `install.sh` script to download and install the release binaries.
- [#35](https://github.com/sdss/xmatch-rs/pull/35): Added the `xmatch-rs update` command to update the last catalogue of a product with new rows. `xmatch-rs run` then cross-matches only the rows that are not yet in the product, with the same phase options, and runs phase 4 on the new targets; existing catalogids do not change. Only the last catalogue can be updated, and its schema parameters must not change. `database load-xmatch --update <N>` loads only the rows added by an update into a cross-match plan that is already in the database. Phase 1 now also skips targets already in the final `catalog_to_<catalogue>` dataset, so an update does not duplicate the existing phase 1 associations.
- [#37](https://github.com/sdss/xmatch-rs/pull/37): Added the `xmatch-rs database load-sdss-id` CLI command to populate the `sdss_id_flat` and `sdss_id_to_catalog` tables for the catalogids of a cross-match product that are in a Parquet file (`--catalogids`) or in `targetdb.target` (`--targetdb`, skipping the targets that are in a carton whose name starts with `ops_sky`). Each catalogid has one sdss_id (`rank = 1`), inherited sdss_ids keep the `ra_sdss_id` and `dec_sdss_id` of their existing rows in `sdss_id_flat` (which must have an index on `sdss_id`), and columns for the primary keys of new catalogues are added to `sdss_id_to_catalog`, without indices, except for catalogues without matches to the loaded catalogids (e.g., `sdss5_skies_v2` when the sky targets are skipped). Both tables are vacuumed and analysed after loading unless `--no-vacuum` is passed. The load fails before writing anything if the cross-match plan has not been loaded into the database or the tables already contain catalogids with the run_id of the product.
- [#38](https://github.com/sdss/xmatch-rs/pull/38): Added `phase_4.explicit_links` to give explicit sdss_ids to rows of a catalogue in the run, read from a column of its HATS dataset (`sdss_id_column`) or from a Parquet file (`path`, `pk_column`, `sdss_id_column`). Explicit links take precedence over the bootstrap links, and phase 4 fails before committing anything if an explicit sdss_id cannot be honoured (e.g., two rows with the same explicit sdss_id in different targets). Explicit sdss_ids must be below `2^52`, and each primary key can have only one. `check-phase-4` checks that every explicit sdss_id is honoured.
- [#40](https://github.com/sdss/xmatch-rs/pull/40): Added `--rebuild-indices` to `database load-xmatch` and `database load-table`. The indices, primary key, and unique constraints of the existing tables are dropped before loading and recreated afterwards (keeping their names, definitions, tablespaces, and `CLUSTER` index), which is faster when loading many rows into large tables. If an index cannot be recreated, the error includes the statements to recreate it.
- Tables created by the database tools support `Datetime` and `Date` columns.

### ✨ Improved

- [#32](https://github.com/sdss/xmatch-rs/pull/32):
  - Progress bars and spinners are shown with `indicatif`. Log messages are printed above active progress bars.
  - The database tools use the `postgres` crate and stream all the data with `COPY`, including list and array columns.
  - `database load-xmatch` refuses to load a product with provisional catalogids.
  - `database copy-table` accepts `--if-exists fail|replace|append`.
  - `xmatch-rs add` checks that `--version`, `--epoch`, and `--pixelation-order`, if passed for an existing product, match the product. The HATS path is stored as an absolute path.
- [#39](https://github.com/sdss/xmatch-rs/pull/39): Added `docs/phase_4.md`, which documents the `catalogid` and `sdss_id` encoding (including how to extract the `sdss_id` from a `catalogid`), the `phase_4` options (`bootstrap`, `previous_product`, `pk_translations`, `explicit_links`, and the tuning options), and the workflow of phase 4. It is linked from the README.
- [#40](https://github.com/sdss/xmatch-rs/pull/40):
  - The database tools load data with binary `COPY` instead of CSV, which avoids formatting and parsing every value as text. Columns whose types cannot be converted exactly to the table columns (e.g., `NUMERIC` columns) fall back to CSV.
  - The connections that load data turn off `synchronous_commit`, so that each committed chunk does not wait for the WAL to be flushed to disk.
- [#41](https://github.com/sdss/xmatch-rs/pull/41): `database load-xmatch` adds a `pk` `BIGSERIAL` column, as the first column and primary key, to the `catalog_to_<catalogue>` tables that it creates. Existing tables are accepted with or without the column. The column is not added if the `catalog_to` files already have a `pk` column (e.g., if `pk` is the primary key of the catalogue).
- Progress bars and spinners use a rotating `[*]` spinner and a `=>` bar with a human-readable ETA, instead of the styles inherited from the Python version.
- `build-links` writes the links of each catalogue as one file per hash bucket (`links/<catalogue>/dataset/bucket-<N>.parquet`) instead of partitioning every bucket by HEALPix pixel. This reduces the number of files from about `n_buckets × n_pixels` (over a million for all-sky catalogues) to `n_buckets`. The links no longer have a `healpix_xmatch` column; `_healpix_29` is kept. Links built with the previous layout can still be read.

### 🔧 Fixed

- [#33](https://github.com/sdss/xmatch-rs/pull/33): The database commands read the password from the PostgreSQL password file (`$PGPASSFILE` or `~/.pgpass`) when the database URI does not include one, as libpq does.

### ⚙️ Engineering

- [#32](https://github.com/sdss/xmatch-rs/pull/32):
  - Ported the Python tests to Rust integration tests. The database tests run if `XMATCH_RS_TEST_DATABASE_URI` is set.
  - Updated the lint, test, and release GitHub workflows for the Rust-only project.
- [#34](https://github.com/sdss/xmatch-rs/pull/34): Reduced the size of debug builds. The integration tests are compiled into a single binary (`tests/integration/`) instead of one per file, and dependencies are built with `opt-level = 1` in the dev profile, which reduces the debug binaries from ~445 MB to ~143 MB and the integration test time from ~42 s to ~7 s. Fixed a race in the `test_bounded_error_stops` test.

## 0.1.0 - 2026-12-04

### 🚀 New

- Initial release.
- Conversion of CSV, FITS (including Astropy readers), and Parquet catalogues to Parquet, driven by a YAML/JSON schema that supports column renaming, units, descriptions, array/list types, `nan_to_null`, and primary key generation. Schemas can be generated interactively and validated with `xmatch-rs schema generate` and `xmatch-rs schema validate`.
- Conversion of datasets to [HATS](https://www.ivoa.net/documents/Notes/HATS/20250822/NOTE-hats-ivoa-1.0-20250822.html) collections, with the HEALPix repartitioning and rechunking done in Rust, plus collection properties, partition info, and density maps. Primary key and column indices (`xmatch-rs hats create-index`) and margin caches (`xmatch-rs hats create-margin`) can be added to a collection. `HATSProduct` and `HATSStore` handle validation and row count checks.
- Cross-match engine with a Rust core that runs per HEALPix pixel in parallel:
  - Phase 1 associates catalogues through join paths, including join tables (for example the Gaia neighbourhood tables) and joins on non-primary-key columns.
  - Phase 2 runs a k-d tree spatial match with proper motion propagation to a common epoch, marking one best match per `catalogid`. Specific catalogues can be excluded from phase 2.
  - Phase 3 assigns new `catalogid`s to unmatched targets.
  - [#30](https://github.com/sdss/xmatch-rs/pull/30): Phase 4 makes `catalogid`s stable by encoding the `sdss_id` (`catalogid = run_id << 53 | sdss_id`), inheriting each target's `sdss_id` from a previous product, resolving splits and blends, and recording changes in `sdss_id_lineage`. Phase 4 is resumable and runs in bounded memory.
- The `XMatch` class manages a cross-match product (`xmatch.yaml`): adding and deleting catalogues (refusing to delete catalogues others depend on, [#20](https://github.com/sdss/xmatch-rs/pull/20)), running all or some phases, `describe()`, and lazy access to the outputs. [#28](https://github.com/sdss/xmatch-rs/pull/28) added the `xmatch-rs xmatch add` and `xmatch-rs xmatch run` CLI commands, and [#30](https://github.com/sdss/xmatch-rs/pull/30) added `xmatch run-phase-4` and `xmatch build-links`.
- Database tools to load Parquet and HATS datasets into PostgreSQL (`xmatch-rs database load-hats` and `load-table`), with optional primary key and index creation, and to copy and download tables between databases (`copy-table` and `download-table`), with resumable downloads and automatic use of `COPY` for large tables. SQLModel classes can be generated from database tables.
- [#23](https://github.com/sdss/xmatch-rs/pull/23), [#24](https://github.com/sdss/xmatch-rs/pull/24), [#25](https://github.com/sdss/xmatch-rs/pull/25), [#26](https://github.com/sdss/xmatch-rs/pull/26): Reduced peak memory and run time in the cross-match phases, the HATS tools, and the conversion.

# Change Log

This document records the main changes to the `xmatch-rs` code.

## Next release

### 🚀 New

* [#29](https://github.com/sdss/xmatch-rs/pull/29): Added `write_xmatch_to_database`, `XMatch.load_to_database`, and the `xmatch-rs database load-xmatch` CLI command to load a cross-match product into the database. The `catalog` and `catalog_to_<catalogue>` tables are created if they do not exist or appended to otherwise, and `_healpix_29` is renamed to `healpix_29`. The load fails before writing anything if a catalogue is incomplete, the version is already in the database, or the datamodel of the existing tables does not match the files.
* [#31](https://github.com/sdss/xmatch-rs/pull/31): Loading a cross-match into the database now adds the version to the `version` table (`plan` is the cross-match version, `tag` the `xmatch-rs` version), or reuses an existing row with the same `plan`. The `catalog` and `catalog_to_<catalogue>` tables have a `version_id` column referencing `version.id` instead of a `version` column. A legacy `version` column in existing tables is ignored. Added the `version_table` argument and `--version-table` CLI option.
* `create_table_sql` now supports `Datetime` and `Date` columns.


## 0.1.0 - 2026-12-04

### 🚀 New

* Initial release.
* Conversion of CSV, FITS (including Astropy readers), and Parquet catalogues to Parquet, driven by a YAML/JSON schema that supports column renaming, units, descriptions, array/list types, `nan_to_null`, and primary key generation. Schemas can be generated interactively and validated with `xmatch-rs schema generate` and `xmatch-rs schema validate`.
* Conversion of datasets to [HATS](https://www.ivoa.net/documents/Notes/HATS/20250822/NOTE-hats-ivoa-1.0-20250822.html) collections, with the HEALPix repartitioning and rechunking done in Rust, plus collection properties, partition info, and density maps. Primary key and column indices (`xmatch-rs hats create-index`) and margin caches (`xmatch-rs hats create-margin`) can be added to a collection. `HATSProduct` and `HATSStore` handle validation and row count checks.
* Cross-match engine with a Rust core that runs per HEALPix pixel in parallel:
  * Phase 1 associates catalogues through join paths, including join tables (for example the Gaia neighbourhood tables) and joins on non-primary-key columns.
  * Phase 2 runs a k-d tree spatial match with proper motion propagation to a common epoch, marking one best match per `catalogid`. Specific catalogues can be excluded from phase 2.
  * Phase 3 assigns new `catalogid`s to unmatched targets.
  * [#30](https://github.com/sdss/xmatch-rs/pull/30): Phase 4 makes `catalogid`s stable by encoding the `sdss_id` (`catalogid = run_id << 53 | sdss_id`), inheriting each target's `sdss_id` from a previous product, resolving splits and blends, and recording changes in `sdss_id_lineage`. Phase 4 is resumable and runs in bounded memory.
* The `XMatch` class manages a cross-match product (`xmatch.yaml`): adding and deleting catalogues (refusing to delete catalogues others depend on, [#20](https://github.com/sdss/xmatch-rs/pull/20)), running all or some phases, `describe()`, and lazy access to the outputs. [#28](https://github.com/sdss/xmatch-rs/pull/28) added the `xmatch-rs xmatch add` and `xmatch-rs xmatch run` CLI commands, and [#30](https://github.com/sdss/xmatch-rs/pull/30) added `xmatch run-phase-4` and `xmatch build-links`.
* Database tools to load Parquet and HATS datasets into PostgreSQL (`xmatch-rs database load-hats` and `load-table`), with optional primary key and index creation, and to copy and download tables between databases (`copy-table` and `download-table`), with resumable downloads and automatic use of `COPY` for large tables. SQLModel classes can be generated from database tables.
* [#23](https://github.com/sdss/xmatch-rs/pull/23), [#24](https://github.com/sdss/xmatch-rs/pull/24), [#25](https://github.com/sdss/xmatch-rs/pull/25), [#26](https://github.com/sdss/xmatch-rs/pull/26): Reduced peak memory and run time in the cross-match phases, the HATS tools, and the conversion.

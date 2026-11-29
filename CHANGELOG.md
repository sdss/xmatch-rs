# Change Log

This document records the main changes to the `xmatch-rs` code.

## Next release

* Added the `xmatch-rs xmatch` CLI group with `add` (add catalogues, creating the product if needed) and `run` (with `--log-level`, `--quiet`, `--log-file`, `--no-log-file`, and `--trace`) commands.
* Added a `log_level` parameter to `XMatch` and `XMatch.init_logger`.
* Added `write_xmatch_to_database`, `XMatch.load_to_database`, and the `xmatch-rs database load-xmatch` CLI command to load a cross-match product into the database. The `catalog` and `catalog_to_<catalogue>` tables are created if they do not exist or appended to otherwise, and `_healpix_29` is renamed to `healpix_29`. The load fails before writing anything if a catalogue is incomplete, the version is already in the database, or the datamodel of the existing tables does not match the files.
* `create_table_sql` now supports `Datetime` and `Date` columns.

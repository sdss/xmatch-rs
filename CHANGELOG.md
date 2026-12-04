# Change Log

This document records the main changes to the `xmatch-rs` code.

## Next release

### 🚀 New

* [#29](https://github.com/sdss/xmatch-rs/pull/29): Added `write_xmatch_to_database`, `XMatch.load_to_database`, and the `xmatch-rs database load-xmatch` CLI command to load a cross-match product into the database. The `catalog` and `catalog_to_<catalogue>` tables are created if they do not exist or appended to otherwise, and `_healpix_29` is renamed to `healpix_29`. The load fails before writing anything if a catalogue is incomplete, the version is already in the database, or the datamodel of the existing tables does not match the files.
* `create_table_sql` now supports `Datetime` and `Date` columns.


## 0.1.0 - 2026-12-04

### 🚀 New

* Initial release

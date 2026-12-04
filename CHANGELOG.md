# Change Log

This document records the main changes to the `xmatch-rs` code.

## Next release

* Added phase 4 (stable catalogids). Every catalogid is now `run_id << 53 | sdss_id`. Phases 1-3 assign provisional catalogids (run_id 2047), and phase 4, which runs at the end of `XMatch.run()`, inherits each target's previous sdss_id through the links of its members (from a previous product or, for the first run, a Parquet copy of `catalogdb.sdss_id_to_catalog`), resolves splits, blends and disappearances, mints HEALPix-based sdss_ids for new targets, and records every change in `sdss_id_lineage`. Configured with the new `phase_4` block (`Phase4Config`), including optional primary-key translations the number of workers (`n_workers`, overridden by `--n-workers`), and a row budget (`max_rows_in_flight`, default 100M) that bounds the memory of the per-partition staging, minting and rewriting steps, which process the largest partitions first.
* Phase 4 runs its parallel steps on plain threads instead of a rayon pool. A rayon worker waiting for Polars started other tasks on top of its stack, which crashed phase 4 with a stack overflow and let more partitions be in memory at once than there were workers.
* Phase 4 rewrites the catalogids one pixel at a time, reading the mapping of each pixel once for all its files instead of reading the mapping of the pixel and its eight neighbours for every file. Neighbouring pixels are only searched for the catalogids missing from the pixel, and catalogids missing from the neighbourhood are looked up together in a single scan of the whole mapping, instead of one scan per file.
* The phase 4 invariant checks honour `--n-workers` (`XMatch.check_phase_4(n_workers=...)`), scan the catalog once for the run_id, minted-cell and row-count checks, and check that the previous sdss_ids are carried or retired from the member counts (one row per sdss_id) instead of the links, which made the check take over an hour for an all-sky product.
* **Breaking:** `run_id` is now a product-level setting shared by all catalogues (`XMatch(run_id=...)`, `xmatch add --run-id` only when creating a product), and must be in the range 100-1023. Existing `xmatch.yaml` files with the same per-catalogue `run_id` are migrated on read. `add_catalogue()` no longer takes `run_id`, and `get_max_catalogid()` returns the maximum provisional catalogid.
* Added the `xmatch run-phase-4`, `xmatch build-links` and `xmatch check-phase-4` CLI commands, and `--n-workers` and `--skip-phase-4` to `xmatch run` (`XMatch.run(run_phase_4=False)`).
* `write_parquet_to_database` refuses to load data with provisional catalogids.
* The Polars `POLARS_MAX_BLOCKING_THREAD_COUNT reached` warning is no longer printed.
* Added a GitHub workflow that runs `cargo test`.
* Added the `xmatch-rs xmatch` CLI group with `add` (add catalogues, creating the product if needed) and `run` (with `--log-level`, `--quiet`, `--log-file`, `--no-log-file`, and `--trace`) commands.
* Added a `log_level` parameter to `XMatch` and `XMatch.init_logger`.

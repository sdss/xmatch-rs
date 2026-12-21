# Phase 4: stable `catalogids`

Phases 1-3 assign *provisional* `catalogids` to the targets of a cross-match product. Phase 4 replaces them with stable `catalogids`, so that a target that already had an `sdss_id` in a previous cross-match keeps it, and new targets get a new `sdss_id` that does not depend on the order in which the cross-match was run.

This document describes the identifiers that phase 4 produces, the `phase_4` options in `xmatch.yaml`, and the steps that phase 4 runs.

## Identifiers

A `catalogid` has 64 bits: the top 11 bits hold the `run_id` and the low 53 bits the `sdss_id`:

```text
catalogid = run_id << 53 | sdss_id
```

To get the `sdss_id` and the `run_id` back from a `catalogid`, keep the low 53 bits with the mask `(1 << 53) - 1` (`9007199254740991`, or `0x1FFFFFFFFFFFFF`) and shift out the rest:

```text
sdss_id = catalogid & ((1 << 53) - 1)
run_id  = catalogid >> 53
```

For example, in Python:

```python
SDSS_ID_MASK = (1 << 53) - 1

catalogid = (100 << 53) | 123456789
sdss_id = catalogid & SDSS_ID_MASK  # 123456789
run_id = catalogid >> 53  # 100
```

or in PostgreSQL, where `catalogid` is a `bigint`:

```sql
SELECT catalogid & 9007199254740991 AS sdss_id,
       catalogid >> 53 AS run_id
FROM catalogdb.catalog;
```

This only applies to the `catalogids` created by `xmatch-rs` phase 4. In the `catalogids` of the earlier SDSS-V cross-matches (and in provisional `catalogids`), the low 53 bits are a sequential number, not an `sdss_id`.

- **Provisional `catalogids`** use the reserved `run_id` 2047 and a sequential number instead of an `sdss_id`. They only exist between phase 3 and phase 4, and `database load-xmatch` refuses to load them.
- **Final `catalogids`** use the `run_id` of the product (100-1023), set with `xmatch-rs add --run-id`.

An `sdss_id` is either:

- **Inherited** from a previous cross-match (through bootstrap, a previous product, or explicit links). Inherited `sdss_ids` are always below `2^52`.
- **Minted** by phase 4. A minted `sdss_id` has bit 52 set and encodes the position of the target:

  ```text
  sdss_id = 1 << 52 | cell << 24 | index
  ```

  where `cell` is the order-12 nested HEALPix pixel of the target position propagated to `id_epoch`, and `index` is a counter within the cell. The counters are kept in `phase_4_state/id_cells.parquet` and are never reused, so a minted `sdss_id` is never minted twice.

## Running phase 4

Phase 4 runs automatically at the end of `xmatch-rs run`, after the last catalogue, unless `--skip-phase-4` is passed. Pass `--no-check-invariants` to run phase 4 without checking the invariants afterwards. The related commands are:

| Command | Description |
| --- | --- |
| `xmatch-rs run-phase-4 <XMATCH_PATH>` | Runs phase 4 alone, e.g., after `run --skip-phase-4` or to resume after a failure. Checks the invariants afterwards unless `--no-check` is passed. |
| `xmatch-rs check-phase-4 <XMATCH_PATH>` | Checks the invariants of a product after phase 4 (see step 10 of the [workflow](#workflow)). |
| `xmatch-rs build-links <XMATCH_PATH>` | Builds the links to previous `sdss_ids` from the `phase_4` configuration, without running phase 4. Use `--overwrite` to rebuild existing links. |

All three accept `-w/--n-workers`, which overrides `phase_4.n_workers`.

## Configuration

Phase 4 is configured in the `phase_4` section of `xmatch.yaml`. The section is optional: without it, phase 4 uses the defaults below and, since there are no sources of links, mints a new `sdss_id` for every target.

```yaml
plan: 1.0.0
run_id: 100
epoch: 2016.0
pixelation_order: 5
phase_4:
  id_epoch: 2016.0
  bootstrap:
    sdss_id_to_catalog: /data/sdss_id_to_catalog/
    column_map:
      gaia_dr3_source__source_id: gaia_dr3
      twomass_psc__pts_key: twomass_psc
      tic_v8__id: tic_v8
  pk_translations:
    - from: tic_v8
      to: tic_v9
      path: /data/tic_v8_to_v9.parquet
      old_column: tic_v8_id
      new_column: tic_v9_id
      order_by: separation
  explicit_links:
    - catalogue: sdss5_skies
      sdss_id_column: sdss_id
    - catalogue: manual_targets
      path: /data/manual_sdss_ids.parquet
      pk_column: target_id
      sdss_id_column: sdss_id
  vanished_warning_fraction: 0.001
  rows_per_bucket: 10000000
  max_rows_in_flight: 100000000
  n_workers: 32
catalogues: [...]
```

| Option | Default | Description |
| --- | --- | --- |
| `id_epoch` | `2016.0` | Epoch to which target positions are propagated to compute the cell of a minted `sdss_id`. It is stored in `phase_4_state/state.json` the first time phase 4 runs and **cannot change** afterwards. |
| `bootstrap` | none | Inherits `sdss_ids` from the SDSS-V cross-matches (see [Bootstrap](#bootstrap)). Mutually exclusive with `previous_product`. |
| `previous_product` | none | Path to a previous `xmatch-rs` product from which `sdss_ids` are inherited (see [Previous product](#previous-product)). Mutually exclusive with `bootstrap`. |
| `pk_translations` | `[]` | Translations of the links of an old catalogue to a catalogue in the run (see [Primary-key translations](#primary-key-translations)). |
| `explicit_links` | `[]` | Explicit `sdss_ids` for rows of catalogues in the run (see [Explicit links](#explicit-links)). |
| `vanished_warning_fraction` | `0.001` | A warning is logged for each catalogue in which the fraction of links that point to vanished `sdss_ids` is larger than this value. |
| `rows_per_bucket` | `10000000` | Approximate number of rows per hash bucket in the memory-bounded steps (link building, resolution, invariants). Lower it to reduce memory usage. |
| `max_rows_in_flight` | `100000000` | Maximum number of rows processed at the same time when staging, minting and rewriting targets per partition. Bounds the memory of those steps independently of the number of workers. |
| `n_workers` | one per CPU | Number of workers. The `--n-workers` option of the commands takes precedence. |

The configuration is validated before phase 4 or `build-links` run. Validation fails if `bootstrap` and `previous_product` are both set, if `n_workers`, `rows_per_bucket` or `max_rows_in_flight` are zero, or if the `pk_translations` or `explicit_links` are inconsistent (see below).

### Sources of links

A *link* connects a row of a catalogue (by its primary key) with the `sdss_id` that row had before. Links are what allow a target to inherit an `sdss_id`. They can come from:

- `bootstrap` or `previous_product` (at most one of them), optionally extended with `pk_translations`.
- `explicit_links`, which can be used alone or together with either of the above.

If none is configured, no links are built and every target gets a minted `sdss_id`.

Links are built once, the first time phase 4 runs (or with `build-links`), and stored in the `links/` directory of the product. Later runs of phase 4 (e.g., after `xmatch-rs update`) reuse them. To rebuild them after changing the configuration, run `xmatch-rs build-links --overwrite`.

### Bootstrap

`bootstrap` is used for the first `xmatch-rs` run, to inherit the `sdss_ids` assigned by the SDSS-V cross-matches in `catalogdb`. No database access is needed: the links are read from a Parquet copy of `catalogdb.sdss_id_to_catalog`, which can be created with `xmatch-rs database download-table`.

```yaml
bootstrap:
  sdss_id_to_catalog: /data/sdss_id_to_catalog/
  column_map:
    gaia_dr3_source__source_id: gaia_dr3
    twomass_psc__pts_key: twomass_psc
```

| Option | Description |
| --- | --- |
| `sdss_id_to_catalog` | Parquet file or directory with a copy of `sdss_id_to_catalog`. It must have the columns `sdss_id`, `catalogid`, `version_id` and `lead`, plus the columns named in `column_map`. |
| `column_map` | Maps the primary-key columns of `sdss_id_to_catalog` (`<table>__<column>`) to the names of the catalogues in the run. Columns of catalogues that are not in the run (or that are not the `from` of a primary-key translation) are ignored. |

Bootstrap links are built as follows:

- Only the rows of the cross-match versions 21, 25 and 31 are used. Each link gets a `source_rank` from its version: 31 is preferred (rank 1), then 25 (rank 2), then 21 (rank 3).
- All the `sdss_ids` in the file must be below `2^52`.
- Within each old `catalogid`, the *lead* link is the row from the table named in the `lead` column. If that table is not in the run, or its column is null, the lead is the row of the catalogue with the highest priority in the run, ties broken by the lowest primary key.
- The position of each link is taken from the HATS collection of the catalogue. Links whose primary key is not in the collection are dropped.
- The number of `sdss_ids` that cannot be linked to any catalogue in the run is logged per version.

### Previous product

`previous_product` is used for the cross-matches after the first `xmatch-rs` run. It inherits the `sdss_ids` of another `xmatch-rs` product:

```yaml
previous_product: /data/xmatch/1.0.0
```

- The previous product must have run phase 4: it fails if it still has provisional `catalogids`.
- A link is built from every `best` row of the `catalog_to_<catalogue>` datasets of the previous product. The link is a lead if the row was the lead of its target there (added by phase 3), and all links have `source_rank = 0`.
- The minting counters of the previous product are continued, so that `sdss_ids` it minted are never minted again.

### Primary-key translations

A primary-key translation rewrites the links of an old catalogue (for example, the previous version of a catalogue) to a catalogue in the run, using a table that maps the old primary keys to the new ones:

```yaml
pk_translations:
  - from: tic_v8
    to: tic_v9
    path: /data/tic_v8_to_v9.parquet
    old_column: tic_v8_id
    new_column: tic_v9_id
    order_by: separation
```

| Option | Description |
| --- | --- |
| `from` | Catalogue whose links are translated. It does not need to be in the run, but it must have links (in `column_map` for bootstrap, or in the previous product). |
| `to` | Catalogue of the run that receives the translated links. |
| `path` | Parquet file or directory with the translation table. |
| `old_column` | Column with the primary key of `from`. |
| `new_column` | Column with the primary key of `to`. Its values must be castable to the primary-key type of `to`. |
| `order_by` | Optional. If an old primary key maps to several new ones, only the first, by this column and then by the new primary key, is kept. Without `order_by`, one-to-many mappings are an error. |

The translated links are added to the links of `to` and flagged as `translated`, so that a direct link is preferred over a translated one. The links of `from` are kept. Rows of the table with a null in either column are ignored, and the number of rows seen, translated, unmatched and dropped as duplicates is logged.

Validation requires `to` to be a catalogue in the run and different from `from`, and does not allow chains (a catalogue that is the `to` of a translation cannot be the `from` of another).

### Explicit links

Explicit links give specific `sdss_ids` to rows of a catalogue in the run, for example to keep the `sdss_ids` of targets that were added outside the cross-match. They are read from a column of the HATS collection of the catalogue, or from a separate Parquet file:

```yaml
explicit_links:
  # From the HATS collection of the catalogue, using its primary key.
  - catalogue: sdss5_skies
    sdss_id_column: sdss_id
  # From a Parquet file or directory.
  - catalogue: manual_targets
    path: /data/manual_sdss_ids.parquet
    pk_column: target_id
    sdss_id_column: sdss_id
```

| Option | Description |
| --- | --- |
| `catalogue` | Catalogue of the run whose rows get the `sdss_ids`. Each catalogue can appear only once. |
| `path` | Optional. Parquet file or directory with the `sdss_ids`. Defaults to the HATS collection of the catalogue. |
| `pk_column` | Column with the primary key of the rows. Required with `path`, and not allowed without it (the primary key of the catalogue is used instead). |
| `sdss_id_column` | Column with the `sdss_ids`. |

When the links are built:

- Rows with a null `sdss_id` are ignored.
- It is an error if a primary key appears more than once or an `sdss_id` is not below `2^52`.
- Rows whose primary key is not in the HATS collection of the catalogue are dropped with a warning.
- Explicit links are added to the links of the catalogue as leads with `source_rank = 0`, so they win over bootstrap links. They are also stored separately in `links/_explicit/<catalogue>`.

Explicit links are a requirement, not a preference. After the `sdss_ids` are assigned, and before anything is committed, phase 4 checks that every row with an explicit link got its explicit `sdss_id`, and fails otherwise. This happens, for example, if two rows with the same explicit `sdss_id` ended up in different targets, or a target has rows with different explicit `sdss_ids`. `check-phase-4` runs the same check on the final product.

If `explicit_links` are added after the links were built, phase 4 fails and asks to rebuild them with `xmatch-rs build-links --overwrite`.

## Workflow

Phase 4 only processes the *pending* targets, those with a provisional `catalogid`. Targets that already have a final `catalogid` (e.g., from before an `xmatch-rs update`) are not modified. If there are no pending targets, phase 4 does nothing.

Phase 4 first writes everything it needs to a staging directory (`phase_4_state/staging`) without modifying the product, then rewrites the datasets, and finally commits the new state. Every step that joins or groups whole datasets runs in hash buckets on disk, so memory stays bounded for all-sky products.

```text
validate ─► build links ─► candidates ─► score ─► resolve ─► mint ─► check explicit links
                                                                            │
                         check invariants ◄── commit ◄── rewrite ◄── READY ◄┘
```

### 1. Validation

The `run_id` must be in the range 100-1023, `pixelation_order` must be 12 or lower, and the `phase_4` configuration must be valid. `id_epoch` is compared with `phase_4_state/state.json` (or stored there the first time).

### 2. Links

If a source of links is configured and the `links/` directory does not exist, the links are built as described in [Sources of links](#sources-of-links). The number of members (distinct catalogue rows) of each previous `sdss_id` is also stored, in `links/member_counts`.

### 3. Candidates

The `best` rows of every `catalog_to_<catalogue>` dataset that belong to a pending target are joined with the links of the catalogue on the primary key. Each match is a *candidate*: the target could inherit that previous `sdss_id`.

Candidates whose `sdss_id` is *taken* are dropped. An `sdss_id` is taken if it is already used by a target of the product with a final `catalogid`, or if it was retired (blended or vanished) by a previous run of phase 4.

### 4. Scoring

The candidates are grouped into `(target, previous sdss_id)` pairs. Each pair is ranked by the following criteria, in order:

1. `lead`: at least one of the links was the lead of the previous `sdss_id` (preferred).
2. `src`: the best (lowest) `source_rank` of the links.
3. `translated`: direct links are preferred over translated ones.
4. `prio`: the priority of the catalogue of the best member row (catalogues added earlier have higher priority).
5. `n`: the number of member rows that link the target to the `sdss_id` (more is better).
6. The target key: the priority of the catalogue of the lead row of the target, and its primary key (lower first).
7. The previous `sdss_id` (lower first), as a final tie-breaker.

The ranking is deterministic, so the result does not depend on the order in which the data is processed.

### 5. Resolution

Each previous `sdss_id` can go to at most one target, and each target can inherit at most one `sdss_id`:

1. Each previous `sdss_id` goes to its best-ranked target.
2. Each target keeps its best-ranked `sdss_id` from those it won, and releases the others.
3. Released `sdss_ids` are offered to their next-best target that still has no `sdss_id`. This is repeated until nothing changes (at most five rounds; phase 4 fails if the resolution does not converge).

The outcome of each target and previous `sdss_id` is recorded in the lineage with one of these statuses:

| Status | Meaning |
| --- | --- |
| `carried` | The target inherits the previous `sdss_id`. `n_members_lost` is the number of members of that `sdss_id` that are not in the target. |
| `split_new` | The target had candidates but all of them went to other targets (the previous `sdss_id` was split). It gets a minted `sdss_id`; `related_sdss_id` is its best-ranked candidate. |
| `new` | The target had no candidates. It gets a minted `sdss_id`. |
| `blended` | The previous `sdss_id` had candidates but none kept it: the target that won it in the first round inherited another `sdss_id`. The `sdss_id` is retired; `related_sdss_id` is the `sdss_id` of that target. |
| `vanished` | None of the members of the previous `sdss_id` are in any pending target. The `sdss_id` is retired. |

A warning is logged for each catalogue in which the fraction of links to vanished `sdss_ids` exceeds `vanished_warning_fraction`, which usually points to a problem in the links (e.g., a wrong `column_map`).

Retired `sdss_ids` are never assigned again: later runs of phase 4 treat them as taken.

### 6. Minting

The targets without an inherited `sdss_id` (`new` and `split_new`) get a minted one. Their positions are propagated to `id_epoch` to find their order-12 cell, and within each cell they are ordered by their order-29 HEALPix pixel and then by target key, and numbered from the counter of the cell. With `previous_product`, the counters of the previous product are continued.

### 7. Checking the explicit links

If `explicit_links` are configured, phase 4 checks that each pending row with an explicit link gets its explicit `sdss_id`, and fails otherwise. Nothing has been written to the product at this point.

Once the staging is complete, phase 4 writes a `READY` marker to the staging directory.

### 8. Rewriting

Every provisional `catalogid` in the `catalog` and `catalog_to_<catalogue>` datasets is replaced by its final `catalogid`, `run_id << 53 | sdss_id`. Files are rewritten one pixel at a time, through a temporary file that replaces the original, so the step can be repeated safely.

### 9. Commit

The lineage of the run is moved to the `sdss_id_lineage/dataset` of the product, the minting counters are updated in `phase_4_state/id_cells.parquet`, and the staging directory is removed.

If phase 4 is interrupted after the `READY` marker is written, running it again (`xmatch-rs run-phase-4`) skips the staging and only repeats the rewrite and the commit. If it is interrupted before, the staging is started from scratch.

### 10. Invariants

Unless `--no-check-invariants` is passed to `run`, or `--no-check` to `run-phase-4`, phase 4 ends by checking the invariants of the product. They can also be checked at any time with `xmatch-rs check-phase-4`:

- Every `catalogid` in `catalog` and `catalog_to_<catalogue>` has the `run_id` of the product (so none is provisional).
- `catalogids` in `catalog` are unique, and every `catalogid` in a `catalog_to_<catalogue>` dataset is in `catalog`.
- Inherited `sdss_ids` are below `2^52`, and minted ones have a valid cell.
- A retired `sdss_id` is not used by any `catalogid` and is retired only once.
- Every previous `sdss_id` is either carried or retired.
- Every explicit `sdss_id` is honoured.

## Files

Phase 4 adds the following to the cross-match product directory:

| Path | Description |
| --- | --- |
| `links/<catalogue>/dataset` | Links of each catalogue: `catalogue`, `pk`, `prev_sdss_id`, `prev_was_lead`, `source_rank`, `translated`, `_healpix_29`. |
| `links/member_counts` | Number of members of each previous `sdss_id`. |
| `links/_explicit/<catalogue>` | Explicit links of each catalogue (`pk`, `prev_sdss_id`). |
| `sdss_id_lineage/dataset` | Lineage of the `sdss_ids`: `sdss_id`, `run_id`, `plan`, `status`, `related_sdss_id`, `catalogid`, `n_members_lost`, `_healpix_29`. One row per carried, minted and retired `sdss_id`, for every run of phase 4. |
| `phase_4_state/state.json` | `id_epoch` and the order of the minting cells, checked on every run. |
| `phase_4_state/id_cells.parquet` | Minting counter of each order-12 cell. |
| `phase_4_state/staging` | Temporary staging directory, removed after the commit. |

/*
 *  @Author: José Sánchez-Gallego (gallegoj@uw.edu)
 *  @Date: 2026-12-01
 *  @Filename: mint.rs
 *  @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)
 */

//! Minting of new HEALPix-based sdss_ids (phase 4, step 5).
//!
//! A minted sdss_id is `1 << 52 | cell << 24 | index`, where `cell` is the order-12 nested
//! HEALPix pixel of the target position at `id_epoch` and `index` is a counter within the
//! cell, continued from a high-water mark kept in `phase_4_state/id_cells.parquet`.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Result, bail};
use polars::prelude::*;

use crate::xmatch::models::{CatalogueModel, CoordUnit};
use crate::xmatch::tools::{
    ID_CELL_ORDER, ID_INDEX_BITS, mint_healpix_sdss_id, propagate_coordinates,
};

/// High-water marks of the minting index, per order-12 cell.
pub(crate) type IdCells = HashMap<u64, u32>;

/// Reads the `id_cells` file. Returns an empty map if it does not exist.
pub(crate) fn read_id_cells(path: &Path) -> Result<IdCells> {
    let mut cells = IdCells::new();
    if !path.exists() {
        return Ok(cells);
    }

    let df = ParquetReader::new(std::fs::File::open(path)?).finish()?;
    let cell = df.column("cell")?.u64()?;
    let next_index = df.column("next_index")?.u32()?;
    for (cell, next_index) in cell.iter().zip(next_index.iter()) {
        if let (Some(cell), Some(next_index)) = (cell, next_index) {
            cells.insert(cell, next_index);
        }
    }

    Ok(cells)
}

/// Writes the `id_cells` file, sorted by cell.
pub(crate) fn write_id_cells(path: &Path, cells: &IdCells) -> Result<()> {
    let mut entries: Vec<(u64, u32)> = cells.iter().map(|(c, n)| (*c, *n)).collect();
    entries.sort();

    let mut df = df!(
        "cell" => entries.iter().map(|e| e.0).collect::<Vec<u64>>(),
        "next_index" => entries.iter().map(|e| e.1).collect::<Vec<u32>>(),
    )?;

    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }

    let tmp = path.with_extension("parquet.tmp");
    ParquetWriter::new(std::fs::File::create(&tmp)?).finish(&mut df)?;
    std::fs::rename(tmp, path)?;

    Ok(())
}

/// Returns a catalogue model that describes the columns of the `catalog` dataset, used to
/// propagate the positions of the targets.
fn catalog_model() -> CatalogueModel {
    CatalogueModel {
        name: "catalog".to_string(),
        plan: None,
        run_id: None,
        complete: true,
        hats_path: Default::default(),
        xmatch_rs_version: String::new(),
        added_on: String::new(),
        primary_key: "catalogid".to_string(),
        ra_column: "ra".to_string(),
        ra_column_unit: CoordUnit::Degrees,
        dec_column: "dec".to_string(),
        dec_column_unit: CoordUnit::Degrees,
        pmra_column: Some("pmra".to_string()),
        pmra_is_cosdec: Some(true),
        pmdec_column: Some("pmdec".to_string()),
        epoch: None,
        epoch_format: None,
        epoch_column: Some("epoch".to_string()),
        parallax_column: None,
        phases: Vec::new(),
        updates: Vec::new(),
    }
}

/// Adds the columns `id_cell` (order-12 pixel) and `id_h29` (order-29 pixel) with the
/// position of each target at `id_epoch`.
///
/// The frame must have the `catalog` columns `ra, dec, pmra, pmdec, epoch`.
pub(crate) fn add_id_cell(lf: LazyFrame, id_epoch: f64) -> Result<DataFrame> {
    let lf = propagate_coordinates(lf, &catalog_model(), id_epoch as f32)?;
    let mut df = lf.collect()?;

    let ra = df.column("ra_epoch")?.cast(&DataType::Float64)?;
    let dec = df.column("dec_epoch")?.cast(&DataType::Float64)?;
    let ra = ra.f64()?;
    let dec = dec.f64()?;

    let layer_cell = cdshealpix::nested::get(ID_CELL_ORDER);
    let layer_29 = cdshealpix::nested::get(29);

    let mut cells: Vec<Option<u64>> = Vec::with_capacity(df.height());
    let mut h29: Vec<Option<u64>> = Vec::with_capacity(df.height());
    for (ra, dec) in ra.iter().zip(dec.iter()) {
        match (ra, dec) {
            (Some(ra), Some(dec)) if ra.is_finite() && dec.is_finite() => {
                let (ra, dec) = (ra.to_radians(), dec.to_radians());
                cells.push(Some(layer_cell.hash(ra, dec)));
                h29.push(Some(layer_29.hash(ra, dec)));
            }
            _ => {
                cells.push(None);
                h29.push(None);
            }
        }
    }

    df.with_column(Column::new("id_cell".into(), cells))?;
    df.with_column(Column::new("id_h29".into(), h29))?;
    df.drop_in_place("ra_epoch")?;
    df.drop_in_place("dec_epoch")?;

    Ok(df)
}

/// Assigns minted sdss_ids to the targets in a frame.
///
/// The frame must have the columns `id_cell`, `id_h29` and the target key `tk_prio, tk_int,
/// tk_str`. Targets are ranked within each cell by `(id_h29, target key)` and numbered from
/// the high-water mark of the cell in `cells`. Returns the frame, sorted by that ranking, with
/// a new column `sdss_id`, and the new high-water marks of the cells it touched.
pub(crate) fn assign_minted_ids(df: DataFrame, cells: &IdCells) -> Result<(DataFrame, IdCells)> {
    if df.column("id_cell")?.null_count() > 0 {
        bail!("Cannot mint an sdss_id for a target without a valid position.");
    }

    let df = df
        .lazy()
        .sort(
            ["id_cell", "id_h29", "tk_prio", "tk_int", "tk_str"],
            SortMultipleOptions::default()
                .with_nulls_last(true)
                .with_maintain_order(true),
        )
        .collect()?;

    let mut updated = IdCells::new();
    let mut sdss_ids: Vec<u64> = Vec::with_capacity(df.height());

    for cell in df.column("id_cell")?.u64()?.into_no_null_iter() {
        let next = updated
            .entry(cell)
            .or_insert_with(|| cells.get(&cell).copied().unwrap_or(0));

        if (*next as u64) >= (1_u64 << ID_INDEX_BITS) {
            bail!("Minting index overflow in order-{ID_CELL_ORDER} cell {cell}.");
        }

        sdss_ids.push(mint_healpix_sdss_id(cell, *next));
        *next += 1;
    }

    let mut df = df;
    df.with_column(Column::new("sdss_id".into(), sdss_ids))?;

    Ok((df, updated))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::xmatch::tools::MINTED_HEALPIX_FLAG;

    fn targets() -> DataFrame {
        df!(
            "id_cell" => [5_u64, 5, 7, 5],
            "id_h29" => [30_u64, 10, 1, 10],
            "tk_prio" => [0_u32, 1, 0, 0],
            "tk_int" => [Some(1_i64), Some(2), Some(3), Some(4)],
            "tk_str" => [None::<&str>, None, None, None],
            "name" => ["a", "b", "c", "d"],
        )
        .unwrap()
    }

    #[test]
    fn test_assign_minted_ids() {
        let mut cells = IdCells::new();
        cells.insert(5, 10);

        let (df, updated) = assign_minted_ids(targets(), &cells).unwrap();

        let names: Vec<&str> = df
            .column("name")
            .unwrap()
            .str()
            .unwrap()
            .iter()
            .flatten()
            .collect();
        assert_eq!(names, vec!["d", "b", "a", "c"]);

        let ids: Vec<u64> = df
            .column("sdss_id")
            .unwrap()
            .u64()
            .unwrap()
            .into_no_null_iter()
            .collect();
        assert_eq!(ids[0], mint_healpix_sdss_id(5, 10));
        assert_eq!(ids[1], mint_healpix_sdss_id(5, 11));
        assert_eq!(ids[2], mint_healpix_sdss_id(5, 12));
        assert_eq!(ids[3], mint_healpix_sdss_id(7, 0));
        assert!(ids.iter().all(|id| id & MINTED_HEALPIX_FLAG != 0));

        assert_eq!(updated.get(&5), Some(&13));
        assert_eq!(updated.get(&7), Some(&1));
    }

    #[test]
    fn test_assign_minted_ids_overflow() {
        let mut cells = IdCells::new();
        cells.insert(5, (1 << ID_INDEX_BITS) - 1);
        assert!(assign_minted_ids(targets(), &cells).is_err());
    }
}

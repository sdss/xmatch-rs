/*
 *  @Author: José Sánchez-Gallego (gallegoj@uw.edu)
 *  @Date: 2026-12-01
 *  @Filename: relabel.rs
 *  @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)
 */

//! Rewrites the provisional catalogids in the `catalog` and `catalog_to_<name>` datasets
//! (phase 4, step 6).
//!
//! The mapping from provisional to final catalogid is partitioned by the partition of the
//! `catalog` row of each target. Each file is rewritten with the mapping of its partition and
//! the neighbouring partitions, since members of a target can sit in an adjacent pixel. Any
//! catalogid not found there is looked up in the whole mapping. Each file is written to a
//! temporary file and renamed over the original, so the step can be rerun after a failure.

use std::path::{Path, PathBuf};

use anyhow::{Result, bail};
use glob::glob;
use polars::prelude::*;

use crate::tools::to_pl_path;
use crate::xmatch::tools::{MIN_PROVISIONAL_CATALOGID, get_xmatch_pixels};

/// Returns the pixel of a file in a dataset partitioned as `Norder=/Dir=/Npix=`.
fn file_pixel(path: &Path) -> Option<(u8, u64)> {
    let npix_dir = path.parent()?;
    let norder_dir = npix_dir.parent()?.parent()?;

    let npix = npix_dir
        .file_name()?
        .to_str()?
        .strip_prefix("Npix=")?
        .parse()
        .ok()?;
    let norder = norder_dir
        .file_name()?
        .to_str()?
        .strip_prefix("Norder=")?
        .parse()
        .ok()?;

    Some((norder, npix))
}

/// Lists the Parquet files of a dataset partitioned as `Norder=/Dir=/Npix=`.
pub(crate) fn list_dataset_files(dataset_path: &Path) -> Result<Vec<PathBuf>> {
    let pattern = format!(
        "{}/Norder=*/Dir=*/Npix=*/*.parquet",
        dataset_path.to_string_lossy()
    );

    let mut files: Vec<PathBuf> = glob(&pattern)?.filter_map(|p| p.ok()).collect();
    files.sort();
    Ok(files)
}

/// Returns the directory of a pixel in a dataset partitioned as `Norder=/Dir=/Npix=`.
pub(crate) fn pixel_dir(dataset_path: &Path, order: u8, pixel: u64) -> PathBuf {
    dataset_path
        .join(format!("Norder={order}"))
        .join(format!("Dir={}", pixel / 10_000 * 10_000))
        .join(format!("Npix={pixel}"))
}

fn scan_files(files: &[PathBuf]) -> Result<LazyFrame> {
    let paths: Vec<PlRefPath> = files
        .iter()
        .map(|f| to_pl_path(f))
        .collect::<Result<Vec<_>>>()?;

    Ok(LazyFrame::scan_parquet_files(
        paths.into(),
        ScanArgsParquet {
            hive_options: HiveOptions::new_disabled(),
            ..Default::default()
        },
    )?)
}

/// Returns the mapping for a pixel and its neighbours, if any.
fn scan_mapping_neighbourhood(
    mapping_path: &Path,
    order: u8,
    pixel: u64,
) -> Result<Option<LazyFrame>> {
    let mut files = Vec::new();
    for pix in get_xmatch_pixels(order, order, pixel, true)? {
        let dir = pixel_dir(mapping_path, order, pix);
        if dir.exists() {
            for entry in std::fs::read_dir(dir)? {
                let path = entry?.path();
                if path.extension().map(|e| e == "parquet").unwrap_or(false) {
                    files.push(path);
                }
            }
        }
    }

    if files.is_empty() {
        return Ok(None);
    }

    Ok(Some(scan_files(&files)?))
}

/// Returns `true` if a file contains provisional catalogids.
fn has_provisional(path: &Path) -> Result<bool> {
    let df = LazyFrame::scan_parquet(
        to_pl_path(path)?,
        ScanArgsParquet {
            hive_options: HiveOptions::new_disabled(),
            ..Default::default()
        },
    )?
    .select([col("catalogid").max()])
    .collect()?;

    Ok(df
        .column("catalogid")?
        .cast(&DataType::UInt64)?
        .u64()?
        .get(0)
        .map(|max| max >= MIN_PROVISIONAL_CATALOGID)
        .unwrap_or(false))
}

/// Replaces the catalogids of a frame using a mapping `catalogid -> new_catalogid`.
fn apply_mapping(lf: LazyFrame, mapping: LazyFrame) -> LazyFrame {
    lf.join(
        mapping.select([col("catalogid"), col("new_catalogid")]),
        [col("catalogid")],
        [col("catalogid")],
        JoinArgs::new(JoinType::Left),
    )
    .with_column(coalesce(&[col("new_catalogid"), col("catalogid")]).alias("catalogid"))
    .drop(by_name(["new_catalogid"], true, false))
}

/// Rewrites the provisional catalogids of one file.
///
/// Returns `false` if the file had no provisional catalogids.
pub(crate) fn relabel_file(file: &Path, mapping_path: &Path) -> Result<bool> {
    if !has_provisional(file)? {
        return Ok(false);
    }

    let mut df = ParquetReader::new(std::fs::File::open(file)?).finish()?;
    let columns: Vec<PlSmallStr> = df.get_column_names_owned();

    let mut lf = df.clone().lazy();
    if let Some((order, pixel)) = file_pixel(file) {
        if let Some(mapping) = scan_mapping_neighbourhood(mapping_path, order, pixel)? {
            lf = apply_mapping(lf, mapping);
        }
    }
    df = lf.collect()?;

    // Look up any catalogid not found in the neighbourhood in the whole mapping.
    let pending = col("catalogid").gt_eq(crate::polars_expressions::lit_u64(
        MIN_PROVISIONAL_CATALOGID,
    ));
    let n_pending = df
        .clone()
        .lazy()
        .filter(pending.clone())
        .collect()?
        .height();
    if n_pending > 0 {
        let missing = df
            .clone()
            .lazy()
            .filter(pending.clone())
            .select([col("catalogid")]);
        let all_mapping = list_dataset_files(mapping_path)?;
        if !all_mapping.is_empty() {
            let mapping = scan_files(&all_mapping)?.join(
                missing,
                [col("catalogid")],
                [col("catalogid")],
                JoinArgs::new(JoinType::Semi),
            );
            df = apply_mapping(df.lazy(), mapping).collect()?;
        }

        let n_left = df.clone().lazy().filter(pending).collect()?.height();
        if n_left > 0 {
            bail!(
                "{} provisional catalogids in {} are not in the phase 4 mapping.",
                n_left,
                file.display()
            );
        }
    }

    let mut df = df
        .lazy()
        .select(columns.iter().map(|c| col(c.clone())).collect::<Vec<_>>())
        .sort(
            ["catalogid"],
            SortMultipleOptions::default().with_maintain_order(true),
        )
        .collect()?;

    let tmp = file.with_extension("parquet.tmp");
    ParquetWriter::new(std::fs::File::create(&tmp)?).finish(&mut df)?;
    std::fs::rename(&tmp, file)?;

    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_file_pixel() {
        let path = PathBuf::from("/a/catalog/dataset/Norder=5/Dir=10000/Npix=10123/x.parquet");
        assert_eq!(file_pixel(&path), Some((5, 10123)));
        assert_eq!(file_pixel(&PathBuf::from("/a/x.parquet")), None);
    }
}

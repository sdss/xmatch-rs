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
//! `catalog` row of each target. The files are rewritten one pixel at a time: the mapping of
//! the pixel is read once and used for every file of the pixel, in all the datasets. Members
//! of a target can sit in an adjacent pixel, so the catalogids not found in the mapping of
//! the pixel are looked up in the mapping of the neighbouring pixels, again once per pixel.
//! The files with catalogids still missing are collected and resolved together at the end
//! against the whole mapping. Each file is written to a temporary file and renamed over the
//! original, so the step can be rerun after a failure.

use std::path::{Path, PathBuf};

use anyhow::{Result, bail};
use glob::glob;
use polars::prelude::*;

use crate::tools::to_pl_path;
use crate::xmatch::tools::{MIN_PROVISIONAL_CATALOGID, get_xmatch_pixels};

/// Returns the pixel of a file in a dataset partitioned as `Norder=/Dir=/Npix=`.
pub(crate) fn file_pixel(path: &Path) -> Option<(u8, u64)> {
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

/// Scans the mapping of a set of pixels, if any.
fn scan_mapping_pixels(
    mapping_path: &Path,
    order: u8,
    pixels: &[u64],
) -> Result<Option<LazyFrame>> {
    let mut files = Vec::new();
    for pix in pixels {
        let dir = pixel_dir(mapping_path, order, *pix);
        if dir.exists() {
            for entry in std::fs::read_dir(dir)? {
                let path = entry?.path();
                if path.extension().is_some_and(|e| e == "parquet") {
                    files.push(path);
                }
            }
        }
    }

    if files.is_empty() {
        return Ok(None);
    }

    Ok(Some(
        scan_files(&files)?.select([col("catalogid"), col("new_catalogid")]),
    ))
}

fn is_provisional() -> Expr {
    col("catalogid").gt_eq(crate::polars_expressions::lit_u64(
        MIN_PROVISIONAL_CATALOGID,
    ))
}

/// Returns the unique provisional catalogids of a file, reading only that column.
fn provisional_catalogids(path: &Path) -> Result<DataFrame> {
    Ok(scan_files(&[path.to_path_buf()])?
        .select([col("catalogid")])
        .filter(is_provisional())
        .unique(None, UniqueKeepStrategy::Any)
        .collect()?)
}

/// Returns `true` if a file contains provisional catalogids.
pub(crate) fn has_provisional(path: &Path) -> Result<bool> {
    Ok(provisional_catalogids(path)?.height() > 0)
}

/// Concatenates frames of catalogids into their unique values.
fn unique_catalogids(frames: Vec<DataFrame>) -> Result<Option<LazyFrame>> {
    if frames.is_empty() {
        return Ok(None);
    }
    let lfs: Vec<LazyFrame> = frames.into_iter().map(|df| df.lazy()).collect();
    Ok(Some(
        concat(lfs, UnionArgs::default())?.unique(None, UniqueKeepStrategy::Any),
    ))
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

/// Rewrites a file with a mapping. Returns the number of provisional catalogids left.
fn rewrite_file(file: &Path, mapping: &DataFrame) -> Result<usize> {
    let df = ParquetReader::new(std::fs::File::open(file)?).finish()?;
    let columns: Vec<Expr> = df.get_column_names_owned().into_iter().map(col).collect();

    let mut df = apply_mapping(df.lazy(), mapping.clone().lazy())
        .select(columns)
        .sort(
            ["catalogid"],
            SortMultipleOptions::default().with_maintain_order(true),
        )
        .collect()?;

    let n_left = df
        .clone()
        .lazy()
        .filter(is_provisional())
        .collect()?
        .height();

    let tmp = file.with_extension("parquet.tmp");
    ParquetWriter::new(std::fs::File::create(&tmp)?).finish(&mut df)?;
    std::fs::rename(&tmp, file)?;

    Ok(n_left)
}

/// The outcome of rewriting the files of a pixel.
#[derive(Debug, Default)]
pub(crate) struct PixelRelabel {
    /// Files that had provisional catalogids.
    pub n_rewritten: usize,
    /// Files with provisional catalogids not found in the mapping of the pixel or of its
    /// neighbours.
    pub leftovers: Vec<PathBuf>,
}

/// Rewrites the provisional catalogids of the files of a pixel, in any dataset.
pub(crate) fn relabel_pixel(
    mapping_path: &Path,
    order: u8,
    pixel: u64,
    files: &[PathBuf],
) -> Result<PixelRelabel> {
    let mut own: Option<Option<DataFrame>> = None;
    let mut to_rewrite = Vec::new();
    let mut missing = Vec::new();

    for file in files {
        let ids = provisional_catalogids(file)?;
        if ids.height() == 0 {
            continue;
        }

        // The mapping of the pixel is read only if some file needs it.
        if own.is_none() {
            own = Some(
                scan_mapping_pixels(mapping_path, order, &[pixel])?
                    .map(|lf| lf.collect())
                    .transpose()?,
            );
        }

        let not_found = match own.as_ref().and_then(|o| o.as_ref()) {
            Some(own) => ids
                .lazy()
                .join(
                    own.clone().lazy().select([col("catalogid")]),
                    [col("catalogid")],
                    [col("catalogid")],
                    JoinArgs::new(JoinType::Anti),
                )
                .collect()?,
            None => ids,
        };
        if not_found.height() > 0 {
            missing.push(not_found);
        }

        to_rewrite.push(file);
    }

    let mut mapping = own.flatten();

    // Look up the catalogids not found in the pixel in the neighbouring pixels.
    if let Some(missing) = unique_catalogids(missing)? {
        let neighbours: Vec<u64> = get_xmatch_pixels(order, order, pixel, true)?
            .into_iter()
            .filter(|pix| *pix != pixel)
            .collect();
        if let Some(lf) = scan_mapping_pixels(mapping_path, order, &neighbours)? {
            let extra = lf
                .join(
                    missing,
                    [col("catalogid")],
                    [col("catalogid")],
                    JoinArgs::new(JoinType::Semi),
                )
                .collect()?;
            mapping = Some(match mapping {
                Some(mut own) => {
                    own.vstack_mut(&extra)?;
                    own
                }
                None => extra,
            });
        }
    }

    let mut outcome = PixelRelabel::default();
    for file in to_rewrite {
        outcome.n_rewritten += 1;
        let n_left = match &mapping {
            Some(mapping) => rewrite_file(file, mapping)?,
            None => 1,
        };
        if n_left > 0 {
            outcome.leftovers.push(file.clone());
        }
    }

    Ok(outcome)
}

/// Returns the part of the whole mapping needed by files whose provisional catalogids were
/// not found near their pixel. The mapping is scanned once for all the files.
pub(crate) fn leftover_mapping(mapping_path: &Path, files: &[PathBuf]) -> Result<DataFrame> {
    let ids = files
        .iter()
        .map(|file| provisional_catalogids(file))
        .collect::<Result<Vec<_>>>()?;

    let all_mapping = list_dataset_files(mapping_path)?;
    let (Some(missing), false) = (unique_catalogids(ids)?, all_mapping.is_empty()) else {
        bail!("Provisional catalogids are not in the phase 4 mapping.");
    };

    Ok(scan_files(&all_mapping)?
        .select([col("catalogid"), col("new_catalogid")])
        .join(
            missing,
            [col("catalogid")],
            [col("catalogid")],
            JoinArgs::new(JoinType::Semi),
        )
        .collect()?)
}

/// Rewrites a file with the mapping from `leftover_mapping`. Fails if any provisional
/// catalogid is left.
pub(crate) fn relabel_leftover(file: &Path, mapping: &DataFrame) -> Result<()> {
    let n_left = rewrite_file(file, mapping)?;
    if n_left > 0 {
        bail!(
            "{} provisional catalogids in {} are not in the phase 4 mapping.",
            n_left,
            file.display()
        );
    }
    Ok(())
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

    fn write(path: &Path, mut df: DataFrame) {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        ParquetWriter::new(std::fs::File::create(path).unwrap())
            .finish(&mut df)
            .unwrap();
    }

    fn catalogids(path: &Path) -> Vec<u64> {
        let df = ParquetReader::new(std::fs::File::open(path).unwrap())
            .finish()
            .unwrap();
        df.column("catalogid")
            .unwrap()
            .u64()
            .unwrap()
            .into_no_null_iter()
            .collect()
    }

    #[test]
    fn test_relabel_pixel_neighbours_and_leftovers() {
        let root = std::env::temp_dir().join(format!("relabel-{}", uuid::Uuid::new_v4()));
        let mapping_path = root.join("mapping");
        let data_path = root.join("data");
        let order = 4;

        let pixel = 100;
        let neighbour = get_xmatch_pixels(order, order, pixel, true).unwrap()[1];
        let far = (0..3072)
            .find(|p| {
                !get_xmatch_pixels(order, order, pixel, true)
                    .unwrap()
                    .contains(p)
            })
            .unwrap();

        let p = |n: u64| MIN_PROVISIONAL_CATALOGID + n;
        let mapping =
            |old: &[u64], new: &[u64]| df!("catalogid" => old, "new_catalogid" => new).unwrap();
        write(
            &pixel_dir(&mapping_path, order, pixel).join("a.parquet"),
            mapping(&[p(1), p(2)], &[11, 12]),
        );
        write(
            &pixel_dir(&mapping_path, order, neighbour).join("a.parquet"),
            mapping(&[p(3)], &[13]),
        );
        write(
            &pixel_dir(&mapping_path, order, far).join("a.parquet"),
            mapping(&[p(4)], &[14]),
        );

        // One file found in the pixel, one needing a neighbour, one needing the whole
        // mapping, and one with no provisional catalogids.
        let dir = pixel_dir(&data_path, order, pixel);
        let files: Vec<PathBuf> = ["own", "neighbour", "far", "stable"]
            .iter()
            .map(|n| dir.join(format!("{n}.parquet")))
            .collect();
        write(
            &files[0],
            df!("catalogid" => [p(2), p(1), 5], "x" => [1, 2, 3]).unwrap(),
        );
        write(
            &files[1],
            df!("catalogid" => [p(1), p(3)], "x" => [1, 2]).unwrap(),
        );
        write(
            &files[2],
            df!("catalogid" => [p(4), p(2)], "x" => [1, 2]).unwrap(),
        );
        write(&files[3], df!("catalogid" => [7_u64], "x" => [1]).unwrap());

        let outcome = relabel_pixel(&mapping_path, order, pixel, &files).unwrap();
        assert_eq!(outcome.n_rewritten, 3);
        assert_eq!(outcome.leftovers, vec![files[2].clone()]);

        assert_eq!(catalogids(&files[0]), vec![5, 11, 12]);
        assert_eq!(catalogids(&files[1]), vec![11, 13]);
        assert_eq!(catalogids(&files[2]), vec![12, p(4)]);

        let leftover = leftover_mapping(&mapping_path, &outcome.leftovers).unwrap();
        assert_eq!(leftover.height(), 1);
        relabel_leftover(&files[2], &leftover).unwrap();
        assert_eq!(catalogids(&files[2]), vec![12, 14]);

        // Rerunning is a no-op.
        let outcome = relabel_pixel(&mapping_path, order, pixel, &files).unwrap();
        assert_eq!(outcome.n_rewritten, 0);

        // A catalogid missing from the whole mapping is an error.
        write(&files[3], df!("catalogid" => [p(9)], "x" => [1]).unwrap());
        let outcome = relabel_pixel(&mapping_path, order, pixel, &files).unwrap();
        assert_eq!(outcome.leftovers, vec![files[3].clone()]);
        let leftover = leftover_mapping(&mapping_path, &outcome.leftovers).unwrap();
        assert!(relabel_leftover(&files[3], &leftover).is_err());

        std::fs::remove_dir_all(root).unwrap();
    }
}

/*
 *  @Author: José Sánchez-Gallego (gallegoj@uw.edu)
 *  @Date: 2026-06-15
 *  @Filename: tools.rs
 *  @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)
 */

use std::{
    collections::HashMap,
    fs::{File, OpenOptions},
    io::{Seek, SeekFrom},
    path::{Path, PathBuf},
    sync::{LazyLock, Mutex},
};

use anyhow::{Result, bail};
use cdshealpix::nested::get;
use chrono::Utc;
use glob::glob;
use polars::prelude::*;
use regex::Regex;
use serde::{Deserialize, Serialize};

use crate::{
    hats::tools::get_root_path,
    tools::{IsEmpty, lf_row_count, sink_lf_to_partitioned_parquet, to_pl_path},
    xmatch::models::{
        CATALOG_SCHEMA, CATALOG_TO_TABLE_SCHEMA, CatalogueModel, CoordUnit, EpochFormat,
        XMatchData, cast_and_reorder,
    },
};

/// Returns the path of a temporary directory for the xmatch dataset.
pub fn get_temp_dir_path(
    xmatch_path: PathBuf,
    catalogue_name: &str,
    version: &str,
    create: bool,
) -> Result<PathBuf> {
    let temp_dir_path = get_xmatch_path_root(xmatch_path)?
        .join("tmp")
        .join(format!("{}_{}", catalogue_name, version));

    if create {
        std::fs::create_dir_all(&temp_dir_path)?;
    }

    Ok(temp_dir_path)
}

/// Number of bits the run_id is shifted in a catalogid. The run_id occupies the top 11 bits
/// and the sdss_id (or, for provisional catalogids, a sequential number) the low 53 bits.
pub const RUN_ID_BIT_SHIFT: u32 = 53;

/// Mask for the sdss_id part of a catalogid, `2^53 - 1`.
pub const SDSS_ID_MASK: u64 = (1 << 53) - 1;

/// Bit set in every sdss_id minted by xmatch-rs. Inherited sdss_ids are always below `2^52`.
pub const MINTED_HEALPIX_FLAG: u64 = 1 << 52;

/// HEALPix order of the cell encoded in a minted sdss_id.
pub const ID_CELL_ORDER: u8 = 12;

/// Number of bits of the per-cell index in a minted sdss_id.
pub const ID_INDEX_BITS: u32 = 24;

/// Run_ids `0..=99` are reserved for pre-v2 cross-matches (v0.1, v0.5, v1, ToOs).
pub const MIN_RUN_ID: u64 = 100;

/// Largest valid run_id. Larger values would make the catalogid negative as an `i64`.
pub const MAX_RUN_ID: u64 = 1023;

/// Run_id used for the catalogids assigned in phase 3, before phase 4 stabilises them.
pub const PROVISIONAL_RUN_ID: u64 = 2047;

/// Composes a catalogid from a run_id and an sdss_id.
pub fn compose_catalogid(run_id: u64, sdss_id: u64) -> u64 {
    debug_assert!(run_id < 2048 && sdss_id <= SDSS_ID_MASK);
    (run_id << RUN_ID_BIT_SHIFT) | sdss_id
}

/// Returns the sdss_id encoded in a catalogid.
pub fn sdss_id_from_catalogid(catalogid: u64) -> u64 {
    catalogid & SDSS_ID_MASK
}

/// Returns the run_id encoded in a catalogid.
pub fn run_id_from_catalogid(catalogid: u64) -> u64 {
    catalogid >> RUN_ID_BIT_SHIFT
}

/// Builds a minted sdss_id from an order-12 HEALPix cell and an index within that cell.
pub fn mint_healpix_sdss_id(cell: u64, index: u32) -> u64 {
    debug_assert!(index < (1 << ID_INDEX_BITS));
    MINTED_HEALPIX_FLAG | (cell << ID_INDEX_BITS) | index as u64
}

/// Returns `true` if the run_id can be used for a new cross-match product.
pub fn is_valid_run_id(run_id: u64) -> bool {
    (MIN_RUN_ID..=MAX_RUN_ID).contains(&run_id)
}

/// Returns `true` if the catalogid was produced by a cross-match before xmatch-rs (v0.1, v0.5,
/// v1, ToOs).
pub fn is_pre_v2_catalogid(catalogid: u64) -> bool {
    run_id_from_catalogid(catalogid) < MIN_RUN_ID
}

/// Returns `true` if the catalogid is provisional, i.e., it has not been stabilised by phase 4.
pub fn is_provisional_catalogid(catalogid: u64) -> bool {
    run_id_from_catalogid(catalogid) == PROVISIONAL_RUN_ID
}

/// Smallest provisional catalogid.
pub const MIN_PROVISIONAL_CATALOGID: u64 = PROVISIONAL_RUN_ID << RUN_ID_BIT_SHIFT;

/// Cache of the maximum provisional catalogid for each xmatch product. The cache is global to
/// the process so it must be keyed by the xmatch product, otherwise processing two xmatch
/// products in the same process would mix their catalogids.
static RUN_ID_CACHE: LazyLock<Mutex<HashMap<PathBuf, u64>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

/// Returns the key for the catalogid cache.
fn run_id_cache_key(xmatch_path: &Path) -> Result<PathBuf> {
    let root = get_xmatch_path_root(xmatch_path.to_path_buf())?;
    Ok(std::fs::canonicalize(&root).unwrap_or(root))
}

/// Updates the cache with the maximum provisional catalogid for a given xmatch product.
pub(crate) fn update_run_id_cache(xmatch_path: &Path, max_catalogid: u64) -> Result<()> {
    let key = run_id_cache_key(xmatch_path)?;
    let mut cache = RUN_ID_CACHE.lock().unwrap();
    cache.insert(key, max_catalogid);
    Ok(())
}

/// Removes the cached maximum provisional catalogid for an xmatch product.
pub(crate) fn invalidate_run_id_cache(xmatch_path: &Path) -> Result<()> {
    let key = run_id_cache_key(xmatch_path)?;
    let mut cache = RUN_ID_CACHE.lock().unwrap();
    cache.remove(&key);
    Ok(())
}

/// Clears the run_id cache.
#[allow(dead_code)]
pub(crate) fn clear_run_id_cache() {
    let mut cache = RUN_ID_CACHE.lock().unwrap();
    cache.clear();
}

/// Retrieves the maximum provisional `catalogid` in the xmatch dataset.
///
/// If there are no provisional catalogids, returns `PROVISIONAL_RUN_ID << RUN_ID_BIT_SHIFT`.
pub fn get_max_catalogid(xmatch_path: PathBuf, use_cache: bool) -> Result<u64> {
    let xmatch_path = get_xmatch_path_root(xmatch_path)?;

    // If we are using the cache, check if there is a hit and return.
    if use_cache {
        let key = run_id_cache_key(&xmatch_path)?;
        let cache = RUN_ID_CACHE.lock().unwrap();
        if let Some(cached_value) = cache.get(&key) {
            return Ok(*cached_value);
        }
    }

    let catalog_path = xmatch_path.join("catalog/dataset");
    let max_cid = if catalog_path.exists() && !is_directory_empty(&catalog_path) {
        // Read the dataset. Use a schema so that even if it's empty we get the catalogid column.
        // Provisional catalogids are the largest possible values, so a filter on the range
        // allows Parquet statistics to be used to skip row groups.
        LazyFrame::scan_parquet(
            to_pl_path(&catalog_path)?,
            ScanArgsParquet {
                schema: Some(Arc::new(CATALOG_SCHEMA.clone())),
                hive_options: HiveOptions::new_disabled(),
                ..Default::default()
            },
        )?
        .select([col("catalogid")])
        .filter(col("catalogid").gt_eq(crate::polars_expressions::lit_u64(
            MIN_PROVISIONAL_CATALOGID,
        )))
        .select([col("catalogid").max()])
        .collect_with_engine(Engine::Streaming)?
        .unwrap_single()
        .column("catalogid")?
        .u64()?
        .get(0)
    } else {
        None
    };

    let max_cid = max_cid.unwrap_or(MIN_PROVISIONAL_CATALOGID);
    update_run_id_cache(&xmatch_path, max_cid)?;

    Ok(max_cid)
}

/// Adds a provisional `catalogid` column to the input `LazyFrame`.
pub fn add_provisional_catalogid(
    xmatch_path: PathBuf,
    cat_lf: &LazyFrame,
    update_cache: bool,
) -> Result<LazyFrame> {
    let max_cat_id = get_max_catalogid(xmatch_path.clone(), true)?;
    let cat_lf = cat_lf
        .clone()
        .with_row_index(PlSmallStr::from("catalogid"), None)
        .with_column(
            col("catalogid").cast(DataType::UInt64)
                + crate::polars_expressions::lit_u64(max_cat_id + 1),
        );

    if update_cache {
        let n_rows = lf_row_count(&cat_lf)? as u64;
        let new_max_cat_id = max_cat_id + n_rows;
        if run_id_from_catalogid(new_max_cat_id) != PROVISIONAL_RUN_ID {
            bail!("Provisional catalogid range exhausted.");
        }
        update_run_id_cache(&xmatch_path, new_max_cat_id)?;
    }

    Ok(cat_lf)
}

/// Checks if a directory is empty. If the directory does not exist, returns true.
pub fn is_directory_empty(path: impl AsRef<Path>) -> bool {
    match std::fs::read_dir(path) {
        Ok(mut entries) => entries.next().is_none(),
        Err(_) => true,
    }
}

/// Returns the current unix timestamp in milliseconds.
pub fn get_unix_timestamp_ms() -> i64 {
    let now = Utc::now();
    now.timestamp_millis()
}

/// Propagates RA/Dec coordinates from pmra/pmdec. Does nothing if the columns are not present.
///
/// Returns a `LazyFrame` with the propagated coordinates as columns `ra_epoch` and `dec_epoch`.
pub fn propagate_coordinates(
    cat_lf: LazyFrame,
    cat_model: &CatalogueModel,
    to_epoch: f32,
) -> Result<LazyFrame> {
    let ra_col = cat_model.ra_column.clone();
    let dec_col = cat_model.dec_column.clone();

    // Ensure RA and Dec are in degrees.
    let cat_lf = match cat_model.ra_column_unit {
        CoordUnit::Radians => cat_lf.with_column(col(&ra_col).degrees().alias("ra_epoch")),
        CoordUnit::Hours => cat_lf.with_column((col(&ra_col) * lit(15.0)).alias("ra_epoch")),
        _ => cat_lf.with_column(col(&ra_col).alias("ra_epoch")),
    };

    let cat_lf = match cat_model.dec_column_unit {
        CoordUnit::Radians => cat_lf.with_column(col(&dec_col).degrees().alias("dec_epoch")),
        _ => cat_lf.with_column(col(&dec_col).alias("dec_epoch")),
    };

    // If the catalogue does not have proper motion columns, return the frame as it is now.
    if cat_model.pmra_column.is_none() || cat_model.pmdec_column.is_none() {
        return Ok(cat_lf);
    }

    // Same if there is not catalogue epoch information.
    if cat_model.epoch.is_none() && cat_model.epoch_column.is_none() {
        return Ok(cat_lf);
    }

    let pmra_col = cat_model.pmra_column.clone().unwrap();
    let pmdec_col = cat_model.pmdec_column.clone().unwrap();

    // cos_dec factor
    let cos_dec = col("dec_epoch").radians().cos();

    // If pmra is not a great circle angle, convert it now.
    let cat_lf = if cat_model.pmra_is_cosdec.is_some() && !cat_model.pmra_is_cosdec.unwrap() {
        cat_lf.with_column(col(&pmra_col) * cos_dec.clone())
    } else {
        cat_lf
    };

    // Epoch difference. We have two cases to consider: either the reference epoch is a single
    // value or a column, and it could be in Julian date or JD.
    let ref_epoch = if let Some(ref_epoch) = &cat_model.epoch {
        lit((*ref_epoch).clone())
    } else if let Some(ref_epoch) = &cat_model.epoch_column {
        col(ref_epoch)
    } else {
        bail!("Reference epoch is not specified");
    };

    // If the ref_epoch values are in JD, convert them to Julian year.
    // 2451545 is the JD for 2000.0 and a Julian year is 365.25 days.
    let ref_epoch = if cat_model.epoch_format.is_some()
        && cat_model.epoch_format.clone().unwrap() == EpochFormat::JD
    {
        (ref_epoch - lit(2451545.0)) / lit(365.25) + lit(2000.0)
    } else {
        ref_epoch
    };

    let epoch_diff = (lit(to_epoch) - ref_epoch).fill_nan(0.0).fill_null(0.0);

    // ra difference. Note that we need to convert back to on-dec angle and convert to deg.
    let ra_diff = col(&pmra_col).fill_null(0.0).fill_null(0.0) / cos_dec.clone()
        * epoch_diff.clone()
        / lit(3600.0)
        / lit(1000.0);

    // dec difference in deg.
    let dec_diff = col(&pmdec_col).fill_null(0.0).fill_null(0.0) * epoch_diff.clone()
        / lit(3600.0)
        / lit(1000.0);

    // Update RA and Dec.
    let cat_lf = cat_lf.with_columns([
        (col("ra_epoch") + ra_diff).alias("ra_epoch"),
        (col("dec_epoch") + dec_diff).alias("dec_epoch"),
    ]);

    Ok(normalise_coordinates(cat_lf, "ra_epoch", "dec_epoch"))
}

/// Brings coordinates back into the valid range after propagation.
///
/// A Dec beyond a pole is reflected back (dec' = ±180 - dec) and RA is rotated by 180 degrees.
/// RA is then wrapped to the range [0, 360).
pub(crate) fn normalise_coordinates(lf: LazyFrame, ra_col: &str, dec_col: &str) -> LazyFrame {
    let dec = col(dec_col);
    let beyond_north = dec.clone().gt(lit(90.0));
    let beyond_south = dec.clone().lt(lit(-90.0));
    let beyond_pole = beyond_north.clone().or(beyond_south.clone());

    let new_dec = when(beyond_north)
        .then(lit(180.0) - dec.clone())
        .when(beyond_south)
        .then(lit(-180.0) - dec.clone())
        .otherwise(dec);

    let ra = when(beyond_pole)
        .then(col(ra_col) + lit(180.0))
        .otherwise(col(ra_col));

    // Wrap to [0, 360). Proper motion offsets are much smaller than 360 degrees so a single
    // correction is enough.
    let new_ra = when(ra.clone().lt(lit(0.0)))
        .then(ra.clone() + lit(360.0))
        .when(ra.clone().gt_eq(lit(360.0)))
        .then(ra.clone() - lit(360.0))
        .otherwise(ra);

    lf.with_columns([new_ra.alias(ra_col), new_dec.alias(dec_col)])
}

/// Move files from a temporary directory to the final path.
pub fn move_temp_files(
    temp_path: PathBuf,
    final_path: PathBuf,
    suffix: Option<String>,
) -> Result<()> {
    std::fs::create_dir_all(&final_path)?;

    if !temp_path.exists() {
        return Ok(());
    }

    // Work with absolute paths. glob() drops a leading "./" from the paths it returns, so
    // they would not start with a relative temp_path and the files would not be moved.
    let temp_path = std::fs::canonicalize(&temp_path)?;
    let final_path = std::fs::canonicalize(&final_path)?;

    let pattern = format!(
        "{}/Norder=*/Dir=*/Npix=*/*.parquet",
        glob::Pattern::escape(&temp_path.to_string_lossy())
    );

    let re = Regex::new(r"^([a-z0-9]+)(\.parquet)$").unwrap();

    for path in glob(&pattern)? {
        let path = path?;

        let Ok(relative) = path.strip_prefix(&temp_path) else {
            bail!(
                "File {} is not in the temporary directory {}.",
                path.display(),
                temp_path.display()
            );
        };

        let mut new_path = final_path.join(relative);

        if let Some(suffix) = &suffix {
            let file_name = new_path.file_name().unwrap().to_string_lossy();
            let new_file_name = re
                .replace(&file_name, format!("$1-{suffix}$2"))
                .into_owned();
            new_path.set_file_name(new_file_name);
        }

        std::fs::create_dir_all(new_path.parent().unwrap())?;
        std::fs::rename(path, new_path)?;
    }

    Ok(())
}

fn _list_files(vec: &mut Vec<PathBuf>, path: PathBuf) -> Result<()> {
    if path.is_dir() {
        let paths = std::fs::read_dir(&path)?;
        for path_result in paths {
            let full_path = path_result?.path();
            _list_files(vec, full_path)?;
        }
    } else {
        vec.push(path);
    }
    Ok(())
}

/// Lists all files (excluding directories) in a directory and its subdirectories.
pub fn list_files<T: Into<PathBuf>>(path: T) -> Result<Vec<PathBuf>> {
    let mut vec = Vec::new();
    let path = path.into();
    _list_files(&mut vec, path)?;
    Ok(vec)
}

/// Deletes a directory if it and its subdirectories are empty.
pub fn delete_dir_if_empty(path: impl AsRef<Path>) -> Result<()> {
    if list_files(path.as_ref())?.is_empty() {
        std::fs::remove_dir_all(path)?;
    }

    Ok(())
}

/// Delete all entries for a catalogue in the xmatch dataset.
pub fn delete_catalogue_from_dataset(
    xmatch_path: PathBuf,
    catalogue_name: &str,
    version: &str,
    phase: Option<usize>,
) -> Result<()> {
    let xmatch_path = get_xmatch_path_root(xmatch_path)?;

    // For the catalog dataset, iterate over each Parquet file and filter out the
    // entries for the catalogue. This should be faster than repartitioning.
    // If phase is provided, we only do this if phase=3 because it's the only phase that
    // writes to the catalog dataset.
    if phase.is_none() || (phase.is_some() && phase.unwrap() == 3) {
        if let Ok(paths) = glob::glob(&format!(
            "{}/Norder=*/Dir=*/Npix=*/*.parquet",
            xmatch_path.join("catalog/dataset").to_string_lossy()
        )) {
            for path in paths {
                if let Ok(path) = path {
                    let lf = LazyFrame::scan_parquet(
                        to_pl_path(&path)?,
                        ScanArgsParquet {
                            hive_options: HiveOptions::new_disabled(),
                            ..Default::default()
                        },
                    )?;

                    let expr = col("added_by")
                        .eq(lit(catalogue_name))
                        .and(col("version").eq(lit(version)));

                    let filtered_lf = lf.filter(expr.not());

                    if filtered_lf.is_empty() {
                        std::fs::remove_file(&path)?;
                        continue;
                    }

                    // Save to a temporary file to prevent issues sinking to the source.
                    // Then rename the temporary file to the original path.
                    let tmp_path = path.with_extension(".parquet.tmp");
                    filtered_lf
                        .sink(
                            SinkDestination::File {
                                target: SinkTarget::Path(to_pl_path(tmp_path.clone())?),
                            },
                            FileWriteFormat::Parquet(Arc::new(ParquetWriteOptions::default())),
                            UnifiedSinkArgs::default(),
                        )?
                        .collect_with_engine(Engine::Streaming)?;
                    std::fs::rename(tmp_path, path)?;
                }
            }
        }
    }

    // Same for the catalog_to_table dataset.
    // For the catalog dataset, iterate over each Parquet file and filter out the
    // entries for the catalogue. This should be faster than repartitioning.
    let catalogue_to_table_path = xmatch_path
        .join(format!("catalog_to_{}", catalogue_name))
        .join("dataset");

    if let Ok(paths) = glob::glob(&format!(
        "{}/Norder=*/Dir=*/Npix=*/*.parquet",
        catalogue_to_table_path.to_string_lossy()
    )) {
        for path in paths {
            if let Ok(path) = path {
                let lf = LazyFrame::scan_parquet(
                    to_pl_path(&path)?,
                    ScanArgsParquet {
                        hive_options: HiveOptions::new_disabled(),
                        ..Default::default()
                    },
                )?;

                let expr = col("version").eq(lit(version));

                let expr = if let Some(phase) = phase {
                    expr.and(col("added_by_phase").eq(lit(phase as u32)))
                } else {
                    expr
                };

                let filtered_lf = lf.filter(expr.not());

                if filtered_lf.is_empty() {
                    std::fs::remove_file(&path)?;
                    continue;
                }

                let tmp_path = path.with_extension(".parquet.tmp");
                filtered_lf
                    .sink(
                        SinkDestination::File {
                            target: SinkTarget::Path(to_pl_path(tmp_path.clone())?),
                        },
                        FileWriteFormat::Parquet(Arc::new(ParquetWriteOptions::default())),
                        UnifiedSinkArgs::default(),
                    )?
                    .collect_with_engine(Engine::Streaming)?;
                std::fs::rename(tmp_path, path)?;
            }
        }
    }

    Ok(())
}

/// Returns a list of pixels in the xmatch dataset that contain the input pixel.
///
/// If `include_neighbours=true`, it will include one ring of neighbour pixels around
/// the pixels that contain the input pixel. This is useful when cross-matching catalogues
/// with different epochs, in which the matching target may be in one of the neighbouring pixels.
/// The vector of returned pixels correspond to the xmatch order, `xmatch_order`.
///
pub fn get_xmatch_pixels(
    xmatch_order: u8,
    in_order: u8,
    in_pixel: u64,
    include_neighbours: bool,
) -> Result<Vec<u64>> {
    let mut out_pixels: Vec<u64> = Vec::new();

    // Create the list of pixels at the xmatch order that contain the input pixel.
    if in_order == xmatch_order {
        out_pixels.push(in_pixel);
    } else if in_order < xmatch_order {
        let factor = 4_u64.pow((xmatch_order - in_order) as u32);
        let start_pixel = in_pixel * factor;
        for i in 0..factor {
            out_pixels.push(start_pixel + i);
        }
    } else {
        let factor = 4_u64.pow((in_order - xmatch_order) as u32);
        let pixel = in_pixel / factor;
        out_pixels.push(pixel);
    }

    // If we don't need to include neighbours, return early.
    if !include_neighbours {
        return Ok(out_pixels);
    }

    // Create a list of neighbour pixels by getting the neighbours of each pixel
    // in out_pixels at the xmatch order.
    let layer = get(xmatch_order);
    let neighbour_pixels: Vec<u64> = out_pixels
        .iter()
        .flat_map(|pixel| layer.neighbours(*pixel, false).values_vec())
        .collect();

    // Add the neighbour pixels to the output list, ensuring there are no duplicates.
    for pixel in neighbour_pixels {
        if !out_pixels.contains(&pixel) {
            out_pixels.push(pixel);
        }
    }

    Ok(out_pixels)
}

/// Find the root of the xmatch path, looking for the `xmatch.yaml` file.
pub(crate) fn get_xmatch_path_root(xmatch_path: PathBuf) -> Result<PathBuf> {
    get_root_path(xmatch_path, "xmatch.yaml")
}

/// Gets the path of the catalog or catalog_to datasets in the xmatch directory.
pub(crate) fn get_xmatch_path(
    xmatch_path: PathBuf,
    catalogue_name: Option<String>,
) -> Result<PathBuf> {
    let xmatch_path = get_xmatch_path_root(xmatch_path.clone())?;

    if let Some(catalogue_name) = catalogue_name {
        Ok(xmatch_path.join(format!("catalog_to_{catalogue_name}/dataset")))
    } else {
        Ok(xmatch_path.join("catalog/dataset"))
    }
}

/// Sinks the catalog_to_table lazy frame.
pub fn write_catalog_to_table(
    catalogue_name: String,
    xmatch_path: impl AsRef<Path>,
    lf: LazyFrame,
    primary_key: String,
    xmatch_order: u8,
    version: String,
    use_temporary_path: bool,
) -> Result<()> {
    let lf = cast_and_reorder(lf, &CATALOG_TO_TABLE_SCHEMA, Some(primary_key.clone()))?;

    let xmatch_path = get_xmatch_path_root(xmatch_path.as_ref().to_path_buf())?;

    let catalog_to_table_path = if use_temporary_path {
        let temporary_path =
            get_temp_dir_path(xmatch_path.clone(), &catalogue_name, &version, true)?;
        temporary_path
    } else {
        xmatch_path
    };

    let catalog_to_table_path = catalog_to_table_path
        .join(format!("catalog_to_{}", catalogue_name))
        .join("dataset")
        .join(format!("Norder={}", xmatch_order));

    let lf = lf.clone().with_column(
        (col("_healpix_29") / lit(4_u64.pow((29 - xmatch_order) as u32)).cast(DataType::UInt64))
            .alias("healpix_xmatch"),
    );

    sink_lf_to_partitioned_parquet(
        lf.sort(["catalogid"], Default::default()),
        catalog_to_table_path,
        vec!["healpix_xmatch".into()],
        Default::default(),
    )?;

    Ok(())
}

/// Model for tracking the progress of a long-running operation.
#[derive(Debug, Serialize, Deserialize)]
pub struct CompletionModel {
    pub n_total: i32,
    pub n_completed: i32,
    pub show_progress: bool,
}

/// Struct for tracking the progress of a long-running operation and writing it to a file.
pub struct ProgressTracker {
    progress_file: Mutex<File>,
    progress_file_path: PathBuf,
    show_progress: bool,
    n_total: i32,
    n_completed: i32,
}

/// Implementation of the `ProgressTracker` struct.
impl ProgressTracker {
    /// Creates a new `ProgressTracker` instance with the given progress file path and total count.
    pub fn new(progress_file: PathBuf, n_total: i32, show_progress: bool) -> Self {
        let mut obj = Self {
            progress_file: Mutex::new(
                OpenOptions::new()
                    .read(true)
                    .write(true)
                    .create(true)
                    .truncate(true)
                    .open(&progress_file)
                    .unwrap(),
            ),
            progress_file_path: progress_file,
            n_completed: 0,
            n_total,
            show_progress,
        };

        obj.update_progress(0, n_total).unwrap();

        obj
    }

    /// Updates the progress of the operation and writes it to the progress file.
    pub fn update_progress(&mut self, n_completed: i32, n_total: i32) -> Result<()> {
        let completion_model = CompletionModel {
            n_total,
            n_completed,
            show_progress: self.show_progress,
        };
        let file = self.progress_file.lock().unwrap();
        serde_json::to_writer(&*file, &completion_model)?;

        self.n_completed = n_completed;
        self.n_total = n_total;

        Ok(())
    }

    /// Sets the `show_progress` flag to `true` or `false`.
    pub fn set_show_progress(&mut self, show: bool) {
        self.show_progress = show;
    }

    /// Increments the number of completed tasks by one and updates the progress file.
    pub fn increment(&mut self) -> Result<()> {
        let mut file = self.progress_file.lock().unwrap();

        file.seek(SeekFrom::Start(0))?;

        let mut completion_model: CompletionModel =
            serde_json::from_reader(&*file).unwrap_or(CompletionModel {
                n_total: -1,
                n_completed: 0,
                show_progress: self.show_progress,
            });
        completion_model.n_completed += 1;

        file.set_len(0)?;
        file.seek(std::io::SeekFrom::Start(0))?;

        serde_json::to_writer(&*file, &completion_model)?;

        self.n_completed = completion_model.n_completed;

        Ok(())
    }

    /// Sets `n_completed` to `n_total` and updates the progress file.
    pub fn terminate(&mut self) -> Result<()> {
        self.set_show_progress(false);
        self.update_progress(self.n_total, self.n_total)?;
        std::fs::remove_file(&self.progress_file_path)?;

        std::thread::sleep(std::time::Duration::from_millis(200));

        Ok(())
    }
}

/// Sinks a lazy frame to a Parquet file, creating the pixel directory structure.
pub fn sink_lazyframe_pixel(
    lf: LazyFrame,
    base_path: PathBuf,
    order: u8,
    pixel: u64,
    use_uuid: bool,
) -> Result<()> {
    let pixel_path = base_path
        .join(format!("Norder={}", order))
        .join(format!("Dir={}", (pixel / 10000) * 10000))
        .join(format!("Npix={}", pixel));

    let filename = if use_uuid {
        let mut uuid_part = uuid::Uuid::new_v4().to_string();
        uuid_part = uuid_part.replace("-", "");

        format!("{}-00.parquet", uuid_part)
    } else {
        "part-00.parquet".to_string()
    };

    let file_path = pixel_path.join(filename);
    std::fs::create_dir_all(&pixel_path)?;

    lf.sink(
        SinkDestination::File {
            target: SinkTarget::Path(to_pl_path(file_path)?),
        },
        FileWriteFormat::Parquet(Arc::new(ParquetWriteOptions::default())),
        UnifiedSinkArgs::default(),
    )?
    .collect_with_engine(Engine::Streaming)?;

    Ok(())
}

/// Sinks a lazy frame to a single Parquet file.
pub fn sink_lazyframe_to_file(lf: LazyFrame, file_path: &Path) -> Result<()> {
    lf.sink(
        SinkDestination::File {
            target: SinkTarget::Path(to_pl_path(file_path)?),
        },
        FileWriteFormat::Parquet(Arc::new(ParquetWriteOptions::default())),
        UnifiedSinkArgs::default(),
    )?
    .collect_with_engine(Engine::Streaming)?;

    Ok(())
}

/// Flags the best row of each group of a lazy frame.
///
/// Rows are sorted by `group_column` and then by each `(column, descending)` pair in
/// `order_by`, with nulls last. The first row of each group is flagged as `true` in a new
/// column `alias`, the rest as `false`. A row whose first `order_by` value is null is never
/// flagged. The returned frame is sorted by `group_column` and `order_by`.
///
/// This is equivalent to comparing each row with the minimum or maximum of the group computed
/// with window expressions, but much faster. Nested window expressions (a window inside the
/// aggregation of another window) are extremely slow in Polars for large frames.
pub(crate) fn flag_best_per_group(
    lf: LazyFrame,
    group_column: &str,
    order_by: &[(&str, bool)],
    alias: &str,
) -> LazyFrame {
    let mut by: Vec<PlSmallStr> = vec![group_column.into()];
    let mut descending = vec![false];
    for (column, desc) in order_by {
        by.push((*column).into());
        descending.push(*desc);
    }

    let sort_options = SortMultipleOptions::default()
        .with_order_descending_multi(descending)
        .with_nulls_last(true)
        .with_maintain_order(true);

    // After sorting, the first row of each group is the one whose group value differs from the
    // previous row. neq_missing() treats the null from shift() in the first row as different.
    let mut is_first = col(group_column).neq_missing(col(group_column).shift(lit(1)));
    if let Some((first_order_column, _)) = order_by.first() {
        is_first = is_first.and(col(*first_order_column).is_not_null());
    }

    lf.sort(by, sort_options).with_column(is_first.alias(alias))
}

/// Adds the healpix_xmatch column to a lazy frame.
pub fn add_healpix_xmatch_column(lf: LazyFrame, xmatch_order: u8) -> Result<LazyFrame> {
    let lf = lf.with_column(
        (col("_healpix_29") / lit(4_u64.pow((29 - xmatch_order) as u32)).cast(DataType::UInt64))
            .alias("healpix_xmatch"),
    );

    Ok(lf)
}

/// Tests the progress tracker.
pub fn test_progress_tracker(progress_file: PathBuf, log_messages: bool) -> Result<()> {
    let mut tracker = ProgressTracker::new(progress_file.clone(), 10, true);

    for i in 0..10 {
        if log_messages {
            log::info!("Progress: {}/10", i + 1);
        }

        tracker.increment()?;
        std::thread::sleep(std::time::Duration::from_millis(1000));
    }

    tracker.terminate()?;

    Ok(())
}

/// Determines whether we should skip a phase.
pub(crate) fn should_skip(xmatch_data: &XMatchData, phase: usize) -> bool {
    let cat_name = &xmatch_data.catalogue_name;
    let cat_model = xmatch_data.get_catalogue_model(cat_name.as_str()).unwrap();

    let phase = cat_model.get_phase(phase as i64).clone();

    if phase.is_none() {
        return true;
    }

    phase.unwrap().skip
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_move_temp_files_dot_relative_path() {
        // Regression test: a temporary path starting with "./" (an xmatch path given as
        // "./") left the files in the temporary directory.
        let root = PathBuf::from(format!(
            "./target/test_move_temp_files_{}",
            std::process::id()
        ));
        if root.exists() {
            std::fs::remove_dir_all(&root).unwrap();
        }

        let temp_path = root.join("tmp/dataset");
        let final_path = root.join("final/dataset");

        let pixel_dir = temp_path.join("Norder=4/Dir=0/Npix=671");
        std::fs::create_dir_all(&pixel_dir).unwrap();
        std::fs::write(pixel_dir.join("abc123.parquet"), b"").unwrap();

        move_temp_files(
            temp_path.clone(),
            final_path.clone(),
            Some("cat-1-100".into()),
        )
        .unwrap();

        assert!(
            final_path
                .join("Norder=4/Dir=0/Npix=671/abc123-cat-1-100.parquet")
                .exists()
        );
        assert!(std::fs::read_dir(&pixel_dir).unwrap().next().is_none());

        // A missing temporary directory is not an error.
        move_temp_files(root.join("missing"), final_path, None).unwrap();

        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn test_flag_best_per_group() {
        let df = df!(
            "group" => [1u64, 1, 1, 2, 2, 3, 3, 4],
            "value" => [Some(2.0f64), Some(1.0), Some(1.0), None, Some(5.0), Some(3.0), Some(4.0), None],
            "tie" => [10u64, 30, 20, 1, 2, 5, 6, 7],
        )
        .unwrap();

        // Lowest value, ties broken by the lowest tie column.
        let result = flag_best_per_group(
            df.clone().lazy(),
            "group",
            &[("value", false), ("tie", false)],
            "best",
        )
        .filter(col("best"))
        .select([col("group"), col("tie")])
        .collect()
        .unwrap();

        let groups: Vec<u64> = result
            .column("group")
            .unwrap()
            .u64()
            .unwrap()
            .into_no_null_iter()
            .collect();
        let ties: Vec<u64> = result
            .column("tie")
            .unwrap()
            .u64()
            .unwrap()
            .into_no_null_iter()
            .collect();

        // Group 4 only has a null value, so it has no best row.
        assert_eq!(groups, vec![1, 2, 3]);
        assert_eq!(ties, vec![20, 2, 5]);

        // Highest value.
        let result = flag_best_per_group(df.lazy(), "group", &[("value", true)], "best")
            .filter(col("best"))
            .select([col("tie")])
            .collect()
            .unwrap();

        let ties: Vec<u64> = result
            .column("tie")
            .unwrap()
            .u64()
            .unwrap()
            .into_no_null_iter()
            .collect();
        assert_eq!(ties, vec![10, 2, 6]);
    }

    #[test]
    fn test_catalogid_helpers() {
        for run_id in [100_u64, 1023, PROVISIONAL_RUN_ID] {
            for sdss_id in [0_u64, (1 << 52) - 1, SDSS_ID_MASK] {
                let catalogid = compose_catalogid(run_id, sdss_id);
                assert_eq!(sdss_id_from_catalogid(catalogid), sdss_id);
                assert_eq!(run_id_from_catalogid(catalogid), run_id);
            }
        }

        assert!(!is_valid_run_id(99));
        assert!(is_valid_run_id(100));
        assert!(is_valid_run_id(1023));
        assert!(!is_valid_run_id(1024));
        assert!(!is_valid_run_id(PROVISIONAL_RUN_ID));

        // A valid run_id always gives a positive i64.
        assert!(compose_catalogid(MAX_RUN_ID, SDSS_ID_MASK) as i64 > 0);

        assert!(is_pre_v2_catalogid(compose_catalogid(31, 12345)));
        assert!(!is_pre_v2_catalogid(compose_catalogid(100, 12345)));
        assert!(is_provisional_catalogid(compose_catalogid(
            PROVISIONAL_RUN_ID,
            1
        )));

        let minted = mint_healpix_sdss_id(12 * 4_u64.pow(12) - 1, (1 << ID_INDEX_BITS) - 1);
        assert!(minted & MINTED_HEALPIX_FLAG != 0);
        assert!(minted <= SDSS_ID_MASK);
        assert_eq!(
            (minted & !MINTED_HEALPIX_FLAG) >> ID_INDEX_BITS,
            12 * 4_u64.pow(12) - 1
        );
    }
}

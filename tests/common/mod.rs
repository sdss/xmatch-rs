/*
 *  @Author: José Sánchez-Gallego (gallegoj@uw.edu)
 *  @Date: 2026-12-05
 *  @Filename: mod.rs
 *  @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)
 */

//! Helpers to build small synthetic HATS collections and cross-match products.

#![allow(dead_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::path::{Path, PathBuf};

use polars::prelude::*;
use serde_yaml::{Mapping, Value};
use xmatch_rs::healpix::ra_dec_to_healpix;
use xmatch_rs::tools::to_pl_path;
use xmatch_rs::xmatch::XMatch;
use xmatch_rs::xmatch::product::{NewProduct, RunOptions};

/// Epoch used for all the test cross-match products.
pub const XMATCH_EPOCH: f32 = 2015.5;

/// Pixelation order used for all the test cross-match products.
pub const XMATCH_ORDER: u8 = 5;

/// Run ID used for the test cross-match products.
pub const XMATCH_RUN_ID: i64 = 100;

/// Order at which the HATS fixtures are partitioned.
pub const HATS_ORDER: u8 = 5;

/// 2**53, the factor between the run_id and the sdss_id in a catalogid.
pub const RUN_ID_FACTOR: u64 = 1 << 53;

/// Options for the catalogue schema of a fixture.
#[derive(Debug, Clone)]
pub struct SchemaOptions {
    /// Add `pmra` and `pmdec` columns as proper motions, with `epoch`.
    pub pm: bool,
    /// Epoch of the coordinates when `pm` is `true`.
    pub epoch: f64,
    /// Add `parallax` as the parallax column.
    pub parallax: bool,
    /// Per-row epoch column. Replaces `epoch`.
    pub epoch_column: Option<String>,
}

impl Default for SchemaOptions {
    fn default() -> Self {
        Self {
            pm: false,
            epoch: 2000.0,
            parallax: false,
            epoch_column: None,
        }
    }
}

/// Returns the Polars (Python) name of a data type, as written in the catalogue schemas.
fn dtype_name(dtype: &DataType) -> String {
    match dtype {
        DataType::Int8 => "Int8".into(),
        DataType::Int16 => "Int16".into(),
        DataType::Int32 => "Int32".into(),
        DataType::Int64 => "Int64".into(),
        DataType::UInt8 => "UInt8".into(),
        DataType::UInt16 => "UInt16".into(),
        DataType::UInt32 => "UInt32".into(),
        DataType::UInt64 => "UInt64".into(),
        DataType::Float32 => "Float32".into(),
        DataType::Float64 => "Float64".into(),
        DataType::String => "String".into(),
        DataType::Boolean => "Boolean".into(),
        other => format!("{other:?}"),
    }
}

/// Returns the catalogue schema of a synthetic catalogue, as a YAML value.
pub fn make_schema(name: &str, df: &DataFrame, primary_key: &str, opts: &SchemaOptions) -> Value {
    let mut columns = Mapping::new();
    for (col_name, dtype) in df.schema().iter() {
        let mut column = Mapping::new();
        column.insert("dtype".into(), dtype_name(dtype).into());
        columns.insert(col_name.as_str().into(), Value::Mapping(column));
    }

    let mut source = Mapping::new();
    source.insert("data_url".into(), "https://example.com".into());
    source.insert("format".into(), "parquet".into());
    source.insert("columns".into(), Value::Mapping(columns));

    let mut database = Mapping::new();
    database.insert("table_name".into(), name.into());
    database.insert("schema".into(), "catalogdb".into());

    let mut schema = Mapping::new();
    schema.insert("catalogue_name".into(), name.into());
    schema.insert("short_name".into(), name.into());
    schema.insert("url".into(), "https://example.com".into());
    schema.insert("primary_key".into(), primary_key.into());
    schema.insert("ra_column".into(), "ra".into());
    schema.insert("ra_column_unit".into(), "degrees".into());
    schema.insert("dec_column".into(), "dec".into());
    schema.insert("dec_column_unit".into(), "degrees".into());

    if opts.pm {
        schema.insert("pmra_column".into(), "pmra".into());
        schema.insert("pmdec_column".into(), "pmdec".into());
        schema.insert("pmra_is_cosdec".into(), true.into());
        schema.insert("epoch".into(), opts.epoch.into());
    }

    if let Some(epoch_column) = &opts.epoch_column {
        schema.remove("epoch");
        schema.insert("epoch_column".into(), epoch_column.as_str().into());
    }

    if opts.parallax {
        schema.insert("parallax_column".into(), "parallax".into());
    }

    schema.insert("source_catalogue".into(), Value::Mapping(source));
    schema.insert("database".into(), Value::Mapping(database));

    Value::Mapping(schema)
}

/// Writes a HATS collection with the default schema options. See [`make_hats_with`].
pub fn make_hats(root: &Path, name: &str, df: &DataFrame, primary_key: &str) -> PathBuf {
    make_hats_with(root, name, df, primary_key, &SchemaOptions::default())
}

/// Writes a data frame as a HATS collection in `<root>/hats/<name>` and returns its path.
///
/// Mirrors the layout written by `hats-rs`: `_schema.yaml` and `collection.properties` at
/// the root, and an `object` catalogue with `properties`, `partition_info.csv` and the
/// dataset partitioned at order 5. Each pixel file has the columns of the data frame plus
/// a `UInt64` `_healpix_29` column at the end, and is sorted by the primary key.
pub fn make_hats_with(
    root: &Path,
    name: &str,
    df: &DataFrame,
    primary_key: &str,
    opts: &SchemaOptions,
) -> PathBuf {
    let path = root.join("hats").join(name);
    let object = path.join("object");
    let dataset = object.join("dataset");
    std::fs::create_dir_all(&dataset).unwrap();

    let ra = f64s(df, "ra");
    let dec = f64s(df, "dec");
    let healpix_29: Vec<u64> = ra
        .iter()
        .zip(dec.iter())
        .map(|(&ra, &dec)| ra_dec_to_healpix(ra, dec, 29))
        .collect();

    let shift = 2 * (29 - HATS_ORDER as u32);
    let pixels: Vec<u64> = healpix_29.iter().map(|h| h >> shift).collect();

    let mut full = df.clone();
    full.with_column(Column::new("_healpix_29".into(), healpix_29))
        .unwrap();

    let unique: BTreeSet<u64> = pixels.iter().copied().collect();
    for &pixel in &unique {
        let mask: BooleanChunked = pixels.iter().map(|&p| p == pixel).collect();
        let mut pixel_df = full
            .filter(&mask)
            .unwrap()
            .sort([primary_key], SortMultipleOptions::default())
            .unwrap();

        let dir = pixel / 10_000 * 10_000;
        let pixel_dir = dataset.join(format!("Norder={HATS_ORDER}/Dir={dir}/Npix={pixel}"));
        std::fs::create_dir_all(&pixel_dir).unwrap();

        let file = File::create(pixel_dir.join("part-000001.parquet")).unwrap();
        ParquetWriter::new(file).finish(&mut pixel_df).unwrap();
    }

    let mut partition_info = String::from("Norder,Npix\n");
    for pixel in &unique {
        partition_info.push_str(&format!("{HATS_ORDER},{pixel}\n"));
    }
    std::fs::write(object.join("partition_info.csv"), partition_info).unwrap();

    let now = chrono::Utc::now().format("%Y-%m-%dT%H:%M:%SZ");
    std::fs::write(
        object.join("properties"),
        format!(
            "# HATS object properties\n\
             obs_collection={name}\n\
             dataproduct_type=object\n\
             hats_col_ra=ra\n\
             hats_col_dec=dec\n\
             hats_frame=equatorial\n\
             hats_nrows={}\n\
             hats_order={HATS_ORDER}\n\
             hats_primary_table_url=https://example.com/\n\
             hats_builder=xmatch-rs tests\n\
             hats_creation_date={now}\n\
             hats_version=1.0\n",
            df.height()
        ),
    )
    .unwrap();

    std::fs::write(
        path.join("collection.properties"),
        format!(
            "# HATS collection properties\n\
             obs_collection={name}\n\
             dataproduct_type=collection\n\
             hats_primary_table_url=https://example.com/\n\
             hats_builder=xmatch-rs tests\n\
             hats_creation_date={now}\n\
             hats_version=1.0\n"
        ),
    )
    .unwrap();

    let schema = make_schema(name, df, primary_key, opts);
    std::fs::write(
        path.join("_schema.yaml"),
        serde_yaml::to_string(&schema).unwrap(),
    )
    .unwrap();

    path
}

/// Parameters for a new test cross-match product.
pub fn new_product(run_id: i64) -> NewProduct {
    NewProduct {
        version: "test".to_string(),
        epoch: XMATCH_EPOCH,
        pixelation_order: XMATCH_ORDER,
        run_id,
    }
}

/// Creates an empty cross-match product in `<root>/<name>`.
pub fn make_xmatch(root: &Path, name: &str) -> XMatch {
    XMatch::create(root.join(name), new_product(XMATCH_RUN_ID)).unwrap()
}

/// Run options without progress bars.
pub fn run_options() -> RunOptions {
    RunOptions {
        show_progress: false,
        ..Default::default()
    }
}

/// Runs a cross-match product without progress bars.
pub fn run(xm: &mut XMatch) {
    xm.run(&run_options()).unwrap();
}

/// Returns `true` if there is any Parquet file under `path`.
pub fn has_parquet(path: &Path) -> bool {
    path.exists()
        && glob::glob(&format!("{}/**/*.parquet", path.display()))
            .unwrap()
            .next()
            .is_some()
}

/// Lists the Parquet files under `path`.
pub fn parquet_files(path: &Path) -> Vec<PathBuf> {
    let mut files: Vec<PathBuf> = glob::glob(&format!("{}/**/*.parquet", path.display()))
        .unwrap()
        .filter_map(|p| p.ok())
        .collect();
    files.sort();
    files
}

/// Reads all the Parquet files in a directory, without hive partitioning.
pub fn read_dataset(path: &Path) -> DataFrame {
    let args = ScanArgsParquet {
        hive_options: HiveOptions::new_disabled(),
        ..Default::default()
    };
    LazyFrame::scan_parquet(to_pl_path(path).unwrap().join("**/*.parquet"), args)
        .unwrap()
        .collect()
        .unwrap()
}

/// Reads a single Parquet file.
pub fn read_parquet(path: &Path) -> DataFrame {
    ParquetReader::new(File::open(path).unwrap())
        .finish()
        .unwrap()
}

/// Writes a data frame to a Parquet file.
pub fn write_parquet(df: &DataFrame, path: &Path) {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).unwrap();
    }
    let mut df = df.clone();
    ParquetWriter::new(File::create(path).unwrap())
        .finish(&mut df)
        .unwrap();
}

/// Reads the `catalog` dataset of a cross-match product.
pub fn read_catalog(xm: &XMatch) -> DataFrame {
    let path = xm.path.join("catalog").join("dataset");
    if !has_parquet(&path) {
        return df!(
            "catalogid" => Vec::<u64>::new(),
            "added_by" => Vec::<String>::new(),
        )
        .unwrap();
    }
    read_dataset(&path)
}

/// Reads the `catalog_to_<name>` dataset of a cross-match product.
pub fn read_catalog_to(xm: &XMatch, name: &str) -> DataFrame {
    let path = xm.path.join(format!("catalog_to_{name}")).join("dataset");
    if !has_parquet(&path) {
        return DataFrame::empty();
    }
    read_dataset(&path)
}

/// Reads the `sdss_id_lineage` dataset of a cross-match product.
pub fn read_lineage(xm: &XMatch) -> DataFrame {
    xm.scan_lineage().unwrap().unwrap().collect().unwrap()
}

/// A small deterministic random number generator (SplitMix64).
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Returns a uniform random number in `[low, high)`.
    pub fn uniform(&mut self, low: f64, high: f64) -> f64 {
        let unit = (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
        low + (high - low) * unit
    }
}

/// Returns random coordinates in a square patch of side `2*size` degrees.
///
/// Points are on a jittered grid, at least ~10 arcsec apart, so that 1 arcsec matches are
/// unambiguous.
pub fn random_patch(n: usize, ra0: f64, dec0: f64, size: f64, seed: u64) -> (Vec<f64>, Vec<f64>) {
    let mut rng = Rng::new(seed);
    let grid = (n as f64).sqrt().ceil() as usize;
    let step = 2.0 * size / grid as f64;

    let jitter_ra: Vec<f64> = (0..n).map(|_| rng.uniform(-0.25, 0.25) * step).collect();
    let jitter_dec: Vec<f64> = (0..n).map(|_| rng.uniform(-0.25, 0.25) * step).collect();

    let mut ra = Vec::with_capacity(n);
    let mut dec = Vec::with_capacity(n);
    for idx in 0..n {
        let (ii, jj) = (idx / grid, idx % grid);
        ra.push(ra0 - size + (jj as f64 + 0.5) * step + jitter_ra[idx]);
        dec.push(dec0 - size + (ii as f64 + 0.5) * step + jitter_dec[idx]);
    }

    (ra, dec)
}

/// Shorthand for [`random_patch`] with `size=1` and `seed=42`.
pub fn patch(n: usize, ra0: f64, dec0: f64) -> (Vec<f64>, Vec<f64>) {
    random_patch(n, ra0, dec0, 1.0, 42)
}

/// Offsets coordinates in Dec by a number of arcsec.
pub fn offset_coords(ra: &[f64], dec: &[f64], arcsec: f64) -> (Vec<f64>, Vec<f64>) {
    (
        ra.to_vec(),
        dec.iter().map(|d| d + arcsec / 3600.0).collect(),
    )
}

/// Returns `B` coordinates for `A` where even rows are 0.3 arcsec away from A (and match
/// in phase 2) and odd rows are 30 arcsec away (and are new targets).
pub fn even_match_odd_far(ra: &[f64], dec: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let (ra_b, mut dec_b) = offset_coords(ra, dec, 0.3);
    let (_, dec_far) = offset_coords(ra, dec, 30.0);
    for ii in (1..dec_b.len()).step_by(2) {
        dec_b[ii] = dec_far[ii];
    }
    (ra_b, dec_b)
}

/// Returns `0..n` as a vector of `i64`.
pub fn arange(start: i64, end: i64) -> Vec<i64> {
    (start..end).collect()
}

/// Returns a data frame with an id column and coordinates.
pub fn coords_df(pk: &str, ids: Vec<i64>, ra: Vec<f64>, dec: Vec<f64>) -> DataFrame {
    DataFrame::new_infer_height(vec![
        Column::new(pk.into(), ids),
        Column::new("ra".into(), ra),
        Column::new("dec".into(), dec),
    ])
    .unwrap()
}

/// Returns a column cast to `i64`.
pub fn i64s(df: &DataFrame, name: &str) -> Vec<i64> {
    df.column(name)
        .unwrap()
        .cast(&DataType::Int64)
        .unwrap()
        .i64()
        .unwrap()
        .into_no_null_iter()
        .collect()
}

/// Returns a column cast to `u64`.
pub fn u64s(df: &DataFrame, name: &str) -> Vec<u64> {
    df.column(name)
        .unwrap()
        .cast(&DataType::UInt64)
        .unwrap()
        .u64()
        .unwrap()
        .into_no_null_iter()
        .collect()
}

/// Returns a column cast to `f64`. Nulls are returned as NaN.
pub fn f64s(df: &DataFrame, name: &str) -> Vec<f64> {
    df.column(name)
        .unwrap()
        .cast(&DataType::Float64)
        .unwrap()
        .f64()
        .unwrap()
        .iter()
        .map(|v| v.unwrap_or(f64::NAN))
        .collect()
}

/// Returns a boolean column.
pub fn bools(df: &DataFrame, name: &str) -> Vec<bool> {
    df.column(name)
        .unwrap()
        .bool()
        .unwrap()
        .iter()
        .map(|v| v.unwrap())
        .collect()
}

/// Returns a string column.
pub fn strs(df: &DataFrame, name: &str) -> Vec<String> {
    df.column(name)
        .unwrap()
        .str()
        .unwrap()
        .iter()
        .map(|v| v.unwrap().to_string())
        .collect()
}

/// Returns the set of values of an integer column.
pub fn i64_set(df: &DataFrame, name: &str) -> BTreeSet<i64> {
    i64s(df, name).into_iter().collect()
}

/// Returns the number of unique values of an integer column.
pub fn n_unique(df: &DataFrame, name: &str) -> usize {
    u64s(df, name).into_iter().collect::<BTreeSet<_>>().len()
}

/// Filters a data frame with an expression.
pub fn filter(df: &DataFrame, expr: Expr) -> DataFrame {
    df.clone().lazy().filter(expr).collect().unwrap()
}

/// Inner-joins two data frames on a column.
pub fn join(left: &DataFrame, right: &DataFrame, on: &str) -> DataFrame {
    left.clone()
        .lazy()
        .join(
            right.clone().lazy(),
            [col(on)],
            [col(on)],
            JoinArgs::new(JoinType::Inner),
        )
        .collect()
        .unwrap()
}

/// Sorts a data frame by a column.
pub fn sort(df: &DataFrame, by: &str) -> DataFrame {
    df.sort([by], SortMultipleOptions::default()).unwrap()
}

/// Returns a range of `i64` as a set.
pub fn range_set(start: i64, end: i64) -> BTreeSet<i64> {
    (start..end).collect()
}

/// Returns the run_ids of the catalogids in a column.
pub fn run_ids(df: &DataFrame) -> BTreeSet<u64> {
    u64s(df, "catalogid")
        .into_iter()
        .map(|cid| cid / RUN_ID_FACTOR)
        .collect()
}

/// Maps the primary key of the best rows of a catalogue to their sdss_id.
pub fn sdss_ids_by_member(xm: &XMatch, name: &str, pk: &str) -> BTreeMap<i64, u64> {
    let df = filter(&read_catalog_to(xm, name), col("best"));
    i64s(&df, pk)
        .into_iter()
        .zip(
            u64s(&df, "catalogid")
                .into_iter()
                .map(|c| c % RUN_ID_FACTOR),
        )
        .collect()
}

/// Asserts that two float vectors are close.
pub fn assert_allclose(actual: &[f64], expected: &[f64], atol: f64, rtol: f64) {
    assert_eq!(actual.len(), expected.len());
    for (ii, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!(
            (a - e).abs() <= atol + rtol * e.abs(),
            "Element {ii}: {a} != {e}"
        );
    }
}

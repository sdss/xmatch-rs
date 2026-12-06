/*
 *  @Author: José Sánchez-Gallego (gallegoj@uw.edu)
 *  @Date: 2026-12-05
 *  @Filename: schema.rs
 *  @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)
 */

//! Read-only access to catalogue schemas.
//!
//! Catalogue schemas are YAML files that describe a catalogue, its columns, and how it is
//! loaded into the database. They are created and validated with `hats-rs`, which stores
//! a copy of the schema as `_schema.yaml` at the root of each HATS collection. This module
//! only parses the fields that the cross-match needs; any other field is ignored.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use serde::Deserialize;

use crate::xmatch::models::{CoordUnit, EpochFormat};

/// Name of the schema file in a HATS collection.
pub const SCHEMA_FILE: &str = "_schema.yaml";

/// A catalogue schema.
#[derive(Debug, Clone, Deserialize)]
pub struct CatalogueSchema {
    pub catalogue_name: String,
    pub short_name: String,
    pub primary_key: String,
    #[serde(default)]
    pub ra_column: Option<String>,
    #[serde(default = "default_unit")]
    pub ra_column_unit: CoordUnit,
    #[serde(default)]
    pub dec_column: Option<String>,
    #[serde(default = "default_unit")]
    pub dec_column_unit: CoordUnit,
    #[serde(default)]
    pub pmra_column: Option<String>,
    #[serde(default)]
    pub pmra_is_cosdec: Option<bool>,
    #[serde(default)]
    pub pmdec_column: Option<String>,
    #[serde(default)]
    pub epoch: Option<f64>,
    #[serde(default)]
    pub epoch_format: Option<EpochFormat>,
    #[serde(default)]
    pub epoch_column: Option<String>,
    #[serde(default)]
    pub parallax_column: Option<String>,
}

fn default_unit() -> CoordUnit {
    CoordUnit::Degrees
}

impl CatalogueSchema {
    /// Reads a schema from a YAML file.
    pub fn read(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let data = std::fs::read_to_string(path)
            .with_context(|| format!("Cannot read schema file {}.", path.display()))?;
        let schema: Self = serde_yaml::from_str(&data)
            .with_context(|| format!("Invalid schema file {}.", path.display()))?;
        Ok(schema)
    }

    /// Reads the schema of a HATS collection, or the schema at `schema_path` if provided.
    pub fn for_collection(hats_path: impl AsRef<Path>, schema_path: Option<&Path>) -> Result<Self> {
        let path: PathBuf = match schema_path {
            Some(path) => path.to_path_buf(),
            None => hats_path.as_ref().join(SCHEMA_FILE),
        };

        if !path.exists() {
            bail!("No schema file found at {}.", path.display());
        }

        Self::read(path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SCHEMA: &str = r#"
catalogue_name: Test catalogue
short_name: test
url: https://example.com
primary_key: id
ra_column: ra
dec_column: dec
pmra_column: pmra
pmdec_column: pmdec
pmra_is_cosdec: true
epoch: 2016.0
source_catalogue:
  data_url: https://example.com
  format: parquet
  columns:
    source_id:
      dtype: Int64
      rename_to: id
    ra:
      dtype: Float64
    dec:
      dtype: Float64
      database_name: decl
    pmra:
      dtype: Float32
    pmdec:
      dtype: Float32
database:
  table_name: test
  schema: catalogdb
  indices:
    - ra
    - [ra, decl]
    - q3c_ang2ipix(ra, decl)
"#;

    #[test]
    fn test_read_schema() {
        let schema: CatalogueSchema = serde_yaml::from_str(SCHEMA).unwrap();

        assert_eq!(schema.short_name, "test");
        assert_eq!(schema.primary_key, "id");
        assert_eq!(schema.ra_column.as_deref(), Some("ra"));
        assert_eq!(schema.ra_column_unit, CoordUnit::Degrees);
        assert_eq!(schema.pmra_is_cosdec, Some(true));
        assert_eq!(schema.epoch, Some(2016.0));
    }
}

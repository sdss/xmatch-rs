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
//! only parses the fields that the cross-match and the database loader need; any other field
//! is ignored.

use std::collections::BTreeMap;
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
    pub source_catalogue: SourceCatalogue,
    #[serde(default)]
    pub extra_columns: BTreeMap<String, ColumnSchema>,
    pub database: DatabaseSchema,
}

/// Information about the source data of the catalogue.
#[derive(Debug, Clone, Deserialize)]
pub struct SourceCatalogue {
    /// Columns in the source data. The order of the mapping is preserved.
    #[serde(default, with = "ordered_columns")]
    pub columns: Vec<(String, ColumnSchema)>,
}

/// A column in the schema.
#[derive(Debug, Clone, Deserialize)]
pub struct ColumnSchema {
    pub dtype: String,
    #[serde(default)]
    pub cast_to: Option<String>,
    #[serde(default)]
    pub rename_to: Option<String>,
    #[serde(default)]
    pub database_name: Option<String>,
}

/// An index definition: a column, a function of columns (e.g., `q3c_ang2ipix(ra, dec)`),
/// or a list of columns for a multi-column index.
#[derive(Debug, Clone, Deserialize, PartialEq)]
#[serde(untagged)]
pub enum IndexSchema {
    Column(String),
    Columns(Vec<String>),
}

/// Database parameters of the catalogue.
#[derive(Debug, Clone, Deserialize)]
pub struct DatabaseSchema {
    pub table_name: String,
    pub schema: String,
    #[serde(default)]
    pub indices: Vec<IndexSchema>,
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

    /// Returns the names of the columns in the HATS collection (after `rename_to`) mapped to
    /// their names in the database (`database_name`, or the same name if not set).
    pub fn database_names(&self) -> BTreeMap<String, String> {
        self.source_catalogue
            .columns
            .iter()
            .map(|(name, column)| (name, column))
            .chain(self.extra_columns.iter())
            .map(|(name, column)| {
                let hats_name = column.rename_to.clone().unwrap_or_else(|| name.clone());
                let db_name = column
                    .database_name
                    .clone()
                    .unwrap_or_else(|| hats_name.clone());
                (hats_name, db_name)
            })
            .collect()
    }

    /// Returns the name of a column in the database.
    pub fn database_name(&self, column: &str) -> String {
        self.database_names()
            .get(column)
            .cloned()
            .unwrap_or_else(|| column.to_string())
    }
}

/// Deserialises a YAML mapping into a vector of key-value pairs, preserving the order.
mod ordered_columns {
    use serde::de::{Deserializer, MapAccess, Visitor};

    use super::ColumnSchema;

    pub fn deserialize<'de, D>(deserializer: D) -> Result<Vec<(String, ColumnSchema)>, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct OrderedVisitor;

        impl<'de> Visitor<'de> for OrderedVisitor {
            type Value = Vec<(String, ColumnSchema)>;

            fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
                formatter.write_str("a mapping of column names to column definitions")
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut columns = Vec::new();
                while let Some((key, value)) = map.next_entry::<String, ColumnSchema>()? {
                    columns.push((key, value));
                }
                Ok(columns)
            }

            fn visit_unit<E>(self) -> Result<Self::Value, E> {
                Ok(Vec::new())
            }
        }

        deserializer.deserialize_any(OrderedVisitor)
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
        assert_eq!(schema.ra_column_unit, CoordUnit::Degrees);
        assert_eq!(schema.epoch, Some(2016.0));
        assert_eq!(schema.source_catalogue.columns[0].0, "source_id");
        assert_eq!(schema.database.indices.len(), 3);
        assert_eq!(
            schema.database.indices[1],
            IndexSchema::Columns(vec!["ra".into(), "decl".into()])
        );

        assert_eq!(schema.database_name("id"), "id");
        assert_eq!(schema.database_name("dec"), "decl");
        assert_eq!(schema.database_name("unknown"), "unknown");
    }
}

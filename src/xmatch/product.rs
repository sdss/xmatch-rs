/*
 *  @Author: José Sánchez-Gallego (gallegoj@uw.edu)
 *  @Date: 2026-12-05
 *  @Filename: product.rs
 *  @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)
 */

//! The cross-match product.
//!
//! A cross-match product is a directory with an `xmatch.yaml` configuration file and the
//! `catalog` and `catalog_to_<catalogue>` datasets. [`XMatch`] creates products, adds
//! catalogues to them, and runs the cross-match phases.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, anyhow, bail};
use polars::prelude::*;

use crate::hats::tools::scan_hats_object;
use crate::schema::{CatalogueSchema, SCHEMA_FILE};
use crate::tools::{IsEmpty, lf_row_count, to_pl_path};
use crate::xmatch::models::{
    CATALOG_SCHEMA, CatalogueModel, CatalogueUpdate, JoinPathModel, JoinPathType, PhaseModel,
    XMatchData, XMatchModel, XMatchOptions,
};
use crate::xmatch::{phase_1, phase_2, phase_3, phase_4, tools as xmatch_tools};

/// Name of the configuration file of a cross-match product.
pub const XMATCH_FILE: &str = "xmatch.yaml";

/// Directory of a cross-match product with the file snapshots of the catalogue updates.
pub const UPDATES_DIR: &str = "updates";

/// Options to update a catalogue with new rows.
#[derive(Debug, Clone, Default)]
pub struct UpdateCatalogueOptions {
    /// Path to the updated HATS collection. Defaults to the current HATS collection of the
    /// catalogue, e.g., if it was updated in place.
    pub hats_path: Option<PathBuf>,
    /// Path to the catalogue schema. Defaults to the schema in the HATS collection.
    pub schema_path: Option<PathBuf>,
}

/// The dataset files with the rows added by a catalogue update.
#[derive(Debug, Clone, Default)]
pub struct UpdateFiles {
    /// Files of the `catalog` dataset.
    pub catalog: Vec<PathBuf>,
    /// Files of the `catalog_to_<catalogue>` dataset.
    pub catalog_to: Vec<PathBuf>,
}

/// Parameters to create a new cross-match product.
#[derive(Debug, Clone)]
pub struct NewProduct {
    /// Plan (version) of the cross-match product.
    pub plan: String,
    /// Epoch of the cross-match coordinates, as Julian year.
    pub epoch: f32,
    /// HEALPix order used to pixelate the sky.
    pub pixelation_order: u8,
    /// Run ID shared by every catalogue in the product (100-1023).
    pub run_id: i64,
}

/// Options to add a catalogue to a cross-match product.
#[derive(Debug, Clone)]
pub struct AddCatalogueOptions {
    /// Name of the catalogue. Defaults to the short name in the catalogue schema.
    pub name: Option<String>,
    /// Path to the catalogue schema. Defaults to the schema in the HATS collection.
    pub schema_path: Option<PathBuf>,
    /// Phases to skip.
    pub skip_phases: Vec<i64>,
    /// Phase 1 join paths.
    pub join_paths: Vec<JoinPathModel>,
    /// Phase 2 query radius, in arcseconds.
    pub query_radius: f64,
    /// Number of workers for each phase. `None` uses the default for each phase.
    pub n_workers: Option<usize>,
}

impl Default for AddCatalogueOptions {
    fn default() -> Self {
        Self {
            name: None,
            schema_path: None,
            skip_phases: Vec::new(),
            join_paths: Vec::new(),
            query_radius: 1.0,
            n_workers: None,
        }
    }
}

/// Options to run the cross-match.
#[derive(Debug, Clone)]
pub struct RunOptions {
    /// Delete existing temporary files before processing each catalogue.
    pub delete_temporary: bool,
    /// Skip the checks for existing entries and temporary files.
    pub skip_checks: bool,
    /// Number of workers for phase 4. Overrides `phase_4.n_workers` in the configuration.
    pub n_workers_phase_4: Option<usize>,
    /// Run phase 4 after all the catalogues are complete.
    pub run_phase_4: bool,
    /// Check the invariants of the product after phase 4.
    pub check_phase_4: bool,
    /// Show progress bars.
    pub show_progress: bool,
}

impl Default for RunOptions {
    fn default() -> Self {
        Self {
            delete_temporary: false,
            skip_checks: false,
            n_workers_phase_4: None,
            run_phase_4: true,
            check_phase_4: true,
            show_progress: true,
        }
    }
}

/// A cross-match product.
#[derive(Debug, Clone)]
pub struct XMatch {
    /// Path to the cross-match product directory.
    pub path: PathBuf,
    /// The cross-match configuration, as read from `xmatch.yaml`.
    pub model: XMatchModel,
}

impl XMatch {
    /// Returns `true` if `path` contains a cross-match product.
    pub fn exists(path: impl AsRef<Path>) -> bool {
        path.as_ref().join(XMATCH_FILE).exists()
    }

    /// Opens an existing cross-match product.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let xmatch_file = path.join(XMATCH_FILE);

        if !xmatch_file.exists() {
            bail!("{} does not contain a cross-match product.", path.display());
        }

        let model = XMatchModel::read(&xmatch_file)
            .with_context(|| format!("Cannot read {}.", xmatch_file.display()))?;

        Ok(Self { path, model })
    }

    /// Creates a new, empty cross-match product. Fails if the product already exists.
    pub fn create(path: impl AsRef<Path>, params: NewProduct) -> Result<Self> {
        let path = path.as_ref().to_path_buf();

        if Self::exists(&path) {
            bail!("{} already contains a cross-match product.", path.display());
        }

        if !xmatch_tools::is_valid_run_id(params.run_id as u64) || params.run_id < 0 {
            bail!(
                "Invalid run_id {}. It must be in the range 100-1023.",
                params.run_id
            );
        }

        let model = XMatchModel {
            plan: params.plan,
            run_id: params.run_id,
            epoch: params.epoch,
            pixelation_order: params.pixelation_order,
            phase_4: None,
            catalogues: Vec::new(),
        };

        std::fs::create_dir_all(&path)?;

        let xmatch = Self { path, model };
        xmatch.write()?;

        Ok(xmatch)
    }

    /// Writes the configuration to `xmatch.yaml`.
    pub fn write(&self) -> Result<()> {
        self.model.write(self.path.join(XMATCH_FILE))
    }

    /// Returns the plan of the product.
    pub fn plan(&self) -> &str {
        &self.model.plan
    }

    /// Returns the names of the catalogues in the product, in processing order.
    pub fn catalogue_names(&self) -> Vec<String> {
        self.model
            .catalogues
            .iter()
            .map(|cat| cat.name.clone())
            .collect()
    }

    /// Returns the model of a catalogue.
    pub fn catalogue(&self, name: &str) -> Result<&CatalogueModel> {
        self.model
            .get_catalogue(name)
            .ok_or_else(|| anyhow!("Catalogue {name:?} not found."))
    }

    fn catalogue_mut(&mut self, name: &str) -> Result<&mut CatalogueModel> {
        self.model
            .catalogues
            .iter_mut()
            .find(|cat| cat.name == name)
            .ok_or_else(|| anyhow!("Catalogue {name:?} not found."))
    }

    /// Adds a catalogue from a HATS collection to the product.
    pub fn add_catalogue(
        &mut self,
        hats_path: impl AsRef<Path>,
        options: AddCatalogueOptions,
    ) -> Result<&CatalogueModel> {
        let hats_path = hats_path.as_ref();

        if let Some(name) = &options.name
            && self.model.get_catalogue(name).is_some()
        {
            bail!("Catalogue {name:?} is already in the cross-match file.");
        }

        for join_path in &options.join_paths {
            validate_join_path(join_path)?;
        }

        let is_first = self.model.catalogues.is_empty();

        let mut phases: Vec<PhaseModel> = Vec::new();
        for phase in [1, 2, 3] {
            if options.skip_phases.contains(&phase) {
                continue;
            }

            // The first catalogue only runs phase 3.
            if is_first && (phase == 1 || phase == 2) {
                continue;
            }

            phases.push(PhaseModel {
                phase,
                complete: false,
                n_matched: None,
                join_paths: if phase == 1 {
                    options.join_paths.clone()
                } else {
                    Vec::new()
                },
                query_radius: if phase == 2 {
                    Some(options.query_radius)
                } else {
                    None
                },
                phase_2_ignore: Vec::new(),
                n_workers: options.n_workers,
                skip: false,
            });
        }

        let cat_model = catalogue_model_from_hats(
            hats_path,
            options.name.as_deref(),
            phases,
            options.schema_path.as_deref(),
        )?;

        if self.model.get_catalogue(&cat_model.name).is_some() {
            bail!(
                "Catalogue {:?} is already in the cross-match file.",
                cat_model.name
            );
        }

        self.model.catalogues.push(cat_model);
        self.write()?;

        Ok(self.model.catalogues.last().unwrap())
    }

    /// Updates the last catalogue of the product with new rows.
    ///
    /// The phases of the catalogue are marked as incomplete so that the next run processes
    /// the rows of the (updated) HATS collection that are not yet in the product. The
    /// configuration of the phases is kept. Rows are identified by their primary key, so rows
    /// whose primary key is already in the product are not processed again, even if they
    /// changed, and rows removed from the HATS collection are not removed from the product.
    ///
    /// Only the last catalogue can be updated, since the catalogues processed after it would
    /// not be cross-matched against the new rows. The catalogue must be complete and the
    /// product must not have provisional catalogids (phase 4 must have run). The catalogue
    /// parameters in the schema of the updated HATS collection (primary key, coordinates,
    /// proper motions, epoch) must not change.
    ///
    /// Before the configuration is updated, the list of files in the `catalog` and
    /// `catalog_to_<catalogue>` datasets is written to the `updates` directory, so that the
    /// rows added by the update can be found with [`XMatch::update_files`].
    pub fn update_catalogue(
        &mut self,
        name: &str,
        options: UpdateCatalogueOptions,
    ) -> Result<&CatalogueUpdate> {
        let cat = self.catalogue(name)?.clone();

        let last = self.model.catalogues.last().unwrap();
        if last.name != name {
            bail!(
                "Only the last catalogue in the product ({:?}) can be updated. Catalogues \
                 processed after {name:?} would not be cross-matched against its new rows.",
                last.name
            );
        }

        if !cat.complete {
            bail!("Catalogue {name:?} is not complete. Run the cross-match before updating it.");
        }

        if self.has_pending_targets()? {
            bail!(
                "The product has provisional catalogids. Run phase 4 before updating a \
                 catalogue."
            );
        }

        let tmp_path = self.temporary_path(name);
        if is_non_empty_dir(&tmp_path) {
            bail!(
                "Temporary path {} exists and is not empty. Remove it before updating the \
                 catalogue.",
                tmp_path.display()
            );
        }

        let hats_path = options
            .hats_path
            .clone()
            .unwrap_or_else(|| cat.hats_path.clone());

        let updated = catalogue_model_from_hats(
            &hats_path,
            Some(name),
            cat.phases.clone(),
            options.schema_path.as_deref(),
        )?;
        check_same_parameters(&cat, &updated)?;

        let number = cat.updates.len() as u32 + 1;
        let files_snapshot = PathBuf::from(UPDATES_DIR).join(format!("{name}_{number}.txt"));
        self.write_files_snapshot(name, &files_snapshot)?;

        let cat = self.catalogue_mut(name)?;
        cat.updates.push(CatalogueUpdate {
            update: number,
            updated_on: chrono::Utc::now().format("%Y-%m-%d %H:%M:%S").to_string(),
            xmatch_rs_version: env!("CARGO_PKG_VERSION").to_string(),
            previous_hats_path: cat.hats_path.clone(),
            files_snapshot,
            added: false,
        });
        cat.hats_path = updated.hats_path;
        cat.complete = false;
        for phase in cat.phases.iter_mut().filter(|phase| !phase.skip) {
            phase.complete = false;
        }

        self.write()?;

        Ok(self.catalogue(name)?.updates.last().unwrap())
    }

    /// Returns the files of the `catalog` and `catalog_to_<catalogue>` datasets with the rows
    /// added by an update of a catalogue.
    ///
    /// These are the files that are not in the snapshot taken before the update and, if the
    /// catalogue was updated again later, that are in the snapshot of the next update. The
    /// catalogue must be the last catalogue of the product.
    pub fn update_files(&self, name: &str, update: u32) -> Result<UpdateFiles> {
        let cat = self.catalogue(name)?;

        let last = self.model.catalogues.last().unwrap();
        if last.name != name {
            bail!(
                "Catalogue {name:?} is not the last catalogue in the product. The rows added \
                 by its updates cannot be separated from those of later catalogues."
            );
        }

        let Some(index) = cat.updates.iter().position(|upd| upd.update == update) else {
            bail!("Catalogue {name:?} does not have an update {update}.");
        };

        let before = self.read_files_snapshot(&cat.updates[index].files_snapshot)?;
        let after = match cat.updates.get(index + 1) {
            Some(next) => self.read_files_snapshot(&next.files_snapshot)?,
            None => self.list_update_dataset_files(name)?,
        };

        let catalog_prefix = Path::new("catalog");
        let catalog_to_prefix = PathBuf::from(format!("catalog_to_{name}"));

        let mut files = UpdateFiles::default();
        for file in after.difference(&before) {
            if file.starts_with(catalog_prefix) {
                files.catalog.push(self.path.join(file));
            } else if file.starts_with(&catalog_to_prefix) {
                files.catalog_to.push(self.path.join(file));
            }
        }

        Ok(files)
    }

    /// Lists the files of the `catalog` and `catalog_to_<name>` datasets, relative to the
    /// product.
    fn list_update_dataset_files(&self, name: &str) -> Result<BTreeSet<PathBuf>> {
        let mut files = BTreeSet::new();

        for dataset in [
            PathBuf::from("catalog").join("dataset"),
            PathBuf::from(format!("catalog_to_{name}")).join("dataset"),
        ] {
            let path = self.path.join(&dataset);
            if !path.exists() {
                continue;
            }

            let pattern = format!(
                "{}/**/*.parquet",
                glob::Pattern::escape(&path.to_string_lossy())
            );
            for file in glob::glob(&pattern)? {
                let file = file?;
                let relative = file.strip_prefix(&path).with_context(|| {
                    format!("File {} is not in {}.", file.display(), path.display())
                })?;
                files.insert(dataset.join(relative));
            }
        }

        Ok(files)
    }

    /// Writes the list of files of the `catalog` and `catalog_to_<name>` datasets.
    fn write_files_snapshot(&self, name: &str, snapshot: &Path) -> Result<()> {
        let files = self.list_update_dataset_files(name)?;

        // An existing file is not in use: it is from an update that was not recorded in the
        // configuration or that was cleared when the data of the catalogue was deleted.
        let path = self.path.join(snapshot);
        std::fs::create_dir_all(path.parent().unwrap())?;

        let mut content = String::new();
        for file in files {
            let Some(file) = file.to_str() else {
                bail!("Invalid file name {}.", file.display());
            };
            content.push_str(file);
            content.push('\n');
        }

        std::fs::write(&path, content)?;

        Ok(())
    }

    /// Reads a list of files written by [`XMatch::write_files_snapshot`].
    fn read_files_snapshot(&self, snapshot: &Path) -> Result<BTreeSet<PathBuf>> {
        let path = self.path.join(snapshot);
        let content = std::fs::read_to_string(&path)
            .with_context(|| format!("Cannot read the file snapshot {}.", path.display()))?;

        Ok(content
            .lines()
            .filter(|line| !line.is_empty())
            .map(PathBuf::from)
            .collect())
    }

    /// Records the addition of a catalogue to a finished product as its first update, so that
    /// its rows can be loaded into a database that already has the product.
    ///
    /// A product is finished if all its other catalogues are complete and it does not have
    /// provisional catalogids. Does nothing if it is not, or if any phase of the catalogue has
    /// already run. The rows can only be separated for the last catalogue, so a warning is
    /// logged if there are others after it.
    fn record_addition(&mut self, name: &str) -> Result<()> {
        let cat = self.catalogue(name)?;
        if !cat.updates.is_empty() || cat.phases.iter().any(|phase| phase.complete) {
            return Ok(());
        }

        let position = self.model.get_priority(name).unwrap() as usize;
        let previous = &self.model.catalogues[..position];
        if previous.is_empty()
            || !previous.iter().all(|cat| cat.complete)
            || self.has_pending_targets()?
        {
            return Ok(());
        }

        if position + 1 != self.model.catalogues.len() {
            log::warn!(
                "Catalogue {name:?} is not the last catalogue in the product. Its rows cannot \
                 be loaded separately into a database that already has this cross-match. To do \
                 that, add and run the catalogues one at a time."
            );
            return Ok(());
        }

        let files_snapshot = PathBuf::from(UPDATES_DIR).join(format!("{name}_1.txt"));
        self.write_files_snapshot(name, &files_snapshot)?;

        let cat = self.catalogue_mut(name)?;
        cat.updates.push(CatalogueUpdate {
            update: 1,
            updated_on: chrono::Utc::now().format("%Y-%m-%d %H:%M:%S").to_string(),
            xmatch_rs_version: env!("CARGO_PKG_VERSION").to_string(),
            previous_hats_path: cat.hats_path.clone(),
            files_snapshot,
            added: true,
        });
        self.write()?;

        log::info!(
            "Recorded the addition of catalogue {name:?} as update 1. If the cross-match is \
             already in the database, load the new rows with 'database load-xmatch --update 1'."
        );

        Ok(())
    }

    /// Runs the cross-match for all the incomplete catalogues in the product.
    ///
    /// If a catalogue was added to a finished product, its addition is recorded as update 1
    /// of the catalogue, so that its rows can be found with [`XMatch::update_files`].
    ///
    /// After the last catalogue, phase 4 replaces the provisional catalogids created in
    /// phase 3 with stable ones, unless `options.run_phase_4` is `false`. The invariants of the
    /// product are then checked, unless `options.check_phase_4` is `false`.
    pub fn run(&mut self, options: &RunOptions) -> Result<()> {
        for name in self.catalogue_names() {
            if self.catalogue(&name)?.complete {
                log::debug!("Skipping complete catalogue {name:?}.");
                continue;
            }

            crate::logging::set_prefix(None);
            log::info!("Processing catalogue {name:?}.");

            let result = self.process_catalogue(&name, options);
            crate::logging::set_prefix(None);
            result?;
        }

        if !self.model.catalogues.iter().all(|cat| cat.complete) {
            log::warn!("Not all catalogues are complete. Skipping phase 4.");
            return Ok(());
        }

        if !self.has_pending_targets()? {
            return Ok(());
        }

        if !options.run_phase_4 {
            log::warn!(
                "Skipping phase 4. The product has provisional catalogids; run phase 4 \
                 before using or loading it."
            );
            return Ok(());
        }

        self.run_phase_4(options.n_workers_phase_4, options.check_phase_4)
    }

    /// Returns `true` if the product has provisional catalogids.
    pub fn has_pending_targets(&self) -> Result<bool> {
        phase_4::has_pending_targets(self.path.clone())
    }

    /// Runs phase 4: replaces the provisional catalogids with stable ones.
    ///
    /// Phase 4 can be rerun to resume after a failure. If `check` is `true`, the invariants
    /// of the product are checked after phase 4.
    pub fn run_phase_4(&self, n_workers: Option<usize>, check: bool) -> Result<()> {
        log::info!("Running phase 4.");

        let t0 = Instant::now();
        let spinner = crate::progress::spinner("Running phase 4");

        let result = phase_4::run_phase_4(self.path.clone(), self.model.clone(), n_workers, check);
        spinner.finish_and_clear();
        result.map_err(with_log_file)?;

        log::info!(
            "Phase 4 completed in {:.2} seconds.",
            t0.elapsed().as_secs_f64()
        );

        Ok(())
    }

    /// Builds the links to previous sdss_ids from the `phase_4` configuration.
    ///
    /// Returns `false` if the configuration does not define a source of links.
    pub fn build_links(&self, overwrite: bool, n_workers: Option<usize>) -> Result<bool> {
        let spinner = crate::progress::spinner("Building links to previous sdss_ids");
        let result = phase_4::links::build_links(&self.path, &self.model, overwrite, n_workers);
        spinner.finish_and_clear();
        result
    }

    /// Checks the invariants of a product after phase 4. Fails if an invariant does not hold.
    pub fn check_phase_4(&self, n_workers: Option<usize>) -> Result<()> {
        log::info!("Checking the phase 4 invariants.");

        let t0 = Instant::now();
        let spinner = crate::progress::spinner("Checking the phase 4 invariants");
        let result =
            phase_4::invariants::check_invariants(self.path.clone(), &self.model, n_workers);
        spinner.finish_and_clear();
        result?;

        log::info!(
            "Phase 4 invariants checked in {:.2} seconds.",
            t0.elapsed().as_secs_f64()
        );

        Ok(())
    }

    /// Returns the temporary path for a catalogue.
    pub fn temporary_path(&self, name: &str) -> PathBuf {
        self.path
            .join("tmp")
            .join(format!("{}_{}", name, self.model.plan))
    }

    /// Returns a lazy frame with the `catalog` dataset.
    pub fn scan_catalog(&self) -> Result<LazyFrame> {
        let dataset = self.path.join("catalog").join("dataset");
        if !has_parquet_files(&dataset) {
            return Ok(DataFrame::empty_with_schema(&CATALOG_SCHEMA).lazy());
        }

        scan_dataset(&dataset, Some(CATALOG_SCHEMA.clone()))
    }

    /// Returns a lazy frame with the `catalog_to_<name>` dataset, or `None` if it is empty.
    pub fn scan_catalog_to(&self, name: &str) -> Result<Option<LazyFrame>> {
        let dataset = self.path.join(format!("catalog_to_{name}")).join("dataset");
        if !has_parquet_files(&dataset) {
            return Ok(None);
        }

        Ok(Some(scan_dataset(&dataset, None)?))
    }

    /// Returns a lazy frame with the `sdss_id_lineage` dataset, or `None` if it is empty.
    pub fn scan_lineage(&self) -> Result<Option<LazyFrame>> {
        let dataset = self.path.join("sdss_id_lineage").join("dataset");
        if !has_parquet_files(&dataset) {
            return Ok(None);
        }

        Ok(Some(scan_dataset(&dataset, None)?))
    }

    /// Deletes the data added by a catalogue.
    ///
    /// If `phase` is `None`, deletes the data from all phases and, if `delete_from_schema`
    /// is `true`, removes the catalogue from the configuration (otherwise its phases are
    /// marked as incomplete). Deleting the `catalog` entries of a catalogue (`phase=None` or
    /// `phase=3`) fails if a later catalogue has been processed, unless `force` is `true`.
    pub fn delete_catalogue_data(
        &mut self,
        name: &str,
        phase: Option<i64>,
        delete_from_schema: bool,
        force: bool,
    ) -> Result<()> {
        if phase.is_none() || phase == Some(3) {
            let dependent = self.dependent_catalogues(name)?;
            if !dependent.is_empty() && !force {
                bail!(
                    "Cannot delete the catalog entries for {name:?} because catalogues \
                     {dependent:?} were processed after it and may be associated with its \
                     catalogids. Delete those catalogues first or use force."
                );
            }
        } else {
            self.catalogue(name)?;
        }

        xmatch_tools::delete_catalogue_from_dataset(
            self.path.clone(),
            name,
            &self.model.plan,
            phase.map(|phase| phase as usize),
        )?;

        match phase {
            None if delete_from_schema => {
                self.model.catalogues.retain(|cat| cat.name != name);
            }
            None => {
                let cat = self.catalogue_mut(name)?;
                for phase in cat.phases.iter_mut() {
                    phase.complete = false;
                }
                cat.complete = false;
                // All the data of the catalogue is gone, so it is no longer an update.
                cat.updates.clear();
            }
            Some(phase_number) => {
                let cat = self.catalogue_mut(name)?;
                if let Some(phase) = cat.get_phase_mut(phase_number) {
                    phase.complete = false;
                }
                cat.complete = false;
            }
        }

        self.write()
    }

    /// Returns the catalogues processed after a catalogue.
    ///
    /// These catalogues may have `catalog_to` entries pointing to catalogids added by
    /// `name`.
    pub fn dependent_catalogues(&self, name: &str) -> Result<Vec<String>> {
        let position = self
            .model
            .catalogues
            .iter()
            .position(|cat| cat.name == name)
            .ok_or_else(|| anyhow!("Catalogue {name:?} not found."))?;

        Ok(self.model.catalogues[position + 1..]
            .iter()
            .filter(|cat| cat.complete || cat.phases.iter().any(|phase| phase.complete))
            .map(|cat| cat.name.clone())
            .collect())
    }

    /// Returns a data frame with the number of rows, entries, and matches for each complete
    /// catalogue and phase.
    pub fn describe(&self) -> Result<DataFrame> {
        let mut catalogues: Vec<String> = Vec::new();
        let mut n_rows: Vec<Option<u64>> = Vec::new();
        let mut entries: [Vec<Option<u64>>; 3] = Default::default();
        let mut matched: [Vec<Option<u64>>; 3] = Default::default();

        for cat in self.model.catalogues.iter().filter(|cat| cat.complete) {
            catalogues.push(cat.name.clone());

            let cat_lf = scan_hats_object(&cat.hats_path)?;
            n_rows.push(Some(lf_row_count(&cat_lf)? as u64));

            let catalog_to = self.scan_catalog_to(&cat.name)?;

            for phase_number in 1..=3_i64 {
                let idx = (phase_number - 1) as usize;
                let phase = cat.get_phase(phase_number).filter(|phase| !phase.skip);

                let (Some(_), Some(lf)) = (phase, &catalog_to) else {
                    entries[idx].push(None);
                    matched[idx].push(None);
                    continue;
                };

                let in_phase = lf
                    .clone()
                    .filter(col("added_by_phase").eq(lit(phase_number as u8)));

                entries[idx].push(Some(lf_row_count(&in_phase)? as u64));

                let n_matched = in_phase
                    .filter(col("best"))
                    .select([col(cat.primary_key.as_str())
                        .n_unique()
                        .cast(DataType::UInt64)])
                    .collect()?
                    .column(&cat.primary_key)?
                    .u64()?
                    .get(0);
                matched[idx].push(n_matched);
            }
        }

        let sum = |values: &[Vec<Option<u64>>; 3]| -> Vec<u64> {
            (0..catalogues.len())
                .map(|ii| values.iter().map(|v| v[ii].unwrap_or(0)).sum())
                .collect()
        };
        let total_entries = sum(&entries);
        let total_matched = sum(&matched);

        let [e1, e2, e3] = entries;
        let [m1, m2, m3] = matched;

        let df = df!(
            "catalogue" => catalogues,
            "n_rows" => n_rows,
            "phase_1_entries" => e1,
            "phase_1_matched" => m1,
            "phase_2_entries" => e2,
            "phase_2_matched" => m2,
            "phase_3_entries" => e3,
            "phase_3_matched" => m3,
            "total_entries" => total_entries,
            "total_matched" => total_matched,
        )?;

        Ok(df)
    }

    /// Processes a catalogue and updates the configuration.
    fn process_catalogue(&mut self, name: &str, options: &RunOptions) -> Result<()> {
        crate::logging::set_prefix(Some(name));

        let cat = self.catalogue(name)?.clone();

        // If all phases are complete, the catalogue can be marked as cross-matched.
        if cat.phases.iter().all(|phase| phase.complete) {
            log::debug!(
                "All phases for catalogue {name:?} are complete. Marking catalogue as \
                 cross-matched."
            );
            self.catalogue_mut(name)?.complete = true;
            return self.write();
        }

        if !cat.hats_path.exists() {
            bail!("HATS path {} does not exist.", cat.hats_path.display());
        }

        if !options.skip_checks {
            self.check_existing_entries(&cat)?;

            let tmp_path = self.temporary_path(name);
            if is_non_empty_dir(&tmp_path) {
                if options.delete_temporary {
                    log::warn!(
                        "Temporary path {} not empty. Deleting it.",
                        tmp_path.display()
                    );
                    std::fs::remove_dir_all(&tmp_path)?;
                } else {
                    bail!(
                        "Temporary path {} exists and is not empty. Use --delete-temporary \
                         to delete it before processing the catalogue.",
                        tmp_path.display()
                    );
                }
            }
        }

        self.record_addition(name)?;

        std::fs::create_dir_all(self.temporary_path(name))?;

        let t0 = Instant::now();

        for phase in &cat.phases {
            if phase.complete {
                log::info!("Skipping complete phase {}.", phase.phase);
                continue;
            }

            if phase.skip {
                log::info!("Skipping phase {}.", phase.phase);
                continue;
            }

            let t_phase = Instant::now();

            let xmatch_data = XMatchData {
                path: self.path.clone(),
                model: self.model.clone(),
                catalogue_name: name.to_string(),
                options: XMatchOptions {
                    move_files: true,
                    show_progress: options.show_progress,
                },
            };

            let result = match phase.phase {
                1 => phase_1::run_phase_1(xmatch_data),
                2 => phase_2::run_phase_2(xmatch_data),
                3 => phase_3::run_phase_3(xmatch_data),
                other => Err(anyhow!("Invalid phase {other}.")),
            };
            result.map_err(with_log_file)?;

            log::info!(
                "Phase {} completed in {:.2} seconds.",
                phase.phase,
                t_phase.elapsed().as_secs_f64()
            );

            if let Some(phase_model) = self.catalogue_mut(name)?.get_phase_mut(phase.phase) {
                phase_model.complete = true;
            }
            self.write()?;
        }

        log::info!(
            "Catalogue {name:?} processed in {:.2} seconds.",
            t0.elapsed().as_secs_f64()
        );

        let cat = self.catalogue_mut(name)?;
        if cat.phases.iter().all(|phase| phase.complete) {
            log::info!("All phases are complete. Marking catalogue complete.");
            cat.complete = true;
            self.write()?;
        }

        Ok(())
    }

    /// Checks that the `catalog` and `catalog_to` datasets do not have entries for a
    /// catalogue that has not been processed.
    fn check_existing_entries(&self, cat: &CatalogueModel) -> Result<()> {
        // An updated catalogue already has entries from before the update. Its phases only
        // process the rows that are not yet in the product.
        if cat.updates.iter().any(|update| !update.added) {
            log::debug!(
                "Catalogue {:?} has been updated. Not checking for existing entries.",
                cat.name
            );
            return Ok(());
        }

        let plan = self.model.plan.as_str();

        let catalog = self.scan_catalog()?.filter(
            col("added_by")
                .eq(lit(cat.name.as_str()))
                .and(col("plan").eq(lit(plan))),
        );
        if !catalog.is_empty() {
            bail!(
                "Catalogue {:?} already has entries in the catalog dataset. Remove them \
                 before processing this catalogue.",
                cat.name
            );
        }

        if let Some(catalog_to) = self.scan_catalog_to(&cat.name)? {
            let catalog_to = catalog_to.filter(col("plan").eq(lit(plan)));
            if !catalog_to.is_empty() {
                if !cat.phases.iter().any(|phase| phase.complete) {
                    bail!(
                        "Catalogue {:?} already has entries in the catalog_to_{} dataset, \
                         but no phases are marked as complete. Remove the entries in the \
                         catalog_to dataset before processing this catalogue.",
                        cat.name,
                        cat.name
                    );
                }

                log::warn!(
                    "Catalogue {:?} already has entries in the catalog_to_{} dataset. If \
                     this is not expected, remove them before processing this catalogue.",
                    cat.name,
                    cat.name
                );
            }
        }

        Ok(())
    }
}

/// Creates a catalogue model from a HATS collection.
///
/// The catalogue parameters (primary key, coordinate columns, proper motions, epoch) are
/// read from the catalogue schema, which defaults to the `_schema.yaml` file in the
/// collection.
pub fn catalogue_model_from_hats(
    hats_path: &Path,
    name: Option<&str>,
    phases: Vec<PhaseModel>,
    schema_path: Option<&Path>,
) -> Result<CatalogueModel> {
    validate_hats_collection(hats_path, schema_path.is_some())
        .with_context(|| format!("Invalid HATS collection {}.", hats_path.display()))?;

    let schema = CatalogueSchema::for_collection(hats_path, schema_path)?;

    let (Some(ra_column), Some(dec_column)) = (schema.ra_column, schema.dec_column) else {
        bail!("RA and Dec columns must be specified in the catalogue schema.");
    };

    let hats_path = std::fs::canonicalize(hats_path)?;

    let model = CatalogueModel {
        name: name.map(String::from).unwrap_or(schema.short_name),
        plan: None,
        run_id: None,
        complete: false,
        hats_path,
        xmatch_rs_version: env!("CARGO_PKG_VERSION").to_string(),
        added_on: chrono::Utc::now().format("%Y-%m-%d %H:%M:%S").to_string(),
        primary_key: schema.primary_key,
        ra_column,
        ra_column_unit: schema.ra_column_unit,
        dec_column,
        dec_column_unit: schema.dec_column_unit,
        pmra_column: schema.pmra_column,
        pmra_is_cosdec: schema.pmra_is_cosdec,
        pmdec_column: schema.pmdec_column,
        epoch: schema.epoch,
        epoch_format: schema.epoch_format,
        epoch_column: schema.epoch_column,
        parallax_column: schema.parallax_column,
        phases,
        updates: Vec::new(),
    };

    for phase in &model.phases {
        phase.validate()?;
    }

    Ok(model)
}

/// Checks that an updated catalogue has the same parameters as the original catalogue.
fn check_same_parameters(original: &CatalogueModel, updated: &CatalogueModel) -> Result<()> {
    let mut changed: Vec<&str> = Vec::new();

    macro_rules! compare {
        ($($field:ident),*) => {
            $(
                if original.$field != updated.$field {
                    changed.push(stringify!($field));
                }
            )*
        };
    }

    compare!(
        primary_key,
        ra_column,
        ra_column_unit,
        dec_column,
        dec_column_unit,
        pmra_column,
        pmra_is_cosdec,
        pmdec_column,
        epoch,
        epoch_format,
        epoch_column,
        parallax_column
    );

    if !changed.is_empty() {
        bail!(
            "The schema of the updated catalogue {:?} changes {changed:?}. An update can only \
             add rows to the catalogue.",
            original.name
        );
    }

    Ok(())
}

/// Checks that a path is a valid HATS collection.
pub fn validate_hats_collection(path: &Path, skip_schema_check: bool) -> Result<()> {
    if !path.is_dir() {
        bail!("{} is not a directory.", path.display());
    }

    if !path.join("object").exists() {
        bail!("The HATS collection must contain an 'object' product.");
    }

    if !path.join("collection.properties").exists() {
        bail!("Missing 'collection.properties' file.");
    }

    if !skip_schema_check && !path.join(SCHEMA_FILE).exists() {
        bail!("Missing '{SCHEMA_FILE}' file.");
    }

    Ok(())
}

/// Validates a join path, including that the join table exists.
fn validate_join_path(join_path: &JoinPathModel) -> Result<()> {
    join_path.validate()?;

    if join_path.join_type == JoinPathType::JoinTable
        && let Some(path) = &join_path.join_table_path
        && !path.exists()
    {
        bail!("join_table_path does not exist: {}", path.display());
    }

    Ok(())
}

/// Adds the path to the log file to an error message, if there is a log file.
fn with_log_file(err: anyhow::Error) -> anyhow::Error {
    match crate::logging::log_file() {
        Some(path) => err.context(format!("See log file {} for more details.", path.display())),
        None => err,
    }
}

fn has_parquet_files(path: &Path) -> bool {
    path.exists()
        && glob::glob(&format!("{}/**/*.parquet", path.display()))
            .map(|mut paths| paths.next().is_some())
            .unwrap_or(false)
}

fn is_non_empty_dir(path: &Path) -> bool {
    path.is_dir()
        && std::fs::read_dir(path)
            .map(|mut entries| entries.next().is_some())
            .unwrap_or(false)
}

fn scan_dataset(path: &Path, schema: Option<Schema>) -> Result<LazyFrame> {
    let args = ScanArgsParquet {
        schema: schema.map(Arc::new),
        hive_options: HiveOptions::new_disabled(),
        ..Default::default()
    };

    Ok(LazyFrame::scan_parquet(
        to_pl_path(path)?.join("**/*.parquet"),
        args,
    )?)
}

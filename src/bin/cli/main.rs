/*
 *  @Author: José Sánchez-Gallego (gallegoj@uw.edu)
 *  @Date: 2026-12-05
 *  @Filename: main.rs
 *  @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)
 */

use std::num::NonZeroUsize;
use std::path::PathBuf;

use clap::{Parser, Subcommand, ValueEnum};
use clap_cargo::style::CLAP_STYLING;

mod database;
mod tools;
mod xmatch;

/// Cross-match astronomical catalogues and load them into the database.
#[derive(Parser, Debug)]
#[command(version, about, long_about = None, disable_help_subcommand = true)]
#[command(styles = CLAP_STYLING)]
pub struct Args {
    #[command(subcommand)]
    pub command: Commands,
}

/// Console logging levels.
#[derive(ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
pub enum LogLevel {
    Trace,
    Debug,
    Info,
    Warning,
    Error,
}

impl LogLevel {
    fn to_level_filter(self) -> log::LevelFilter {
        match self {
            LogLevel::Trace => log::LevelFilter::Trace,
            LogLevel::Debug => log::LevelFilter::Debug,
            LogLevel::Info => log::LevelFilter::Info,
            LogLevel::Warning => log::LevelFilter::Warn,
            LogLevel::Error => log::LevelFilter::Error,
        }
    }
}

#[derive(Subcommand, Debug)]
pub enum Commands {
    /// Adds a catalogue to a cross-match product.
    ///
    /// If the cross-match product does not exist, it is created and --plan, --epoch,
    /// --pixelation-order, and --run-id must be provided.
    Add {
        /// Path to the cross-match product directory. Created if it does not exist.
        #[arg(value_name = "XMATCH_PATH")]
        xmatch_path: PathBuf,

        /// Path to the HATS collection of the catalogue to add.
        #[arg(value_name = "HATS_PATH")]
        hats_path: PathBuf,

        /// Name of the catalogue. Defaults to the short name in the catalogue schema.
        #[arg(long, help_heading = "Catalogue options")]
        name: Option<String>,

        /// Path to the catalogue schema. Defaults to the schema in the HATS collection.
        #[arg(long, value_name = "SCHEMA_FILE", help_heading = "Catalogue options")]
        schema: Option<PathBuf>,

        /// Phase to skip. Can be passed multiple times.
        #[arg(
            long = "skip-phase",
            value_name = "PHASE",
            value_parser = clap::value_parser!(i64).range(1..=3),
            help_heading = "Catalogue options"
        )]
        skip_phases: Vec<i64>,

        /// YAML or JSON file with a list of phase 1 join paths.
        #[arg(long, value_name = "FILE", help_heading = "Catalogue options")]
        join_paths: Option<PathBuf>,

        /// Phase 2 query radius, in arcseconds.
        #[arg(long, default_value_t = 1.0, help_heading = "Catalogue options")]
        query_radius: f64,

        /// Number of workers to use for each phase.
        #[arg(long, short = 'w', help_heading = "Catalogue options")]
        n_workers: Option<NonZeroUsize>,

        /// Plan (version) of the cross-match product.
        #[arg(
            long = "plan",
            value_name = "PLAN",
            help_heading = "Options to create a new cross-match product"
        )]
        plan: Option<String>,

        /// Epoch of the cross-match coordinates, as Julian year.
        #[arg(long, help_heading = "Options to create a new cross-match product")]
        epoch: Option<f32>,

        /// HEALPix order used to pixelate the sky.
        #[arg(
            long,
            value_parser = clap::value_parser!(u8).range(0..=29),
            help_heading = "Options to create a new cross-match product"
        )]
        pixelation_order: Option<u8>,

        /// Run ID shared by every catalogue in the product (100-1023). If provided for an
        /// existing product, it must match the product run ID.
        #[arg(long, help_heading = "Options to create a new cross-match product")]
        run_id: Option<i64>,
    },

    /// Updates the last catalogue of a product with new rows.
    ///
    /// Marks the phases of the catalogue as incomplete, keeping their configuration, so that
    /// 'xmatch-rs run' cross-matches the rows of the updated HATS collection that are not yet
    /// in the product and then runs phase 4 on the new targets. Rows are identified by their
    /// primary key: rows that changed or were removed are not updated. Only the last catalogue
    /// in the product can be updated, and phase 4 must have run.
    Update {
        /// Path to the cross-match product directory.
        #[arg(value_name = "XMATCH_PATH")]
        xmatch_path: PathBuf,

        /// Name of the catalogue to update. Must be the last catalogue in the product.
        #[arg(value_name = "CATALOGUE")]
        catalogue: String,

        /// Path to the updated HATS collection. Defaults to the current HATS collection of
        /// the catalogue (e.g., if it was updated in place).
        #[arg(long, value_name = "HATS_PATH")]
        hats_path: Option<PathBuf>,

        /// Path to the catalogue schema. Defaults to the schema in the HATS collection.
        #[arg(long, value_name = "SCHEMA_FILE")]
        schema: Option<PathBuf>,
    },

    /// Runs the cross-match for all the incomplete catalogues in a product.
    Run {
        /// Path to the cross-match product directory.
        #[arg(value_name = "XMATCH_PATH")]
        xmatch_path: PathBuf,

        /// Delete existing temporary files before processing each catalogue.
        #[arg(long)]
        delete_temporary: bool,

        /// Skip the checks for existing entries and temporary files.
        #[arg(long)]
        skip_checks: bool,

        /// Number of workers for phase 4. Overrides phase_4.n_workers in xmatch.yaml. If
        /// neither is set, defaults to the number of CPUs. The workers for phases 1-3 are set
        /// per catalogue in xmatch.yaml.
        #[arg(long, short = 'w')]
        n_workers: Option<NonZeroUsize>,

        /// Do not run phase 4 after the catalogues. The product keeps its provisional
        /// catalogids until 'xmatch-rs run-phase-4' is run.
        #[arg(long)]
        skip_phase_4: bool,

        /// Do not check the invariants of the product after phase 4.
        #[arg(long)]
        no_check_invariants: bool,

        #[command(flatten)]
        logging: LoggingArgs,
    },

    /// Runs phase 4 (stable catalogids) alone.
    ///
    /// Replaces the provisional catalogids with stable ones. Use it to resume after a failure
    /// in phase 4.
    #[command(name = "run-phase-4")]
    RunPhase4 {
        /// Path to the cross-match product directory.
        #[arg(value_name = "XMATCH_PATH")]
        xmatch_path: PathBuf,

        /// Number of workers. Overrides phase_4.n_workers in xmatch.yaml. If neither is set,
        /// defaults to the number of CPUs.
        #[arg(long, short = 'w')]
        n_workers: Option<NonZeroUsize>,

        /// Do not check the invariants of the product after phase 4.
        #[arg(long)]
        no_check: bool,

        #[command(flatten)]
        logging: LoggingArgs,
    },

    /// Checks the invariants of a product after phase 4.
    ///
    /// Checks that the catalogids are unique and stable, that every catalog_to catalogid is
    /// in catalog, that minted sdss_ids are valid, and that every previous sdss_id is carried
    /// or retired exactly once. Exits with an error if an invariant fails.
    #[command(name = "check-phase-4")]
    CheckPhase4 {
        /// Path to the cross-match product directory.
        #[arg(value_name = "XMATCH_PATH")]
        xmatch_path: PathBuf,

        /// Number of workers. Overrides phase_4.n_workers in xmatch.yaml. If neither is set,
        /// defaults to the number of CPUs.
        #[arg(long, short = 'w')]
        n_workers: Option<NonZeroUsize>,

        /// Suppress console logging output.
        #[arg(long, short = 'q')]
        quiet: bool,
    },

    /// Builds the links to previous sdss_ids.
    ///
    /// Links are built from the phase_4 configuration in xmatch.yaml: from the Parquet copy
    /// of sdss_id_to_catalog (bootstrap) or from a previous product, plus the explicit
    /// sdss_ids in phase_4.explicit_links. No database access is needed.
    BuildLinks {
        /// Path to the cross-match product directory.
        #[arg(value_name = "XMATCH_PATH")]
        xmatch_path: PathBuf,

        /// Delete existing links and build them again.
        #[arg(long)]
        overwrite: bool,

        /// Number of workers. Overrides phase_4.n_workers in xmatch.yaml. If neither is set,
        /// defaults to the number of CPUs.
        #[arg(long, short = 'w')]
        n_workers: Option<NonZeroUsize>,

        /// Suppress console logging output.
        #[arg(long, short = 'q')]
        quiet: bool,
    },

    /// Deletes the data added by a catalogue to a cross-match product.
    ///
    /// The phases of the catalogue are marked as incomplete so that it can be run again.
    Delete {
        /// Path to the cross-match product directory.
        #[arg(value_name = "XMATCH_PATH")]
        xmatch_path: PathBuf,

        /// Name of the catalogue.
        #[arg(value_name = "CATALOGUE")]
        catalogue: String,

        /// Only delete the data added in this phase.
        #[arg(long, value_parser = clap::value_parser!(i64).range(1..=3))]
        phase: Option<i64>,

        /// Also remove the catalogue from xmatch.yaml. Ignored with --phase.
        #[arg(long)]
        remove: bool,

        /// Delete the catalog entries of the catalogue even if later catalogues have been
        /// processed. Their catalog_to entries may point to catalogids that no longer exist.
        #[arg(long)]
        force: bool,
    },

    /// Shows the number of rows, entries, and matches for each catalogue and phase.
    Describe {
        /// Path to the cross-match product directory.
        #[arg(value_name = "XMATCH_PATH")]
        xmatch_path: PathBuf,
    },

    /// Loads data into the database and handles database tables.
    #[command(subcommand)]
    Database(DatabaseCommands),
}

#[derive(Subcommand, Debug)]
pub enum DatabaseCommands {
    /// Loads a cross-match product into the database.
    ///
    /// Adds the cross-match plan to the version table and creates the catalog and
    /// catalog_to tables if they do not exist, or appends to them. Fails before loading
    /// anything if a catalogue is incomplete, the product has provisional catalogids, the
    /// cross-match plan is already in the database, or the datamodel of the existing tables
    /// does not match.
    ///
    /// With --update, only loads the rows added by an update of the last catalogue (see
    /// 'xmatch-rs update'). The cross-match plan must already be in the database.
    LoadXmatch {
        /// Database URI (e.g., postgresql://user:password@host:port/database).
        #[arg(value_name = "DATABASE_URI")]
        database_uri: String,

        /// Path to the cross-match product directory.
        #[arg(value_name = "XMATCH_PATH")]
        xmatch_path: PathBuf,

        /// Database schema for the catalog and catalog_to tables.
        #[arg(long, default_value = "catalogdb")]
        schema: String,

        /// Name of the catalog table. catalog_to tables are named
        /// <CATALOG_TABLE>_to_<catalogue>.
        #[arg(long, default_value = "catalog")]
        catalog_table: String,

        /// Name of the table, in --schema, where cross-match plans are stored.
        #[arg(long, default_value = "version")]
        version_table: String,

        /// Maximum number of rows sent in each COPY command. Files with fewer rows are
        /// combined up to this number of rows.
        #[arg(long, default_value = "1000000")]
        chunk_size: NonZeroUsize,

        /// Do not create the primary key and indices on newly created tables.
        #[arg(long)]
        no_create_indices: bool,

        /// Drop the indices and primary key of the existing tables before loading and
        /// recreate them afterwards. Faster when loading many rows into existing tables.
        #[arg(long)]
        rebuild_indices: bool,

        /// Number of files, or groups of small files, loaded in parallel.
        #[arg(long, short = 'w', default_value = "1")]
        n_workers: NonZeroUsize,

        #[command(flatten)]
        maintenance: MaintenanceArgs,

        /// Only load the rows added by this update of the last catalogue. If the catalogue
        /// was added to a finished product, update 1 is its addition. The cross-match plan
        /// must already be in the database.
        #[arg(long, value_name = "UPDATE", value_parser = clap::value_parser!(u32).range(1..))]
        update: Option<u32>,

        /// Suppress output.
        #[arg(long, short = 'q')]
        quiet: bool,
    },

    /// Populates the sdss_id_flat and sdss_id_to_catalog tables for a cross-match product.
    ///
    /// Adds one row to each table for each catalogid of the product that is in the
    /// --catalogids Parquet files or in targetdb.target (--targetdb), skipping the targets in
    /// a carton whose name starts with ops_sky. The sdss_id is part of the catalogid, so each
    /// catalogid has one sdss_id and rank is 1. ra_sdss_id and dec_sdss_id are the
    /// coordinates of the catalogid, also for sdss_ids inherited from a previous cross-match.
    /// Columns for the primary keys of new catalogues are added to
    /// sdss_id_to_catalog, without indices, except for catalogues without matches to the
    /// loaded catalogids. Fails before loading anything if the cross-match plan has not been
    /// loaded with 'database load-xmatch' or if the tables already contain catalogids with the
    /// run_id of the product, unless --update is used. The data is loaded in a single
    /// transaction.
    #[command(group(
        clap::ArgGroup::new("source").required(true).args(["catalogids", "targetdb"])
    ))]
    LoadSdssId {
        /// Database URI (e.g., postgresql://user:password@host:port/database).
        #[arg(value_name = "DATABASE_URI")]
        database_uri: String,

        /// Path to the cross-match product directory.
        #[arg(value_name = "XMATCH_PATH")]
        xmatch_path: PathBuf,

        /// Parquet file, or directory of Parquet files, with a catalogid column. Only these
        /// catalogids are loaded.
        #[arg(long, value_name = "PARQUET_PATH")]
        catalogids: Option<PathBuf>,

        /// Only load the catalogids in the target table (targetdb.target). Targets in a carton
        /// whose name starts with ops_sky are skipped, even if they are also in other cartons.
        #[arg(long)]
        targetdb: bool,

        /// Schema of the target, carton_to_target, and carton tables used with
        /// --targetdb.
        #[arg(long, default_value = "targetdb", requires = "targetdb")]
        target_schema: String,

        /// Database schema of the catalog, version, and sdss_id tables.
        #[arg(long, default_value = "catalogdb")]
        schema: String,

        /// Name of the catalog table.
        #[arg(long, default_value = "catalog")]
        catalog_table: String,

        /// Name of the table, in --schema, where cross-match plans are stored.
        #[arg(long, default_value = "version")]
        version_table: String,

        /// Maximum number of rows sent in each COPY command.
        #[arg(long, default_value = "1000000")]
        chunk_size: NonZeroUsize,

        /// Allow the sdss_id tables to already contain catalogids from this cross-match and
        /// only load the selected catalogids that are not yet in sdss_id_flat (e.g., after
        /// new targets were added to targetdb.target).
        #[arg(long)]
        update: bool,

        #[command(flatten)]
        maintenance: MaintenanceArgs,

        /// Suppress output.
        #[arg(long, short = 'q')]
        quiet: bool,
    },

    /// Loads Parquet files into a table.
    ///
    /// Refuses to load provisional catalogids. Run phase 4 on the cross-match product first.
    LoadTable {
        /// Database URI (e.g., postgresql://user:password@host:port/database).
        #[arg(value_name = "DATABASE_URI")]
        database_uri: String,

        /// Name of the table.
        #[arg(value_name = "TABLE_NAME")]
        table: String,

        /// Parquet files or directories with Parquet files to load.
        #[arg(value_name = "DATA_PATH", required = true)]
        data_paths: Vec<PathBuf>,

        /// Database schema.
        #[arg(long, default_value = "public")]
        schema: String,

        /// Maximum number of rows sent in each COPY command.
        #[arg(long, default_value = "1000000")]
        chunk_size: NonZeroUsize,

        /// Do not create the table if it does not exist.
        #[arg(long)]
        no_create_table: bool,

        /// Name of the primary key column for the table.
        #[arg(long)]
        primary_key: Option<String>,

        /// Create an index on this column, function (e.g., 'q3c_ang2ipix(ra, dec)'), or
        /// comma-separated list of columns. Can be specified multiple times.
        #[arg(long = "index", value_name = "INDEX")]
        indices: Vec<String>,

        /// If the table exists, drop its indices and primary key before loading and
        /// recreate them afterwards. Faster when loading many rows into an existing table.
        #[arg(long)]
        rebuild_indices: bool,

        #[command(flatten)]
        maintenance: MaintenanceArgs,

        /// Suppress output.
        #[arg(long, short = 'q')]
        quiet: bool,
    },

    /// Downloads a table to Parquet files.
    ///
    /// The table is streamed with COPY and written to <OUTPUT_PATH>/<TABLE_NAME>_NNNN.parquet
    /// files with at most --chunk-size rows each.
    DownloadTable {
        /// Database URI (e.g., postgresql://user:password@host:port/database).
        #[arg(value_name = "DATABASE_URI")]
        database_uri: String,

        /// Name of the table.
        #[arg(value_name = "TABLE_NAME")]
        table: String,

        /// Directory where the Parquet files are written.
        #[arg(value_name = "OUTPUT_PATH")]
        output_path: PathBuf,

        /// Database schema of the table.
        #[arg(long, default_value = "public")]
        schema: String,

        /// Maximum number of rows in each Parquet file.
        #[arg(long, default_value = "10000000")]
        chunk_size: NonZeroUsize,

        /// Number of threads converting chunks to Parquet.
        #[arg(long, short = 'w', default_value = "4")]
        n_workers: NonZeroUsize,

        /// Replace existing Parquet files for the table in OUTPUT_PATH.
        #[arg(long)]
        overwrite: bool,

        /// Suppress output.
        #[arg(long, short = 'q')]
        quiet: bool,
    },

    /// Copies a table from one database to another.
    CopyTable {
        /// URI of the source database.
        #[arg(value_name = "SOURCE_DATABASE_URI")]
        source_uri: String,

        /// URI of the target database.
        #[arg(value_name = "TARGET_DATABASE_URI")]
        target_uri: String,

        /// Name of the table to copy.
        #[arg(value_name = "TABLE_NAME")]
        table: String,

        /// Schema of the source table.
        #[arg(long, default_value = "public")]
        source_schema: String,

        /// Name of the target table. Defaults to TABLE_NAME.
        #[arg(long)]
        target_table: Option<String>,

        /// Schema of the target table. Defaults to --source-schema.
        #[arg(long)]
        target_schema: Option<String>,

        /// What to do if the target table exists.
        #[arg(long, value_enum, default_value = "fail")]
        if_exists: IfExistsArg,

        /// Do not create the primary key of the source table.
        #[arg(long)]
        no_create_primary_key: bool,

        /// Do not create the indices of the source table.
        #[arg(long)]
        no_create_indices: bool,

        #[command(flatten)]
        maintenance: MaintenanceArgs,

        /// Suppress output.
        #[arg(long, short = 'q')]
        quiet: bool,
    },
}

/// What to do if the target table exists.
#[derive(ValueEnum, Clone, Copy, Debug)]
pub enum IfExistsArg {
    /// Fail.
    Fail,
    /// Drop the table and create it again.
    Replace,
    /// Append the rows. The primary key and indices are not created.
    Append,
}

/// Maintenance of the tables after loading.
#[derive(clap::Args, Debug)]
pub struct MaintenanceArgs {
    /// Run VACUUM on the loaded tables.
    #[arg(long)]
    pub vacuum: bool,

    /// Run ANALYZE on the loaded tables.
    #[arg(long)]
    pub analyze: bool,
}

/// Logging options.
#[derive(clap::Args, Debug)]
#[command(next_help_heading = "Logging options")]
pub struct LoggingArgs {
    /// Console logging level.
    #[arg(long, short = 'l', value_enum, default_value = "info")]
    pub log_level: LogLevel,

    /// Suppress all console logging output and progress bars. Overrides --log-level.
    #[arg(long, short = 'q')]
    pub quiet: bool,

    /// Path to the log file. Relative paths are relative to the cross-match product.
    /// Defaults to ~/.local/share/xmatch_rs/logs/xmatch_<plan>.log.
    #[arg(long, value_name = "LOG_FILE", conflicts_with = "no_log_file")]
    pub log_file: Option<PathBuf>,

    /// Do not write a log file.
    #[arg(long)]
    pub no_log_file: bool,

    /// Write trace messages to the log file. May add some overhead.
    #[arg(long)]
    pub trace: bool,
}

fn main() {
    tools::configure_polars();

    let args = Args::parse();

    if let Err(err) = ctrlc::set_handler(|| {
        xmatch_rs::logging::flush();
        eprintln!("\nInterrupted.");
        std::process::exit(130);
    }) {
        eprintln!("Warning: cannot install the interrupt handler: {err}");
    }

    let result = match args.command {
        Commands::Database(command) => database::run(command),
        command => xmatch::run(command),
    };

    // The logger is a static, so it is not dropped, and its buffer flushed, on exit.
    xmatch_rs::logging::flush();

    if let Err(err) = result {
        tools::exit_with_error("Error", &err);
    }
}

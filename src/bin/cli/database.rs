/*
 *  @Author: José Sánchez-Gallego (gallegoj@uw.edu)
 *  @Date: 2026-12-05
 *  @Filename: database.rs
 *  @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)
 */

use anyhow::Result;
use xmatch_rs::database::copy::IfExists;
use xmatch_rs::database::{
    CopyTableOptions, DownloadTableOptions, LoadTableOptions, LoadXMatchOptions, copy_table,
    download_table, load_table, load_xmatch,
};
use xmatch_rs::xmatch::XMatch;

use crate::tools::init_console_logging;
use crate::{DatabaseCommands, IfExistsArg};

/// Runs a database command.
pub fn run(command: DatabaseCommands) -> Result<()> {
    match command {
        DatabaseCommands::LoadXmatch {
            database_uri,
            xmatch_path,
            schema,
            catalog_table,
            version_table,
            chunk_size,
            no_create_indices,
            n_workers,
            vacuum,
            update,
            quiet,
        } => {
            init_console_logging(quiet)?;
            let xm = XMatch::open(&xmatch_path)?;
            load_xmatch(
                &xm,
                &database_uri,
                &LoadXMatchOptions {
                    schema,
                    catalog_table,
                    version_table,
                    n_workers: n_workers.get(),
                    chunk_size: chunk_size.get(),
                    create_indices: !no_create_indices,
                    vacuum,
                    quiet,
                    update,
                },
            )
        }

        DatabaseCommands::LoadTable {
            database_uri,
            table,
            data_paths,
            schema,
            chunk_size,
            no_create_table,
            primary_key,
            indices,
            quiet,
            vacuum,
        } => {
            init_console_logging(quiet)?;
            load_table(
                &data_paths,
                &database_uri,
                &table,
                &LoadTableOptions {
                    schema,
                    chunk_size: chunk_size.get(),
                    create_table: !no_create_table,
                    primary_key,
                    indices,
                    quiet,
                    vacuum,
                },
            )
        }

        DatabaseCommands::DownloadTable {
            database_uri,
            table,
            output_path,
            schema,
            chunk_size,
            n_workers,
            overwrite,
            quiet,
        } => {
            init_console_logging(quiet)?;
            download_table(
                &database_uri,
                &table,
                &output_path,
                &DownloadTableOptions {
                    schema,
                    chunk_size: Some(chunk_size.get()),
                    n_workers: n_workers.get(),
                    overwrite,
                    quiet,
                },
            )
            .map(|_| ())
        }

        DatabaseCommands::CopyTable {
            source_uri,
            target_uri,
            table,
            source_schema,
            target_table,
            target_schema,
            if_exists,
            no_create_primary_key,
            no_create_indices,
            vacuum,
            quiet,
        } => {
            init_console_logging(quiet)?;
            copy_table(
                &source_uri,
                &target_uri,
                &table,
                &CopyTableOptions {
                    source_schema,
                    target_table,
                    target_schema,
                    create_primary_key: !no_create_primary_key,
                    create_indices: !no_create_indices,
                    if_exists: match if_exists {
                        IfExistsArg::Fail => IfExists::Fail,
                        IfExistsArg::Replace => IfExists::Replace,
                        IfExistsArg::Append => IfExists::Append,
                    },
                    vacuum,
                    quiet,
                },
            )
        }
    }
}

/*
 *  @Author: José Sánchez-Gallego (gallegoj@uw.edu)
 *  @Date: 2026-12-05
 *  @Filename: copy.rs
 *  @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)
 */

//! Copies a table between databases.

use std::time::Instant;

use anyhow::{Result, bail};

use super::load::{status_spinner, vacuum_analyze_with_status};
use super::{
    add_primary_key, connect, connect_for_loading, create_schema, get_index_info,
    get_primary_key_columns, get_primary_key_index_name, get_table_columns, now_utc, print_info,
    print_success, print_warning, qualified_name, quote_ident, table_exists,
};

/// What to do if the target table exists.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum IfExists {
    /// Fail.
    #[default]
    Fail,
    /// Drop the table and create it again.
    Replace,
    /// Append the rows to the existing table. No primary key or indices are created.
    Append,
}

/// Options to copy a table.
#[derive(Debug, Clone)]
pub struct CopyTableOptions {
    /// Schema of the source table.
    pub source_schema: String,
    /// Name of the target table. Defaults to the source table name.
    pub target_table: Option<String>,
    /// Schema of the target table. Defaults to the source schema.
    pub target_schema: Option<String>,
    /// Recreate the primary key of the source table.
    pub create_primary_key: bool,
    /// Recreate the indices of the source table.
    pub create_indices: bool,
    /// What to do if the target table exists.
    pub if_exists: IfExists,
    /// Run `VACUUM` on the target table after copying.
    pub vacuum: bool,
    /// Run `ANALYZE` on the target table after copying.
    pub analyze: bool,
    /// Do not print messages or show progress bars.
    pub quiet: bool,
}

impl Default for CopyTableOptions {
    fn default() -> Self {
        Self {
            source_schema: "public".to_string(),
            target_table: None,
            target_schema: None,
            create_primary_key: true,
            create_indices: true,
            if_exists: IfExists::Fail,
            vacuum: false,
            analyze: false,
            quiet: false,
        }
    }
}

/// Copies a table, and optionally its primary key and indices, from one database to another.
///
/// Both databases can be on different servers. Data is streamed between the two connections
/// using binary `COPY`, without materialising the table in memory. The source table is
/// locked in share mode during the copy.
pub fn copy_table(
    source_uri: &str,
    target_uri: &str,
    table: &str,
    options: &CopyTableOptions,
) -> Result<()> {
    let quiet = options.quiet;
    print_info(quiet, &format!("Starting copy process on {}.", now_utc()));

    let schema = options.source_schema.as_str();
    let target_schema = options.target_schema.as_deref().unwrap_or(schema);
    let target_table = options.target_table.as_deref().unwrap_or(table);

    let src_qual = format!("{schema}.{table}");
    let tgt_qual = format!("{target_schema}.{target_table}");

    let mut source = connect(source_uri)?;
    let mut target = connect_for_loading(target_uri)?;

    if !table_exists(&mut source, schema, table)? {
        bail!("Table {src_qual} does not exist in the source database.");
    }

    let columns = get_table_columns(&mut source, schema, table)?;
    if columns.is_empty() {
        bail!("Table {src_qual} has no columns.");
    }
    let pk_columns = get_primary_key_columns(&mut source, schema, table)?;
    let pk_index_name = get_primary_key_index_name(&mut source, schema, table)?;

    let mut target_exists = table_exists(&mut target, target_schema, target_table)?;
    if target_exists {
        match options.if_exists {
            IfExists::Fail => {
                bail!("Table {tgt_qual} already exists in the target database.")
            }
            IfExists::Replace => {
                target.batch_execute(&format!(
                    "DROP TABLE {}",
                    qualified_name(target_schema, target_table)
                ))?;
                target_exists = false;
                print_warning(
                    quiet,
                    &format!("Dropped existing table {tgt_qual} in the target database."),
                );
            }
            IfExists::Append => {}
        }
    }

    if !target_exists {
        create_schema(&mut target, target_schema)?;
        let column_defs = columns
            .iter()
            .map(|(name, data_type, not_null)| {
                format!(
                    "{} {data_type}{}",
                    quote_ident(name),
                    if *not_null { " NOT NULL" } else { "" }
                )
            })
            .collect::<Vec<_>>()
            .join(", ");
        target.batch_execute(&format!(
            "CREATE TABLE {} ({column_defs})",
            qualified_name(target_schema, target_table)
        ))?;
        print_success(quiet, &format!("Created table {tgt_qual}."));
    }

    // Copy the data. Both sides run in a transaction so that a failure leaves the target
    // table empty and releases the lock on the source table.
    let t0 = Instant::now();
    let spinner = status_spinner(quiet, &format!("Copying {src_qual} to {tgt_qual}"));

    let result = (|| -> Result<u64> {
        let mut src_tx = source.transaction()?;
        src_tx.batch_execute(&format!(
            "LOCK TABLE {} IN SHARE MODE",
            qualified_name(schema, table)
        ))?;

        let mut tgt_tx = target.transaction()?;

        let n_bytes = {
            let mut reader = src_tx.copy_out(&format!(
                "COPY {} TO STDOUT (FORMAT BINARY)",
                qualified_name(schema, table)
            ))?;
            let mut writer = tgt_tx.copy_in(&format!(
                "COPY {} FROM STDIN (FORMAT BINARY)",
                qualified_name(target_schema, target_table)
            ))?;
            let n_bytes = std::io::copy(&mut reader, &mut writer)?;
            writer.finish()?;
            n_bytes
        };

        tgt_tx.commit()?;
        src_tx.commit()?;

        Ok(n_bytes)
    })();
    spinner.finish_and_clear();
    result?;

    print_success(
        quiet,
        &format!(
            "Copied {src_qual} to {tgt_qual} in {:.1} seconds.",
            t0.elapsed().as_secs_f64()
        ),
    );

    if options.if_exists == IfExists::Append {
        return Ok(());
    }

    let create_pk = options.create_primary_key && !pk_columns.is_empty();
    if create_pk {
        let t0 = Instant::now();
        let spinner = status_spinner(quiet, &format!("Creating primary key on {tgt_qual}"));
        let result = add_primary_key(&mut target, target_schema, target_table, &pk_columns);
        spinner.finish_and_clear();
        result?;

        print_success(
            quiet,
            &format!(
                "Created primary key on {tgt_qual} in {:.1} seconds.",
                t0.elapsed().as_secs_f64()
            ),
        );
    }

    if options.create_indices {
        let renamed = (schema, table) != (target_schema, target_table);
        let t0 = Instant::now();

        for index in get_index_info(&mut source, schema, table)? {
            // The primary key index was created with the primary key.
            if create_pk && Some(&index.name) == pk_index_name.as_ref() {
                continue;
            }

            let index_name = if renamed {
                format!("{target_table}_{}", index.name)
            } else {
                index.name.clone()
            };

            let statement = format!(
                "CREATE {}INDEX {} ON {} {}",
                if index.is_unique { "UNIQUE " } else { "" },
                quote_ident(&index_name),
                qualified_name(target_schema, target_table),
                index.using_clause
            );

            let spinner = status_spinner(quiet, &format!("Creating index {index_name}"));
            let result = target.batch_execute(&statement);
            spinner.finish_and_clear();

            // Failures to create an index are reported but do not stop the copy.
            if let Err(err) = result {
                print_warning(
                    quiet,
                    &format!("Failed to create index {index_name}: {err}"),
                );
                log::warn!("Failed to create index {index_name}: {err}");
            }
        }

        print_success(
            quiet,
            &format!(
                "Created indices on {tgt_qual} in {:.1} seconds.",
                t0.elapsed().as_secs_f64()
            ),
        );
    }

    vacuum_analyze_with_status(
        &mut target,
        target_schema,
        target_table,
        options.vacuum,
        options.analyze,
        quiet,
    )?;

    Ok(())
}

#!/usr/bin/env python
# -*- coding: utf-8 -*-
#
# @Author: José Sánchez-Gallego (gallegoj@uw.edu)
# @Date: 2026-06-15
# @Filename: xmatch.pyi
# @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)

from __future__ import annotations

import pathlib

import polars

def init_logger(logger_name: str, use_trace: bool) -> None:
    """
    Initialises the logger bridge between Rust and Python.

    Parameters
    ----------
    logger_name
        The name of the logger to initialise.
    use_trace
        Whether to allow using the trace level for logging. Due to limitations
        in the ``pyo3-log` create, this can cause overheads, but usually small
        compared with the overall run time.

    """
    ...

def get_max_catalogid(xmatch_path: str | pathlib.Path) -> int:
    """Returns the maximum provisional catalogid in the cross-match product.

    Phase 3 assigns provisional catalogids (run_id 2047), which phase 4 replaces
    with stable ones. If there are no provisional catalogids, returns ``2047 << 53``.

    """
    ...

def run_phase_4(
    xmatch_path: str | pathlib.Path,
    xmatch_model_data: str,
    n_workers: int | None = None,
    check: bool = True,
) -> None:
    """Runs phase 4: replaces the provisional catalogids with stable ones."""
    ...

def build_links(
    xmatch_path: str | pathlib.Path,
    xmatch_model_data: str,
    overwrite: bool = False,
    n_workers: int | None = None,
) -> bool:
    """Builds the links to previous sdss_ids. Returns `False` if there is no source."""
    ...

def check_phase_4(
    xmatch_path: str | pathlib.Path,
    xmatch_model_data: str,
    n_workers: int | None = None,
) -> None:
    """Checks the invariants of a stabilised product. Raises if one fails."""
    ...

def has_pending_targets(xmatch_path: str | pathlib.Path) -> bool:
    """Returns `True` if the product has provisional catalogids."""
    ...

def sdss_id_from_catalogid(catalogid: int) -> int:
    """Returns the sdss_id encoded in a catalogid (``catalogid & (2**53 - 1)``)."""
    ...

def run_id_from_catalogid(catalogid: int) -> int:
    """Returns the run_id encoded in a catalogid (``catalogid >> 53``)."""
    ...

def compose_catalogid(run_id: int, sdss_id: int) -> int:
    """Returns ``run_id << 53 | sdss_id``."""
    ...

def is_valid_run_id(run_id: int) -> bool:
    """Returns `True` if the run_id is in the range 100-1023."""
    ...

def pixel_from_dataset(
    hats_path: str | pathlib.Path,
    order: int,
    pixel: int,
    strict: bool,
) -> polars.DataFrame | None:
    """Scans a HEALPix pixel from a HATS dataset.

    Given a HATS dataset and a ``pixel`` of a given ``order``, scans all the pixels in
    the dataset that contain the input pixel. Optionally, the dataset can be filtered
    to includel only the targets for the input pixel by using the ``strict`` parameter;
    otherwise the returned ``DataFrame`` is a superset. If there are no pixels in the
    dataset that contain the input pixel, returns ``None``.


    Parameters
    ----------
    hats_path
        The path to the HATS dataset.
    order
        The order of the input HEALPix pixel.
    pixel
        The HEALPix pixel to scan for.
    strict
        Whether to filter the dataset to include only the targets for the input pixel.

    """
    ...

def delete_catalogue_from_dataset(
    xmatch_path: str | pathlib.Path,
    catalogue_name: str,
    version: str,
    phase: int | None = None,
):
    """Deletes a catalogue from the cross-match dataset.

    Parameters
    ----------
    xmatch_path
        The path to the cross-match dataset.
    catalogue_name
        The name of the catalogue to delete.
    version
        The version of the cross-match process.
    phase
        The phase of the cross-match process. If `None`, deletes the catalogue
        from all phases.

    """
    ...

def run_phase_1(
    xmatch_path: str | pathlib.Path,
    xmatch_model_data: str,
    catalogue_name: str,
    move_files: bool,
    progress_file: str | pathlib.Path | None,
):
    """Runs phase 1 of the cross-match process.

    Parameters
    ----------
    xmatch_path
        The path to the cross-match dataset.
    xmatch_model_data
        A JSON string representing the cross-match model.
    catalogue_name
        The name of the catalogue to process.
    move_files
        Whether to move the data to the final output path.
    progress_file
        The path to a file where the progress will be written.

    """
    ...

def run_phase_2(
    xmatch_path: str | pathlib.Path,
    xmatch_model_data: str,
    catalogue_name: str,
    move_files: bool,
    progress_file: str | pathlib.Path | None,
):
    """Runs phase 2 of the cross-match process.

    Parameters
    ----------
    xmatch_path
        The path to the cross-match dataset.
    xmatch_model_data
        A JSON string representing the cross-match model.
    catalogue_name
        The name of the catalogue to process.
    move_files
        Whether to move the data to the final output path.
    progress_file
        The path to a file where the progress will be written.

    """
    ...

def run_phase_3(
    xmatch_path: str | pathlib.Path,
    xmatch_model_data: str,
    catalogue_name: str,
    move_files: bool,
    progress_file: str | pathlib.Path | None,
):
    """Runs phase 3 of the cross-match process.

    Parameters
    ----------
    xmatch_path
        The path to the cross-match dataset.
    xmatch_model_data
        A JSON string representing the cross-match model.
    catalogue_name
        The name of the catalogue to process.
    move_files
        Whether to move the data to the final output path.
    progress_file
        The path to a file where the progress will be written.

    """
    ...

def test_progress_tracker(progress_file: str | pathlib.Path, log_messages: bool):
    """Tests the progress tracker.

    Parameters
    ----------
    progress_file
        The path to a file where the progress will be written.
    log_messages
        Whether to log messages to the console during testing.

    """
    ...

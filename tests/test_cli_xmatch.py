#!/usr/bin/env python
# -*- coding: utf-8 -*-
#
# @Filename: test_cli_xmatch.py
# @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)

"""Tests for the ``xmatch-rs xmatch`` CLI commands."""

from __future__ import annotations

import numpy
import polars
from click.testing import CliRunner

from xmatch_rs.cli import xmatch_rs_cli
from xmatch_rs.xmatch.models import XMatchModel

from .conftest import (
    XMATCH_EPOCH,
    XMATCH_ORDER,
    XMATCH_RUN_ID,
    offset_coords,
    random_patch,
)


def _new_product_options() -> list[str]:
    return [
        "--version",
        "test",
        "--epoch",
        str(XMATCH_EPOCH),
        "--pixelation-order",
        str(XMATCH_ORDER),
        "--run-id",
        str(XMATCH_RUN_ID),
    ]


def test_cli_add_and_run(tmp_path, make_hats):
    ra, dec = random_patch(100, 10.0, 10.0)
    cat_a = polars.DataFrame({"a_id": numpy.arange(100), "ra": ra, "dec": dec})

    ra_b, dec_b = offset_coords(ra[:50], dec[:50], 0.3)
    cat_b = polars.DataFrame({"b_id": numpy.arange(50), "ra": ra_b, "dec": dec_b})

    hats_a = make_hats("cat_a", cat_a, "a_id")
    hats_b = make_hats("cat_b", cat_b, "b_id")

    xmatch_path = tmp_path / "xmatch"
    runner = CliRunner()

    result = runner.invoke(
        xmatch_rs_cli,
        [
            "xmatch",
            "add",
            str(xmatch_path),
            str(hats_a.path),
            *_new_product_options(),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "Added catalogue 'cat_a'" in result.output

    result = runner.invoke(
        xmatch_rs_cli,
        [
            "xmatch",
            "add",
            str(xmatch_path),
            str(hats_b.path),
            "--query-radius",
            "1.5",
            "--skip-phase",
            "1",
        ],
    )
    assert result.exit_code == 0, result.output

    model = XMatchModel.read(xmatch_path / "xmatch.yaml")
    assert model.list_catalogue_names() == ["cat_a", "cat_b"]

    cat_b_model = model.get_catalogue("cat_b")
    assert model.run_id == XMATCH_RUN_ID
    assert [phase.phase for phase in cat_b_model.phases] == [2, 3]
    assert cat_b_model.phases[0].query_radius == 1.5

    log_file = tmp_path / "logs" / "run.log"
    result = runner.invoke(
        xmatch_rs_cli,
        [
            "xmatch",
            "run",
            str(xmatch_path),
            "--quiet",
            "--log-file",
            str(log_file),
        ],
    )
    assert result.exit_code == 0, result.output
    assert log_file.exists()

    model = XMatchModel.read(xmatch_path / "xmatch.yaml")
    assert all(cat.complete for cat in model.catalogues)

    catalog_to_b = polars.read_parquet(xmatch_path / "catalog_to_cat_b" / "dataset")
    assert catalog_to_b.filter(polars.col.added_by_phase == 2).height == 50


def test_cli_run_dot_relative_path(tmp_path, make_hats, monkeypatch):
    # Regression test: running with the product path given as "./" left the phase
    # outputs in the temporary directory instead of moving them to the product.

    ra, dec = random_patch(100, 10.0, 10.0)
    cat_a = polars.DataFrame({"a_id": numpy.arange(100), "ra": ra, "dec": dec})

    ra_b, dec_b = offset_coords(ra[:50], dec[:50], 0.3)
    cat_b = polars.DataFrame({"b_id": numpy.arange(50), "ra": ra_b, "dec": dec_b})

    hats_a = make_hats("cat_a", cat_a, "a_id")
    hats_b = make_hats("cat_b", cat_b, "b_id")

    xmatch_path = tmp_path / "xmatch"
    runner = CliRunner()

    for hats, options in [(hats_a, _new_product_options()), (hats_b, [])]:
        result = runner.invoke(
            xmatch_rs_cli,
            ["xmatch", "add", str(xmatch_path), str(hats.path), *options],
        )
        assert result.exit_code == 0, result.output

    monkeypatch.chdir(xmatch_path)

    result = runner.invoke(
        xmatch_rs_cli,
        ["xmatch", "run", "./", "--quiet", "--no-log-file"],
    )
    assert result.exit_code == 0, result.output

    assert not any((xmatch_path / "tmp").rglob("*.parquet"))

    catalog = polars.read_parquet(xmatch_path / "catalog" / "dataset")
    assert catalog.height == 100

    catalog_to_a = polars.read_parquet(xmatch_path / "catalog_to_cat_a" / "dataset")
    assert catalog_to_a.height == 100

    catalog_to_b = polars.read_parquet(xmatch_path / "catalog_to_cat_b" / "dataset")
    assert catalog_to_b.filter(polars.col.added_by_phase == 2).height == 50


def test_cli_add_new_product_missing_options(tmp_path, make_hats):
    ra, dec = random_patch(10, 10.0, 10.0)
    cat_a = polars.DataFrame({"a_id": numpy.arange(10), "ra": ra, "dec": dec})
    hats_a = make_hats("cat_a", cat_a, "a_id")

    result = CliRunner().invoke(
        xmatch_rs_cli,
        ["xmatch", "add", str(tmp_path / "xmatch"), str(hats_a.path), "--epoch", "1"],
    )

    assert result.exit_code == 2
    assert "--version, --pixelation-order, --run-id" in result.output
    assert not (tmp_path / "xmatch").exists()


def test_cli_add_duplicate_catalogue(tmp_path, make_hats):
    ra, dec = random_patch(10, 10.0, 10.0)
    cat_a = polars.DataFrame({"a_id": numpy.arange(10), "ra": ra, "dec": dec})
    hats_a = make_hats("cat_a", cat_a, "a_id")

    args = [
        "xmatch",
        "add",
        str(tmp_path / "xmatch"),
        str(hats_a.path),
        "--name",
        "cat_a",
        *_new_product_options(),
    ]

    runner = CliRunner()
    assert runner.invoke(xmatch_rs_cli, args).exit_code == 0

    result = runner.invoke(xmatch_rs_cli, args)
    assert result.exit_code == 1
    assert "already in the cross-match file" in result.output


def test_cli_run_no_product(tmp_path):
    result = CliRunner().invoke(xmatch_rs_cli, ["xmatch", "run", str(tmp_path)])

    assert result.exit_code == 2
    assert "does not contain a cross-match product" in result.output


def test_cli_run_log_file_exclusive(tmp_path):
    (tmp_path / "xmatch.yaml").touch()

    result = CliRunner().invoke(
        xmatch_rs_cli,
        ["xmatch", "run", str(tmp_path), "--log-file", "a.log", "--no-log-file"],
    )

    assert result.exit_code == 2
    assert "mutually exclusive" in result.output


def test_xmatch_log_level(make_xmatch):
    import logging

    import pytest

    xm = make_xmatch()

    xm.init_logger(logfile=False, log_level="debug")
    assert xm.log.logger.sh.level == logging.DEBUG

    xm.init_logger(logfile=False, log_level="trace")
    assert xm.log.logger.sh.level == 5

    with pytest.raises(ValueError, match="Invalid log level"):
        xm.init_logger(logfile=False, log_level="loud")

    xm.init_logger(logfile=False, quiet=True)


def test_cli_add_conflicting_run_id(tmp_path, make_hats):
    ra, dec = random_patch(10, 10.0, 10.0)
    cat_a = polars.DataFrame({"a_id": numpy.arange(10), "ra": ra, "dec": dec})
    cat_b = cat_a.rename({"a_id": "b_id"})
    hats_a = make_hats("cat_a", cat_a, "a_id")
    hats_b = make_hats("cat_b", cat_b, "b_id")

    runner = CliRunner()
    path = str(tmp_path / "xmatch")

    result = runner.invoke(
        xmatch_rs_cli,
        ["xmatch", "add", path, str(hats_a.path), *_new_product_options()],
    )
    assert result.exit_code == 0, result.output

    result = runner.invoke(
        xmatch_rs_cli,
        ["xmatch", "add", path, str(hats_b.path), "--run-id", "101"],
    )
    assert result.exit_code == 2
    assert "does not match the run ID of the product" in result.output

    # The same run ID is accepted.
    result = runner.invoke(
        xmatch_rs_cli,
        ["xmatch", "add", path, str(hats_b.path), "--run-id", str(XMATCH_RUN_ID)],
    )
    assert result.exit_code == 0, result.output


def test_cli_add_invalid_run_id(tmp_path, make_hats):
    ra, dec = random_patch(10, 10.0, 10.0)
    cat_a = polars.DataFrame({"a_id": numpy.arange(10), "ra": ra, "dec": dec})
    hats_a = make_hats("cat_a", cat_a, "a_id")

    options = _new_product_options()
    options[-1] = "99"

    result = CliRunner().invoke(
        xmatch_rs_cli,
        ["xmatch", "add", str(tmp_path / "xmatch"), str(hats_a.path), *options],
    )
    assert result.exit_code == 1
    assert "Invalid run_id 99" in result.output


def test_cli_run_n_workers(tmp_path, make_hats, monkeypatch):
    from xmatch_rs.xmatch.xmatch import XMatch

    ra, dec = random_patch(10, 10.0, 10.0)
    cat_a = polars.DataFrame({"a_id": numpy.arange(10), "ra": ra, "dec": dec})
    hats_a = make_hats("cat_a", cat_a, "a_id")

    path = str(tmp_path / "xmatch")
    runner = CliRunner()
    result = runner.invoke(
        xmatch_rs_cli,
        ["xmatch", "add", path, str(hats_a.path), *_new_product_options()],
    )
    assert result.exit_code == 0, result.output

    calls = []
    monkeypatch.setattr(
        XMatch,
        "run_phase_4",
        lambda self, n_workers=None, check=True: calls.append(n_workers),
    )

    result = runner.invoke(
        xmatch_rs_cli,
        ["xmatch", "run", path, "--quiet", "--no-log-file", "--n-workers", "3"],
    )
    assert result.exit_code == 0, result.output
    assert calls == [3]


def test_cli_run_skip_phase_4(tmp_path, make_hats):
    from xmatch_rs.xmatch.xmatch import XMatch

    ra, dec = random_patch(10, 10.0, 10.0)
    cat_a = polars.DataFrame({"a_id": numpy.arange(10), "ra": ra, "dec": dec})
    hats_a = make_hats("cat_a", cat_a, "a_id")

    path = tmp_path / "xmatch"
    runner = CliRunner()
    result = runner.invoke(
        xmatch_rs_cli,
        ["xmatch", "add", str(path), str(hats_a.path), *_new_product_options()],
    )
    assert result.exit_code == 0, result.output

    result = runner.invoke(
        xmatch_rs_cli,
        ["xmatch", "run", str(path), "--quiet", "--no-log-file", "--skip-phase-4"],
    )
    assert result.exit_code == 0, result.output

    xm = XMatch(path, quiet=True, logfile=False)
    assert all(cat.complete for cat in xm.model.catalogues)
    assert xm.has_pending_targets()

    # Provisional catalogids break the invariants.
    result = runner.invoke(xmatch_rs_cli, ["xmatch", "check-phase-4", str(path), "-q"])
    assert result.exit_code == 1
    assert "run_id different from the product run_id" in result.output

    result = runner.invoke(xmatch_rs_cli, ["xmatch", "run-phase-4", str(path), "-q"])
    assert result.exit_code == 0, result.output
    assert not xm.has_pending_targets()

    result = runner.invoke(
        xmatch_rs_cli, ["xmatch", "check-phase-4", str(path), "-q", "-w", "2"]
    )
    assert result.exit_code == 0, result.output
    assert "All phase 4 invariants hold." in result.output

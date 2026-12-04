#!/usr/bin/env python
# -*- coding: utf-8 -*-
#
# @Filename: test_phase_4.py
# @License: BSD 3-clause (http://www.opensource.org/licenses/BSD-3-Clause)

"""Tests for phase 4 (stable catalogids)."""

from __future__ import annotations

import pathlib

import healpy
import numpy
import polars
import pytest
import yaml

from xmatch_rs._xmatch_rs_lib import xmatch as xmatch_lib
from xmatch_rs.xmatch.models import (
    BootstrapConfig,
    Phase4Config,
    PkTranslation,
    XMatchModel,
)
from xmatch_rs.xmatch.xmatch import XMatch

from .conftest import (
    XMATCH_EPOCH,
    XMATCH_ORDER,
    XMATCH_RUN_ID,
    offset_coords,
    random_patch,
    read_catalog,
    read_catalog_to,
)


MINTED_FLAG = 2**52
PROVISIONAL_RUN_ID = 2047


def build_product(
    path: pathlib.Path,
    catalogues: list[tuple],
    run_id: int = XMATCH_RUN_ID,
    phase_4: Phase4Config | None = None,
    query_radius: float = 1.0,
    n_workers: int | None = None,
) -> XMatch:
    """Creates and runs a cross-match product.

    ``catalogues`` is a list of ``(name, hats)`` tuples in priority order.

    """

    xm = XMatch(
        path,
        version="test",
        epoch=XMATCH_EPOCH,
        pixelation_order=XMATCH_ORDER,
        run_id=run_id,
        quiet=True,
        logfile=False,
    )

    if phase_4 is not None:
        xm.model.phase_4 = phase_4
        xm.model.write()

    for name, hats in catalogues:
        xm.add_catalogue(
            hats.path,
            name=name,
            skip_phases=[1],
            query_radius=query_radius,
            n_workers=n_workers,
        )

    xm.run()

    return xm


def sdss_ids_by_member(xm: XMatch, name: str, pk: str) -> dict:
    """Returns a dictionary of primary key to sdss_id for the best rows."""

    df = read_catalog_to(xm, name).filter(polars.col.best)
    return dict(
        zip(
            df[pk].to_list(),
            (df["catalogid"] % 2**53).to_list(),
        )
    )


def lineage(xm: XMatch) -> polars.DataFrame:
    return xm.get_lineage().collect()


@pytest.fixture
def two_catalogues(make_hats):
    """Catalogue A and catalogue B. Even B rows match A; odd ones are new targets."""

    ra, dec = random_patch(100, 10.0, 10.0)
    cat_a = polars.DataFrame({"a_id": numpy.arange(100), "ra": ra, "dec": dec})

    ra_b, dec_b = offset_coords(ra, dec, 0.3)
    _, dec_far = offset_coords(ra, dec, 30)
    dec_b[1::2] = dec_far[1::2]
    cat_b = polars.DataFrame({"b_id": numpy.arange(100), "ra": ra_b, "dec": dec_b})

    return (
        cat_a,
        cat_b,
        make_hats("cat_a", cat_a, "a_id"),
        make_hats("cat_b", cat_b, "b_id"),
    )


def test_model_migrates_run_id(tmp_path):
    data = {
        "version": "test",
        "epoch": 2016.0,
        "pixelation_order": 5,
        "catalogues": [
            {"name": "a", "run_id": 120, "hats_path": "/a", "primary_key": "id",
             "ra_column": "ra", "dec_column": "dec"},
            {"name": "b", "run_id": 120, "hats_path": "/b", "primary_key": "id",
             "ra_column": "ra", "dec_column": "dec"},
        ],
    }  # fmt: skip

    path = tmp_path / "xmatch.yaml"
    path.write_text(yaml.dump(data))

    model = XMatchModel.read(path)
    assert model.run_id == 120

    model.write()
    written = yaml.safe_load(path.read_text())
    assert written["run_id"] == 120
    assert all("run_id" not in cat for cat in written["catalogues"])

    data["catalogues"][1]["run_id"] = 121
    path.write_text(yaml.dump(data))
    with pytest.raises(ValueError, match="different run_ids"):
        XMatchModel.read(path)


@pytest.mark.parametrize("run_id", [99, 1024, 2047])
def test_invalid_run_id(tmp_path, run_id):
    with pytest.raises(ValueError):
        XMatch(
            tmp_path / "xmatch",
            version="test",
            epoch=XMATCH_EPOCH,
            pixelation_order=XMATCH_ORDER,
            run_id=run_id,
            quiet=True,
            logfile=False,
        )


def test_phase_4_config_rejects_chains():
    translation = {"path": "/x", "old_column": "a", "new_column": "b"}

    with pytest.raises(ValueError, match="Chained"):
        Phase4Config(
            pk_translations=[
                PkTranslation.model_validate({"from": "a", "to": "b", **translation}),
                PkTranslation.model_validate({"from": "b", "to": "c", **translation}),
            ]
        )


def test_phase_4_config_n_workers(tmp_path, two_catalogues):
    with pytest.raises(ValueError):
        Phase4Config(n_workers=0)

    _, _, hats_a, hats_b = two_catalogues
    cats = [("cat_a", hats_a), ("cat_b", hats_b)]

    xm = build_product(tmp_path / "v1", cats, phase_4=Phase4Config(n_workers=2))
    assert not xm.has_pending_targets()

    # The value is written to and read back from the YAML file.
    data = yaml.safe_load((xm.path / "xmatch.yaml").read_text())
    assert data["phase_4"]["n_workers"] == 2
    assert XMatchModel.read(xm.path / "xmatch.yaml").phase_4.n_workers == 2


def test_phase_4_new_product(tmp_path, two_catalogues):
    """Without links, every target gets a minted sdss_id."""

    cat_a, cat_b, hats_a, hats_b = two_catalogues

    xm = build_product(tmp_path / "v1", [("cat_a", hats_a), ("cat_b", hats_b)])

    catalog = read_catalog(xm)
    assert catalog.height == 150
    assert (catalog["catalogid"] // 2**53).unique().to_list() == [XMATCH_RUN_ID]
    assert not xm.has_pending_targets()

    sdss_ids = catalog["catalogid"] % 2**53
    assert (sdss_ids >= MINTED_FLAG).all()
    assert sdss_ids.n_unique() == 150

    # The cell is the order-12 pixel of the position at id_epoch (no proper motions).
    cells = (sdss_ids - MINTED_FLAG) // 2**24
    expected = healpy.ang2pix(
        2**12,
        catalog["ra"].to_numpy(),
        catalog["dec"].to_numpy(),
        nest=True,
        lonlat=True,
    )
    assert (cells.to_numpy() == expected).all()

    # catalog_to tables point to the final catalogids.
    for name in ["cat_a", "cat_b"]:
        catalog_to = read_catalog_to(xm, name)
        assert (catalog_to["catalogid"] // 2**53).unique().to_list() == [XMATCH_RUN_ID]
        assert set(catalog_to["catalogid"]) <= set(catalog["catalogid"])

    lin = lineage(xm)
    assert lin.height == 150
    assert lin["status"].unique().to_list() == ["new"]
    assert set(lin["catalogid"]) == set(catalog["catalogid"])

    xm.check_phase_4()

    # Files are sorted by catalogid.
    for file in (xm.path / "catalog_to_cat_b" / "dataset").rglob("*.parquet"):
        catalogids = polars.read_parquet(file)["catalogid"]
        assert catalogids.is_sorted()


def test_phase_4_deterministic(tmp_path, two_catalogues):
    """Final catalogids do not depend on the number of phase 3 workers."""

    _, _, hats_a, hats_b = two_catalogues
    cats = [("cat_a", hats_a), ("cat_b", hats_b)]

    xm_1 = build_product(tmp_path / "w1", cats, n_workers=1)
    xm_8 = build_product(tmp_path / "w8", cats, n_workers=8)

    for name, pk in [("cat_a", "a_id"), ("cat_b", "b_id")]:
        assert sdss_ids_by_member(xm_1, name, pk) == sdss_ids_by_member(xm_8, name, pk)


def test_phase_4_max_rows_in_flight(tmp_path, two_catalogues):
    """Final catalogids do not depend on the row budget of the staging."""

    _, _, hats_a, hats_b = two_catalogues
    cats = [("cat_a", hats_a), ("cat_b", hats_b)]

    with pytest.raises(ValueError):
        Phase4Config(max_rows_in_flight=0)

    xm_default = build_product(tmp_path / "default", cats)
    xm_small = build_product(
        tmp_path / "small",
        cats,
        phase_4=Phase4Config(max_rows_in_flight=1),
    )

    for name, pk in [("cat_a", "a_id"), ("cat_b", "b_id")]:
        assert sdss_ids_by_member(xm_default, name, pk) == sdss_ids_by_member(
            xm_small, name, pk
        )

    xm_small.check_phase_4()


def test_phase_4_idempotent(tmp_path, two_catalogues):
    """Rerunning on identical inputs keeps every sdss_id."""

    _, _, hats_a, hats_b = two_catalogues
    cats = [("cat_a", hats_a), ("cat_b", hats_b)]

    xm_1 = build_product(tmp_path / "v1", cats)
    xm_2 = build_product(
        tmp_path / "v2",
        cats,
        run_id=101,
        phase_4=Phase4Config(previous_product=xm_1.path, rows_per_bucket=20),
    )

    for name, pk in [("cat_a", "a_id"), ("cat_b", "b_id")]:
        assert sdss_ids_by_member(xm_1, name, pk) == sdss_ids_by_member(xm_2, name, pk)

    assert (read_catalog(xm_2)["catalogid"] // 2**53).unique().to_list() == [101]

    lin = lineage(xm_2)
    assert lin["status"].unique().to_list() == ["carried"]
    assert lin.height == 150
    assert (lin["n_members_lost"] == 0).all()

    xm_2.check_phase_4()

    # A previous sdss_id that is neither carried nor retired breaks the invariants.
    counts_path = xm_2.path / "links" / "member_counts"
    counts = polars.read_parquet(counts_path / "*.parquet")
    orphan = counts.head(1).with_columns(
        prev_sdss_id=polars.lit(counts["prev_sdss_id"].max() + 1, dtype=polars.UInt64)
    )
    orphan.write_parquet(counts_path / "orphan.parquet")

    with pytest.raises(Exception, match="neither carried nor retired"):
        xm_2.check_phase_4(n_workers=2)


def test_phase_4_coordinate_shift(tmp_path, make_hats, two_catalogues):
    """Inheritance goes through members, so a small shift keeps every sdss_id."""

    cat_a, cat_b, hats_a, hats_b = two_catalogues
    xm_1 = build_product(tmp_path / "v1", [("cat_a", hats_a), ("cat_b", hats_b)])

    ra, dec = offset_coords(cat_a["ra"].to_numpy(), cat_a["dec"].to_numpy(), 0.1)
    hats_a2 = make_hats("cat_a2", cat_a.with_columns(ra=ra, dec=dec), "a_id")

    xm_2 = build_product(
        tmp_path / "v2",
        [("cat_a", hats_a2), ("cat_b", hats_b)],
        run_id=101,
        phase_4=Phase4Config(previous_product=xm_1.path, rows_per_bucket=20),
    )

    for name, pk in [("cat_a", "a_id"), ("cat_b", "b_id")]:
        assert sdss_ids_by_member(xm_1, name, pk) == sdss_ids_by_member(xm_2, name, pk)


def test_phase_4_new_top_priority_catalogue(tmp_path, make_hats, two_catalogues):
    """A new top-priority catalogue inherits through the members that join it."""

    cat_a, cat_b, hats_a, hats_b = two_catalogues
    xm_1 = build_product(tmp_path / "v1", [("cat_a", hats_a), ("cat_b", hats_b)])

    # The new catalogue shares the positions of A, offset by 0.2 arcsec.
    ra, dec = offset_coords(cat_a["ra"].to_numpy(), cat_a["dec"].to_numpy(), 0.2)
    cat_n = polars.DataFrame({"n_id": numpy.arange(100) + 5000, "ra": ra, "dec": dec})
    hats_n = make_hats("cat_n", cat_n, "n_id")

    xm_2 = build_product(
        tmp_path / "v2",
        [("cat_n", hats_n), ("cat_a", hats_a), ("cat_b", hats_b)],
        run_id=101,
        phase_4=Phase4Config(previous_product=xm_1.path, rows_per_bucket=20),
    )

    prev = set(sdss_ids_by_member(xm_1, "cat_a", "a_id").values())
    prev |= set(sdss_ids_by_member(xm_1, "cat_b", "b_id").values())

    catalog = read_catalog(xm_2)
    kept = prev & set((catalog["catalogid"] % 2**53).to_list())
    assert len(kept) / len(prev) >= 0.99

    # Targets led by the new catalogue carry the sdss_id of their A member.
    assert sdss_ids_by_member(xm_1, "cat_a", "a_id") == sdss_ids_by_member(
        xm_2, "cat_a", "a_id"
    )

    xm_2.check_phase_4()


def test_phase_4_blend(tmp_path, two_catalogues):
    """A larger match radius blends B targets into A targets."""

    _, _, hats_a, hats_b = two_catalogues
    xm_1 = build_product(tmp_path / "v1", [("cat_a", hats_a), ("cat_b", hats_b)])

    xm_2 = build_product(
        tmp_path / "v2",
        [("cat_a", hats_a), ("cat_b", hats_b)],
        run_id=101,
        query_radius=40.0,
        phase_4=Phase4Config(previous_product=xm_1.path, rows_per_bucket=20),
    )

    sdss_a_1 = sdss_ids_by_member(xm_1, "cat_a", "a_id")
    sdss_b_1 = sdss_ids_by_member(xm_1, "cat_b", "b_id")

    assert read_catalog(xm_2).height == 100
    assert sdss_ids_by_member(xm_2, "cat_a", "a_id") == sdss_a_1

    lin = lineage(xm_2)
    blended = lin.filter(polars.col.status == "blended")
    assert blended.height == 50

    # Each odd B target is blended into the A target it now belongs to.
    for b_id in range(1, 100, 2):
        row = blended.filter(polars.col.sdss_id == sdss_b_1[b_id])
        assert row.height == 1
        assert row["related_sdss_id"][0] == sdss_a_1[b_id]

    xm_2.check_phase_4()


def test_phase_4_rekeyed_catalogue(tmp_path, make_hats, two_catalogues):
    """A re-keyed catalogue loses its sdss_ids unless a pk translation is given."""

    _, cat_b, hats_a, hats_b = two_catalogues
    xm_1 = build_product(tmp_path / "v1", [("cat_a", hats_a), ("cat_b", hats_b)])
    sdss_b_1 = sdss_ids_by_member(xm_1, "cat_b", "b_id")

    cat_b2 = cat_b.with_columns(b_id=polars.col.b_id + 1000)
    hats_b2 = make_hats("cat_b2", cat_b2, "b_id")

    # Without a translation the B-led targets vanish.
    xm_2 = build_product(
        tmp_path / "v2",
        [("cat_a", hats_a), ("cat_b2", hats_b2)],
        run_id=101,
        phase_4=Phase4Config(previous_product=xm_1.path, rows_per_bucket=20),
    )

    vanished = lineage(xm_2).filter(polars.col.status == "vanished")
    assert set(vanished["sdss_id"]) == {sdss_b_1[b_id] for b_id in range(1, 100, 2)}

    # With a translation they are carried. The extra row makes the table
    # one-to-many, resolved with order_by.
    table = polars.DataFrame(
        {
            "old": list(range(100)) + [1],
            "new": [i + 1000 for i in range(100)] + [999_999],
            "dist": [0.1] * 100 + [5.0],
        }
    )
    table_path = tmp_path / "translation.parquet"
    table.write_parquet(table_path)

    translation = PkTranslation.model_validate(
        {
            "from": "cat_b",
            "to": "cat_b2",
            "path": table_path,
            "old_column": "old",
            "new_column": "new",
            "order_by": "dist",
        }
    )

    xm_3 = build_product(
        tmp_path / "v3",
        [("cat_a", hats_a), ("cat_b2", hats_b2)],
        run_id=102,
        phase_4=Phase4Config(
            previous_product=xm_1.path,
            pk_translations=[translation],
            rows_per_bucket=20,
        ),
    )

    sdss_b_3 = sdss_ids_by_member(xm_3, "cat_b2", "b_id")
    assert {b_id - 1000: s for b_id, s in sdss_b_3.items()} == sdss_b_1
    assert lineage(xm_3).filter(polars.col.status == "vanished").height == 0

    # The links of the translated rows are flagged and the lead stays the lead.
    links = polars.read_parquet(xm_3.path / "links" / "cat_b2" / "dataset")
    assert links["translated"].all()
    assert links.filter(polars.col.pk % 2 == 1)["prev_was_lead"].all()

    # Without order_by the one-to-many table is an error.
    translation.order_by = None
    xm_4 = XMatch(
        tmp_path / "v4",
        version="test",
        epoch=XMATCH_EPOCH,
        pixelation_order=XMATCH_ORDER,
        run_id=103,
        quiet=True,
        logfile=False,
    )
    xm_4.model.phase_4 = Phase4Config(
        previous_product=xm_1.path,
        pk_translations=[translation],
        rows_per_bucket=20,
    )
    xm_4.add_catalogue(hats_a.path, name="cat_a")
    xm_4.add_catalogue(hats_b2.path, name="cat_b2", skip_phases=[1])
    with pytest.raises(Exception, match="maps to several new pks"):
        xm_4.build_links()


def test_phase_4_incremental(tmp_path, make_hats, two_catalogues):
    """Adding a catalogue to a stabilised product does not change existing IDs."""

    cat_a, _, hats_a, hats_b = two_catalogues

    xm = build_product(tmp_path / "v1", [("cat_a", hats_a)])
    before = sdss_ids_by_member(xm, "cat_a", "a_id")
    cells_before = polars.read_parquet(xm.path / "phase_4_state" / "id_cells.parquet")

    xm.add_catalogue(hats_b.path, name="cat_b", skip_phases=[1])
    xm.run()

    assert sdss_ids_by_member(xm, "cat_a", "a_id") == before

    catalog = read_catalog(xm)
    assert catalog.height == 150
    assert catalog["catalogid"].n_unique() == 150

    cells_after = polars.read_parquet(xm.path / "phase_4_state" / "id_cells.parquet")
    assert cells_after["next_index"].sum() == 150
    assert cells_before["next_index"].sum() == 100

    xm.check_phase_4()


def test_phase_4_bootstrap(tmp_path, make_hats):
    """Bootstrap links from a copy of sdss_id_to_catalog."""

    ra, dec = random_patch(10, 10.0, 10.0)
    cat_a = polars.DataFrame({"a_id": numpy.arange(10), "ra": ra, "dec": dec})
    ra_b, dec_b = offset_coords(ra, dec, 0.3)
    cat_b = polars.DataFrame({"b_id": numpy.arange(10), "ra": ra_b, "dec": dec_b})
    hats_a = make_hats("cat_a", cat_a, "a_id")
    hats_b = make_hats("cat_b", cat_b, "b_id")

    rows = [
        # sdss_id 1 through v1 and v0.5.
        (1, 5001, 31, "gaia", 0, 0, None),
        (1, 3001, 25, "gaia", 0, None, None),
        # The lead table is not in the run: the lead falls back to priority.
        (2, 5002, 31, "tic_v8", 1, 1, 77),
        # n_associated = 2.
        (3, 5003, 31, "gaia", 2, None, None),
        (4, 5003, 31, "gaia", 2, None, None),
        # The lead is the 2MASS row.
        (6, 5006, 31, "twomass", 3, 3, None),
        # Only known through a catalogue not in the run.
        (7, 5007, 31, "tic_v8", None, None, 78),
    ]
    view = polars.DataFrame(
        rows,
        schema={
            "sdss_id": polars.Int64,
            "catalogid": polars.Int64,
            "version_id": polars.Int16,
            "lead": polars.String,
            "gaia__a_id": polars.Int64,
            "twomass__b_id": polars.Int64,
            "tic_v8__id": polars.Int64,
        },
        orient="row",
    )
    view_path = tmp_path / "sdss_id_to_catalog.parquet"
    view.write_parquet(view_path)

    config = Phase4Config(
        bootstrap=BootstrapConfig(
            sdss_id_to_catalog=view_path,
            column_map={
                "gaia__a_id": "cat_a",
                "twomass__b_id": "cat_b",
                "tic_v8__id": "tic_v8",
            },
        ),
        rows_per_bucket=3,
    )

    xm = build_product(
        tmp_path / "xmatch",
        [("cat_a", hats_a), ("cat_b", hats_b)],
        phase_4=config,
    )

    links_a = polars.read_parquet(xm.path / "links" / "cat_a" / "dataset")
    links_b = polars.read_parquet(xm.path / "links" / "cat_b" / "dataset")

    # One row per (pk, sdss_id), with the best source_rank.
    row = links_a.filter(polars.col.pk == 0)
    assert row.height == 1
    assert row["source_rank"][0] == 1
    assert row["prev_was_lead"][0]

    # Lead fallback to the highest priority catalogue in the run.
    assert links_a.filter(polars.col.pk == 1)["prev_was_lead"][0]
    assert not links_b.filter(polars.col.pk == 1)["prev_was_lead"][0]

    # Lead from the lead table.
    assert not links_a.filter(polars.col.pk == 3)["prev_was_lead"][0]
    assert links_b.filter(polars.col.pk == 3)["prev_was_lead"][0]

    sdss_a = sdss_ids_by_member(xm, "cat_a", "a_id")
    assert sdss_a[0] == 1
    assert sdss_a[1] == 2
    assert sdss_a[2] == 3
    assert sdss_a[3] == 6
    assert all(sdss_a[i] >= MINTED_FLAG for i in range(4, 10))

    lin = lineage(xm)
    blended = lin.filter(polars.col.status == "blended")
    assert blended["sdss_id"].to_list() == [4]
    assert blended["related_sdss_id"].to_list() == [3]
    assert 7 not in lin["sdss_id"].to_list()

    assert sorted(lin.filter(polars.col.status == "carried")["sdss_id"]) == [1, 2, 3, 6]

    xm.check_phase_4()


def test_run_phase_4_resumes(tmp_path, two_catalogues):
    """Phase 4 can be run on its own after the catalogues are processed."""

    _, _, hats_a, hats_b = two_catalogues

    xm = XMatch(
        tmp_path / "xmatch",
        version="test",
        epoch=XMATCH_EPOCH,
        pixelation_order=XMATCH_ORDER,
        run_id=XMATCH_RUN_ID,
        quiet=True,
        logfile=False,
    )
    xm.add_catalogue(hats_a.path, name="cat_a")
    xm.add_catalogue(hats_b.path, name="cat_b", skip_phases=[1])

    # Run the catalogues without phase 4.
    xm.run(run_phase_4=False)

    assert xm.has_pending_targets()
    catalog = read_catalog(xm)
    assert (catalog["catalogid"] // 2**53).unique().to_list() == [PROVISIONAL_RUN_ID]

    xm.run_phase_4()
    assert not xm.has_pending_targets()
    xm.check_phase_4()

    # Running it again does nothing.
    xm.run_phase_4()
    assert lineage(xm).height == 150


def test_sdss_id_from_catalogid():
    catalogid = xmatch_lib.compose_catalogid(100, 12345)
    assert xmatch_lib.sdss_id_from_catalogid(catalogid) == 12345


def test_load_refuses_provisional_catalogids(tmp_path):
    pytest.importorskip("psycopg")

    from xmatch_rs.database.load import (
        check_no_provisional_catalogids,
        write_parquet_to_database,
    )

    provisional = (PROVISIONAL_RUN_ID << 53) + 1
    df = polars.DataFrame(
        {
            "catalogid": polars.Series(
                [(100 << 53) + 1, provisional], dtype=polars.UInt64
            )
        }
    )
    path = tmp_path / "catalog.parquet"
    df.write_parquet(path)

    # The check runs before connecting to the database.
    with pytest.raises(ValueError, match="provisional catalogids"):
        write_parquet_to_database(path, "postgresql://localhost:1/none", "catalog")

    # As a signed integer a provisional catalogid is negative.
    with pytest.raises(ValueError, match="provisional catalogids"):
        check_no_provisional_catalogids(
            df.with_columns(
                polars.col.catalogid.cast(polars.Int64, wrap_numerical=True)
            )
        )

    check_no_provisional_catalogids(df.head(1))
    check_no_provisional_catalogids(polars.DataFrame({"other": [1]}))


def test_links_independent_of_buckets(tmp_path, make_hats, two_catalogues):
    """The links and member counts do not depend on the number of buckets."""

    _, cat_b, hats_a, hats_b = two_catalogues
    xm_1 = build_product(tmp_path / "v1", [("cat_a", hats_a), ("cat_b", hats_b)])

    cat_b2 = cat_b.with_columns(b_id=polars.col.b_id + 1000)
    hats_b2 = make_hats("cat_b2", cat_b2, "b_id")

    table = polars.DataFrame(
        {"old": list(range(100)), "new": [i + 1000 for i in range(100)]}
    )
    table.write_parquet(tmp_path / "translation.parquet")
    translation = PkTranslation.model_validate(
        {
            "from": "cat_b",
            "to": "cat_b2",
            "path": tmp_path / "translation.parquet",
            "old_column": "old",
            "new_column": "new",
        }
    )

    xm = XMatch(
        tmp_path / "v2",
        version="test",
        epoch=XMATCH_EPOCH,
        pixelation_order=XMATCH_ORDER,
        run_id=101,
        quiet=True,
        logfile=False,
    )
    xm.add_catalogue(hats_a.path, name="cat_a")
    xm.add_catalogue(hats_b2.path, name="cat_b2", skip_phases=[1])

    def read_links(rows_per_bucket: int):
        xm.model.phase_4 = Phase4Config(
            previous_product=xm_1.path,
            pk_translations=[translation],
            rows_per_bucket=rows_per_bucket,
        )
        assert xm.build_links(overwrite=True, n_workers=4)

        frames = {}
        for name in ["cat_a", "cat_b2"]:
            frames[name] = polars.read_parquet(
                xm.path / "links" / name / "dataset", hive_partitioning=False
            ).sort("pk", "prev_sdss_id")
        frames["counts"] = polars.read_parquet(
            xm.path / "links" / "member_counts"
        ).sort("prev_sdss_id")
        assert not (xm.path / "links" / "_work").exists()
        return frames

    one = read_links(10_000_000)
    many = read_links(7)

    for key in one:
        assert one[key].equals(many[key]), key

    assert one["cat_b2"].height == 100
    assert one["counts"].height == 150

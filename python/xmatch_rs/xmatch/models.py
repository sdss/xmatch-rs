#!/usr/bin/env python
# -*- coding: utf-8 -*-
#
# @Author: José Sánchez-Gallego (gallegoj@uw.edu)
# @Date: 2026-06-11
# @Filename: models.py
# @License: BSD 3-clause (http://www.openleft.org/licenses/BSD-3-Clause)

from __future__ import annotations

import datetime
import pathlib
import re
import warnings
from enum import Enum

from typing import Annotated, Literal

import yaml
from pydantic import (
    BaseModel,
    Field,
    PlainSerializer,
    SerializerFunctionWrapHandler,
    ValidationInfo,
    field_validator,
    model_serializer,
    model_validator,
)

from xmatch_rs import __version__
from xmatch_rs.schema.schema import CoordUnit, EpochFormat
from xmatch_rs.tools import PrettyDumper


__all__ = [
    "XMatchModel",
    "CatalogueModel",
    "PhaseModel",
    "Phase4Config",
    "BootstrapConfig",
    "PkTranslation",
]


#: Run IDs 0-99 are reserved for the pre-v2 cross-matches (v0.1, v0.5, v1, ToOs).
MIN_RUN_ID = 100

#: Largest valid run ID. Larger values make the catalogid negative as a signed integer.
MAX_RUN_ID = 1023


class BootstrapConfig(BaseModel):
    """Configuration to inherit sdss_ids from the SDSS-V cross-matches."""

    sdss_id_to_catalog: Annotated[
        pathlib.Path,
        Field(
            description="Path to a Parquet copy of catalogdb.sdss_id_to_catalog "
            "(a file or a directory of Parquet files)."
        ),
    ]

    column_map: Annotated[
        dict[str, str],
        Field(
            description="Maps view column aliases (e.g., gaia_dr3_source__source_id) "
            "to catalogue names.",
            default_factory=dict,
        ),
    ]


class PkTranslation(BaseModel):
    """A primary-key translation from an old catalogue to a catalogue in the run."""

    model_config = {"populate_by_name": True}

    from_: Annotated[
        str,
        Field(alias="from", description="Old catalogue name."),
    ]

    to: Annotated[
        str,
        Field(description="Catalogue in the run."),
    ]

    path: Annotated[
        pathlib.Path,
        Field(description="Parquet file or directory with the translation table."),
    ]

    old_column: Annotated[
        str,
        Field(description="Column with the primary key in the old catalogue."),
    ]

    new_column: Annotated[
        str,
        Field(description="Column with the primary key in the catalogue in the run."),
    ]

    order_by: Annotated[
        str | None,
        Field(
            description="Column used to pick one match when an old primary key maps "
            "to several new ones. Smaller is better."
        ),
    ] = None

    @model_serializer(mode="wrap")
    def serialize_model(self, handler: SerializerFunctionWrapHandler):
        data = handler(self)
        if "from_" in data:
            data = {"from": data.pop("from_"), **data}
        return data


class Phase4Config(BaseModel):
    """Configuration for the stable catalogids (phase 4)."""

    id_epoch: Annotated[
        float,
        Field(description="Epoch used to mint new sdss_ids. Fixed for good."),
    ] = 2016.0

    bootstrap: Annotated[
        BootstrapConfig | None,
        Field(description="Bootstrap configuration for the first xmatch-rs run."),
    ] = None

    previous_product: Annotated[
        pathlib.Path | None,
        Field(description="Previous xmatch-rs product from which links are built."),
    ] = None

    pk_translations: Annotated[
        list[PkTranslation],
        Field(
            description="Primary-key translations applied to the links.",
            default_factory=list,
        ),
    ]

    vanished_warning_fraction: Annotated[
        float,
        Field(
            description="Fraction of vanished sdss_ids per catalogue above which "
            "a warning is issued."
        ),
    ] = 0.001

    rows_per_bucket: Annotated[
        int,
        Field(
            gt=0,
            description="Approximate number of rows per bucket in the memory-bounded "
            "steps of phase 4. Lower values use less memory and more files.",
        ),
    ] = 10_000_000

    max_rows_in_flight: Annotated[
        int,
        Field(
            gt=0,
            description="Maximum number of rows processed at the same time when "
            "staging, minting and rewriting targets per partition. Bounds the memory "
            "of those steps independently of the number of workers (roughly 30 GB "
            "per 100M rows).",
        ),
    ] = 100_000_000

    n_workers: Annotated[
        int | None,
        Field(
            gt=0,
            description="Number of workers for phase 4. A value passed when running "
            "phase 4 (e.g., the CLI --n-workers option) takes precedence. If neither "
            "is set, one worker per CPU is used.",
        ),
    ] = None

    @model_validator(mode="after")
    def validate_config(self):
        """Validates the configuration."""

        if self.bootstrap is not None and self.previous_product is not None:
            raise ValueError("bootstrap and previous_product are mutually exclusive.")

        froms = [tr.from_ for tr in self.pk_translations]
        for translation in self.pk_translations:
            if translation.to in froms:
                raise ValueError(
                    f"Chained pk_translations are not allowed ({translation.to!r} "
                    "is both a 'to' and a 'from')."
                )

        return self


class XMatchModel(BaseModel):
    """Pydantic model for the XMatch product."""

    version: Annotated[
        str,
        Field(description="Version of the XMatch product."),
    ]

    run_id: Annotated[
        int,
        Field(
            ge=MIN_RUN_ID,
            le=MAX_RUN_ID,
            description="Run ID shared by every catalogue in the product.",
        ),
    ]

    epoch: Annotated[
        float,
        Field(description="The epoch of the coordinates as Julian year."),
    ]

    pixelation_order: Annotated[
        int,
        Field(description="HEALPix order use to pixelate the unit sphere."),
    ]

    phase_4: Annotated[
        Phase4Config | None,
        Field(description="Configuration for the stable catalogids (phase 4)."),
    ] = None

    catalogues: Annotated[
        list[CatalogueModel],
        Field(
            description="List of catalogues included in the XMatch product.",
            default_factory=list,
        ),
    ]

    # Cache the file path.
    _file_path: pathlib.Path | None = None

    @model_validator(mode="before")
    @classmethod
    def migrate_run_id(cls, data):
        """Moves a legacy per-catalogue ``run_id`` to the product level."""

        if not isinstance(data, dict):
            return data

        catalogues = data.get("catalogues") or []
        cat_run_ids: set[int] = set()
        new_catalogues = []
        for cat in catalogues:
            if isinstance(cat, dict) and "run_id" in cat:
                cat = dict(cat)
                cat_run_ids.add(cat.pop("run_id"))
            new_catalogues.append(cat)

        if len(cat_run_ids) == 0:
            return data

        data = dict(data)
        data["catalogues"] = new_catalogues

        if data.get("run_id") is None:
            if len(cat_run_ids) > 1:
                raise ValueError(
                    f"The catalogues have different run_ids ({sorted(cat_run_ids)}). "
                    "All catalogues in a product must share the same run_id."
                )
            data["run_id"] = cat_run_ids.pop()
        elif cat_run_ids != {data["run_id"]}:
            raise ValueError(
                "The catalogues define a run_id that does not match the "
                f"product run_id {data['run_id']}."
            )

        return data

    @classmethod
    def read(cls, path: str | pathlib.Path) -> XMatchModel:
        """Reads the XMatch model from a YAML file.

        Parameters
        ----------
        path
            The path to the input YAML file.

        Returns
        -------
        XMatchModel
            The XMatch model read from the file.

        """

        path = pathlib.Path(path)

        with open(path, "r") as f:
            data = yaml.safe_load(f)

        obj = cls.model_validate(data)
        obj._file_path = path

        return obj

    def write(self, path: str | pathlib.Path | None = None):
        """Writes the XMatch model to a YAML file.

        Parameters
        ----------
        path
            The path to the output YAML file.

        """

        if path is None:
            if self._file_path is None:
                raise ValueError("No file path specified for writing the model.")
            path = self._file_path

        path = pathlib.Path(path)

        with open(path, "w") as f:
            f.write("# This file was generated by xmatch_rs. Do not edit manually.\n\n")
            yaml.dump(
                self.model_dump(mode="json", exclude_none=False, by_alias=True),
                stream=f,
                Dumper=PrettyDumper,
                sort_keys=False,
                indent=2,
                default_flow_style=False,
                allow_unicode=True,
            )

        self._file_path = path

    def list_catalogue_names(self) -> list[str]:
        """Returns a list of the names of the catalogues included in the model."""

        return [catalogue.name for catalogue in self.catalogues]

    def get_catalogue(self, catalogue_name: str) -> CatalogueModel:
        """Returns the catalogue with the specified name."""

        for catalogue in self.catalogues:
            if catalogue.name == catalogue_name:
                return catalogue

        raise ValueError(f"Catalogue {catalogue_name!r} not found.")


class CatalogueModel(BaseModel):
    """Pydantic model for a catalogue included in the XMatch product."""

    name: Annotated[
        str,
        Field(description="Name of the catalogue."),
    ]

    plan: Annotated[
        str | None,
        Field(description="The plan used to cross-match this catalogue.", default=None),
    ]

    hats_path: Annotated[
        pathlib.Path,
        Field(description="Path to the HATS collection for this catalogue."),
    ]

    xmatch_rs_version: Annotated[
        str,
        Field(description="Version of xmatch_rs used to cross-match this catalogue."),
    ] = __version__ if __version__ is not None else "unknown"

    added_on: Annotated[
        datetime.datetime,
        Field(description="The date and time when this catalogue was added."),
        PlainSerializer(lambda dt: dt.strftime("%Y-%m-%d %H:%M:%S"), return_type=str),
    ] = datetime.datetime.now(tz=datetime.timezone.utc)

    complete: Annotated[
        bool,
        Field(description="Whether the cross-match for this catalogue is complete."),
    ] = False

    primary_key: Annotated[
        str,
        Field(description="The primary key column for the catalogue."),
    ]

    ra_column: Annotated[
        str,
        Field(description="The RA column in the catalogue (in degrees)."),
    ]

    ra_column_unit: Annotated[
        CoordUnit,
        Field(description="The unit of the RA column."),
    ] = CoordUnit.DEGREES

    dec_column: Annotated[
        str,
        Field(description="The Dec column in the catalogue."),
    ]

    dec_column_unit: Annotated[
        CoordUnit,
        Field(description="The unit of the Dec column."),
    ] = CoordUnit.DEGREES

    pmra_column: Annotated[
        str | None,
        Field(description="The proper motion in RA column."),
    ] = None

    pmra_is_cosdec: Annotated[
        bool | None,
        Field(
            description="Whether the proper motion in RA column has already been "
            "deprojected by multiplying by cos(dec)."
        ),
    ] = None

    pmdec_column: Annotated[
        str | None,
        Field(description="The proper motion in Dec column."),
    ] = None

    epoch: Annotated[
        float | None,
        Field(description="The epoch of the coordinates as Julian year."),
    ] = None

    epoch_format: Annotated[
        EpochFormat | None,
        Field(description="The format of the epoch."),
    ] = None

    epoch_column: Annotated[
        str | None,
        Field(description="The column containing the epoch of the coordinates."),
    ] = None

    parallax_column: Annotated[
        str | None,
        Field(description="The column containing the parallax of the sources."),
    ] = None

    phases: Annotated[
        list[PhaseModel],
        Field(
            description="List of cross-match phases run for this cataloge.",
            default_factory=list,
        ),
    ]

    def get_phase(self, phase_number: int) -> PhaseModel | None:
        """Returns the phase model for a given phase number."""

        for phase in self.phases:
            if phase.phase == phase_number:
                return phase

        return None

    def add_phase(self, phase_model: PhaseModel | list[PhaseModel]):
        """Adds or updates a phase model to the catalogue model."""

        if isinstance(phase_model, (list, tuple)):
            for model in phase_model:
                self.add_phase(model)
            return

        if self.get_phase(phase_model.phase) is not None:
            self.delete_phase(phase_model.phase)

        self.phases.append(phase_model)

        # Reorder phases by phase number
        self.phases.sort(key=lambda p: p.phase)

    def delete_phase(self, phase_number: int | list[int]):
        """Deletes the phase model for a given phase number."""

        if isinstance(phase_number, (list, tuple)):
            for num in phase_number:
                self.delete_phase(num)
            return

        self.phases = [phase for phase in self.phases if phase.phase != phase_number]

        # Reorder phases by phase number
        self.phases.sort(key=lambda p: p.phase)


class PhaseModel(BaseModel):
    """Pydantic model for a cross-match phase run for a catalogue."""

    phase: Annotated[
        int,
        Field(description="The phase number."),
    ]

    complete: Annotated[
        bool,
        Field(description="Whether this phase is complete."),
    ] = False

    n_workers: Annotated[
        int | None,
        Field(description="The number of workers used for this phase."),
    ] = None

    n_matched: Annotated[
        int | None,
        Field(description="The number of lefts matched in this phase."),
    ] = None

    join_paths: Annotated[
        list[JoinPathModel],
        Field(
            description="List of join paths used in phase 1.",
            default_factory=list,
        ),
    ]

    query_radius: Annotated[
        float | None,
        Field(
            description="The query radius used in phase 2, in arcseconds.",
            validate_default=True,
        ),
    ] = None

    phase_2_ignore: Annotated[
        list[str],
        Field(
            description="List of catalogues to ignore in phase 2.",
            default_factory=list,
            exclude_if=lambda value: len(value) == 0,
        ),
    ]

    skip: Annotated[
        bool,
        Field(description="Whether to skip this phase."),
    ] = False

    @field_validator("join_paths", mode="before")
    @classmethod
    def validate_join_paths(cls, v, info: ValidationInfo):
        """Validator for the ``join_paths`` field."""

        phase = info.data.get("phase")

        if not isinstance(v, list):
            raise ValueError("join_paths must be a list.")

        if phase != 1 and len(v) > 0:
            raise ValueError("join_paths is only allowed for phase 1.")

        return v

    @field_validator("query_radius", mode="before")
    @classmethod
    def validate_query_radius(cls, v, info: ValidationInfo):
        """Validator for the ``query_radius`` field."""

        phase = info.data.get("phase")

        if v is not None and phase != 2:
            raise ValueError("query_radius is only allowed for phase 2.")

        if phase == 2 and v is None:
            raise ValueError("query_radius is required for phase 2.")

        return v

    @model_serializer(mode="wrap")
    def serialize_model(
        self,
        handler: SerializerFunctionWrapHandler,
    ) -> dict[str, object]:
        """Custom serializer for the phase model.

        Skips null fields.

        """

        data = handler(self)
        phase = data.get("phase")

        if data["n_matched"] is None:
            del data["n_matched"]

        if phase != 1 and data["join_paths"] == []:
            del data["join_paths"]

        if phase != 2 and data["query_radius"] is None:
            del data["query_radius"]

        return data


class JoinType(str, Enum):
    COLUMN = "column"
    JOIN_TABLE = "join_table"


class JoinDirection(str, Enum):
    LEFT_TO_RIGHT = "left_to_right"
    RIGHT_TO_LEFT = "right_to_left"


class JoinPathModel(BaseModel):
    """Pydantic model for a join path used in phase 1."""

    join_type: Annotated[
        JoinType,
        Field(
            description="The type of join used. Can be 'column' to use an existing "
            "column in the catalogue being cross-matched, or 'join_table' to use an "
            "external relational table."
        ),
    ] = JoinType.COLUMN

    join_direction: Annotated[
        JoinDirection,
        Field(
            description="The direction of the join. Can be 'left_to_right' or "
            "'right_to_left'."
        ),
    ] = JoinDirection.LEFT_TO_RIGHT

    left_catalogue: Annotated[
        str,
        Field(
            description="The name of the original, source catalogue. Must be a "
            "catalogue that has already been cross-matched."
        ),
    ]

    left_on: Annotated[
        str,
        Field(
            description="The name of the column in the left catalogue "
            "to use for the join."
        ),
    ]

    right_on: Annotated[
        str,
        Field(description="The name of the column in the catalogue being processed."),
    ]

    join_table_path: Annotated[
        str | pathlib.Path | None,
        Field(
            description="The path on disk to the join table to use for the join. "
            "Must be readable using polars.scan_parquet. Only required if "
            "join_type is 'join_table'."
        ),
    ] = None

    join_table_left_on: Annotated[
        str | None,
        Field(
            description="The name of the column in the join table to join "
            "with the 'left_on' column. Only required if join_type is 'join_table'."
        ),
    ] = None

    join_table_right_on: Annotated[
        str | None,
        Field(
            description="The name of the column in the join table to join "
            "with the 'right_on' column. Only required if join_type is 'join_table'."
        ),
    ] = None

    join_table_type: Annotated[
        Literal["gaia_neighbourhood", "gaia_best_neighbour"] | None,
        Field(
            description="The type of join table. Only required if join_type is "
            "'join_table'. Accepted values are null for a normal join table, "
            "'gaia_neighbourhood', or 'gaia_best_neighbour'. For the Gaia types, "
            "a target may be matched to several catalogids and only one is marked "
            "as best: the one with the highest 'score' for 'gaia_neighbourhood' and "
            "the one with the smallest 'angular_distance' for 'gaia_best_neighbour' "
            "(ties are broken by the lowest catalogid). The join table must contain "
            "that column."
        ),
    ] = None

    use_partitioning: Annotated[
        bool,
        Field(description="Whether to process the join path using partitioning."),
    ] = True

    @field_validator(
        "left_on",
        "right_on",
        "join_table_left_on",
        "join_table_right_on",
        mode="before",
    )
    @classmethod
    def validate_column(cls, v: str | None, info: ValidationInfo):
        """Validator for the ``join_paths`` field."""

        if v is None:
            if info.field_name in ["left_on", "right_on"]:
                raise ValueError(f"{info.field_name} is required.")
            else:
                return v

        if not re.match(r"^[a-zA-Z_][a-zA-Z0-9_]*$", v):
            raise ValueError(f"Invalid column: {v!r}.")

        return v

    @model_validator(mode="after")
    def validate_join_path_model(self):
        """Validator the join path model."""

        if self.join_type == "join_table":
            if not self.join_table_path:
                raise ValueError(
                    "join_table_path is required when join_type is 'join_table'."
                )

            if not self.join_table_left_on:
                raise ValueError(
                    "join_table_left_on is required when join_type is 'join_table'."
                )

            if not self.join_table_right_on:
                raise ValueError(
                    "join_table_right_on is required when join_type is 'join_table'."
                )

        else:
            if self.join_table_path:
                warnings.warn(
                    "join_table_path is ignored when join_type is 'column'.",
                    UserWarning,
                )

            if self.join_table_left_on:
                warnings.warn(
                    "join_table_left_on is ignored when join_type is 'column'.",
                    UserWarning,
                )

            if self.join_table_right_on:
                warnings.warn(
                    "join_table_right_on is ignored when join_type is 'column'.",
                    UserWarning,
                )

        return self

    @field_validator("join_table_path")
    @classmethod
    def validate_join_table_path(
        cls,
        v: str | pathlib.Path | None,
    ) -> pathlib.Path | None:
        """Validator for the ``join_table_path`` field."""

        if v is None:
            return v

        path = pathlib.Path(v)

        if not path.exists():
            raise ValueError(f"join_table_path does not exist: {path}")

        return path

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


def _check_finite(val: float, name: str) -> float:
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {val!r}")
    return float(val)


class Point2D(BaseModel):
    """2D point in rectified foil coordinates (origin top-left, +x right, +y down)."""

    model_config = ConfigDict(frozen=True)

    x: float
    y: float

    @field_validator("x", "y")
    @classmethod
    def _validate_finite(cls, v: float) -> float:
        return _check_finite(v, "coordinate")


class Polygon2D(BaseModel):
    """Closed simple polygon represented by >= 3 ordered vertices."""

    model_config = ConfigDict(frozen=True)

    points: list[Point2D] = Field(min_length=3)


class Box2D(BaseModel):
    """Gemini normalized bounding box [y0, x0, y1, x1] in [0, 1000] (Report p. 6)."""

    model_config = ConfigDict(frozen=True)

    y0: float
    x0: float
    y1: float
    x1: float

    @field_validator("y0", "x0", "y1", "x1")
    @classmethod
    def _validate_range(cls, v: float) -> float:
        v = _check_finite(v, "box_2d")
        if v < 0.0 or v > 1000.0:
            raise ValueError(f"box_2d coordinate must be in [0, 1000], got {v}")
        return v

    @model_validator(mode="after")
    def _validate_ordered(self) -> Box2D:
        if not (self.y0 < self.y1):
            raise ValueError(f"box_2d requires y0 < y1, got {self.y0} >= {self.y1}")
        if not (self.x0 < self.x1):
            raise ValueError(f"box_2d requires x0 < x1, got {self.x0} >= {self.x1}")
        return self

    def as_list(self) -> list[float]:
        """Return canonical Gemini [y0, x0, y1, x1] ordering."""
        return [self.y0, self.x0, self.y1, self.x1]

    def to_pixel_bounds(self, width: float, height: float) -> tuple[float, float, float, float]:
        """Scale normalized box to (x0_px, y0_px, x1_px, y1_px) on an unpadded view (Report p. 6)."""
        if width <= 0 or height <= 0:
            raise ValueError("width and height must be strictly positive")
        return (
            self.x0 * width / 1000.0,
            self.y0 * height / 1000.0,
            self.x1 * width / 1000.0,
            self.y1 * height / 1000.0,
        )


class Transform2D(BaseModel):
    """3x3 planar homography matrix stored row-major (9 finite entries)."""

    model_config = ConfigDict(frozen=True)

    matrix: list[float] = Field(min_length=9, max_length=9)

    @field_validator("matrix")
    @classmethod
    def _validate_matrix(cls, vals: list[float]) -> list[float]:
        return [_check_finite(v, "matrix entry") for v in vals]

    @classmethod
    def identity(cls) -> Transform2D:
        return cls(matrix=[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0])


class GridShape(BaseModel):
    """Optional regular r x c grid metadata (None for irregular/arbitrary cell graphs)."""

    model_config = ConfigDict(frozen=True)

    rows: int = Field(ge=1)
    cols: int = Field(ge=1)


class CellGeometry(BaseModel):
    """One blister pocket cell owning its pocket keep-out and inter-pocket foil."""

    model_config = ConfigDict(frozen=True)

    cell_id: str = Field(min_length=1)
    row: int | None = Field(default=None, ge=0)
    col: int | None = Field(default=None, ge=0)
    polygon: Polygon2D
    pocket_keep_out: Polygon2D | None = None
    label: str | None = None


class SeamPolyline(BaseModel):
    """Shared-edge seam segment between two neighboring cells."""

    model_config = ConfigDict(frozen=True)

    seam_id: str = Field(min_length=1)
    cell_a: str = Field(min_length=1)
    cell_b: str = Field(min_length=1)
    points: list[Point2D] = Field(min_length=2)
    allowed: bool = True
    exposed_access: bool = True
    kerf_width: float = Field(default=0.0, ge=0.0)
    uncertainty_band: float = Field(default=0.0, ge=0.0)


class StripGeometry(BaseModel):
    """Grid-agnostic blister-strip topology and polygon representation (Report p. 5, 10).

    Supports arbitrary r x c grids as well as irregular non-grid cell graphs.
    """

    model_config = ConfigDict(frozen=True)

    geometry_id: str = Field(min_length=1)
    unit: Literal["mm", "um", "px", "normalized"] = "mm"
    oriented_outline: Polygon2D
    grid_shape: GridShape | None = None
    cells: list[CellGeometry] = Field(min_length=1)
    neighbor_pairs: list[tuple[str, str]] = Field(default_factory=list)
    seam_polylines: list[SeamPolyline] = Field(default_factory=list)
    path_policy: str = "unrestricted_shared_edge"
    default_loss_band: float = Field(default=0.0, ge=0.0)
    pre_existing_edges: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_graph_integrity(self) -> StripGeometry:
        ids = [c.cell_id for c in self.cells]
        if len(ids) != len(set(ids)):
            raise ValueError("StripGeometry contains duplicate cell_id entries")
        valid_ids = set(ids)
        for a, b in self.neighbor_pairs:
            if a == b:
                raise ValueError(f"Self-loop neighbor pair not allowed: ({a!r}, {b!r})")
            if a not in valid_ids or b not in valid_ids:
                raise ValueError(f"Neighbor pair ({a!r}, {b!r}) references unknown cell_id")
        for seam in self.seam_polylines:
            if seam.cell_a not in valid_ids or seam.cell_b not in valid_ids:
                raise ValueError(
                    f"Seam {seam.seam_id!r} references unknown cell ({seam.cell_a!r}, {seam.cell_b!r})"
                )
        return self

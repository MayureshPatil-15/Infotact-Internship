"""Day 01: Core Mesh Configuration, Coordinate Frames, and Domain Types.

Defines the canonical physical constants, right-handed turbine blade coordinate
conventions shared across Members 1-4, bounding-box math, and typed exceptions
used by the entire 30-day Aero Twin data & meshing pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple
import numpy as np


class AeroTwinDataError(Exception):
    """Base exception for all Aero Twin data ingestion and meshing errors."""


class MeshFormatError(AeroTwinDataError):
    """Raised when an input CAD file cannot be parsed or uses an unsupported format."""


class MeshValidationError(AeroTwinDataError):
    """Raised when a loaded CAD mesh fails topology or manifoldness constraints."""


class CoordinateAlignmentError(AeroTwinDataError):
    """Raised when mesh geometry cannot be aligned to the canonical PDE frame."""


@dataclass(frozen=True)
class PhysicalConstants:
    """Reference thermodynamic & Inconel-718 material constants for Aero Twin."""

    ambient_temp_k: float = 300.0
    combustion_gas_temp_k: float = 1450.0
    coolant_temp_k: float = 650.0
    inconel_718_k_w_mk: float = 11.4
    inconel_718_rho_kg_m3: float = 8190.0
    inconel_718_cp_j_kgk: float = 435.0

    @property
    def thermal_diffusivity_m2_s(self) -> float:
        """Compute thermal diffusivity alpha = k / (rho * cp)."""
        return self.inconel_718_k_w_mk / (
            self.inconel_718_rho_kg_m3 * self.inconel_718_cp_j_kgk
        )


@dataclass(frozen=True)
class CoordinateFrameSpec:
    """Canonical right-handed coordinate frame shared with PINN and Three.js teams.

    Axes convention:
      +X: Chordwise direction (0.0 at leading edge -> chord at trailing edge)
      +Y: Thickness / pitchwise direction (+Y suction side, -Y pressure side)
      +Z: Spanwise direction (0.0 at blade root -> span at blade tip)
    """

    chord_axis: int = 0
    thickness_axis: int = 1
    span_axis: int = 2
    reference_chord_m: float = 0.12
    reference_span_m: float = 0.28
    normalized_chord: float = 1.0
    t_min_s: float = 0.0
    t_max_s: float = 10.0

    def validate(self) -> None:
        """Verify axis permutation and temporal bounds."""
        axes = (self.chord_axis, self.thickness_axis, self.span_axis)
        if sorted(axes) != [0, 1, 2]:
            raise CoordinateAlignmentError(f"Axes must be a permutation of (0,1,2), got {axes}.")
        if self.t_max_s <= self.t_min_s:
            raise CoordinateAlignmentError("t_max_s must be strictly greater than t_min_s.")
        if self.normalized_chord <= 0.0 or self.reference_chord_m <= 0.0:
            raise CoordinateAlignmentError("Chord lengths must be positive.")


@dataclass(frozen=True)
class MeshBoundingBox:
    """Axis-aligned 3D bounding box with containment and volume utilities."""

    min_corner: Tuple[float, float, float]
    max_corner: Tuple[float, float, float]

    @classmethod
    def from_vertices(cls, vertices: np.ndarray) -> "MeshBoundingBox":
        """Build bounding box from an (N, 3) vertex array."""
        pts = ensure_float_array(vertices, expected_cols=3)
        if pts.shape[0] == 0:
            raise MeshValidationError("Cannot compute bounding box of empty vertex array.")
        mins = tuple(float(v) for v in np.min(pts, axis=0))
        maxs = tuple(float(v) for v in np.max(pts, axis=0))
        return cls(min_corner=mins, max_corner=maxs)

    @property
    def extents(self) -> Tuple[float, float, float]:
        """Return (dx, dy, dz) side lengths."""
        return (
            self.max_corner[0] - self.min_corner[0],
            self.max_corner[1] - self.min_corner[1],
            self.max_corner[2] - self.min_corner[2],
        )

    @property
    def center(self) -> Tuple[float, float, float]:
        """Return geometric midpoint (cx, cy, cz)."""
        return (
            0.5 * (self.min_corner[0] + self.max_corner[0]),
            0.5 * (self.min_corner[1] + self.max_corner[1]),
            0.5 * (self.min_corner[2] + self.max_corner[2]),
        )

    @property
    def diagonal(self) -> float:
        """Return Euclidean diagonal length."""
        dx, dy, dz = self.extents
        return float(np.sqrt(dx * dx + dy * dy + dz * dz))

    def contains(self, points: np.ndarray, tol: float = 1e-9) -> np.ndarray:
        """Return boolean mask of shape (M,) for points inside the AABB."""
        pts = ensure_float_array(points, expected_cols=3)
        lo = np.asarray(self.min_corner, dtype=np.float64) - tol
        hi = np.asarray(self.max_corner, dtype=np.float64) + tol
        return np.all((pts >= lo) & (pts <= hi), axis=1)


@dataclass(frozen=True)
class SpatialGridSpec:
    """Configuration for 3D spatial and temporal grid generation."""

    nx: int = 32
    ny: int = 16
    nz: int = 48
    nt: int = 101
    padding_ratio: float = 0.05
    include_cooling_cavities: bool = True

    def validate(self) -> None:
        """Validate grid resolution parameters."""
        if min(self.nx, self.ny, self.nz) < 4:
            raise ValueError("Spatial grid dimensions (nx, ny, nz) must each be >= 4.")
        if self.nt < 2:
            raise ValueError("Temporal grid count nt must be >= 2.")
        if self.padding_ratio < 0.0:
            raise ValueError("padding_ratio must be non-negative.")


@dataclass
class BladeGeometryMetadata:
    """Summary metadata attached to normalized turbine blade assets."""

    mesh_id: str
    source_format: str
    vertex_count: int
    face_count: int
    is_watertight: bool
    is_manifold: bool
    surface_area: float
    signed_volume: float
    bounding_box: MeshBoundingBox
    normalized: bool = False
    tags_present: Tuple[str, ...] = field(default_factory=tuple)


def ensure_float_array(
    arr: np.ndarray,
    expected_cols: int = 3,
    dtype: np.dtype = np.float64,
) -> np.ndarray:
    """Validate and coerce an array into contiguous 2D float shape (N, expected_cols)."""
    out = np.ascontiguousarray(arr, dtype=dtype)
    if out.ndim != 2 or out.shape[1] != expected_cols:
        raise MeshValidationError(
            f"Expected 2D array with {expected_cols} columns, got shape {out.shape}."
        )
    if not np.all(np.isfinite(out)):
        raise MeshValidationError("Array contains NaN or Inf values.")
    return out


def ensure_index_array(arr: np.ndarray, expected_cols: int = 3) -> np.ndarray:
    """Validate and coerce an integer connectivity array into shape (F, expected_cols)."""
    out = np.ascontiguousarray(arr, dtype=np.int64)
    if out.ndim != 2 or out.shape[1] != expected_cols:
        raise MeshValidationError(
            f"Expected 2D index array with {expected_cols} columns, got shape {out.shape}."
        )
    if out.size > 0 and np.min(out) < 0:
        raise MeshValidationError("Index array cannot contain negative indices.")
    return out


if __name__ == "__main__":
    constants = PhysicalConstants()
    frame = CoordinateFrameSpec()
    frame.validate()
    grid_spec = SpatialGridSpec()
    grid_spec.validate()

    sample_pts = np.array([[0.0, -0.02, 0.0], [1.0, 0.02, 2.33]], dtype=np.float64)
    bbox = MeshBoundingBox.from_vertices(sample_pts)
    inside = bbox.contains(np.array([[0.5, 0.0, 1.0], [1.5, 0.0, 1.0]]))

    assert inside.tolist() == [True, False]
    assert np.isclose(constants.thermal_diffusivity_m2_s, 11.4 / (8190.0 * 435.0))
    print(f"[Day 01] OK | alpha={constants.thermal_diffusivity_m2_s:.3e} m^2/s | bbox={bbox.extents}")

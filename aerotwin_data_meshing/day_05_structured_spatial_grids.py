"""Day 05: Structured 3D Spatial Grids, Temporal Grids & Ray-Cast Solid Masking.

Builds Cartesian and cylindrical 3D spatial coordinate grids (x, y, z) and
10-second temporal grids (t), plus a vectorized Möller-Trumbore ray-triangle
classifier to mask points inside the solid blade (excluding cooling cavities).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Tuple
import numpy as np

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aerotwin_data_meshing.day_01_project_config_and_schemas import (
    CoordinateFrameSpec,
    SpatialGridSpec,
    ensure_float_array,
)
from aerotwin_data_meshing.day_02_parametric_blade_cad import (
    export_blade_mesh,
    generate_turbine_blade_mesh,
)
from aerotwin_data_meshing.day_03_cad_loader_and_validator import load_cad_mesh
from aerotwin_data_meshing.day_04_mesh_repair_and_normalization import (
    NormalizedBladeMesh,
    normalize_for_pinn_and_threejs,
)


@dataclass
class StructuredGridData:
    """3D Cartesian spatial grid, inside-blade solid mask, SDF proxy, and time grid."""

    grid_x: np.ndarray
    grid_y: np.ndarray
    grid_z: np.ndarray
    coords_flat: np.ndarray
    inside_mask: np.ndarray
    sdf_approx: np.ndarray
    t_grid: np.ndarray
    spec: SpatialGridSpec


def ray_cast_inside_mask(
    points: np.ndarray,
    vertices: np.ndarray,
    faces: np.ndarray,
    chunk_size: int = 2048,
) -> np.ndarray:
    """Classify points inside a closed mesh via vectorized Moller-Trumbore parity.

    Uses a slightly perturbed +X ray direction to avoid coplanar/edge hits.
    Points inside internal cooling cavities cross an even number of walls and
    are accurately marked False (outside solid metal).
    """
    pts = ensure_float_array(points, 3)
    tris = vertices[faces]  # (F, 3, 3)
    v0 = tris[:, 0, :]
    e1 = tris[:, 1, :] - v0
    e2 = tris[:, 2, :] - v0

    # Irrationally perturbed direction prevents hitting mesh edges/vertices exactly
    ray_dir = np.array([1.0, 1.37e-5, 2.71e-5], dtype=np.float64)
    ray_dir /= np.linalg.norm(ray_dir)

    pvec = np.cross(ray_dir, e2)  # (F, 3)
    det = np.einsum("ij,ij->i", e1, pvec)  # (F,)
    valid_det = np.abs(det) > 1e-12
    inv_det = np.where(valid_det, 1.0 / np.where(valid_det, det, 1.0), 0.0)

    inside = np.zeros(pts.shape[0], dtype=bool)
    for start in range(0, pts.shape[0], chunk_size):
        end = min(start + chunk_size, pts.shape[0])
        p_chunk = pts[start:end]  # (C, 3)
        tvec = p_chunk[:, None, :] - v0[None, :, :]  # (C, F, 3)
        u = np.einsum("cfi,fi->cf", tvec, pvec) * inv_det[None, :]
        qvec = np.cross(tvec, e1[None, :, :])
        v = np.einsum("cfi,i->cf", qvec, ray_dir) * inv_det[None, :]
        t_dist = np.einsum("cfi,fi->cf", qvec, e2) * inv_det[None, :]

        hits = (
            valid_det[None, :]
            & (u >= 0.0)
            & (v >= 0.0)
            & ((u + v) <= 1.0)
            & (t_dist > 1e-9)
        )
        inside[start:end] = (np.sum(hits, axis=1) % 2) == 1
    return inside


def estimate_signed_distance(
    points: np.ndarray,
    vertices: np.ndarray,
    faces: np.ndarray,
    inside_mask: np.ndarray,
    chunk_size: int = 2048,
) -> np.ndarray:
    """Estimate signed distance (negative inside solid, positive outside)."""
    pts = ensure_float_array(points, 3)
    tri_centroids = np.mean(vertices[faces], axis=1)
    min_dist = np.empty(pts.shape[0], dtype=np.float64)

    for start in range(0, pts.shape[0], chunk_size):
        end = min(start + chunk_size, pts.shape[0])
        diff = pts[start:end, None, :] - tri_centroids[None, :, :]
        d2 = np.einsum("cfi,cfi->cf", diff, diff)
        min_dist[start:end] = np.sqrt(np.min(d2, axis=1))

    return np.where(inside_mask, -min_dist, min_dist)


def generate_structured_spatial_grid(
    mesh: NormalizedBladeMesh,
    spec: SpatialGridSpec | None = None,
    frame: CoordinateFrameSpec | None = None,
) -> StructuredGridData:
    """Generate padded 3D Cartesian spatial grid, solid mask, SDF, and time grid."""
    spec = spec or SpatialGridSpec()
    spec.validate()
    frame = frame or CoordinateFrameSpec()
    frame.validate()

    bbox = mesh.metadata.bounding_box
    dx, dy, dz = bbox.extents
    pad = spec.padding_ratio
    xs = np.linspace(bbox.min_corner[0] - pad * dx, bbox.max_corner[0] + pad * dx, spec.nx)
    ys = np.linspace(bbox.min_corner[1] - pad * dy, bbox.max_corner[1] + pad * dy, spec.ny)
    zs = np.linspace(bbox.min_corner[2] - pad * dz, bbox.max_corner[2] + pad * dz, spec.nz)

    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    coords_flat = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])

    in_box = bbox.contains(coords_flat, tol=1e-7)
    inside_mask = np.zeros(coords_flat.shape[0], dtype=bool)
    if np.any(in_box):
        inside_mask[in_box] = ray_cast_inside_mask(
            coords_flat[in_box], mesh.vertices, mesh.faces
        )

    sdf = estimate_signed_distance(coords_flat, mesh.vertices, mesh.faces, inside_mask)
    t_grid = np.linspace(frame.t_min_s, frame.t_max_s, spec.nt, dtype=np.float64)

    return StructuredGridData(
        grid_x=gx,
        grid_y=gy,
        grid_z=gz,
        coords_flat=coords_flat,
        inside_mask=inside_mask,
        sdf_approx=sdf,
        t_grid=t_grid,
        spec=spec,
    )


def generate_cylindrical_blade_grid(
    mesh: NormalizedBladeMesh,
    nr: int = 12,
    ntheta: int = 24,
    nz: int = 20,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate cylindrical (r, theta, z) points mapped to Cartesian (x, y, z) around blade axis."""
    if min(nr, ntheta, nz) < 4:
        raise ValueError("Cylindrical grid dimensions must be >= 4.")
    bbox = mesh.metadata.bounding_box
    cx, cy, _ = bbox.center
    r_max = 0.5 * float(np.hypot(bbox.extents[0], bbox.extents[1])) * 1.05
    r = np.linspace(0.02 * r_max, r_max, nr)
    theta = np.linspace(0.0, 2.0 * np.pi, ntheta, endpoint=False)
    z = np.linspace(bbox.min_corner[2], bbox.max_corner[2], nz)

    rr, tt, zz = np.meshgrid(r, theta, z, indexing="ij")
    x = cx + rr * np.cos(tt)
    y = cy + rr * np.sin(tt)
    xyz = np.column_stack([x.ravel(), y.ravel(), zz.ravel()])
    inside = ray_cast_inside_mask(xyz, mesh.vertices, mesh.faces)
    return xyz, inside


if __name__ == "__main__":
    import tempfile

    verts, tris = generate_turbine_blade_mesh()
    with tempfile.TemporaryDirectory() as tmpdir:
        obj_p = export_blade_mesh(Path(tmpdir) / "blade.obj", verts, tris)
        norm = normalize_for_pinn_and_threejs(load_cad_mesh(obj_p))
        spec = SpatialGridSpec(nx=24, ny=12, nz=28, nt=101)
        sgrid = generate_structured_spatial_grid(norm, spec)
        cyl_pts, cyl_in = generate_cylindrical_blade_grid(norm, nr=8, ntheta=16, nz=12)
        n_in = int(np.sum(sgrid.inside_mask))
        assert n_in > 0 and sgrid.t_grid.shape == (101,)
        assert np.all(sgrid.sdf_approx[sgrid.inside_mask] <= 0.0)
        print(
            f"[Day 05] OK | grid_pts={sgrid.coords_flat.shape[0]} inside={n_in} | "
            f"cyl_inside={int(np.sum(cyl_in))}/{cyl_pts.shape[0]} | t=[{sgrid.t_grid[0]}, {sgrid.t_grid[-1]}]s"
        )

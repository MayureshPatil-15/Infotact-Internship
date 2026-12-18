"""Day 08: Uniform Interior & Area-Weighted Boundary Collocation Sampler.

Generates uniform random 3D collocation points inside the solid blade volume
(both exact Dirichlet-barycentric tetrahedral sampling and ray-cast rejection)
plus area-weighted uniform samples across tagged boundary surface patches.
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Dict, Tuple
import numpy as np

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aerotwin_data_meshing.day_01_project_config_and_schemas import (
    CollocationBatchSchema,
    CoordinateFrameSpec,
    MeshValidationError,
    SpatialGridSpec,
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
from aerotwin_data_meshing.day_05_structured_spatial_grids import (
    generate_structured_spatial_grid,
    ray_cast_inside_mask,
)
from aerotwin_data_meshing.day_06_unstructured_tet_and_surface_mesh import (
    UnstructuredVolumeMesh,
    generate_unstructured_tet_mesh,
)
from aerotwin_data_meshing.day_07_boundary_surface_tagging import (
    BoundaryTaggingResult,
    tag_blade_boundary_surfaces,
)


def sample_interior_uniform_tet(
    vol_mesh: UnstructuredVolumeMesh,
    n_points: int,
    seed: int = 42,
) -> np.ndarray:
    """Sample n_points uniformly inside the tetrahedral volume using Dirichlet(1,1,1,1)."""
    if n_points <= 0:
        raise ValueError("n_points must be positive.")
    total_vol = float(np.sum(vol_mesh.tet_volumes))
    if total_vol <= 0.0:
        raise MeshValidationError("Total tetrahedral volume must be positive.")

    rng = np.random.default_rng(seed)
    probs = vol_mesh.tet_volumes / total_vol
    chosen_tets = rng.choice(vol_mesh.tetrahedra.shape[0], size=n_points, replace=True, p=probs)

    # Exponential(1) normalized by sum produces exact uniform distribution on the 3-simplex
    exp_weights = rng.exponential(scale=1.0, size=(n_points, 4))
    bary = exp_weights / np.sum(exp_weights, axis=1, keepdims=True)

    tet_verts = vol_mesh.nodes[vol_mesh.tetrahedra[chosen_tets]]  # (N, 4, 3)
    return np.einsum("ni,nij->nj", bary, tet_verts)


def sample_interior_uniform_rejection(
    mesh: NormalizedBladeMesh,
    n_points: int,
    seed: int = 42,
    max_rounds: int = 64,
) -> np.ndarray:
    """Sample n_points uniformly inside the closed blade surface via ray-cast rejection."""
    if n_points <= 0:
        raise ValueError("n_points must be positive.")
    rng = np.random.default_rng(seed)
    bbox = mesh.metadata.bounding_box
    lo = np.asarray(bbox.min_corner, dtype=np.float64)
    hi = np.asarray(bbox.max_corner, dtype=np.float64)

    collected = []
    remaining = n_points
    batch_mult = 8
    for _ in range(max_rounds):
        cand = rng.uniform(lo, hi, size=(max(remaining * batch_mult, 1024), 3))
        inside = ray_cast_inside_mask(cand, mesh.vertices, mesh.faces)
        hits = cand[inside]
        if hits.shape[0] > 0:
            collected.append(hits[:remaining])
            remaining -= min(hits.shape[0], remaining)
            fill_rate = max(hits.shape[0] / cand.shape[0], 0.02)
            batch_mult = min(int(np.ceil(1.35 / fill_rate)), 40)
        if remaining <= 0:
            break

    if remaining > 0:
        raise MeshValidationError(f"Rejection sampler could not gather {n_points} interior points.")
    return np.vstack(collected)[:n_points]


def sample_boundary_uniform(
    mesh: NormalizedBladeMesh,
    tagging: BoundaryTaggingResult,
    points_per_zone: Dict[str, int] | int = 512,
    seed: int = 42,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Sample area-weighted uniform points and outward normals on each tagged boundary zone."""
    rng = np.random.default_rng(seed)
    pts_out: Dict[str, np.ndarray] = {}
    norms_out: Dict[str, np.ndarray] = {}

    for zone, patch in tagging.patches.items():
        n_req = points_per_zone[zone] if isinstance(points_per_zone, dict) else int(points_per_zone)
        if n_req <= 0:
            continue
        area_sum = float(np.sum(patch.face_areas))
        probs = patch.face_areas / max(area_sum, 1e-18)
        chosen = rng.choice(patch.face_indices.shape[0], size=n_req, replace=True, p=probs)
        tri_ids = patch.face_indices[chosen]
        tris = mesh.vertices[mesh.faces[tri_ids]]  # (n_req, 3, 3)

        r1 = np.sqrt(rng.uniform(0.0, 1.0, size=n_req))
        r2 = rng.uniform(0.0, 1.0, size=n_req)
        w0 = 1.0 - r1
        w1 = r1 * (1.0 - r2)
        w2 = r1 * r2
        bary = np.column_stack([w0, w1, w2])

        pts_out[zone] = np.einsum("ni,nij->nj", bary, tris)
        norms_out[zone] = patch.face_normals[chosen]
    return pts_out, norms_out


def build_uniform_collocation_batch(
    mesh: NormalizedBladeMesh,
    tagging: BoundaryTaggingResult,
    n_interior: int = 4096,
    n_boundary_per_zone: int = 256,
    vol_mesh: UnstructuredVolumeMesh | None = None,
    frame: CoordinateFrameSpec | None = None,
    seed: int = 42,
) -> CollocationBatchSchema:
    """Build a validated 3D+t uniform CollocationBatchSchema for PINN training."""
    frame = frame or CoordinateFrameSpec()
    frame.validate()
    rng = np.random.default_rng(seed)

    xyz_in = (
        sample_interior_uniform_tet(vol_mesh, n_interior, seed=seed)
        if vol_mesh is not None
        else sample_interior_uniform_rejection(mesh, n_interior, seed=seed)
    )
    t_in = rng.uniform(frame.t_min_s, frame.t_max_s, size=(n_interior, 1))
    interior_xyzt = np.hstack([xyz_in, t_in])

    b_xyz, b_norms = sample_boundary_uniform(mesh, tagging, n_boundary_per_zone, seed=seed + 1)
    boundary_xyzt: Dict[str, np.ndarray] = {}
    for zone, pts in b_xyz.items():
        t_b = rng.uniform(frame.t_min_s, frame.t_max_s, size=(pts.shape[0], 1))
        boundary_xyzt[zone] = np.hstack([pts, t_b])

    batch = CollocationBatchSchema(
        batch_id=f"uniform_{n_interior}",
        sampler_kind="uniform",
        interior_xyzt=interior_xyzt,
        boundary_xyzt=boundary_xyzt,
        boundary_normals=b_norms,
    )
    batch.validate()
    return batch


if __name__ == "__main__":
    import tempfile

    verts, tris = generate_turbine_blade_mesh()
    with tempfile.TemporaryDirectory() as tmpdir:
        glb_p = export_blade_mesh(Path(tmpdir) / "blade.glb", verts, tris)
        norm = normalize_for_pinn_and_threejs(load_cad_mesh(glb_p))
        sgrid = generate_structured_spatial_grid(norm, SpatialGridSpec(nx=20, ny=10, nz=24))
        vol = generate_unstructured_tet_mesh(norm, sgrid)
        tagged = tag_blade_boundary_surfaces(norm)
        batch = build_uniform_collocation_batch(norm, tagged, n_interior=2048, n_boundary_per_zone=128, vol_mesh=vol)
        rej_pts = sample_interior_uniform_rejection(norm, 512)
        assert np.all(ray_cast_inside_mask(rej_pts, norm.vertices, norm.faces))
        print(
            f"[Day 08] OK | tet_interior={batch.interior_xyzt.shape} | "
            f"rej_interior={rej_pts.shape} | zones={len(batch.boundary_xyzt)}"
        )

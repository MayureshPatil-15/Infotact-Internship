"""Day 06: Unstructured Volumetric Tetrahedral Mesh & Three.js Adjacency Graph.

Generates a positive-volume unstructured tetrahedral mesh over the solid turbine
blade domain (via SciPy Delaunay when available or exact Kuhn 6-tet voxel
decomposition), builds CSR vertex-to-cell adjacency, and exports VTU/NPZ bundles.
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
    MeshValidationError,
    SpatialGridSpec,
    ensure_float_array,
    ensure_index_array,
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
    StructuredGridData,
    generate_structured_spatial_grid,
    ray_cast_inside_mask,
)

# Kuhn 6-tetrahedra decomposition of unit cube corners [0..7] with positive Jacobians
_KUHN_TETS = np.array(
    [
        [0, 5, 1, 6],
        [0, 1, 2, 6],
        [0, 2, 3, 6],
        [0, 3, 7, 6],
        [0, 7, 4, 6],
        [0, 4, 5, 6],
    ],
    dtype=np.int64,
)


@dataclass
class UnstructuredVolumeMesh:
    """Volumetric tetrahedral mesh coupled with Three.js surface vertex ordering."""

    nodes: np.ndarray
    tetrahedra: np.ndarray
    surface_faces: np.ndarray
    tet_volumes: np.ndarray
    vertex_to_tet_offsets: np.ndarray
    vertex_to_tet_indices: np.ndarray
    surface_vertex_count: int


def compute_tet_signed_volumes(nodes: np.ndarray, tets: np.ndarray) -> np.ndarray:
    """Compute signed tetrahedral volumes det([v1-v0, v2-v0, v3-v0]) / 6."""
    p = nodes[tets]  # (K, 4, 3)
    a = p[:, 1, :] - p[:, 0, :]
    b = p[:, 2, :] - p[:, 0, :]
    c = p[:, 3, :] - p[:, 0, :]
    return np.einsum("ij,ij->i", a, np.cross(b, c)) / 6.0


def build_vertex_to_tet_csr(num_nodes: int, tets: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Construct CSR adjacency mapping each node to its incident tetrahedron IDs."""
    tet_ids = np.repeat(np.arange(tets.shape[0], dtype=np.int64), 4)
    node_ids = tets.ravel()
    order = np.argsort(node_ids, kind="mergesort")
    sorted_nodes = node_ids[order]
    sorted_tets = tet_ids[order]

    counts = np.bincount(sorted_nodes, minlength=num_nodes)
    offsets = np.zeros(num_nodes + 1, dtype=np.int64)
    np.cumsum(counts, out=offsets[1:])
    return offsets, sorted_tets


def _build_kuhn_voxels_tets(grid: StructuredGridData) -> Tuple[np.ndarray, np.ndarray]:
    """Decompose active interior structured grid hexahedra into 6 positive-volume tets."""
    nx, ny, nz = grid.grid_x.shape
    mask_3d = grid.inside_mask.reshape(nx, ny, nz)
    # Voxel is active if its center or any majority of corners lie inside solid blade
    corner_sum = (
        mask_3d[:-1, :-1, :-1].astype(np.int32)
        + mask_3d[1:, :-1, :-1].astype(np.int32)
        + mask_3d[1:, 1:, :-1].astype(np.int32)
        + mask_3d[:-1, 1:, :-1].astype(np.int32)
        + mask_3d[:-1, :-1, 1:].astype(np.int32)
        + mask_3d[1:, :-1, 1:].astype(np.int32)
        + mask_3d[1:, 1:, 1:].astype(np.int32)
        + mask_3d[:-1, 1:, 1:].astype(np.int32)
    )
    active_i, active_j, active_k = np.where(corner_sum >= 4)
    if active_i.size == 0:
        raise MeshValidationError("No active interior voxels found; increase SpatialGridSpec resolution.")

    def flat_idx(ii: np.ndarray, jj: np.ndarray, kk: np.ndarray) -> np.ndarray:
        return ii * (ny * nz) + jj * nz + kk

    c0 = flat_idx(active_i, active_j, active_k)
    c1 = flat_idx(active_i + 1, active_j, active_k)
    c2 = flat_idx(active_i + 1, active_j + 1, active_k)
    c3 = flat_idx(active_i, active_j + 1, active_k)
    c4 = flat_idx(active_i, active_j, active_k + 1)
    c5 = flat_idx(active_i + 1, active_j, active_k + 1)
    c6 = flat_idx(active_i + 1, active_j + 1, active_k + 1)
    c7 = flat_idx(active_i, active_j + 1, active_k + 1)
    hex_corners = np.column_stack([c0, c1, c2, c3, c4, c5, c6, c7])

    tets_global = hex_corners[:, _KUHN_TETS].reshape(-1, 4)
    used_nodes, inv = np.unique(tets_global.ravel(), return_inverse=True)
    vol_nodes = grid.coords_flat[used_nodes]
    vol_tets = inv.reshape(-1, 4)
    return vol_nodes, vol_tets


def generate_unstructured_tet_mesh(
    mesh: NormalizedBladeMesh,
    grid: StructuredGridData,
) -> UnstructuredVolumeMesh:
    """Create volumetric tetrahedral mesh preserving Three.js surface vertex indices [0..N-1]."""
    surf_n = mesh.vertices.shape[0]
    interior_pts = grid.coords_flat[grid.inside_mask]
    if interior_pts.shape[0] == 0:
        raise MeshValidationError("Structured grid contains zero interior blade points.")

    try:
        from scipy.spatial import Delaunay  # type: ignore

        nodes = np.vstack([mesh.vertices, interior_pts])
        tri = Delaunay(nodes)
        simplices = tri.simplices.astype(np.int64)
        centroids = np.mean(nodes[simplices], axis=1)
        keep = ray_cast_inside_mask(centroids, mesh.vertices, mesh.faces)
        tets = simplices[keep]
    except ImportError:
        vol_nodes, vol_tets = _build_kuhn_voxels_tets(grid)
        nodes = np.vstack([mesh.vertices, vol_nodes])
        tets = vol_tets + surf_n

    vols = compute_tet_signed_volumes(nodes, tets)
    neg = vols < 0.0
    if np.any(neg):
        tets[neg, 2], tets[neg, 3] = tets[neg, 3], tets[neg, 2]
        vols = np.abs(vols)

    valid = vols > 1e-14
    tets = ensure_index_array(tets[valid], 4)
    vols = vols[valid]
    if tets.shape[0] == 0:
        raise MeshValidationError("Generated volumetric mesh has zero valid tetrahedra.")

    offsets, inc = build_vertex_to_tet_csr(nodes.shape[0], tets)
    return UnstructuredVolumeMesh(
        nodes=ensure_float_array(nodes, 3),
        tetrahedra=tets,
        surface_faces=mesh.faces,
        tet_volumes=vols,
        vertex_to_tet_offsets=offsets,
        vertex_to_tet_indices=inc,
        surface_vertex_count=surf_n,
    )


def export_volume_mesh(path: Path | str, vol_mesh: UnstructuredVolumeMesh) -> Path:
    """Export volumetric mesh to .vtu (via meshio if installed) or compressed .npz."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.suffix.lower() == ".vtu":
        try:
            import meshio  # type: ignore

            m = meshio.Mesh(
                points=vol_mesh.nodes,
                cells=[("tetra", vol_mesh.tetrahedra)],
                cell_data={"tet_volume": [vol_mesh.tet_volumes]},
            )
            m.write(out_path)
            return out_path
        except ImportError:
            out_path = out_path.with_suffix(".npz")

    np.savez_compressed(
        out_path,
        nodes=vol_mesh.nodes,
        tetrahedra=vol_mesh.tetrahedra,
        surface_faces=vol_mesh.surface_faces,
        tet_volumes=vol_mesh.tet_volumes,
        vertex_to_tet_offsets=vol_mesh.vertex_to_tet_offsets,
        vertex_to_tet_indices=vol_mesh.vertex_to_tet_indices,
        surface_vertex_count=np.array([vol_mesh.surface_vertex_count], dtype=np.int64),
    )
    return out_path


if __name__ == "__main__":
    import tempfile

    verts, tris = generate_turbine_blade_mesh()
    with tempfile.TemporaryDirectory() as tmpdir:
        base = Path(tmpdir)
        glb_p = export_blade_mesh(base / "blade.glb", verts, tris)
        norm = normalize_for_pinn_and_threejs(load_cad_mesh(glb_p))
        sgrid = generate_structured_spatial_grid(norm, SpatialGridSpec(nx=24, ny=12, nz=28))
        vol_mesh = generate_unstructured_tet_mesh(norm, sgrid)
        saved = export_volume_mesh(base / "blade_volume.npz", vol_mesh)
        assert np.all(vol_mesh.tet_volumes > 0.0)
        assert saved.exists() and saved.stat().st_size > 0
        print(
            f"[Day 06] OK | nodes={vol_mesh.nodes.shape[0]} tets={vol_mesh.tetrahedra.shape[0]} | "
            f"total_tet_vol={np.sum(vol_mesh.tet_volumes):.4e} | saved={saved.name}"
        )

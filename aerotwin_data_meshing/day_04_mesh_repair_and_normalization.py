"""Day 04: Mesh Repair, Winding Fix, PDE Normalization & Three.js Index Alignment.

Repairs raw CAD meshes (welds duplicate STL vertices, removes degenerate faces,
propagates consistent shell winding via BFS), normalizes geometry into the
canonical Aero Twin PDE frame, and emits deterministic Three.js buffers.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Dict, List, Tuple
import numpy as np

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aerotwin_data_meshing.day_01_project_config_and_schemas import (
    BladeGeometryMetadata,
    CoordinateAlignmentError,
    CoordinateFrameSpec,
    MeshBoundingBox,
    MeshValidationError,
    ensure_float_array,
    ensure_index_array,
)
from aerotwin_data_meshing.day_02_parametric_blade_cad import (
    export_blade_mesh,
    generate_turbine_blade_mesh,
)
from aerotwin_data_meshing.day_03_cad_loader_and_validator import (
    RawMeshData,
    load_cad_mesh,
    validate_mesh,
)


@dataclass
class NormalizedBladeMesh:
    """Normalized turbine blade mesh aligned for PINN PDEs and Three.js WebGL."""

    vertices: np.ndarray
    faces: np.ndarray
    vertex_normals: np.ndarray
    face_normals: np.ndarray
    threejs_positions: np.ndarray
    threejs_indices: np.ndarray
    scale_factor: float
    translation: np.ndarray
    metadata: BladeGeometryMetadata


def weld_duplicate_vertices(
    vertices: np.ndarray, faces: np.ndarray, tolerance: float = 1e-7
) -> Tuple[np.ndarray, np.ndarray]:
    """Merge spatially coincident vertices and remap face index references."""
    v = ensure_float_array(vertices, 3)
    f = ensure_index_array(faces, 3)
    quantized = np.round(v / tolerance).astype(np.int64)
    _, first_idx, inverse = np.unique(quantized, axis=0, return_index=True, return_inverse=True)
    order = np.argsort(first_idx)
    remap = np.empty_like(order)
    remap[order] = np.arange(order.shape[0])
    welded_v = v[first_idx[order]]
    welded_f = remap[inverse[f]]
    return welded_v, welded_f


def remove_degenerate_and_unreferenced(
    vertices: np.ndarray, faces: np.ndarray, area_tol: float = 1e-12
) -> Tuple[np.ndarray, np.ndarray]:
    """Drop zero-area or collapsed triangles and compact unreferenced vertices."""
    v = ensure_float_array(vertices, 3)
    f = ensure_index_array(faces, 3)
    distinct = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])
    tris = v[f]
    double_area = np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1)
    keep = distinct & (double_area > area_tol)
    f_clean = f[keep]
    if f_clean.shape[0] == 0:
        raise MeshValidationError("All faces were degenerate after cleanup.")

    used, inverse = np.unique(f_clean.ravel(), return_inverse=True)
    v_clean = v[used]
    f_compacted = inverse.reshape(-1, 3)
    return v_clean, f_compacted


def repair_winding_and_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Propagate consistent triangle orientation per shell and enforce positive solid volume.

    The largest-extent outer shell is oriented outward (+volume), while nested
    internal cooling cavity shells keep inward orientation (-volume) so total
    solid blade volume remains positive.
    """
    v = ensure_float_array(vertices, 3)
    f = ensure_index_array(faces, 3).copy()
    n_faces = f.shape[0]

    edge_map: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    for fi in range(n_faces):
        a, b, c = int(f[fi, 0]), int(f[fi, 1]), int(f[fi, 2])
        for u, w in ((a, b), (b, c), (c, a)):
            key = (u, w) if u < w else (w, u)
            direction = 1 if u < w else -1
            edge_map.setdefault(key, []).append((fi, direction))

    visited = np.zeros(n_faces, dtype=bool)
    components: List[List[int]] = []

    for start in range(n_faces):
        if visited[start]:
            continue
        visited[start] = True
        queue = deque([start])
        comp: List[int] = []
        while queue:
            cur = queue.popleft()
            comp.append(cur)
            a, b, c = int(f[cur, 0]), int(f[cur, 1]), int(f[cur, 2])
            for u, w in ((a, b), (b, c), (c, a)):
                key = (u, w) if u < w else (w, u)
                cur_dir = 1 if u < w else -1
                for nbr, nbr_dir in edge_map.get(key, ()):
                    if not visited[nbr]:
                        if nbr_dir == cur_dir:
                            f[nbr, 1], f[nbr, 2] = f[nbr, 2], f[nbr, 1]
                        visited[nbr] = True
                        queue.append(nbr)
        components.append(comp)

    def _comp_volume(comp_faces: List[int]) -> float:
        tris = v[f[comp_faces]]
        cross = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
        return float(np.sum(np.einsum("ij,ij->i", tris[:, 0], cross)) / 6.0)

    vols = [_comp_volume(c) for c in components]
    outer_idx = int(np.argmax([abs(vol) for vol in vols]))
    for idx, comp in enumerate(components):
        vol = vols[idx]
        if idx == outer_idx and vol < 0.0:
            f[comp, 1], f[comp, 2] = f[comp, 2], f[comp, 1]
        elif idx != outer_idx and vol > 0.0:
            # Interior cooling cavities must have negative signed volume relative to solid
            f[comp, 1], f[comp, 2] = f[comp, 2], f[comp, 1]
    return f


def compute_normals(vertices: np.ndarray, faces: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute unit face normals and area-weighted smooth vertex normals."""
    tris = vertices[faces]
    raw_cross = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    face_norms = np.linalg.norm(raw_cross, axis=1, keepdims=True)
    face_normals = np.divide(raw_cross, np.maximum(face_norms, 1e-18))

    v_normals = np.zeros_like(vertices)
    for corner in range(3):
        np.add.at(v_normals, faces[:, corner], raw_cross)
    v_norms = np.linalg.norm(v_normals, axis=1, keepdims=True)
    vertex_normals = np.divide(v_normals, np.maximum(v_norms, 1e-18))
    return vertex_normals, face_normals


def normalize_for_pinn_and_threejs(
    raw: RawMeshData,
    frame: CoordinateFrameSpec | None = None,
    mesh_id: str = "aero_twin_blade_v1",
) -> NormalizedBladeMesh:
    """Repair, normalize to canonical PDE frame, and emit deterministic Three.js buffers."""
    frame = frame or CoordinateFrameSpec()
    frame.validate()

    v, f = weld_duplicate_vertices(raw.vertices, raw.faces)
    v, f = remove_degenerate_and_unreferenced(v, f)
    f = repair_winding_and_normals(v, f)

    # Align axes if permutation differs from (0, 1, 2)
    perm = [frame.chord_axis, frame.thickness_axis, frame.span_axis]
    v = v[:, perm]

    # Translate leading edge to x=0, thickness centered at y=0, root at z=0
    x_min = float(np.min(v[:, 0]))
    x_max = float(np.max(v[:, 0]))
    chord_raw = x_max - x_min
    if chord_raw <= 1e-12:
        raise CoordinateAlignmentError("Degenerate chord extent during normalization.")

    y_mid = 0.5 * (float(np.min(v[:, 1])) + float(np.max(v[:, 1])))
    z_min = float(np.min(v[:, 2]))
    translation = np.array([-x_min, -y_mid, -z_min], dtype=np.float64)
    scale_factor = frame.normalized_chord / chord_raw
    v_norm = (v + translation) * scale_factor

    # Deterministic lexicographical vertex ordering for Member 4 Three.js stability
    sort_order = np.lexsort((v_norm[:, 2], v_norm[:, 1], v_norm[:, 0]))
    inv_order = np.empty_like(sort_order)
    inv_order[sort_order] = np.arange(sort_order.shape[0])
    v_norm = np.ascontiguousarray(v_norm[sort_order], dtype=np.float64)
    f_norm = np.ascontiguousarray(inv_order[f], dtype=np.int64)

    v_normals, f_normals = compute_normals(v_norm, f_norm)
    repaired_raw = RawMeshData(v_norm, f_norm, raw.source_path, raw.source_format)
    report = validate_mesh(repaired_raw)
    bbox = MeshBoundingBox.from_vertices(v_norm)

    metadata = BladeGeometryMetadata(
        mesh_id=mesh_id,
        source_format=raw.source_format,
        vertex_count=int(v_norm.shape[0]),
        face_count=int(f_norm.shape[0]),
        is_watertight=report.is_watertight,
        is_manifold=report.is_edge_manifold,
        surface_area=report.surface_area,
        signed_volume=report.signed_volume,
        bounding_box=bbox,
        normalized=True,
    )

    return NormalizedBladeMesh(
        vertices=v_norm,
        faces=f_norm,
        vertex_normals=v_normals,
        face_normals=f_normals,
        threejs_positions=np.ascontiguousarray(v_norm.astype(np.float32).ravel()),
        threejs_indices=np.ascontiguousarray(f_norm.astype(np.uint32).ravel()),
        scale_factor=scale_factor,
        translation=translation,
        metadata=metadata,
    )


if __name__ == "__main__":
    import tempfile

    verts, tris = generate_turbine_blade_mesh()
    with tempfile.TemporaryDirectory() as tmpdir:
        stl_path = export_blade_mesh(Path(tmpdir) / "raw_blade.stl", verts, tris)
        raw_stl = load_cad_mesh(stl_path)
        norm = normalize_for_pinn_and_threejs(raw_stl)
        assert norm.metadata.is_watertight, "Repaired STL must be watertight!"
        assert norm.metadata.signed_volume > 0.0
        assert np.isclose(norm.metadata.bounding_box.extents[0], 1.0, atol=1e-6)
        assert norm.threejs_positions.dtype == np.float32
        assert norm.threejs_indices.dtype == np.uint32
        print(
            f"[Day 04] OK | repaired STL verts: {raw_stl.vertices.shape[0]} -> {norm.vertices.shape[0]} | "
            f"watertight={norm.metadata.is_watertight} | bbox_x={norm.metadata.bounding_box.extents[0]:.4f}"
        )

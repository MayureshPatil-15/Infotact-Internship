"""Day 03: Multi-Format CAD Mesh Loader (.obj, .stl, .glb) and Topology Validator.

Loads turbine blade CAD meshes via trimesh/meshio when installed, with native
pure-NumPy parsers for Wavefront OBJ, ASCII/binary STL, and glTF 2.0 GLB.
Runs edge-manifold, watertightness, winding consistency, and volume checks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import struct
import sys
from typing import List, Tuple
import numpy as np

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aerotwin_data_meshing.day_01_project_config_and_schemas import (
    MeshFormatError,
    MeshValidationError,
    ensure_float_array,
    ensure_index_array,
)
from aerotwin_data_meshing.day_02_parametric_blade_cad import (
    export_blade_mesh,
    generate_turbine_blade_mesh,
)


@dataclass
class RawMeshData:
    """Unnormalized triangular surface mesh loaded from disk."""

    vertices: np.ndarray
    faces: np.ndarray
    source_path: Path
    source_format: str


@dataclass
class MeshValidationReport:
    """Topological and geometric diagnostic report for a surface mesh."""

    is_valid: bool
    is_watertight: bool
    is_edge_manifold: bool
    has_consistent_winding: bool
    degenerate_face_count: int
    duplicate_vertex_count: int
    open_boundary_edges: int
    non_manifold_edges: int
    signed_volume: float
    surface_area: float
    warnings: List[str] = field(default_factory=list)


def _parse_obj(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Parse Wavefront OBJ vertices and triangulated faces (supports polygons)."""
    verts: List[List[float]] = []
    faces: List[List[int]] = []
    for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if parts[0] == "v" and len(parts) >= 4:
            verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
        elif parts[0] == "f" and len(parts) >= 4:
            idxs = []
            for tok in parts[1:]:
                v_idx = int(tok.split("/")[0])
                idxs.append(v_idx - 1 if v_idx > 0 else len(verts) + v_idx)
            for k in range(1, len(idxs) - 1):
                faces.append([idxs[0], idxs[k], idxs[k + 1]])
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def _parse_stl(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Parse both binary and ASCII STL files."""
    data = path.read_bytes()
    if len(data) >= 84:
        tri_count = struct.unpack("<I", data[80:84])[0]
        if 84 + tri_count * 50 == len(data):
            rec_dtype = np.dtype(
                [("normal", "<f4", (3,)), ("verts", "<f4", (3, 3)), ("attr", "<u2")]
            )
            recs = np.frombuffer(data, dtype=rec_dtype, offset=84, count=tri_count)
            verts = recs["verts"].reshape(-1, 3).astype(np.float64)
            faces = np.arange(verts.shape[0], dtype=np.int64).reshape(-1, 3)
            return verts, faces

    text = data.decode("utf-8", errors="replace")
    verts_list: List[List[float]] = []
    for line in text.splitlines():
        stripped = line.strip().split()
        if len(stripped) == 4 and stripped[0].lower() == "vertex":
            verts_list.append([float(stripped[1]), float(stripped[2]), float(stripped[3])])
    if len(verts_list) % 3 != 0 or not verts_list:
        raise MeshFormatError(f"Malformed STL file: {path}")
    verts = np.asarray(verts_list, dtype=np.float64)
    faces = np.arange(verts.shape[0], dtype=np.int64).reshape(-1, 3)
    return verts, faces


def _parse_glb(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Parse glTF 2.0 binary (.glb) first mesh primitive positions and indices."""
    data = path.read_bytes()
    if len(data) < 20:
        raise MeshFormatError(f"GLB file too short: {path}")
    magic, version, _ = struct.unpack("<III", data[:12])
    if magic != 0x46546C67 or version != 2:
        raise MeshFormatError(f"Invalid GLB header in {path}")

    offset = 12
    gltf_json = None
    bin_chunk = b""
    while offset + 8 <= len(data):
        chunk_len, chunk_type = struct.unpack("<II", data[offset : offset + 8])
        payload = data[offset + 8 : offset + 8 + chunk_len]
        if chunk_type == 0x4E4F534A:
            gltf_json = json.loads(payload.decode("utf-8"))
        elif chunk_type == 0x004E4942:
            bin_chunk = payload
        offset += 8 + chunk_len

    if gltf_json is None or not bin_chunk:
        raise MeshFormatError(f"Missing JSON or BIN chunk in GLB file: {path}")

    prim = gltf_json["meshes"][0]["primitives"][0]
    pos_acc = gltf_json["accessors"][prim["attributes"]["POSITION"]]
    pos_bv = gltf_json["bufferViews"][pos_acc["bufferView"]]
    pos_off = pos_bv.get("byteOffset", 0) + pos_acc.get("byteOffset", 0)
    verts = np.frombuffer(
        bin_chunk, dtype="<f4", count=pos_acc["count"] * 3, offset=pos_off
    ).reshape(-1, 3).astype(np.float64)

    idx_acc = gltf_json["accessors"][prim["indices"]]
    idx_bv = gltf_json["bufferViews"][idx_acc["bufferView"]]
    idx_off = idx_bv.get("byteOffset", 0) + idx_acc.get("byteOffset", 0)
    comp_map = {5121: "<u1", 5123: "<u2", 5125: "<u4"}
    idx_dtype = comp_map.get(idx_acc["componentType"])
    if idx_dtype is None:
        raise MeshFormatError(f"Unsupported GLB index componentType: {idx_acc['componentType']}")
    faces = np.frombuffer(
        bin_chunk, dtype=idx_dtype, count=idx_acc["count"], offset=idx_off
    ).reshape(-1, 3).astype(np.int64)
    return verts, faces


def load_cad_mesh(path: Path | str) -> RawMeshData:
    """Load a 3D turbine blade mesh from .obj, .stl, or .glb."""
    mesh_path = Path(path)
    if not mesh_path.exists():
        raise FileNotFoundError(f"CAD mesh not found: {mesh_path}")
    ext = mesh_path.suffix.lower()
    if ext not in {".obj", ".stl", ".glb"}:
        raise MeshFormatError(f"Unsupported CAD format '{ext}'. Expected .obj, .stl, or .glb.")

    try:
        import trimesh  # type: ignore

        loaded = trimesh.load(mesh_path, force="mesh")
        verts = ensure_float_array(loaded.vertices, 3)
        faces = ensure_index_array(loaded.faces, 3)
        return RawMeshData(verts, faces, mesh_path, ext)
    except ImportError:
        pass

    if ext == ".obj":
        verts, faces = _parse_obj(mesh_path)
    elif ext == ".stl":
        verts, faces = _parse_stl(mesh_path)
    else:
        verts, faces = _parse_glb(mesh_path)

    return RawMeshData(
        vertices=ensure_float_array(verts, 3),
        faces=ensure_index_array(faces, 3),
        source_path=mesh_path,
        source_format=ext,
    )


def validate_mesh(mesh: RawMeshData, area_tol: float = 1e-12, weld_tol: float = 1e-8) -> MeshValidationReport:
    """Inspect manifoldness, watertightness, winding consistency, area, and volume."""
    v = mesh.vertices
    f = mesh.faces
    if f.shape[0] == 0 or v.shape[0] == 0:
        raise MeshValidationError("Mesh contains no vertices or faces.")
    if np.max(f) >= v.shape[0]:
        raise MeshValidationError("Face indices exceed vertex array bounds.")

    tris = v[f]
    cross = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    double_areas = np.linalg.norm(cross, axis=1)
    degenerate_count = int(np.sum(double_areas <= area_tol))
    surface_area = float(0.5 * np.sum(double_areas))
    signed_volume = float(np.sum(np.einsum("ij,ij->i", tris[:, 0], cross)) / 6.0)

    # Undirected edge counts
    directed = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    undirected = np.sort(directed, axis=1)
    _, counts = np.unique(undirected, axis=0, return_counts=True)
    open_edges = int(np.sum(counts == 1))
    non_manifold_edges = int(np.sum(counts > 2))

    # Consistent orientation: every shared edge must appear once as (a, b) and once as (b, a)
    _, dir_counts = np.unique(directed, axis=0, return_counts=True)
    has_consistent_winding = (non_manifold_edges == 0) and bool(np.all(dir_counts == 1))

    rounded = np.round(v / weld_tol).astype(np.int64)
    unique_v = np.unique(rounded, axis=0)
    duplicate_vertices = int(v.shape[0] - unique_v.shape[0])

    is_watertight = (open_edges == 0) and (non_manifold_edges == 0)
    is_manifold = non_manifold_edges == 0
    is_valid = is_watertight and is_manifold and has_consistent_winding and degenerate_count == 0

    warnings: List[str] = []
    if open_edges > 0:
        warnings.append(f"Mesh has {open_edges} open boundary edges (not watertight).")
    if non_manifold_edges > 0:
        warnings.append(f"Mesh has {non_manifold_edges} non-manifold edges.")
    if duplicate_vertices > 0:
        warnings.append(f"Mesh contains {duplicate_vertices} duplicate vertices within {weld_tol}.")
    if signed_volume <= 0.0:
        warnings.append(f"Non-positive signed volume ({signed_volume:.4e}); normals may be inverted.")

    return MeshValidationReport(
        is_valid=is_valid,
        is_watertight=is_watertight,
        is_edge_manifold=is_manifold,
        has_consistent_winding=has_consistent_winding,
        degenerate_face_count=degenerate_count,
        duplicate_vertex_count=duplicate_vertices,
        open_boundary_edges=open_edges,
        non_manifold_edges=non_manifold_edges,
        signed_volume=signed_volume,
        surface_area=surface_area,
        warnings=warnings,
    )


if __name__ == "__main__":
    import tempfile

    v, f = generate_turbine_blade_mesh()
    with tempfile.TemporaryDirectory() as tmpdir:
        base = Path(tmpdir)
        for ext in (".obj", ".stl", ".glb"):
            p = export_blade_mesh(base / f"test_blade{ext}", v, f)
            loaded = load_cad_mesh(p)
            rep = validate_mesh(loaded)
            assert rep.surface_area > 0.0 and rep.signed_volume > 0.0
            print(
                f"[Day 03] {ext.upper()} | watertight={rep.is_watertight} "
                f"dup_v={rep.duplicate_vertex_count} vol={rep.signed_volume:.4e}"
            )

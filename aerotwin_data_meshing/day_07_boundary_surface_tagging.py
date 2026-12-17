"""Day 07: Boundary Surface Extraction and Semantic Zone Tagging.

Extracts and labels the 7 physical boundary patches of a normalized turbine blade
mesh (leading_edge, trailing_edge, root, tip, pressure_side, suction_side, and
internal cooling_channels) with outward unit normals and Member 2 BC specs.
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
    BoundaryZoneName,
    BoundaryZoneSpec,
    MeshValidationError,
    PhysicalConstants,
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

ZONE_ORDER: Tuple[BoundaryZoneName, ...] = (
    "leading_edge",
    "trailing_edge",
    "root",
    "tip",
    "pressure_side",
    "suction_side",
    "cooling_channels",
)


@dataclass
class TaggedBoundaryPatch:
    """Single labeled boundary surface patch with geometry and BC parameters."""

    spec: BoundaryZoneSpec
    face_indices: np.ndarray
    vertex_indices: np.ndarray
    face_centroids: np.ndarray
    face_normals: np.ndarray
    face_areas: np.ndarray


@dataclass
class BoundaryTaggingResult:
    """Complete semantic boundary decomposition of the normalized blade surface."""

    patches: Dict[BoundaryZoneName, TaggedBoundaryPatch]
    face_zone_ids: np.ndarray
    zone_to_id: Dict[BoundaryZoneName, int]


def _connected_face_components(faces: np.ndarray) -> List[np.ndarray]:
    """Partition surface triangles into edge-connected closed shells."""
    n_faces = faces.shape[0]
    edge_map: Dict[Tuple[int, int], List[int]] = {}
    for fi in range(n_faces):
        a, b, c = int(faces[fi, 0]), int(faces[fi, 1]), int(faces[fi, 2])
        for u, w in ((a, b), (b, c), (c, a)):
            key = (u, w) if u < w else (w, u)
            edge_map.setdefault(key, []).append(fi)

    visited = np.zeros(n_faces, dtype=bool)
    components: List[np.ndarray] = []
    for start in range(n_faces):
        if visited[start]:
            continue
        visited[start] = True
        queue = deque([start])
        comp: List[int] = []
        while queue:
            cur = queue.popleft()
            comp.append(cur)
            a, b, c = int(faces[cur, 0]), int(faces[cur, 1]), int(faces[cur, 2])
            for u, w in ((a, b), (b, c), (c, a)):
                key = (u, w) if u < w else (w, u)
                for nbr in edge_map.get(key, ()):
                    if not visited[nbr]:
                        visited[nbr] = True
                        queue.append(nbr)
        components.append(np.asarray(comp, dtype=np.int64))
    return components


def _default_bc_params(
    zone: BoundaryZoneName, constants: PhysicalConstants
) -> Tuple[str, float, float]:
    """Return (bc_type, target_temp_k, heat_transfer_coeff_w_m2k) per zone."""
    mapping = {
        "leading_edge": ("robin", constants.combustion_gas_temp_k, 1850.0),
        "trailing_edge": ("robin", constants.combustion_gas_temp_k - 80.0, 1400.0),
        "suction_side": ("robin", constants.combustion_gas_temp_k - 120.0, 1150.0),
        "pressure_side": ("robin", constants.combustion_gas_temp_k - 50.0, 1300.0),
        "root": ("dirichlet", constants.ambient_temp_k + 320.0, 0.0),
        "tip": ("robin", constants.combustion_gas_temp_k - 150.0, 950.0),
        "cooling_channels": ("robin", constants.coolant_temp_k, 2400.0),
    }
    return mapping[zone]


def tag_blade_boundary_surfaces(
    mesh: NormalizedBladeMesh,
    constants: PhysicalConstants | None = None,
) -> BoundaryTaggingResult:
    """Classify every surface triangle into one of 7 physical boundary zones."""
    constants = constants or PhysicalConstants()
    v = mesh.vertices
    f = mesh.faces
    if f.shape[0] == 0:
        raise MeshValidationError("Cannot tag boundaries of an empty mesh.")

    tris = v[f]
    centroids = np.mean(tris, axis=1)
    cross = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    normals = mesh.face_normals

    components = _connected_face_components(f)
    comp_vols = [
        float(np.sum(np.einsum("ij,ij->i", tris[c, 0], cross[c])) / 6.0) for c in components
    ]
    outer_idx = int(np.argmax([abs(vol) for vol in comp_vols]))

    is_cavity = np.zeros(f.shape[0], dtype=bool)
    for idx, comp in enumerate(components):
        if idx != outer_idx:
            is_cavity[comp] = True

    bbox = mesh.metadata.bounding_box
    z_min, z_max = bbox.min_corner[2], bbox.max_corner[2]
    z_span = max(z_max - z_min, 1e-9)

    # Local spanwise chord bounds for accurate LE/TE tagging even with twist & sweep
    n_bins = 16
    z_edges = np.linspace(z_min - 1e-6, z_max + 1e-6, n_bins + 1)
    x_local_frac = np.zeros(f.shape[0], dtype=np.float64)
    outer_mask = ~is_cavity
    for b in range(n_bins):
        in_bin = outer_mask & (centroids[:, 2] >= z_edges[b]) & (centroids[:, 2] < z_edges[b + 1])
        if np.any(in_bin):
            xmin_b = float(np.min(centroids[in_bin, 0]))
            xmax_b = float(np.max(centroids[in_bin, 0]))
            span_b = max(xmax_b - xmin_b, 1e-9)
            x_local_frac[in_bin] = (centroids[in_bin, 0] - xmin_b) / span_b

    zone_to_id: Dict[BoundaryZoneName, int] = {name: i for i, name in enumerate(ZONE_ORDER)}
    face_zone_ids = np.full(f.shape[0], -1, dtype=np.int64)

    for fi in range(f.shape[0]):
        if is_cavity[fi]:
            zone: BoundaryZoneName = "cooling_channels"
        else:
            cz = centroids[fi, 2]
            nx, ny, nz = normals[fi]
            if cz <= z_min + 0.02 * z_span and nz < -0.65:
                zone = "root"
            elif cz >= z_max - 0.02 * z_span and nz > 0.65:
                zone = "tip"
            elif x_local_frac[fi] <= 0.14 or nx < -0.60:
                zone = "leading_edge"
            elif x_local_frac[fi] >= 0.86 or nx > 0.60:
                zone = "trailing_edge"
            elif ny >= 0.0:
                zone = "suction_side"
            else:
                zone = "pressure_side"
        face_zone_ids[fi] = zone_to_id[zone]

    patches: Dict[BoundaryZoneName, TaggedBoundaryPatch] = {}
    present_tags: List[str] = []
    for zone in ZONE_ORDER:
        zid = zone_to_id[zone]
        f_idx = np.where(face_zone_ids == zid)[0]
        if f_idx.size == 0:
            continue
        present_tags.append(zone)
        v_idx = np.unique(f[f_idx].ravel())
        bc_type, t_target, h_coeff = _default_bc_params(zone, constants)
        spec = BoundaryZoneSpec(
            zone_name=zone,
            bc_type=bc_type,  # type: ignore[arg-type]
            target_temp_k=t_target,
            heat_transfer_coeff_w_m2k=h_coeff,
            face_count=int(f_idx.size),
            surface_area=float(np.sum(areas[f_idx])),
        )
        patches[zone] = TaggedBoundaryPatch(
            spec=spec,
            face_indices=f_idx,
            vertex_indices=v_idx,
            face_centroids=centroids[f_idx],
            face_normals=normals[f_idx],
            face_areas=areas[f_idx],
        )

    mesh.metadata.tags_present = tuple(present_tags)
    return BoundaryTaggingResult(patches=patches, face_zone_ids=face_zone_ids, zone_to_id=zone_to_id)


if __name__ == "__main__":
    import tempfile

    verts, tris = generate_turbine_blade_mesh()
    with tempfile.TemporaryDirectory() as tmpdir:
        obj_p = export_blade_mesh(Path(tmpdir) / "blade.obj", verts, tris)
        norm = normalize_for_pinn_and_threejs(load_cad_mesh(obj_p))
        tagged = tag_blade_boundary_surfaces(norm)
        assert set(tagged.patches.keys()) == set(ZONE_ORDER)
        total_tagged = sum(p.spec.face_count for p in tagged.patches.values())
        assert total_tagged == norm.faces.shape[0]
        summary = ", ".join(f"{k}:{v.spec.face_count}" for k, v in tagged.patches.items())
        print(f"[Day 07] OK | tagged {total_tagged} faces -> {summary}")

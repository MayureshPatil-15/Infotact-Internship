"""Day 02: Parametric 3D Turbine Blade CAD Generator & Multi-Format Exporter.

Synthesizes a watertight, twisted, tapered NACA-4-digit turbine blade mesh with
optional internal cooling channel cavities and exports it to .obj, binary .stl,
and binary glTF 2.0 (.glb) for downstream ingestion and Three.js visualization.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import struct
import sys
from typing import Dict, Tuple
import numpy as np

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aerotwin_data_meshing.day_01_project_config_and_schemas import (
    MeshFormatError,
    MeshValidationError,
    ensure_float_array,
    ensure_index_array,
)


@dataclass(frozen=True)
class ParametricBladeConfig:
    """Geometric parameters for a lofted 3D turbine blade with cooling channels."""

    naca_code: str = "2412"
    chord_root_m: float = 0.12
    chord_tip_m: float = 0.084
    span_m: float = 0.28
    twist_tip_deg: float = 22.0
    sweep_tip_m: float = 0.014
    n_profile_pts: int = 32
    n_span_layers: int = 20
    include_cooling_channels: bool = True
    cooling_channel_radius_m: float = 0.0022
    cooling_channel_sides: int = 12


def naca4_closed_profile(naca_code: str, n_half: int) -> np.ndarray:
    """Compute a closed 2D NACA 4-digit airfoil loop in counterclockwise order.

    Returns (2 * n_half - 2, 2) array with leading edge near (0, 0) and
    closed trailing edge at (1, 0).
    """
    if len(naca_code) != 4 or not naca_code.isdigit():
        raise ValueError(f"Expected 4-digit NACA code, got '{naca_code}'.")
    if n_half < 8:
        raise ValueError("n_half must be >= 8 for a smooth airfoil profile.")

    m = int(naca_code[0]) / 100.0
    p = int(naca_code[1]) / 10.0
    t = int(naca_code[2:]) / 100.0

    beta = np.linspace(0.0, np.pi, n_half)
    xc = 0.5 * (1.0 - np.cos(beta))

    yt = 5.0 * t * (
        0.2969 * np.sqrt(xc)
        - 0.1260 * xc
        - 0.3516 * xc**2
        + 0.2843 * xc**3
        - 0.1036 * xc**4
    )

    yc = np.zeros_like(xc)
    dyc_dx = np.zeros_like(xc)
    if m > 0.0 and 0.0 < p < 1.0:
        front = xc < p
        back = ~front
        yc[front] = (m / (p**2)) * (2.0 * p * xc[front] - xc[front] ** 2)
        dyc_dx[front] = (2.0 * m / (p**2)) * (p - xc[front])
        yc[back] = (m / ((1.0 - p) ** 2)) * ((1.0 - 2.0 * p) + 2.0 * p * xc[back] - xc[back] ** 2)
        dyc_dx[back] = (2.0 * m / ((1.0 - p) ** 2)) * (p - xc[back])

    theta = np.arctan(dyc_dx)
    xu = xc - yt * np.sin(theta)
    yu = yc + yt * np.cos(theta)
    xl = xc + yt * np.sin(theta)
    yl = yc - yt * np.cos(theta)

    # Counterclockwise loop: TE -> upper surface -> LE -> lower surface -> TE (omit duplicate LE/TE)
    x_ccw = np.concatenate([xu[::-1], xl[1:-1]])
    y_ccw = np.concatenate([yu[::-1], yl[1:-1]])
    return np.column_stack([x_ccw, y_ccw])


def _build_cooling_cavity_cylinder(
    center_xy: Tuple[float, float],
    radius: float,
    z_min: float,
    z_max: float,
    n_sides: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate a closed cylindrical cooling channel cavity with inward normals.

    Because the cavity represents void space subtracted from the solid blade,
    its triangles are oriented toward the cavity interior so total solid signed
    volume remains positive.
    """
    angles = np.linspace(0.0, 2.0 * np.pi, n_sides, endpoint=False)
    cx, cy = center_xy
    ring_x = cx + radius * np.cos(angles)
    ring_y = cy + radius * np.sin(angles)

    bot = np.column_stack([ring_x, ring_y, np.full(n_sides, z_min)])
    top = np.column_stack([ring_x, ring_y, np.full(n_sides, z_max)])
    bot_c = np.array([[cx, cy, z_min]])
    top_c = np.array([[cx, cy, z_max]])
    verts = np.vstack([bot, top, bot_c, top_c])

    bot_c_idx = 2 * n_sides
    top_c_idx = 2 * n_sides + 1
    faces = []
    for i in range(n_sides):
        j = (i + 1) % n_sides
        # Inward-facing side wall quads split into 2 triangles
        faces.append([i, i + n_sides, j])
        faces.append([j, i + n_sides, j + n_sides])
        # Caps facing into the cavity (+Z at bottom, -Z at top)
        faces.append([bot_c_idx, i, j])
        faces.append([top_c_idx, j + n_sides, i + n_sides])
    return verts, np.asarray(faces, dtype=np.int64)


def generate_turbine_blade_mesh(cfg: ParametricBladeConfig | None = None) -> Tuple[np.ndarray, np.ndarray]:
    """Generate watertight 3D turbine blade (vertices, faces) with optional cooling cavities."""
    cfg = cfg or ParametricBladeConfig()
    profile = naca4_closed_profile(cfg.naca_code, cfg.n_profile_pts)
    m_ring = profile.shape[0]
    n_layers = cfg.n_span_layers
    if n_layers < 2:
        raise ValueError("n_span_layers must be >= 2.")

    span_fracs = np.linspace(0.0, 1.0, n_layers)
    rings = []
    for s in span_fracs:
        chord = cfg.chord_root_m + (cfg.chord_tip_m - cfg.chord_root_m) * s
        twist = np.deg2rad(cfg.twist_tip_deg * s)
        sweep_x = cfg.sweep_tip_m * (s**1.5)
        z = cfg.span_m * s

        px = profile[:, 0] * chord
        py = profile[:, 1] * chord
        pivot = 0.35 * chord
        dx = px - pivot
        rx = pivot + dx * np.cos(twist) - py * np.sin(twist) + sweep_x
        ry = dx * np.sin(twist) + py * np.cos(twist)
        rings.append(np.column_stack([rx, ry, np.full(m_ring, z)]))

    outer_verts = np.vstack(rings)
    root_center = np.mean(rings[0], axis=0, keepdims=True)
    tip_center = np.mean(rings[-1], axis=0, keepdims=True)
    root_c_idx = outer_verts.shape[0]
    tip_c_idx = root_c_idx + 1
    outer_verts = np.vstack([outer_verts, root_center, tip_center])

    faces = []
    for layer in range(n_layers - 1):
        b0 = layer * m_ring
        b1 = (layer + 1) * m_ring
        for i in range(m_ring):
            j = (i + 1) % m_ring
            faces.append([b0 + i, b0 + j, b1 + i])
            faces.append([b0 + j, b1 + j, b1 + i])

    # Outward root (-Z) and tip (+Z) end caps
    top_base = (n_layers - 1) * m_ring
    for i in range(m_ring):
        j = (i + 1) % m_ring
        faces.append([root_c_idx, j, i])
        faces.append([tip_c_idx, top_base + i, top_base + j])

    verts_all = outer_verts
    faces_all = np.asarray(faces, dtype=np.int64)

    if cfg.include_cooling_channels:
        z0 = 0.08 * cfg.span_m
        z1 = 0.92 * cfg.span_m
        for chord_frac in (0.28, 0.55):
            cx = chord_frac * cfg.chord_tip_m + 0.3 * cfg.sweep_tip_m
            cv, cf = _build_cooling_cavity_cylinder(
                center_xy=(cx, 0.0005),
                radius=cfg.cooling_channel_radius_m,
                z_min=z0,
                z_max=z1,
                n_sides=cfg.cooling_channel_sides,
            )
            offset = verts_all.shape[0]
            verts_all = np.vstack([verts_all, cv])
            faces_all = np.vstack([faces_all, cf + offset])

    return ensure_float_array(verts_all, 3), ensure_index_array(faces_all, 3)


def export_mesh_obj(path: Path | str, vertices: np.ndarray, faces: np.ndarray) -> Path:
    """Write a Wavefront .obj mesh file (1-indexed faces)."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    v = ensure_float_array(vertices, 3)
    f = ensure_index_array(faces, 3)
    lines = ["# Aero Twin Parametric Turbine Blade\n"]
    lines.extend(f"v {x:.8f} {y:.8f} {z:.8f}\n" for x, y, z in v)
    lines.extend(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in f)
    out_path.write_text("".join(lines), encoding="utf-8")
    return out_path


def export_mesh_stl_binary(path: Path | str, vertices: np.ndarray, faces: np.ndarray) -> Path:
    """Write a binary STL file using vectorized face normal calculation."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    v = ensure_float_array(vertices, 3)
    f = ensure_index_array(faces, 3)
    tris = v[f]
    normals = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.divide(normals, np.maximum(norms, 1e-18))

    header = b"Aero Twin Binary STL Turbine Blade".ljust(80, b"\x00")
    record_dtype = np.dtype(
        [("normal", "<f4", (3,)), ("verts", "<f4", (3, 3)), ("attr", "<u2")]
    )
    records = np.zeros(f.shape[0], dtype=record_dtype)
    records["normal"] = normals.astype(np.float32)
    records["verts"] = tris.astype(np.float32)

    with out_path.open("wb") as fh:
        fh.write(header)
        fh.write(struct.pack("<I", f.shape[0]))
        fh.write(records.tobytes())
    return out_path


def export_mesh_glb(path: Path | str, vertices: np.ndarray, faces: np.ndarray) -> Path:
    """Write a valid glTF 2.0 binary (.glb) file compatible with Three.js GLTFLoader."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    v = ensure_float_array(vertices, 3).astype("<f4")
    f = ensure_index_array(faces, 3).astype("<u4")
    if v.shape[0] == 0 or f.shape[0] == 0:
        raise MeshValidationError("Cannot export empty mesh to GLB.")

    pos_bytes = v.tobytes()
    idx_bytes = f.tobytes()
    bin_blob = pos_bytes + idx_bytes
    bin_pad = (-len(bin_blob)) % 4
    bin_blob += b"\x00" * bin_pad

    gltf: Dict[str, object] = {
        "asset": {"version": "2.0", "generator": "AeroTwin-Member3"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": "TurbineBlade"}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
        "buffers": [{"byteLength": len(bin_blob)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(pos_bytes), "target": 34962},
            {"buffer": 0, "byteOffset": len(pos_bytes), "byteLength": len(idx_bytes), "target": 34963},
        ],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": int(v.shape[0]),
                "type": "VEC3",
                "min": [float(x) for x in np.min(v, axis=0)],
                "max": [float(x) for x in np.max(v, axis=0)],
            },
            {
                "bufferView": 1,
                "componentType": 5125,
                "count": int(f.size),
                "type": "SCALAR",
            },
        ],
    }
    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    json_pad = (-len(json_bytes)) % 4
    json_bytes += b" " * json_pad

    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_blob)
    with out_path.open("wb") as fh:
        fh.write(struct.pack("<III", 0x46546C67, 2, total_len))
        fh.write(struct.pack("<II", len(json_bytes), 0x4E4F534A))
        fh.write(json_bytes)
        fh.write(struct.pack("<II", len(bin_blob), 0x004E4942))
        fh.write(bin_blob)
    return out_path


def export_blade_mesh(path: Path | str, vertices: np.ndarray, faces: np.ndarray) -> Path:
    """Dispatch export based on file suffix (.obj, .stl, .glb)."""
    suffix = Path(path).suffix.lower()
    if suffix == ".obj":
        return export_mesh_obj(path, vertices, faces)
    if suffix == ".stl":
        return export_mesh_stl_binary(path, vertices, faces)
    if suffix == ".glb":
        return export_mesh_glb(path, vertices, faces)
    raise MeshFormatError(f"Unsupported export extension '{suffix}'. Expected .obj, .stl, or .glb.")


if __name__ == "__main__":
    import tempfile

    verts, tris = generate_turbine_blade_mesh()
    with tempfile.TemporaryDirectory() as tmpdir:
        base = Path(tmpdir)
        p_obj = export_blade_mesh(base / "blade.obj", verts, tris)
        p_stl = export_blade_mesh(base / "blade.stl", verts, tris)
        p_glb = export_blade_mesh(base / "blade.glb", verts, tris)
        assert p_obj.stat().st_size > 0 and p_stl.stat().st_size > 0 and p_glb.stat().st_size > 0
        print(
            f"[Day 02] OK | verts={verts.shape[0]} faces={tris.shape[0]} | "
            f"OBJ={p_obj.stat().st_size}B STL={p_stl.stat().st_size}B GLB={p_glb.stat().st_size}B"
        )

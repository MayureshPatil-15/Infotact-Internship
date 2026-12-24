"""Day 14: Three.js WebGL BufferGeometry Vertex-Attribute Packer.

Converts normalized blade geometry and ThermalFieldFrameSchema temperatures into
ready-to-upload Float32Array / Uint32Array WebGL buffers with a piecewise-linear
Inferno thermal colormap lookup table (LUT) for Member 4's React/Three.js renderer.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import struct
import sys
from typing import Dict
import numpy as np

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aerotwin_data_meshing.day_01_project_config_and_schemas import (
    StreamingSchemaError,
    ThermalFieldFrameSchema,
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
from aerotwin_data_meshing.day_13_thermal_field_serializer import build_thermal_frame_from_mesh

# 6-stop Inferno-inspired thermal colormap (cool cobalt -> magenta -> crimson -> orange -> yellow -> white)
_THERMAL_LUT_STOPS = np.array(
    [
        [0.07, 0.14, 0.45],
        [0.42, 0.09, 0.52],
        [0.76, 0.19, 0.28],
        [0.95, 0.48, 0.10],
        [0.99, 0.82, 0.25],
        [0.99, 0.98, 0.85],
    ],
    dtype=np.float32,
)


@dataclass
class WebGLThermalPacket:
    """Packed Three.js BufferGeometry arrays and interleaved binary payload."""

    frame_id: int
    timestamp_s: float
    vertex_count: int
    face_count: int
    positions_f32: np.ndarray
    normals_f32: np.ndarray
    temperatures_f32: np.ndarray
    colors_rgb_f32: np.ndarray
    indices_u32: np.ndarray
    t_min_k: float
    t_max_k: float

    def to_binary_buffer(self) -> bytes:
        """Pack arrays into a single WebGL-ready binary buffer with byte-length header."""
        header = struct.pack(
            "<4sIIff ff",
            b"ATGL",
            self.vertex_count,
            self.face_count,
            self.timestamp_s,
            float(self.frame_id),
            self.t_min_k,
            self.t_max_k,
        )
        return (
            header
            + self.positions_f32.tobytes()
            + self.normals_f32.tobytes()
            + self.temperatures_f32.tobytes()
            + self.colors_rgb_f32.tobytes()
            + self.indices_u32.tobytes()
        )

    def attribute_byte_offsets(self) -> Dict[str, int]:
        """Return exact byte offsets for JS TypedArray views over to_binary_buffer()."""
        hdr = 28
        n = self.vertex_count
        f = self.face_count
        pos_len = n * 3 * 4
        norm_len = n * 3 * 4
        temp_len = n * 4
        col_len = n * 3 * 4
        idx_len = f * 3 * 4
        return {
            "positions": hdr,
            "normals": hdr + pos_len,
            "temperatures": hdr + pos_len + norm_len,
            "colors": hdr + pos_len + norm_len + temp_len,
            "indices": hdr + pos_len + norm_len + temp_len + col_len,
            "total_bytes": hdr + pos_len + norm_len + temp_len + col_len + idx_len,
        }


def temperature_to_thermal_rgb(
    temperatures_k: np.ndarray,
    t_min_k: float,
    t_max_k: float,
) -> np.ndarray:
    """Map scalar temperatures (N,) to normalized RGB vertex colors (N, 3) float32."""
    temps = np.asarray(temperatures_k, dtype=np.float32).ravel()
    span = max(float(t_max_k - t_min_k), 1e-6)
    u = np.clip((temps - float(t_min_k)) / span, 0.0, 1.0)

    n_stops = _THERMAL_LUT_STOPS.shape[0]
    scaled = u * (n_stops - 1)
    idx0 = np.floor(scaled).astype(np.int64)
    idx0 = np.clip(idx0, 0, n_stops - 2)
    frac = (scaled - idx0)[:, None]

    c0 = _THERMAL_LUT_STOPS[idx0]
    c1 = _THERMAL_LUT_STOPS[idx0 + 1]
    return np.ascontiguousarray(c0 + frac * (c1 - c0), dtype=np.float32)


def pack_webgl_thermal_attributes(
    mesh: NormalizedBladeMesh,
    frame: ThermalFieldFrameSchema,
    global_t_min_k: float | None = None,
    global_t_max_k: float | None = None,
) -> WebGLThermalPacket:
    """Build Three.js BufferGeometry attribute packet from mesh and thermal frame."""
    frame.validate()
    n_verts = mesh.vertices.shape[0]
    if frame.positions_xyz.shape[0] != n_verts:
        raise StreamingSchemaError(
            f"Frame vertex count ({frame.positions_xyz.shape[0]}) != mesh vertex count ({n_verts})."
        )

    t_lo = float(global_t_min_k) if global_t_min_k is not None else frame.t_min_k
    t_hi = float(global_t_max_k) if global_t_max_k is not None else frame.t_max_k
    colors_rgb = temperature_to_thermal_rgb(frame.temperature_k, t_lo, t_hi)

    return WebGLThermalPacket(
        frame_id=frame.frame_id,
        timestamp_s=frame.timestamp_s,
        vertex_count=n_verts,
        face_count=int(mesh.faces.shape[0]),
        positions_f32=mesh.threejs_positions,
        normals_f32=np.ascontiguousarray(mesh.vertex_normals.astype(np.float32).ravel()),
        temperatures_f32=np.ascontiguousarray(frame.temperature_k.astype(np.float32).ravel()),
        colors_rgb_f32=np.ascontiguousarray(colors_rgb.ravel()),
        indices_u32=mesh.threejs_indices,
        t_min_k=t_lo,
        t_max_k=t_hi,
    )


if __name__ == "__main__":
    import tempfile

    verts, tris = generate_turbine_blade_mesh()
    with tempfile.TemporaryDirectory() as tmpdir:
        obj_p = export_blade_mesh(Path(tmpdir) / "blade.obj", verts, tris)
        norm = normalize_for_pinn_and_threejs(load_cad_mesh(obj_p))
        frame = build_thermal_frame_from_mesh(norm.vertices, frame_id=5, timestamp_s=6.0)
        pkt = pack_webgl_thermal_attributes(norm, frame, global_t_min_k=550.0, global_t_max_k=1450.0)
        buf = pkt.to_binary_buffer()
        offsets = pkt.attribute_byte_offsets()

        assert len(buf) == offsets["total_bytes"]
        assert pkt.colors_rgb_f32.shape == (norm.vertices.shape[0] * 3,)
        assert np.all((pkt.colors_rgb_f32 >= 0.0) & (pkt.colors_rgb_f32 <= 1.0))
        print(
            f"[Day 14] OK | verts={pkt.vertex_count} faces={pkt.face_count} | "
            f"ATGL_bytes={len(buf)} | indices_offset={offsets['indices']}"
        )

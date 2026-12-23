"""Day 13: Binary & JSON (x, y, z, T) Scalar Thermal Field Serializer.

Implements compact little-endian binary wire framing (ATRM v1 with optional
uint16 temperature quantization and CRC32 integrity) and JSON serialization
for ThermalFieldFrameSchema, plus a physically motivated reference thermal field.
"""

from __future__ import annotations

import json
from pathlib import Path
import struct
import sys
from typing import Tuple
import zlib
import numpy as np

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aerotwin_data_meshing.day_01_project_config_and_schemas import (
    PhysicalConstants,
    StreamingSchemaError,
    ThermalFieldFrameSchema,
    ensure_float_array,
)
from aerotwin_data_meshing.day_02_parametric_blade_cad import (
    export_blade_mesh,
    generate_turbine_blade_mesh,
)
from aerotwin_data_meshing.day_03_cad_loader_and_validator import load_cad_mesh
from aerotwin_data_meshing.day_04_mesh_repair_and_normalization import normalize_for_pinn_and_threejs

_MAGIC = b"ATRM"
_VERSION = 1
_HEADER_STRUCT = struct.Struct("<4sHHI f I ff I")  # 32 bytes fixed header


def evaluate_reference_thermal_field(
    positions_xyz: np.ndarray,
    timestamp_s: float,
    constants: PhysicalConstants | None = None,
) -> np.ndarray:
    """Synthesize a physically realistic 3D transient turbine blade temperature field (K).

    Models stagnation heating near the leading edge (x -> 0), spanwise hot-streak
    profile peaking around 65% span, internal cooling-channel thermal sinks, and
    exponential transient warm-up over t in [0, 10s].
    """
    constants = constants or PhysicalConstants()
    pts = ensure_float_array(positions_xyz, 3)
    x = pts[:, 0]
    y = pts[:, 1]
    z = pts[:, 2]
    z_max = max(float(np.max(z)), 1e-6)
    z_norm = np.clip(z / z_max, 0.0, 1.0)

    # Transient thermal rise factor (0.25 at t=0s -> ~0.98 at t=10s)
    tau = 2.8
    ramp = 1.0 - 0.75 * np.exp(-max(timestamp_s, 0.0) / tau)

    t_base = constants.ambient_temp_k + 320.0
    t_gas_delta = constants.combustion_gas_temp_k - t_base

    # Leading-edge stagnation heating + suction-side slightly hotter than pressure-side
    le_heat = np.exp(-x / 0.22)
    span_streak = 0.65 + 0.35 * np.sin(np.pi * np.clip((z_norm - 0.1) / 0.85, 0.0, 1.0))
    suction_bias = 1.0 + 0.08 * np.tanh(y / 0.02)

    # Internal cooling channel local temperature sinks around x=0.28 and x=0.55
    cool_1 = np.exp(-(((x - 0.28) ** 2 + (y ** 2)) / (0.045**2)))
    cool_2 = np.exp(-(((x - 0.55) ** 2 + (y ** 2)) / (0.045**2)))
    cooling_drop = 210.0 * np.clip(cool_1 + cool_2, 0.0, 1.2) * np.sin(np.pi * z_norm)

    temps = t_base + ramp * (t_gas_delta * (0.35 + 0.65 * le_heat) * span_streak * suction_bias - cooling_drop)
    return np.clip(temps, constants.ambient_temp_k, constants.combustion_gas_temp_k + 50.0).astype(np.float32)


def serialize_thermal_frame_binary(
    frame: ThermalFieldFrameSchema,
    quantize_temp_u16: bool = False,
) -> bytes:
    """Pack a ThermalFieldFrameSchema into a CRC32-protected binary ATRM packet."""
    frame.validate()
    pos_f32 = np.ascontiguousarray(frame.positions_xyz, dtype="<f4")
    temp_f32 = np.ascontiguousarray(frame.temperature_k, dtype="<f4")
    mesh_id_bytes = frame.mesh_id.encode("utf-8")

    flags = 1 if quantize_temp_u16 else 0
    header = _HEADER_STRUCT.pack(
        _MAGIC,
        _VERSION,
        flags,
        int(frame.frame_id),
        float(frame.timestamp_s),
        int(pos_f32.shape[0]),
        float(frame.t_min_k),
        float(frame.t_max_k),
        len(mesh_id_bytes),
    )

    if quantize_temp_u16:
        span = max(float(frame.t_max_k - frame.t_min_k), 1e-6)
        norm = np.clip((temp_f32 - frame.t_min_k) / span, 0.0, 1.0)
        temp_bytes = np.round(norm * 65535.0).astype("<u2").tobytes()
    else:
        temp_bytes = temp_f32.tobytes()

    body = header + mesh_id_bytes + pos_f32.tobytes() + temp_bytes
    crc = zlib.crc32(body) & 0xFFFFFFFF
    return body + struct.pack("<I", crc)


def deserialize_thermal_frame_binary(payload: bytes) -> ThermalFieldFrameSchema:
    """Unpack and verify a CRC32-protected binary ATRM thermal frame."""
    if len(payload) < _HEADER_STRUCT.size + 4:
        raise StreamingSchemaError("Binary thermal payload too short.")

    body = payload[:-4]
    expected_crc = struct.unpack("<I", payload[-4:])[0]
    actual_crc = zlib.crc32(body) & 0xFFFFFFFF
    if actual_crc != expected_crc:
        raise StreamingSchemaError(f"CRC32 mismatch: expected {expected_crc:#x}, got {actual_crc:#x}.")

    magic, version, flags, frame_id, ts, n_verts, t_min, t_max, id_len = _HEADER_STRUCT.unpack_from(body, 0)
    if magic != _MAGIC or version != _VERSION:
        raise StreamingSchemaError(f"Unsupported ATRM header: magic={magic!r}, version={version}.")

    offset = _HEADER_STRUCT.size
    mesh_id = body[offset : offset + id_len].decode("utf-8")
    offset += id_len

    pos_len = n_verts * 3 * 4
    pos = np.frombuffer(body, dtype="<f4", count=n_verts * 3, offset=offset).reshape(n_verts, 3).copy()
    offset += pos_len

    if flags & 1:
        q = np.frombuffer(body, dtype="<u2", count=n_verts, offset=offset).astype(np.float32)
        temps = t_min + (q / 65535.0) * max(t_max - t_min, 1e-6)
    else:
        temps = np.frombuffer(body, dtype="<f4", count=n_verts, offset=offset).copy()

    frame = ThermalFieldFrameSchema(
        frame_id=int(frame_id),
        timestamp_s=float(ts),
        mesh_id=mesh_id,
        positions_xyz=pos,
        temperature_k=temps,
        t_min_k=float(t_min),
        t_max_k=float(t_max),
    )
    frame.validate()
    return frame


def serialize_thermal_frame_json(frame: ThermalFieldFrameSchema) -> str:
    """Serialize ThermalFieldFrameSchema into compact JSON for REST/WebSocket fallback."""
    frame.validate()
    payload = {
        "frame_id": int(frame.frame_id),
        "timestamp_s": round(float(frame.timestamp_s), 5),
        "mesh_id": frame.mesh_id,
        "t_min_k": float(frame.t_min_k),
        "t_max_k": float(frame.t_max_k),
        "vertex_count": int(frame.positions_xyz.shape[0]),
        "positions_xyz": np.round(frame.positions_xyz.astype(np.float32), 6).tolist(),
        "temperature_k": np.round(frame.temperature_k.astype(np.float32), 3).tolist(),
    }
    return json.dumps(payload, separators=(",", ":"))


def deserialize_thermal_frame_json(raw: str) -> ThermalFieldFrameSchema:
    """Parse JSON payload back into a validated ThermalFieldFrameSchema."""
    obj = json.loads(raw)
    frame = ThermalFieldFrameSchema(
        frame_id=int(obj["frame_id"]),
        timestamp_s=float(obj["timestamp_s"]),
        mesh_id=str(obj["mesh_id"]),
        positions_xyz=np.asarray(obj["positions_xyz"], dtype=np.float32),
        temperature_k=np.asarray(obj["temperature_k"], dtype=np.float32),
        t_min_k=float(obj["t_min_k"]),
        t_max_k=float(obj["t_max_k"]),
    )
    frame.validate()
    return frame


def build_thermal_frame_from_mesh(
    positions_xyz: np.ndarray,
    frame_id: int,
    timestamp_s: float,
    mesh_id: str = "aero_twin_blade_v1",
) -> ThermalFieldFrameSchema:
    """Helper constructing a validated ThermalFieldFrameSchema at timestamp_s."""
    temps = evaluate_reference_thermal_field(positions_xyz, timestamp_s)
    frame = ThermalFieldFrameSchema(
        frame_id=frame_id,
        timestamp_s=timestamp_s,
        mesh_id=mesh_id,
        positions_xyz=np.asarray(positions_xyz, dtype=np.float32),
        temperature_k=temps,
        t_min_k=float(np.min(temps)),
        t_max_k=float(np.max(temps)),
    )
    frame.validate()
    return frame


if __name__ == "__main__":
    import tempfile

    verts, tris = generate_turbine_blade_mesh()
    with tempfile.TemporaryDirectory() as tmpdir:
        glb_p = export_blade_mesh(Path(tmpdir) / "blade.glb", verts, tris)
        norm = normalize_for_pinn_and_threejs(load_cad_mesh(glb_p))
        frame = build_thermal_frame_from_mesh(norm.vertices, frame_id=12, timestamp_s=3.5)

        bin_f32 = serialize_thermal_frame_binary(frame, quantize_temp_u16=False)
        bin_u16 = serialize_thermal_frame_binary(frame, quantize_temp_u16=True)
        restored_f32 = deserialize_thermal_frame_binary(bin_f32)
        restored_u16 = deserialize_thermal_frame_binary(bin_u16)
        restored_json = deserialize_thermal_frame_json(serialize_thermal_frame_json(frame))

        assert np.allclose(restored_f32.temperature_k, frame.temperature_k, atol=1e-4)
        max_q_err = float(np.max(np.abs(restored_u16.temperature_k - frame.temperature_k)))
        assert max_q_err < 0.02 and restored_json.frame_id == 12
        print(
            f"[Day 13] OK | verts={norm.vertices.shape[0]} | bin_f32={len(bin_f32)}B "
            f"bin_u16={len(bin_u16)}B | max_u16_err={max_q_err:.4f}K"
        )

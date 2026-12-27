"""Day 15: Apache Parquet & HDF5 Archival Exporter for Thermal & Collocation Data.

Persists multi-timestep (x, y, z, T) thermal field series and 4D collocation
batches to columnar Apache Parquet (via pyarrow) and hierarchical HDF5
(via h5py when installed, with compressed .npz archive fallback).
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Dict, List, Sequence, Tuple
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aerotwin_data_meshing.day_01_project_config_and_schemas import (
    CollocationBatchSchema,
    StreamingSchemaError,
    ThermalFieldFrameSchema,
)
from aerotwin_data_meshing.day_02_parametric_blade_cad import (
    export_blade_mesh,
    generate_turbine_blade_mesh,
)
from aerotwin_data_meshing.day_03_cad_loader_and_validator import load_cad_mesh
from aerotwin_data_meshing.day_04_mesh_repair_and_normalization import normalize_for_pinn_and_threejs
from aerotwin_data_meshing.day_07_boundary_surface_tagging import tag_blade_boundary_surfaces
from aerotwin_data_meshing.day_10_adaptive_residual_refinement import build_adaptive_collocation_batch
from aerotwin_data_meshing.day_13_thermal_field_serializer import build_thermal_frame_from_mesh


def export_thermal_frames_parquet(
    path: Path | str,
    frames: Sequence[ThermalFieldFrameSchema],
    compression: str = "snappy",
) -> Path:
    """Write a sequence of ThermalFieldFrameSchema snapshots to Apache Parquet."""
    if not frames:
        raise StreamingSchemaError("Cannot export empty frame sequence to Parquet.")
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    frame_ids: List[np.ndarray] = []
    timestamps: List[np.ndarray] = []
    vertex_ids: List[np.ndarray] = []
    xs, ys, zs, ts = [], [], [], []

    for fr in frames:
        fr.validate()
        n = fr.positions_xyz.shape[0]
        frame_ids.append(np.full(n, fr.frame_id, dtype=np.int32))
        timestamps.append(np.full(n, fr.timestamp_s, dtype=np.float32))
        vertex_ids.append(np.arange(n, dtype=np.int32))
        xs.append(fr.positions_xyz[:, 0].astype(np.float32))
        ys.append(fr.positions_xyz[:, 1].astype(np.float32))
        zs.append(fr.positions_xyz[:, 2].astype(np.float32))
        ts.append(fr.temperature_k.astype(np.float32))

    table = pa.table(
        {
            "frame_id": pa.array(np.concatenate(frame_ids)),
            "timestamp_s": pa.array(np.concatenate(timestamps)),
            "vertex_id": pa.array(np.concatenate(vertex_ids)),
            "x": pa.array(np.concatenate(xs)),
            "y": pa.array(np.concatenate(ys)),
            "z": pa.array(np.concatenate(zs)),
            "temperature_k": pa.array(np.concatenate(ts)),
        }
    )
    pq.write_table(table, out_path, compression=compression)
    return out_path


def read_thermal_frames_parquet(path: Path | str) -> Dict[str, np.ndarray]:
    """Load thermal field columns back from Parquet into NumPy arrays."""
    table = pq.read_table(Path(path))
    return {col: table[col].to_numpy(zero_copy_only=False) for col in table.column_names}


def export_collocation_parquet(path: Path | str, batch: CollocationBatchSchema) -> Path:
    """Persist interior and boundary collocation clouds into a single Parquet dataset."""
    batch.validate()
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    chunks_xyzt = [batch.interior_xyzt]
    chunks_zone = [np.full(batch.interior_xyzt.shape[0], "interior", dtype=object)]
    chunks_nx = [np.zeros(batch.interior_xyzt.shape[0], dtype=np.float32)]
    chunks_ny = [np.zeros(batch.interior_xyzt.shape[0], dtype=np.float32)]
    chunks_nz = [np.zeros(batch.interior_xyzt.shape[0], dtype=np.float32)]

    for zone, pts in batch.boundary_xyzt.items():
        norms = batch.boundary_normals[zone]
        chunks_xyzt.append(pts)
        chunks_zone.append(np.full(pts.shape[0], zone, dtype=object))
        chunks_nx.append(norms[:, 0].astype(np.float32))
        chunks_ny.append(norms[:, 1].astype(np.float32))
        chunks_nz.append(norms[:, 2].astype(np.float32))

    xyzt = np.vstack(chunks_xyzt)
    zones = np.concatenate(chunks_zone).tolist()
    table = pa.table(
        {
            "zone": pa.array(zones, type=pa.string()),
            "x": pa.array(xyzt[:, 0].astype(np.float32)),
            "y": pa.array(xyzt[:, 1].astype(np.float32)),
            "z": pa.array(xyzt[:, 2].astype(np.float32)),
            "t": pa.array(xyzt[:, 3].astype(np.float32)),
            "nx": pa.array(np.concatenate(chunks_nx)),
            "ny": pa.array(np.concatenate(chunks_ny)),
            "nz": pa.array(np.concatenate(chunks_nz)),
        }
    )
    pq.write_table(table, out_path, compression="snappy")
    return out_path


def export_thermal_series_hdf5(
    path: Path | str,
    frames: Sequence[ThermalFieldFrameSchema],
) -> Tuple[Path, str]:
    """Export time-indexed thermal matrix (T, N) to HDF5 (or compressed NPZ fallback)."""
    if not frames:
        raise StreamingSchemaError("Cannot export empty thermal series.")
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    positions = frames[0].positions_xyz.astype(np.float32)
    timestamps = np.array([f.timestamp_s for f in frames], dtype=np.float64)
    temps_matrix = np.vstack([f.temperature_k.astype(np.float32) for f in frames])

    try:
        import h5py  # type: ignore

        with h5py.File(out_path, "w") as hf:
            hf.attrs["mesh_id"] = frames[0].mesh_id
            hf.create_dataset("positions_xyz", data=positions, compression="gzip")
            hf.create_dataset("timestamps_s", data=timestamps)
            hf.create_dataset("temperature_k", data=temps_matrix, compression="gzip")
        return out_path, "hdf5"
    except ImportError:
        npz_path = out_path.with_suffix(".npz")
        np.savez_compressed(
            npz_path,
            mesh_id=np.array([frames[0].mesh_id]),
            positions_xyz=positions,
            timestamps_s=timestamps,
            temperature_k=temps_matrix,
        )
        return npz_path, "npz_fallback"


def load_thermal_series_hdf5(path: Path | str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load (positions_xyz, timestamps_s, temperature_k) from HDF5 or NPZ fallback."""
    p = Path(path)
    if p.suffix.lower() in {".h5", ".hdf5"}:
        import h5py  # type: ignore

        with h5py.File(p, "r") as hf:
            return hf["positions_xyz"][:], hf["timestamps_s"][:], hf["temperature_k"][:]
    with np.load(p) as data:
        return data["positions_xyz"], data["timestamps_s"], data["temperature_k"]


if __name__ == "__main__":
    import tempfile

    verts, tris = generate_turbine_blade_mesh()
    with tempfile.TemporaryDirectory() as tmpdir:
        base = Path(tmpdir)
        obj_p = export_blade_mesh(base / "blade.obj", verts, tris)
        norm = normalize_for_pinn_and_threejs(load_cad_mesh(obj_p))
        tagged = tag_blade_boundary_surfaces(norm)

        frames = [
            build_thermal_frame_from_mesh(norm.vertices, frame_id=i, timestamp_s=i * 2.5)
            for i in range(5)
        ]
        pq_path = export_thermal_frames_parquet(base / "thermal_frames.parquet", frames)
        pq_data = read_thermal_frames_parquet(pq_path)
        colloc = build_adaptive_collocation_batch(norm, tagged, n_pool=1536, n_select=512)
        colloc_pq = export_collocation_parquet(base / "collocation.parquet", colloc)
        h5_path, backend = export_thermal_series_hdf5(base / "thermal_series.h5", frames)
        pos_l, ts_l, tmat_l = load_thermal_series_hdf5(h5_path)

        assert pq_data["temperature_k"].shape[0] == 5 * norm.vertices.shape[0]
        assert tmat_l.shape == (5, norm.vertices.shape[0])
        assert colloc_pq.exists()
        print(
            f"[Day 15] OK | parquet_rows={pq_data['x'].shape[0]} ({pq_path.stat().st_size}B) | "
            f"series_backend={backend} shape={tmat_l.shape}"
        )


"""Day 12: DeepXDE GeometryXTime & PointSetBC Bridge Adapter.

Connects Member 3's tagged CAD surfaces, QMC/adaptive collocation clouds, and
boundary conditions directly to Member 1 & 2's DeepXDE training pipelines,
providing a compatible PointCloudGeometry shim when deepxde is not installed.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any, Dict, List
import numpy as np

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aerotwin_data_meshing.day_01_project_config_and_schemas import (
    CollocationBatchSchema,
    CoordinateFrameSpec,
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
from aerotwin_data_meshing.day_05_structured_spatial_grids import ray_cast_inside_mask
from aerotwin_data_meshing.day_07_boundary_surface_tagging import (
    BoundaryTaggingResult,
    tag_blade_boundary_surfaces,
)
from aerotwin_data_meshing.day_10_adaptive_residual_refinement import build_adaptive_collocation_batch
from aerotwin_data_meshing.day_11_pytorch_autograd_formatter import (
    PyTorchPhysicsBatch,
    format_collocation_for_pytorch,
)

try:
    import deepxde as dde  # type: ignore

    _HAS_DEEPXDE = True
except ImportError:
    dde = None
    _HAS_DEEPXDE = False


@dataclass
class DeepXDEPointSetRecord:
    """Serializes boundary zone coordinates, normals, and BC values for DeepXDE."""

    zone_name: str
    bc_type: str
    xyzt_points: np.ndarray
    normals: np.ndarray
    target_values: np.ndarray
    heat_transfer_coeff: float


class AeroTwinPointCloudGeometry:
    """DeepXDE-compatible 3D+t PointCloud geometry wrapper for the turbine blade."""

    def __init__(
        self,
        mesh: NormalizedBladeMesh,
        batch: CollocationBatchSchema,
        frame: CoordinateFrameSpec | None = None,
    ) -> None:
        batch.validate()
        self.mesh = mesh
        self.batch = batch
        self.frame = frame or CoordinateFrameSpec()
        self.interior_xyz = batch.interior_xyzt[:, :3]
        self.boundary_xyz = np.vstack([pts[:, :3] for pts in batch.boundary_xyzt.values()])
        self.boundary_normals_arr = np.vstack(list(batch.boundary_normals.values()))

    def inside(self, x: np.ndarray) -> np.ndarray:
        """Return boolean mask indicating whether spatial points x[:, :3] lie inside blade."""
        pts = np.asarray(x, dtype=np.float64)
        if pts.shape[1] < 3:
            raise ValueError("Input points must have at least 3 spatial columns.")
        return ray_cast_inside_mask(pts[:, :3], self.mesh.vertices, self.mesh.faces)

    def random_points(self, n: int, random: str = "pseudo") -> np.ndarray:
        """Draw n (x, y, z, t) interior points from the precomputed collocation cloud."""
        pool = self.batch.interior_xyzt
        if n <= pool.shape[0]:
            idx = np.random.default_rng(42).choice(pool.shape[0], size=n, replace=False)
            return pool[idx]
        idx = np.random.default_rng(42).choice(pool.shape[0], size=n, replace=True)
        return pool[idx]

    def random_boundary_points(self, n: int, random: str = "pseudo") -> np.ndarray:
        """Draw n (x, y, z, t) boundary points across all tagged blade surfaces."""
        pool = np.vstack(list(self.batch.boundary_xyzt.values()))
        replace = n > pool.shape[0]
        idx = np.random.default_rng(43).choice(pool.shape[0], size=n, replace=replace)
        return pool[idx]

    def boundary_normal(self, x: np.ndarray) -> np.ndarray:
        """Return nearest outward unit normal for query boundary points x."""
        q = np.asarray(x, dtype=np.float64)[:, :3]
        diff = q[:, None, :] - self.boundary_xyz[None, :, :]
        nearest = np.argmin(np.einsum("mki,mki->mk", diff, diff), axis=1)
        return self.boundary_normals_arr[nearest]


class AeroTwinDeepXDEBridge:
    """Builds DeepXDE GeometryXTime & PointSetBC objects (or compatible shim feed)."""

    def __init__(
        self,
        mesh: NormalizedBladeMesh,
        tagging: BoundaryTaggingResult,
        batch: CollocationBatchSchema,
        frame: CoordinateFrameSpec | None = None,
        constants: PhysicalConstants | None = None,
    ) -> None:
        self.mesh = mesh
        self.tagging = tagging
        self.batch = batch
        self.frame = frame or CoordinateFrameSpec()
        self.constants = constants or PhysicalConstants()
        self.geometry = AeroTwinPointCloudGeometry(mesh, batch, self.frame)

    def build_boundary_records(self) -> List[DeepXDEPointSetRecord]:
        """Generate structured boundary records for every tagged patch."""
        records: List[DeepXDEPointSetRecord] = []
        for zone, pts_xyzt in self.batch.boundary_xyzt.items():
            patch = self.tagging.patches[zone]  # type: ignore[index]
            targets = np.full((pts_xyzt.shape[0], 1), patch.spec.target_temp_k, dtype=np.float64)
            records.append(
                DeepXDEPointSetRecord(
                    zone_name=zone,
                    bc_type=patch.spec.bc_type,
                    xyzt_points=pts_xyzt,
                    normals=self.batch.boundary_normals[zone],
                    target_values=targets,
                    heat_transfer_coeff=patch.spec.heat_transfer_coeff_w_m2k,
                )
            )
        return records

    def to_deepxde_objects(self) -> Dict[str, Any]:
        """Return live DeepXDE PointCloud/GeometryXTime/PointSetBC or shim feed dict."""
        records = self.build_boundary_records()
        if _HAS_DEEPXDE:
            geom_3d = dde.geometry.PointCloud(
                points=self.geometry.interior_xyz,
                boundary_points=self.geometry.boundary_xyz,
                boundary_normals=self.geometry.boundary_normals_arr,
            )
            timedomain = dde.geometry.TimeDomain(self.frame.t_min_s, self.frame.t_max_s)
            geomtime = dde.geometry.GeometryXTime(geom_3d, timedomain)
            bcs = [
                dde.icbc.PointSetBC(rec.xyzt_points, rec.target_values, component=0)
                for rec in records
            ]
            return {
                "backend": "deepxde",
                "geomtime": geomtime,
                "bcs": bcs,
                "anchors": self.batch.interior_xyzt,
                "boundary_records": records,
            }

        return {
            "backend": "deepxde_shim",
            "geomtime": self.geometry,
            "bcs": records,
            "anchors": self.batch.interior_xyzt,
            "boundary_records": records,
        }

    def to_pytorch_physics_batch(self, device: str = "cpu") -> PyTorchPhysicsBatch:
        """Delegate formatting to Day 11 PyTorch autograd tensor adapter."""
        return format_collocation_for_pytorch(self.batch, self.tagging, self.frame, device=device)


if __name__ == "__main__":
    import tempfile

    verts, tris = generate_turbine_blade_mesh()
    with tempfile.TemporaryDirectory() as tmpdir:
        glb_p = export_blade_mesh(Path(tmpdir) / "blade.glb", verts, tris)
        norm = normalize_for_pinn_and_threejs(load_cad_mesh(glb_p))
        tagged = tag_blade_boundary_surfaces(norm)
        batch = build_adaptive_collocation_batch(norm, tagged, n_pool=2048, n_select=768)

        bridge = AeroTwinDeepXDEBridge(norm, tagged, batch)
        dde_bundle = bridge.to_deepxde_objects()
        pt_batch = bridge.to_pytorch_physics_batch()
        sample_b = bridge.geometry.random_boundary_points(32)
        normals_b = bridge.geometry.boundary_normal(sample_b)

        assert len(dde_bundle["boundary_records"]) == len(tagged.patches)
        assert np.allclose(np.linalg.norm(normals_b, axis=1), 1.0, atol=1e-5)
        assert pt_batch.xyzt.shape == (768, 4)
        print(
            f"[Day 12] OK | backend={dde_bundle['backend']} | anchors={dde_bundle['anchors'].shape} | "
            f"bc_zones={len(dde_bundle['bcs'])} | pt_backend={pt_batch.backend}"
        )

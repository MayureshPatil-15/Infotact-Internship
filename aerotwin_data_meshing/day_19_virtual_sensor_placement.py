"""Day 19: Virtual Thermocouple & IR Camera Sensor Placement Registry.

Places realistic thermocouple probes (leading edge, cooling channels, root,
trailing edge) and infrared (IR) thermography camera pixels (suction & pressure
surfaces) onto tagged blade faces with exact barycentric coordinates.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import sys
from typing import Any, Dict, List, Literal, Tuple
import numpy as np

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aerotwin_data_meshing.day_01_project_config_and_schemas import (
    BoundaryZoneName,
    MeshValidationError,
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
from aerotwin_data_meshing.day_07_boundary_surface_tagging import (
    BoundaryTaggingResult,
    tag_blade_boundary_surfaces,
)


@dataclass(frozen=True)
class VirtualSensorProbe:
    """Single virtual thermal sensor anchored to a tagged mesh triangle."""

    sensor_id: str
    sensor_kind: Literal["thermocouple", "ir_camera"]
    zone_name: BoundaryZoneName
    face_index: int
    barycentric_weights: Tuple[float, float, float]
    xyz: Tuple[float, float, float]
    outward_normal: Tuple[float, float, float]
    nominal_noise_std_k: float


class SensorRegistry:
    """Registry managing virtual thermocouple & IR sensors on the turbine blade."""

    def __init__(self, probes: List[VirtualSensorProbe] | None = None) -> None:
        self.probes: List[VirtualSensorProbe] = list(probes or [])

    def __len__(self) -> int:
        return len(self.probes)

    def positions_xyz(self) -> np.ndarray:
        """Return (S, 3) float64 spatial coordinates of all registered sensors."""
        if not self.probes:
            return np.empty((0, 3), dtype=np.float64)
        return np.asarray([p.xyz for p in self.probes], dtype=np.float64)

    def sensor_ids(self) -> Tuple[str, ...]:
        return tuple(p.sensor_id for p in self.probes)

    def noise_stds(self) -> np.ndarray:
        return np.asarray([p.nominal_noise_std_k for p in self.probes], dtype=np.float64)

    def query_by_zone(self, zone: BoundaryZoneName) -> List[VirtualSensorProbe]:
        return [p for p in self.probes if p.zone_name == zone]

    def to_manifest_dict(self) -> Dict[str, Any]:
        """Serialize sensor placement manifest for REST API & Member 1/2 logging."""
        return {
            "total_sensors": len(self.probes),
            "thermocouple_count": sum(1 for p in self.probes if p.sensor_kind == "thermocouple"),
            "ir_pixel_count": sum(1 for p in self.probes if p.sensor_kind == "ir_camera"),
            "sensors": [asdict(p) for p in self.probes],
        }

    @classmethod
    def place_default_turbine_array(
        cls,
        mesh: NormalizedBladeMesh,
        tagging: BoundaryTaggingResult,
        thermocouples_per_zone: Dict[BoundaryZoneName, int] | None = None,
        ir_pixels_per_side: int = 18,
    ) -> "SensorRegistry":
        """Place spanwise-stratified thermocouples and IR pixels on blade surfaces."""
        tc_plan: Dict[BoundaryZoneName, int] = thermocouples_per_zone or {
            "leading_edge": 6,
            "trailing_edge": 4,
            "cooling_channels": 4,
            "root": 3,
        }
        probes: List[VirtualSensorProbe] = []
        bary = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)

        def _stratified_select(zone: BoundaryZoneName, count: int) -> np.ndarray:
            patch = tagging.patches.get(zone)
            if patch is None or patch.face_indices.size == 0:
                raise MeshValidationError(f"Zone '{zone}' missing for sensor placement.")
            order = np.argsort(patch.face_centroids[:, 2], kind="mergesort")
            pick = np.linspace(0, order.size - 1, min(count, order.size)).astype(np.int64)
            return order[pick]

        tc_counter = 0
        for zone, count in tc_plan.items():
            patch = tagging.patches[zone]
            chosen = _stratified_select(zone, count)
            for idx in chosen:
                tc_counter += 1
                fi = int(patch.face_indices[idx])
                xyz = tuple(float(v) for v in patch.face_centroids[idx])
                nrm = tuple(float(v) for v in patch.face_normals[idx])
                probes.append(
                    VirtualSensorProbe(
                        sensor_id=f"TC_{tc_counter:03d}",
                        sensor_kind="thermocouple",
                        zone_name=zone,
                        face_index=fi,
                        barycentric_weights=bary,
                        xyz=xyz,  # type: ignore[arg-type]
                        outward_normal=nrm,  # type: ignore[arg-type]
                        nominal_noise_std_k=2.5,
                    )
                )

        ir_counter = 0
        for side_zone in ("suction_side", "pressure_side"):
            patch = tagging.patches.get(side_zone)  # type: ignore[arg-type]
            if patch is None:
                continue
            # Sort lexicographically by span (Z) and chord (X) for grid-like IR pixel coverage
            order = np.lexsort((patch.face_centroids[:, 0], patch.face_centroids[:, 2]))
            pick = np.linspace(0, order.size - 1, min(ir_pixels_per_side, order.size)).astype(np.int64)
            for idx in order[pick]:
                ir_counter += 1
                fi = int(patch.face_indices[idx])
                xyz = tuple(float(v) for v in patch.face_centroids[idx])
                nrm = tuple(float(v) for v in patch.face_normals[idx])
                probes.append(
                    VirtualSensorProbe(
                        sensor_id=f"IR_{ir_counter:03d}",
                        sensor_kind="ir_camera",
                        zone_name=side_zone,  # type: ignore[arg-type]
                        face_index=fi,
                        barycentric_weights=bary,
                        xyz=xyz,  # type: ignore[arg-type]
                        outward_normal=nrm,  # type: ignore[arg-type]
                        nominal_noise_std_k=4.5,
                    )
                )

        return cls(probes)


if __name__ == "__main__":
    import tempfile

    verts, tris = generate_turbine_blade_mesh()
    with tempfile.TemporaryDirectory() as tmpdir:
        obj_p = export_blade_mesh(Path(tmpdir) / "blade.obj", verts, tris)
        norm = normalize_for_pinn_and_threejs(load_cad_mesh(obj_p))
        tagged = tag_blade_boundary_surfaces(norm)
        reg = SensorRegistry.place_default_turbine_array(norm, tagged)
        manifest = reg.to_manifest_dict()
        assert manifest["thermocouple_count"] == 17 and manifest["ir_pixel_count"] == 36
        assert reg.positions_xyz().shape == (53, 3)
        print(
            f"[Day 19] OK | total_sensors={len(reg)} | "
            f"TC={manifest['thermocouple_count']} IR={manifest['ir_pixel_count']}"
        )

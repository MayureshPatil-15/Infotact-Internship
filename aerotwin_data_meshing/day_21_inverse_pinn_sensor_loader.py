"""Day 21: Inverse PINN Sensor Observation Loader & Weighted Data-Loss Builder.

Pairs noisy thermocouple/IR sensor readings (x_s, y_s, z_s, t_s, T_obs) with
inverse-variance uncertainty weights (1 / sigma^2), provides train/val splits by
sensor ID, and yields PyTorch (or NumPy proxy) mini-batches for inverse k(T) PINNs.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any, Iterator, Tuple
import numpy as np

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aerotwin_data_meshing.day_01_project_config_and_schemas import SensorReadingSchema
from aerotwin_data_meshing.day_02_parametric_blade_cad import (
    export_blade_mesh,
    generate_turbine_blade_mesh,
)
from aerotwin_data_meshing.day_03_cad_loader_and_validator import load_cad_mesh
from aerotwin_data_meshing.day_04_mesh_repair_and_normalization import normalize_for_pinn_and_threejs
from aerotwin_data_meshing.day_07_boundary_surface_tagging import tag_blade_boundary_surfaces
from aerotwin_data_meshing.day_11_pytorch_autograd_formatter import (
    _HAS_TORCH,
    AutogradTensorProxy,
    torch,
)
from aerotwin_data_meshing.day_19_virtual_sensor_placement import SensorRegistry
from aerotwin_data_meshing.day_20_sensor_noise_and_drift_injector import (
    generate_synthetic_sensor_dataset,
)


@dataclass
class InverseObservationBatch:
    """Mini-batch of valid sensor measurements and uncertainty weights."""

    xyzt: Any
    temperature_obs_k: Any
    inv_var_weights: Any
    backend: str


def _wrap_tensor(arr: np.ndarray, requires_grad: bool, device: str, dtype: str) -> Any:
    np_dt = np.float32 if dtype == "float32" else np.float64
    c_arr = np.ascontiguousarray(arr, dtype=np_dt)
    if _HAS_TORCH:
        t_dt = torch.float32 if dtype == "float32" else torch.float64
        return torch.tensor(c_arr, dtype=t_dt, device=device, requires_grad=requires_grad)
    return AutogradTensorProxy(c_arr, requires_grad=requires_grad, device=device)


class InverseSensorDataLoader:
    """Shuffled mini-batch loader for Member 1 & 2's inverse thermal PINN loss."""

    def __init__(
        self,
        readings: SensorReadingSchema,
        batch_size: int = 256,
        device: str = "cpu",
        dtype: str = "float32",
        shuffle: bool = True,
        seed: int = 42,
    ) -> None:
        readings.validate()
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1.")
        valid = ~readings.dropout_mask
        if not np.any(valid):
            raise ValueError("All sensor readings were marked as dropped out.")

        self.xyzt = readings.xyzt[valid]
        self.temps = readings.temperature_k[valid][:, None]
        raw_inv_var = 1.0 / np.square(readings.noise_std_k[valid])
        self.weights = (raw_inv_var / np.mean(raw_inv_var))[:, None]
        self.sensor_ids = np.asarray(readings.sensor_ids)[valid]
        self.batch_size = batch_size
        self.device = device
        self.dtype = dtype
        self.shuffle = shuffle
        self._rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return int(np.ceil(self.xyzt.shape[0] / self.batch_size))

    @property
    def sample_count(self) -> int:
        return int(self.xyzt.shape[0])

    def __iter__(self) -> Iterator[InverseObservationBatch]:
        n = self.xyzt.shape[0]
        order = self._rng.permutation(n) if self.shuffle else np.arange(n)
        for start in range(0, n, self.batch_size):
            idx = order[start : min(start + self.batch_size, n)]
            yield InverseObservationBatch(
                xyzt=_wrap_tensor(self.xyzt[idx], True, self.device, self.dtype),
                temperature_obs_k=_wrap_tensor(self.temps[idx], False, self.device, self.dtype),
                inv_var_weights=_wrap_tensor(self.weights[idx], False, self.device, self.dtype),
                backend="torch" if _HAS_TORCH else "numpy_proxy",
            )


def split_sensor_readings_by_probe(
    readings: SensorReadingSchema,
    val_fraction: float = 0.2,
    seed: int = 42,
) -> Tuple[SensorReadingSchema, SensorReadingSchema]:
    """Hold out entire physical sensors for spatial generalization validation."""
    if not (0.0 < val_fraction < 1.0):
        raise ValueError("val_fraction must be strictly between 0 and 1.")
    ids_arr = np.asarray(readings.sensor_ids)
    unique_ids = np.unique(ids_arr)
    rng = np.random.default_rng(seed)
    val_count = max(1, int(round(unique_ids.size * val_fraction)))
    val_ids = set(rng.choice(unique_ids, size=val_count, replace=False).tolist())
    is_val = np.array([sid in val_ids for sid in ids_arr], dtype=bool)
    is_train = ~is_val

    def _subset(mask: np.ndarray) -> SensorReadingSchema:
        sub = SensorReadingSchema(
            sensor_ids=tuple(ids_arr[mask].tolist()),
            sensor_kind=readings.sensor_kind,
            xyzt=readings.xyzt[mask],
            temperature_k=readings.temperature_k[mask],
            noise_std_k=readings.noise_std_k[mask],
            dropout_mask=readings.dropout_mask[mask],
        )
        sub.validate()
        return sub

    return _subset(is_train), _subset(is_val)


def compute_weighted_inverse_loss(t_pred: Any, batch: InverseObservationBatch) -> float:
    """Evaluate uncertainty-weighted observation loss mean(w * (T_pred - T_obs)^2)."""
    if _HAS_TORCH and hasattr(t_pred, "detach"):
        diff = t_pred - batch.temperature_obs_k
        return float(torch.mean(batch.inv_var_weights * (diff**2)).item())
    pred_np = t_pred.numpy() if hasattr(t_pred, "numpy") else np.asarray(t_pred)
    obs_np = batch.temperature_obs_k.numpy()
    w_np = batch.inv_var_weights.numpy()
    return float(np.mean(w_np * np.square(pred_np - obs_np)))


if __name__ == "__main__":
    import tempfile

    verts, tris = generate_turbine_blade_mesh()
    with tempfile.TemporaryDirectory() as tmpdir:
        obj_p = export_blade_mesh(Path(tmpdir) / "blade.obj", verts, tris)
        norm = normalize_for_pinn_and_threejs(load_cad_mesh(obj_p))
        tagged = tag_blade_boundary_surfaces(norm)
        reg = SensorRegistry.place_default_turbine_array(norm, tagged)
        readings, _, _ = generate_synthetic_sensor_dataset(reg, n_timesteps=31)
        train_r, val_r = split_sensor_readings_by_probe(readings, val_fraction=0.2)
        loader = InverseSensorDataLoader(train_r, batch_size=256)

        batches = list(loader)
        first = batches[0]
        loss_zero = compute_weighted_inverse_loss(first.temperature_obs_k, first)
        loss_shifted = compute_weighted_inverse_loss(first.temperature_obs_k.numpy() + 5.0, first)
        assert np.isclose(loss_zero, 0.0) and loss_shifted > 10.0
        print(
            f"[Day 21] OK | train_obs={loader.sample_count} val_obs={int(np.sum(~val_r.dropout_mask))} | "
            f"batches={len(batches)} | shifted_loss={loss_shifted:.2f}"
        )

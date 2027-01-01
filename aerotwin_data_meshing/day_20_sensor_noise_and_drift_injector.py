"""Day 20: Synthetic Sensor Noise, Thermal Drift & Dropout Injector.

Generates realistic transient thermocouple and IR thermography observations over
t in [0.0s, 10.0s] with configurable Gaussian white noise, calibration bias,
temporal thermal drift, and packet dropout for inverse k(T) PINN discovery.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Tuple
import numpy as np

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aerotwin_data_meshing.day_01_project_config_and_schemas import (
    CoordinateFrameSpec,
    PhysicalConstants,
    SensorReadingSchema,
)
from aerotwin_data_meshing.day_02_parametric_blade_cad import (
    export_blade_mesh,
    generate_turbine_blade_mesh,
)
from aerotwin_data_meshing.day_03_cad_loader_and_validator import load_cad_mesh
from aerotwin_data_meshing.day_04_mesh_repair_and_normalization import normalize_for_pinn_and_threejs
from aerotwin_data_meshing.day_07_boundary_surface_tagging import tag_blade_boundary_surfaces
from aerotwin_data_meshing.day_13_thermal_field_serializer import evaluate_reference_thermal_field
from aerotwin_data_meshing.day_19_virtual_sensor_placement import SensorRegistry


@dataclass(frozen=True)
class SensorNoiseConfig:
    """Noise, bias, drift, and dropout parameters for inverse PINN datasets."""

    gaussian_std_tc_k: float = 2.5
    gaussian_std_ir_k: float = 4.5
    calibration_bias_std_k: float = 1.2
    linear_drift_k_per_s: float = 0.25
    periodic_drift_amp_k: float = 0.8
    dropout_prob: float = 0.05
    true_conductivity_w_mk: float = 11.4
    seed: int = 42

    def validate(self) -> None:
        if self.gaussian_std_tc_k <= 0.0 or self.gaussian_std_ir_k <= 0.0:
            raise ValueError("Gaussian noise standard deviations must be positive.")
        if not (0.0 <= self.dropout_prob < 1.0):
            raise ValueError("dropout_prob must be in [0.0, 1.0).")
        if self.true_conductivity_w_mk <= 0.0:
            raise ValueError("true_conductivity_w_mk must be positive.")


@dataclass(frozen=True)
class SyntheticSensorSummary:
    """Quality diagnostics comparing noisy observations against clean ground truth."""

    total_observations: int
    valid_observations: int
    dropped_observations: int
    empirical_rmse_k: float
    empirical_snr_db: float
    true_conductivity_w_mk: float


def generate_synthetic_sensor_dataset(
    registry: SensorRegistry,
    n_timesteps: int = 51,
    frame: CoordinateFrameSpec | None = None,
    constants: PhysicalConstants | None = None,
    noise_cfg: SensorNoiseConfig | None = None,
) -> Tuple[SensorReadingSchema, np.ndarray, SyntheticSensorSummary]:
    """Generate transient noisy SensorReadingSchema + ground-truth vector + SNR metrics."""
    if len(registry) == 0:
        raise ValueError("SensorRegistry is empty.")
    if n_timesteps < 2:
        raise ValueError("n_timesteps must be >= 2.")

    frame = frame or CoordinateFrameSpec()
    frame.validate()
    constants = constants or PhysicalConstants()
    cfg = noise_cfg or SensorNoiseConfig()
    cfg.validate()

    rng = np.random.default_rng(cfg.seed)
    t_grid = np.linspace(frame.t_min_s, frame.t_max_s, n_timesteps, dtype=np.float64)
    s_xyz = registry.positions_xyz()
    n_sensors = s_xyz.shape[0]

    # Scale transient time constant inversely with thermal conductivity k_true
    k_ratio = cfg.true_conductivity_w_mk / constants.inconel_718_k_w_mk

    clean_temps_list = []
    xyzt_list = []
    for t_val in t_grid:
        t_eff = t_val * k_ratio
        t_clean = evaluate_reference_thermal_field(s_xyz, t_eff, constants=constants).astype(np.float64)
        clean_temps_list.append(t_clean)
        xyzt_list.append(np.column_stack([s_xyz, np.full(n_sensors, t_val, dtype=np.float64)]))

    clean_temps = np.concatenate(clean_temps_list)
    xyzt_all = np.vstack(xyzt_list)

    # Per-sensor noise std, calibration bias, and linear+periodic drift across timesteps
    base_std = np.array(
        [
            cfg.gaussian_std_tc_k if p.sensor_kind == "thermocouple" else cfg.gaussian_std_ir_k
            for p in registry.probes
        ],
        dtype=np.float64,
    )
    bias_per_sensor = rng.normal(0.0, cfg.calibration_bias_std_k, size=n_sensors)
    drift_sign = rng.choice([-1.0, 1.0], size=n_sensors)

    std_all = np.tile(base_std, n_timesteps)
    bias_all = np.tile(bias_per_sensor, n_timesteps)
    t_col = xyzt_all[:, 3]
    drift_all = np.tile(drift_sign, n_timesteps) * (
        cfg.linear_drift_k_per_s * t_col + cfg.periodic_drift_amp_k * np.sin(0.8 * t_col)
    )
    white_noise = rng.normal(0.0, std_all)

    noisy_temps = clean_temps + bias_all + drift_all + white_noise
    dropout_mask = rng.uniform(0.0, 1.0, size=noisy_temps.shape[0]) < cfg.dropout_prob
    sensor_ids = tuple(p.sensor_id for _ in range(n_timesteps) for p in registry.probes)

    schema = SensorReadingSchema(
        sensor_ids=sensor_ids,
        sensor_kind="mixed",
        xyzt=xyzt_all,
        temperature_k=noisy_temps,
        noise_std_k=std_all,
        dropout_mask=dropout_mask,
    )
    schema.validate()

    valid = ~dropout_mask
    err = noisy_temps[valid] - clean_temps[valid]
    rmse = float(np.sqrt(np.mean(err**2)))
    sig_power = float(np.var(clean_temps[valid]))
    noise_power = max(float(np.mean(err**2)), 1e-12)
    snr_db = float(10.0 * np.log10(max(sig_power / noise_power, 1e-12)))

    summary = SyntheticSensorSummary(
        total_observations=int(noisy_temps.shape[0]),
        valid_observations=int(np.sum(valid)),
        dropped_observations=int(np.sum(dropout_mask)),
        empirical_rmse_k=rmse,
        empirical_snr_db=snr_db,
        true_conductivity_w_mk=cfg.true_conductivity_w_mk,
    )
    return schema, clean_temps, summary


if __name__ == "__main__":
    import tempfile

    verts, tris = generate_turbine_blade_mesh()
    with tempfile.TemporaryDirectory() as tmpdir:
        obj_p = export_blade_mesh(Path(tmpdir) / "blade.obj", verts, tris)
        norm = normalize_for_pinn_and_threejs(load_cad_mesh(obj_p))
        tagged = tag_blade_boundary_surfaces(norm)
        reg = SensorRegistry.place_default_turbine_array(norm, tagged)
        readings, clean_t, stats = generate_synthetic_sensor_dataset(reg, n_timesteps=41)

        assert stats.valid_observations + stats.dropped_observations == stats.total_observations
        assert 15.0 < stats.empirical_snr_db < 60.0
        print(
            f"[Day 20] OK | obs={stats.valid_observations}/{stats.total_observations} | "
            f"RMSE={stats.empirical_rmse_k:.2f}K | SNR={stats.empirical_snr_db:.1f}dB"
        )

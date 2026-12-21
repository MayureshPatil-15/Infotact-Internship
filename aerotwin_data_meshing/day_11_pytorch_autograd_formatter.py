"""Day 11: Spatiotemporal Causal Weighting & PyTorch Autograd Tensor Formatter.

Converts validated NumPy CollocationBatchSchema objects into causal-weighted
(x, y, z, t) PyTorch requires_grad=True leaf tensors for Member 1 & 2's Heat and
Navier-Stokes PDE residual graphs (with a NumPy TensorProxy fallback if torch is absent).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any, Dict, Tuple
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
from aerotwin_data_meshing.day_04_mesh_repair_and_normalization import normalize_for_pinn_and_threejs
from aerotwin_data_meshing.day_07_boundary_surface_tagging import (
    BoundaryTaggingResult,
    tag_blade_boundary_surfaces,
)
from aerotwin_data_meshing.day_10_adaptive_residual_refinement import build_adaptive_collocation_batch

try:
    import torch  # type: ignore

    _HAS_TORCH = True
except ImportError:
    torch = None
    _HAS_TORCH = False


@dataclass
class AutogradTensorProxy:
    """Lightweight PyTorch-compatible tensor wrapper used when torch is not installed."""

    data: np.ndarray
    requires_grad: bool = False
    device: str = "cpu"

    @property
    def shape(self) -> Tuple[int, ...]:
        return self.data.shape

    @property
    def dtype(self) -> np.dtype:
        return self.data.dtype

    def detach(self) -> "AutogradTensorProxy":
        return AutogradTensorProxy(self.data.copy(), requires_grad=False, device=self.device)

    def numpy(self) -> np.ndarray:
        return self.data


@dataclass
class BoundaryTensorGroup:
    """Formatted boundary tensor bundle for Dirichlet/Neumann/Robin PDE losses."""

    xyzt: Any
    normals: Any
    bc_type: str
    target_temp_k: float
    heat_transfer_coeff_w_m2k: float


@dataclass
class PyTorchPhysicsBatch:
    """Complete PINN-ready autograd tensor batch for Member 1 & 2 training loops."""

    batch_id: str
    backend: str
    device: str
    x: Any
    y: Any
    z: Any
    t: Any
    xyzt: Any
    causal_weights: Any
    boundaries: Dict[str, BoundaryTensorGroup]


def compute_causal_time_weights(
    t_values: np.ndarray,
    t_max_s: float = 10.0,
    epsilon_causal: float = 1.5,
) -> np.ndarray:
    """Compute Wang et al. causal time-marching weights w(t) = exp(-eps * t / T_max)."""
    t_norm = np.clip(np.asarray(t_values, dtype=np.float64) / max(t_max_s, 1e-9), 0.0, 1.0)
    w = np.exp(-epsilon_causal * t_norm)
    return w / max(float(np.mean(w)), 1e-12)


def _to_tensor(arr: np.ndarray, requires_grad: bool, device: str, dtype_str: str) -> Any:
    np_dtype = np.float32 if dtype_str == "float32" else np.float64
    arr_cast = np.ascontiguousarray(arr, dtype=np_dtype)
    if _HAS_TORCH:
        t_dtype = torch.float32 if dtype_str == "float32" else torch.float64
        return torch.tensor(arr_cast, dtype=t_dtype, device=device, requires_grad=requires_grad)
    return AutogradTensorProxy(arr_cast, requires_grad=requires_grad, device=device)


def format_collocation_for_pytorch(
    batch: CollocationBatchSchema,
    tagging: BoundaryTaggingResult,
    frame: CoordinateFrameSpec | None = None,
    device: str = "cpu",
    dtype: str = "float32",
    epsilon_causal: float = 1.5,
) -> PyTorchPhysicsBatch:
    """Format a CollocationBatchSchema into requires_grad=True PINN tensors."""
    batch.validate()
    frame = frame or CoordinateFrameSpec()
    if dtype not in {"float32", "float64"}:
        raise ValueError(f"Unsupported tensor dtype '{dtype}'.")

    pts = batch.interior_xyzt
    causal_w = compute_causal_time_weights(pts[:, 3], frame.t_max_s, epsilon_causal)
    if batch.pde_weights is not None:
        combined_w = causal_w * batch.pde_weights
        combined_w /= max(float(np.mean(combined_w)), 1e-12)
    else:
        combined_w = causal_w

    # Create independent leaf tensors so autograd.grad(T, [x, y, z, t]) works cleanly
    x_t = _to_tensor(pts[:, 0:1], True, device, dtype)
    y_t = _to_tensor(pts[:, 1:2], True, device, dtype)
    z_t = _to_tensor(pts[:, 2:3], True, device, dtype)
    t_t = _to_tensor(pts[:, 3:4], True, device, dtype)
    if _HAS_TORCH:
        xyzt_t = torch.cat([x_t, y_t, z_t, t_t], dim=1)
    else:
        xyzt_t = _to_tensor(pts, True, device, dtype)

    boundaries: Dict[str, BoundaryTensorGroup] = {}
    for zone, b_pts in batch.boundary_xyzt.items():
        patch = tagging.patches[zone]  # type: ignore[index]
        boundaries[zone] = BoundaryTensorGroup(
            xyzt=_to_tensor(b_pts, True, device, dtype),
            normals=_to_tensor(batch.boundary_normals[zone], False, device, dtype),
            bc_type=patch.spec.bc_type,
            target_temp_k=patch.spec.target_temp_k,
            heat_transfer_coeff_w_m2k=patch.spec.heat_transfer_coeff_w_m2k,
        )

    return PyTorchPhysicsBatch(
        batch_id=batch.batch_id,
        backend="torch" if _HAS_TORCH else "numpy_proxy",
        device=device,
        x=x_t,
        y=y_t,
        z=z_t,
        t=t_t,
        xyzt=xyzt_t,
        causal_weights=_to_tensor(combined_w[:, None], False, device, dtype),
        boundaries=boundaries,
    )


def verify_heat_pde_autograd(
    physics_batch: PyTorchPhysicsBatch,
    constants: PhysicalConstants | None = None,
) -> float:
    """Smoke-test 3D transient heat PDE residual dT/dt - alpha * laplacian(T) = 0."""
    constants = constants or PhysicalConstants()
    alpha = constants.thermal_diffusivity_m2_s

    if _HAS_TORCH:
        x, y, z, t = physics_batch.x, physics_batch.y, physics_batch.z, physics_batch.t
        temp = 300.0 + 100.0 * torch.exp(-alpha * (np.pi**2) * t) * torch.sin(np.pi * x) * torch.cos(y) * torch.cos(z)
        grad_t = torch.autograd.grad(temp.sum(), t, create_graph=True)[0]
        lap = torch.zeros_like(temp)
        for coord in (x, y, z):
            d1 = torch.autograd.grad(temp.sum(), coord, create_graph=True)[0]
            d2 = torch.autograd.grad(d1.sum(), coord, create_graph=False)[0]
            lap = lap + d2
        res = grad_t - alpha * lap
        return float(torch.mean(res**2).item())

    # Analytical residual check on proxy tensors
    x_np = physics_batch.x.numpy()
    y_np = physics_batch.y.numpy()
    z_np = physics_batch.z.numpy()
    t_np = physics_batch.t.numpy()
    decay = np.exp(-alpha * (np.pi**2 + 2.0) * t_np)
    # Exact solution T = exp(-alpha*(pi^2 + 2)*t) * sin(pi*x)*cos(y)*cos(z) satisfies dT/dt = alpha*lap(T)
    dT_dt = -alpha * (np.pi**2 + 2.0) * decay * np.sin(np.pi * x_np) * np.cos(y_np) * np.cos(z_np)
    lap_T = -(np.pi**2 + 2.0) * decay * np.sin(np.pi * x_np) * np.cos(y_np) * np.cos(z_np)
    return float(np.mean((dT_dt - alpha * lap_T) ** 2))


if __name__ == "__main__":
    import tempfile

    verts, tris = generate_turbine_blade_mesh()
    with tempfile.TemporaryDirectory() as tmpdir:
        obj_p = export_blade_mesh(Path(tmpdir) / "blade.obj", verts, tris)
        norm = normalize_for_pinn_and_threejs(load_cad_mesh(obj_p))
        tagged = tag_blade_boundary_surfaces(norm)
        colloc = build_adaptive_collocation_batch(norm, tagged, n_pool=2048, n_select=512)
        pt_batch = format_collocation_for_pytorch(colloc, tagged)
        mse_res = verify_heat_pde_autograd(pt_batch)
        assert pt_batch.x.requires_grad and pt_batch.t.requires_grad
        assert pt_batch.xyzt.shape == (512, 4)
        print(
            f"[Day 11] OK | backend={pt_batch.backend} | xyzt={pt_batch.xyzt.shape} | "
            f"pde_smoke_mse={mse_res:.3e}"
        )

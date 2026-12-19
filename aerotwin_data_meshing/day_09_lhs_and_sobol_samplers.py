"""Day 09: Quasi-Monte Carlo Latin Hypercube (LHS) & Sobol Collocation Samplers.

Implements low-discrepancy LHS and scrambled Sobol sequence collocation
samplers (via scipy.stats.qmc when available, with exact stratified NumPy LHS
and Halton/Van-der-Corput scrambled QMC fallbacks) plus centered L2 discrepancy.
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Dict, Literal
import numpy as np

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aerotwin_data_meshing.day_01_project_config_and_schemas import (
    CollocationBatchSchema,
    CoordinateFrameSpec,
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
from aerotwin_data_meshing.day_05_structured_spatial_grids import ray_cast_inside_mask
from aerotwin_data_meshing.day_07_boundary_surface_tagging import (
    BoundaryTaggingResult,
    tag_blade_boundary_surfaces,
)
from aerotwin_data_meshing.day_08_uniform_collocation_sampler import sample_boundary_uniform

_PRIMES = (2, 3, 5, 7, 11, 13)


def _van_der_corput_scrambled(n: int, base: int, shift: float) -> np.ndarray:
    """Compute Cranley-Patterson shifted radical inverse sequence in [0, 1)."""
    indices = np.arange(1, n + 1, dtype=np.int64)
    vals = np.zeros(n, dtype=np.float64)
    denom = float(base)
    while np.any(indices > 0):
        vals += (indices % base) / denom
        indices //= base
        denom *= base
    return (vals + shift) % 1.0


def generate_unit_qmc_samples(
    n_samples: int,
    dim: int,
    method: Literal["lhs", "sobol"] = "sobol",
    seed: int = 42,
) -> np.ndarray:
    """Generate low-discrepancy points in [0, 1)^dim via LHS or Sobol."""
    if n_samples <= 0 or dim <= 0:
        raise ValueError("n_samples and dim must be positive.")
    rng = np.random.default_rng(seed)

    try:
        from scipy.stats import qmc  # type: ignore

        if method == "lhs":
            return qmc.LatinHypercube(d=dim, seed=rng).random(n=n_samples)
        # Sobol works cleanly for any n with random_base2 or random(n)
        sampler = qmc.Sobol(d=dim, scramble=True, seed=rng)
        return sampler.random(n=n_samples)
    except ImportError:
        pass

    if method == "lhs":
        out = np.empty((n_samples, dim), dtype=np.float64)
        for d in range(dim):
            perm = rng.permutation(n_samples)
            u = rng.uniform(0.0, 1.0, size=n_samples)
            out[:, d] = (perm + u) / n_samples
        return out

    if dim > len(_PRIMES):
        raise ValueError(f"Fallback QMC supports dim <= {len(_PRIMES)}, got {dim}.")
    shifts = rng.uniform(0.0, 1.0, size=dim)
    cols = [_van_der_corput_scrambled(n_samples, _PRIMES[d], float(shifts[d])) for d in range(dim)]
    return np.column_stack(cols)


def centered_l2_discrepancy(unit_points: np.ndarray) -> float:
    """Compute Hickernell's centered L2 discrepancy CD2 for points in [0, 1]^d."""
    x = np.asarray(unit_points, dtype=np.float64)
    n, d = x.shape
    if n == 0:
        raise ValueError("Cannot compute discrepancy of empty point set.")

    term1 = (13.0 / 12.0) ** d
    abs_half = np.abs(x - 0.5)
    prod_t2 = np.prod(1.0 + 0.5 * abs_half - 0.5 * (abs_half**2), axis=1)
    term2 = (2.0 / n) * float(np.sum(prod_t2))

    # Pairwise discrepancy term computed in blocks to bound peak RAM
    block = 512
    pair_sum = 0.0
    for i in range(0, n, block):
        xi = x[i : i + block, None, :]
        for j in range(0, n, block):
            xj = x[None, j : j + block, :]
            factor = 1.0 + 0.5 * np.abs(xi - 0.5) + 0.5 * np.abs(xj - 0.5) - 0.5 * np.abs(xi - xj)
            pair_sum += float(np.sum(np.prod(factor, axis=2)))
    term3 = pair_sum / (n * n)
    return float(np.sqrt(max(term1 - term2 + term3, 0.0)))


def sample_interior_qmc(
    mesh: NormalizedBladeMesh,
    n_points: int,
    method: Literal["lhs", "sobol"] = "sobol",
    frame: CoordinateFrameSpec | None = None,
    seed: int = 42,
) -> np.ndarray:
    """Sample 4D (x, y, z, t) interior collocation points using LHS or Sobol."""
    frame = frame or CoordinateFrameSpec()
    frame.validate()
    bbox = mesh.metadata.bounding_box
    lo = np.array([bbox.min_corner[0], bbox.min_corner[1], bbox.min_corner[2], frame.t_min_s])
    hi = np.array([bbox.max_corner[0], bbox.max_corner[1], bbox.max_corner[2], frame.t_max_s])

    # Estimate solid fill fraction via initial 4096-point QMC probe
    probe_u = generate_unit_qmc_samples(4096, 4, method=method, seed=seed)
    probe_xyzt = lo + probe_u * (hi - lo)
    in_probe = ray_cast_inside_mask(probe_xyzt[:, :3], mesh.vertices, mesh.faces)
    fill_ratio = max(float(np.mean(in_probe)), 0.03)

    n_total = int(np.ceil((n_points / fill_ratio) * 1.35))
    for attempt in range(5):
        u_all = generate_unit_qmc_samples(n_total, 4, method=method, seed=seed + attempt + 1)
        xyzt_all = lo + u_all * (hi - lo)
        inside = ray_cast_inside_mask(xyzt_all[:, :3], mesh.vertices, mesh.faces)
        valid = xyzt_all[inside]
        if valid.shape[0] >= n_points:
            return valid[:n_points]
        n_total = int(n_total * 1.8)

    raise MeshValidationError(f"QMC sampler ({method}) could not collect {n_points} solid blade points.")


def build_qmc_collocation_batch(
    mesh: NormalizedBladeMesh,
    tagging: BoundaryTaggingResult,
    n_interior: int = 4096,
    n_boundary_per_zone: int = 256,
    method: Literal["lhs", "sobol"] = "sobol",
    frame: CoordinateFrameSpec | None = None,
    seed: int = 42,
) -> CollocationBatchSchema:
    """Build a low-discrepancy LHS or Sobol CollocationBatchSchema."""
    frame = frame or CoordinateFrameSpec()
    interior_xyzt = sample_interior_qmc(mesh, n_interior, method=method, frame=frame, seed=seed)
    b_xyz, b_norms = sample_boundary_uniform(mesh, tagging, n_boundary_per_zone, seed=seed + 10)

    boundary_xyzt: Dict[str, np.ndarray] = {}
    for idx, (zone, pts) in enumerate(b_xyz.items()):
        t_unit = generate_unit_qmc_samples(pts.shape[0], 1, method=method, seed=seed + 20 + idx)
        t_col = frame.t_min_s + t_unit * (frame.t_max_s - frame.t_min_s)
        boundary_xyzt[zone] = np.hstack([pts, t_col])

    batch = CollocationBatchSchema(
        batch_id=f"{method}_{n_interior}",
        sampler_kind=method,
        interior_xyzt=interior_xyzt,
        boundary_xyzt=boundary_xyzt,
        boundary_normals=b_norms,
    )
    batch.validate()
    return batch


if __name__ == "__main__":
    import tempfile

    mc_u = np.random.default_rng(7).uniform(0.0, 1.0, size=(512, 3))
    lhs_u = generate_unit_qmc_samples(512, 3, method="lhs", seed=7)
    sob_u = generate_unit_qmc_samples(512, 3, method="sobol", seed=7)
    d_mc = centered_l2_discrepancy(mc_u)
    d_lhs = centered_l2_discrepancy(lhs_u)
    d_sob = centered_l2_discrepancy(sob_u)
    assert d_sob < d_mc and d_lhs < d_mc

    verts, tris = generate_turbine_blade_mesh()
    with tempfile.TemporaryDirectory() as tmpdir:
        obj_p = export_blade_mesh(Path(tmpdir) / "blade.obj", verts, tris)
        norm = normalize_for_pinn_and_threejs(load_cad_mesh(obj_p))
        tagged = tag_blade_boundary_surfaces(norm)
        batch = build_qmc_collocation_batch(norm, tagged, n_interior=1536, method="sobol")
        assert batch.interior_xyzt.shape == (1536, 4)
        print(
            f"[Day 09] OK | CD2: MC={d_mc:.5f} > LHS={d_lhs:.5f}, Sobol={d_sob:.5f} | "
            f"batch={batch.interior_xyzt.shape}"
        )

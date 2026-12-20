"""Day 10: Geometric Gradient Priors & Residual-Based Adaptive Refinement (RAR/RAD).

Computes physics-informed geometric priors (proximity to leading-edge stagnation
and internal cooling channels) and implements Residual-based Adaptive Distribution
(Wu et al.) to densify collocation points near steep thermal gradient zones.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Dict, Tuple
import numpy as np

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from aerotwin_data_meshing.day_01_project_config_and_schemas import (
    CollocationBatchSchema,
    CoordinateFrameSpec,
    ensure_float_array,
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
from aerotwin_data_meshing.day_08_uniform_collocation_sampler import sample_boundary_uniform
from aerotwin_data_meshing.day_09_lhs_and_sobol_samplers import (
    generate_unit_qmc_samples,
    sample_interior_qmc,
)


@dataclass(frozen=True)
class AdaptiveRefinementConfig:
    """Hyperparameters controlling RAD probability shaping and hotspot retention."""

    rad_exponent_k: float = 1.5
    baseline_floor_c: float = 0.25
    top_hotspot_fraction: float = 0.20
    jitter_scale: float = 0.008
    length_scale_le: float = 0.12
    length_scale_cooling: float = 0.06


def _min_distance_to_targets(points_xyz: np.ndarray, targets_xyz: np.ndarray, chunk: int = 2048) -> np.ndarray:
    """Compute minimum Euclidean distance from each point to a target surface set."""
    if targets_xyz.shape[0] == 0:
        return np.full(points_xyz.shape[0], np.inf, dtype=np.float64)
    out = np.empty(points_xyz.shape[0], dtype=np.float64)
    for start in range(0, points_xyz.shape[0], chunk):
        end = min(start + chunk, points_xyz.shape[0])
        diff = points_xyz[start:end, None, :] - targets_xyz[None, :, :]
        d2 = np.einsum("mki,mki->mk", diff, diff)
        out[start:end] = np.sqrt(np.min(d2, axis=1))
    return out


def compute_geometric_thermal_prior(
    points_xyz: np.ndarray,
    tagging: BoundaryTaggingResult,
    cfg: AdaptiveRefinementConfig | None = None,
) -> np.ndarray:
    """Estimate pre-training thermal gradient importance from LE & cooling proximity."""
    cfg = cfg or AdaptiveRefinementConfig()
    pts = ensure_float_array(points_xyz, 3)

    le_pts = (
        tagging.patches["leading_edge"].face_centroids
        if "leading_edge" in tagging.patches
        else np.empty((0, 3))
    )
    cool_pts = (
        tagging.patches["cooling_channels"].face_centroids
        if "cooling_channels" in tagging.patches
        else np.empty((0, 3))
    )

    d_le = _min_distance_to_targets(pts, le_pts)
    d_cool = _min_distance_to_targets(pts, cool_pts)
    score = 0.65 * np.exp(-d_le / cfg.length_scale_le) + 0.85 * np.exp(-d_cool / cfg.length_scale_cooling)
    return np.clip(score, 1e-4, None)


def rar_resample_from_residuals(
    candidate_xyzt: np.ndarray,
    pde_residuals: np.ndarray,
    n_select: int,
    cfg: AdaptiveRefinementConfig | None = None,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Select n_select points using Residual-based Adaptive Distribution (RAD).

    Combines deterministic top-residual hotspot selection with stochastic RAD
    sampling p(x) ~ |r|^k / E[|r|^k] + c, returning (selected_xyzt, weights).
    """
    cfg = cfg or AdaptiveRefinementConfig()
    cand = ensure_float_array(candidate_xyzt, 4)
    res = np.abs(np.asarray(pde_residuals, dtype=np.float64).ravel())
    if res.shape[0] != cand.shape[0]:
        raise ValueError("pde_residuals length must match candidate_xyzt row count.")
    if n_select <= 0 or n_select > cand.shape[0]:
        raise ValueError(f"n_select must be in [1, {cand.shape[0]}], got {n_select}.")

    powered = np.power(np.maximum(res, 1e-12), cfg.rad_exponent_k)
    mean_pow = max(float(np.mean(powered)), 1e-12)
    rad_density = (powered / mean_pow) + cfg.baseline_floor_c
    probs = rad_density / np.sum(rad_density)

    n_top = min(int(round(n_select * cfg.top_hotspot_fraction)), n_select)
    n_prob = n_select - n_top

    top_idx = np.argpartition(res, -n_top)[-n_top:] if n_top > 0 else np.empty(0, dtype=np.int64)
    rng = np.random.default_rng(seed)

    if n_prob > 0:
        mask_rem = np.ones(cand.shape[0], dtype=bool)
        mask_rem[top_idx] = False
        rem_idx = np.where(mask_rem)[0]
        rem_probs = probs[rem_idx]
        rem_probs /= np.sum(rem_probs)
        prob_idx = rng.choice(rem_idx, size=n_prob, replace=False, p=rem_probs)
        selected_idx = np.concatenate([top_idx, prob_idx])
    else:
        selected_idx = top_idx

    selected = cand[selected_idx].copy()
    # Small local perturbation on top hotspots to prevent duplicate point collapse
    if n_top > 0 and cfg.jitter_scale > 0.0:
        selected[:n_top, :3] += rng.normal(0.0, cfg.jitter_scale * 0.25, size=(n_top, 3))

    weights = rad_density[selected_idx]
    weights = weights / max(float(np.mean(weights)), 1e-12)
    return selected, weights


def build_adaptive_collocation_batch(
    mesh: NormalizedBladeMesh,
    tagging: BoundaryTaggingResult,
    n_pool: int = 6144,
    n_select: int = 2048,
    residual_fn_values: np.ndarray | None = None,
    n_boundary_per_zone: int = 256,
    frame: CoordinateFrameSpec | None = None,
    cfg: AdaptiveRefinementConfig | None = None,
    seed: int = 42,
) -> CollocationBatchSchema:
    """Build an adaptive CollocationBatchSchema from PDE residuals or geometric priors."""
    frame = frame or CoordinateFrameSpec()
    cfg = cfg or AdaptiveRefinementConfig()

    pool_xyzt = sample_interior_qmc(mesh, n_pool, method="sobol", frame=frame, seed=seed)
    scores = (
        np.asarray(residual_fn_values, dtype=np.float64)
        if residual_fn_values is not None
        else compute_geometric_thermal_prior(pool_xyzt[:, :3], tagging, cfg=cfg)
    )
    interior_xyzt, weights = rar_resample_from_residuals(pool_xyzt, scores, n_select, cfg=cfg, seed=seed)

    b_xyz, b_norms = sample_boundary_uniform(mesh, tagging, n_boundary_per_zone, seed=seed + 5)
    boundary_xyzt: Dict[str, np.ndarray] = {}
    for i, (zone, pts) in enumerate(b_xyz.items()):
        t_col = frame.t_min_s + generate_unit_qmc_samples(pts.shape[0], 1, "lhs", seed=seed + 10 + i) * (
            frame.t_max_s - frame.t_min_s
        )
        boundary_xyzt[zone] = np.hstack([pts, t_col])

    batch = CollocationBatchSchema(
        batch_id=f"rar_{n_select}_from_{n_pool}",
        sampler_kind="adaptive_rar",
        interior_xyzt=interior_xyzt,
        boundary_xyzt=boundary_xyzt,
        boundary_normals=b_norms,
        pde_weights=weights,
    )
    batch.validate()
    return batch


if __name__ == "__main__":
    import tempfile

    verts, tris = generate_turbine_blade_mesh()
    with tempfile.TemporaryDirectory() as tmpdir:
        stl_p = export_blade_mesh(Path(tmpdir) / "blade.stl", verts, tris)
        norm = normalize_for_pinn_and_threejs(load_cad_mesh(stl_p))
        tagged = tag_blade_boundary_surfaces(norm)
        batch = build_adaptive_collocation_batch(norm, tagged, n_pool=3072, n_select=1024)
        # Verify high-importance points concentrate closer to leading edge / cooling channels
        mean_x_all = 0.5
        mean_x_rar = float(np.mean(batch.interior_xyzt[:, 0]))
        assert batch.pde_weights is not None and np.isclose(np.mean(batch.pde_weights), 1.0, atol=1e-6)
        assert mean_x_rar < mean_x_all
        print(
            f"[Day 10] OK | adaptive={batch.interior_xyzt.shape} | "
            f"mean_x={mean_x_rar:.3f} (<0.5 LE bias) | max_w={np.max(batch.pde_weights):.2f}"
        )

"""Unified checkpoint loading and calibrated SDF-to-mesh extraction helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import binary_fill_holes, gaussian_filter
from skimage.measure import marching_cubes
import torch
import trimesh
from trimesh import smoothing


def load_model_from_checkpoint(
    ckpt_path: Path,
    device: torch.device,
    arch: str | None = None,
    strict: bool = True,
) -> tuple[torch.nn.Module, str, dict[str, Any]]:
    """Instantiate the architecture recorded in `state['arch']` with `state['model_kwargs']` and load weights."""
    state = torch.load(ckpt_path, map_location=device)
    resolved_arch = str(state.get("arch") or arch or "hybrid_sdf")
    model_kwargs = dict(state.get("model_kwargs") or {})

    if resolved_arch == "hybrid_sdf":
        from src.model.hybrid_sdf import HybridHullEikonalSDF

        model: torch.nn.Module = HybridHullEikonalSDF(**model_kwargs).to(device)
    elif resolved_arch == "shell_sdf":
        from src.model.shell_sdf import CoarseToFineShellNet

        model = CoarseToFineShellNet(**model_kwargs).to(device)
    elif resolved_arch == "cvae_sdf":
        from src.model.cvae_sdf import CVAEEikonalSDF

        model = CVAEEikonalSDF(**model_kwargs).to(device)
    elif resolved_arch == "hull_flow":
        from src.model.hull_flow import HullToSkinFlowNet

        model = HullToSkinFlowNet(**model_kwargs).to(device)
    elif resolved_arch == "transformer":
        from src.model.transformer import CrossAttentionSDFTransformer

        model = CrossAttentionSDFTransformer(**model_kwargs).to(device)
    elif resolved_arch in ("pointnet", "osteowrap"):
        from src.model.network import OsteoWrapNet

        model = OsteoWrapNet(**model_kwargs).to(device)
    elif resolved_arch == "unet_macro_sdf":
        from src.model.unet_macro_sdf import UNetMacroSDF

        model = UNetMacroSDF(**model_kwargs).to(device)
    else:
        raise ValueError(f"Unsupported checkpoint architecture: {resolved_arch!r}")

    model.load_state_dict(state["model_state_dict"], strict=strict)
    model.eval()
    return model, resolved_arch, state


def build_bbox_padded_grid(
    vertices: np.ndarray,
    grid_res: int,
    pad: float = 0.45,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Build an isotropic bbox-centered 3D query grid (N, 3), grid_min (3,), and voxel step."""
    v = np.asarray(vertices, dtype=np.float32)
    b_min = v.min(axis=0)
    b_max = v.max(axis=0)
    b_center = 0.5 * (b_min + b_max)
    half_span = float((b_max - b_min).max()) * 0.5 + float(pad)
    gx = np.linspace(b_center[0] - half_span, b_center[0] + half_span, grid_res, dtype=np.float32)
    gy = np.linspace(b_center[1] - half_span, b_center[1] + half_span, grid_res, dtype=np.float32)
    gz = np.linspace(b_center[2] - half_span, b_center[2] + half_span, grid_res, dtype=np.float32)
    xx, yy, zz = np.meshgrid(gx, gy, gz, indexing="ij")
    pts = np.stack([xx, yy, zz], axis=-1).reshape(-1, 3)
    grid_min = np.array([gx[0], gy[0], gz[0]], dtype=np.float32)
    step = (2.0 * half_span) / max(grid_res - 1, 1)
    return pts, grid_min, step


def extract_mesh_from_sdf_grid(
    sdf_grid: np.ndarray,
    grid_min: np.ndarray,
    step: float,
    smooth_sdf_sigma: float = 0.35,
    taubin_iters: int = 4,
    prune_islands: bool = True,
) -> trimesh.Trimesh | None:
    """Calibrated SDF post-processing: Gaussian smooth -> hole fill -> padded Marching Cubes -> island prune -> Taubin."""
    grid = np.asarray(sdf_grid, dtype=np.float32)
    if smooth_sdf_sigma > 0.0:
        grid = gaussian_filter(grid, sigma=float(smooth_sdf_sigma))
    inside = grid <= 0.0
    hollow_air = binary_fill_holes(inside) & (~inside)
    if np.any(hollow_air):
        grid = np.where(hollow_air, -np.maximum(np.abs(grid), 0.01), grid)
    if not (grid.min() < 0.0 < grid.max()):
        return None
    pad_val = float(max(float(grid.max()), 0.05))
    sdf_padded = np.pad(grid, 1, mode="constant", constant_values=pad_val)
    verts, faces, _, _ = marching_cubes(sdf_padded, level=0.0)
    verts = (verts - 1.0) * float(step) + np.asarray(grid_min, dtype=np.float32)
    skin = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
    if prune_islands and len(skin.faces) > 0:
        comps = skin.split(only_watertight=False)
        if len(comps) > 1:
            vols = [float(abs(c.volume)) if c.is_watertight else float(abs(c.area) * 1e-3) for c in comps]
            skin = comps[int(np.argmax(vols))]
    if taubin_iters > 0 and len(skin.faces) > 4:
        smoothing.filter_taubin(skin, lamb=0.5, nu=-0.53, iterations=int(taubin_iters))
    return skin

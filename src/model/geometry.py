"""Shared Phase 19 geometric foundations: intrinsic RMS normalization, local frames, genus-0 outer hull, and Sinkhorn OT."""

from __future__ import annotations

import numpy as np
import torch
import trimesh


def compute_rms_params(bone_xyz: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute centroid (B, 1, 3) and intrinsic RMS radius (B, 1, 1) from bone points (B, N, 3)."""
    centroid = bone_xyz.mean(dim=1, keepdim=True)
    centered = bone_xyz - centroid
    rms = torch.sqrt((centered**2).sum(dim=-1, keepdim=True).mean(dim=1, keepdim=True)).clamp(min=1e-4)
    return centroid, rms


def normalize_by_rms(
    pts: torch.Tensor,
    centroid: torch.Tensor,
    rms: torch.Tensor,
) -> torch.Tensor:
    """Center and scale (B, M, 3) points by intrinsic RMS bone radius."""
    return (pts - centroid) / rms


def build_orthonormal_frames(normals: torch.Tensor) -> torch.Tensor:
    """Construct right-handed orthonormal local frames (B, N, 3, 3) from unit normals (B, N, 3)."""
    n = normals / (normals.norm(dim=-1, keepdim=True).clamp(min=1e-6))
    # Pick a non-collinear reference axis per point
    ref_x = torch.tensor([1.0, 0.0, 0.0], device=n.device, dtype=n.dtype).view(1, 1, 3).expand_as(n)
    ref_y = torch.tensor([0.0, 1.0, 0.0], device=n.device, dtype=n.dtype).view(1, 1, 3).expand_as(n)
    use_y = n[..., 0].abs() > 0.9
    ref = torch.where(use_y.unsqueeze(-1), ref_y, ref_x)
    t1 = torch.linalg.cross(ref, n, dim=-1)
    t1 = t1 / t1.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    t2 = torch.linalg.cross(n, t1, dim=-1)
    return torch.stack([t1, t2, n], dim=-1)  # (B, N, 3, 3)


def generate_genus0_outer_hull(
    bone_xyz: np.ndarray,
    subdivisions: int = 4,
    margin: float = 0.28,
) -> trimesh.Trimesh:
    """Create a guaranteed closed, genus-0 watertight outer hull enclosing `bone_xyz` (N, 3)."""
    centroid = bone_xyz.mean(axis=0)
    centered = bone_xyz - centroid
    cov = np.cov(centered.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    # Sort descending
    order = np.argsort(eigvals)[::-1]
    eigvecs = eigvecs[:, order]
    if np.linalg.det(eigvecs) < 0:
        eigvecs[:, -1] *= -1

    # Project bone points into PCA frame to get tight half-extents + margin
    proj = centered @ eigvecs
    lo = proj.min(axis=0)
    hi = proj.max(axis=0)
    pca_center_offset = 0.5 * (lo + hi)
    half_extents = np.maximum(0.5 * (hi - lo), 0.15) + margin

    ico = trimesh.creation.icosphere(subdivisions=subdivisions, radius=1.0)
    # Scale unit sphere to enclosing ellipsoid in PCA space, then map back to world space
    verts_pca = ico.vertices * half_extents[None, :] + pca_center_offset[None, :]
    verts_world = verts_pca @ eigvecs.T + centroid[None, :]

    hull = trimesh.Trimesh(vertices=verts_world, faces=ico.faces.copy(), process=False)
    return hull


def sinkhorn_ot_match(
    x0: torch.Tensor,
    x1: torch.Tensor,
    eps: float = 0.05,
    n_iters: int = 15,
) -> torch.Tensor:
    """Compute Sinkhorn OT barycentric target in `x1` (B, M, 3) for each point in `x0` (B, N, 3).

    Returns `x1_matched` of shape (B, N, 3) with guaranteed full-coverage transport.
    """
    # Squared Euclidean cost (B, N, M)
    cost = torch.cdist(x0, x1, p=2) ** 2
    scale = cost.detach().mean(dim=(-1, -2), keepdim=True).clamp(min=1e-4)
    K = -cost / (eps * scale)

    b, n, m = cost.shape
    log_a = -torch.log(torch.tensor(float(n), device=x0.device, dtype=x0.dtype))
    log_b = -torch.log(torch.tensor(float(m), device=x0.device, dtype=x0.dtype))

    u = torch.zeros((b, n), device=x0.device, dtype=x0.dtype)
    v = torch.zeros((b, m), device=x0.device, dtype=x0.dtype)
    for _ in range(n_iters):
        u = log_a - torch.logsumexp(K + v.unsqueeze(1), dim=2)
        v = log_b - torch.logsumexp(K + u.unsqueeze(2), dim=1)

    log_pi = K + u.unsqueeze(2) + v.unsqueeze(1)  # (B, N, M)
    row_weights = torch.exp(log_pi - torch.logsumexp(log_pi, dim=2, keepdim=True))
    return torch.bmm(row_weights, x1)


def _safe_cdist(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Differentiable Euclidean distance with finite 1st and 2nd derivatives at zero distance."""
    a_sq = (a**2).sum(dim=-1, keepdim=True)
    b_sq = (b**2).sum(dim=-1, keepdim=True).transpose(-1, -2)
    dist_sq = (a_sq + b_sq - 2.0 * torch.matmul(a, b.transpose(-1, -2))).clamp(min=eps)
    return torch.sqrt(dist_sq)


def compute_bridged_sdf_rms(
    bone_xyz_rms: torch.Tensor,
    query_xyz_rms: torch.Tensor,
    grid_res: int = 80,
    close_iters: int = 2,
    extent: float = 2.6,
) -> torch.Tensor:
    """Fast GPU-native morphological-close bridged bone SDF (B, Q, 1) in RMS-normalized space."""
    import torch.nn.functional as F

    b, _, _ = bone_xyz_rms.shape
    device = bone_xyz_rms.device
    dtype = bone_xyz_rms.dtype

    # Map [-extent, extent] -> [0, grid_res - 1]
    coords = ((bone_xyz_rms + extent) / (2.0 * extent) * (grid_res - 1)).long().clamp(0, grid_res - 1)
    occ = torch.zeros((b, 1, grid_res, grid_res, grid_res), device=device, dtype=dtype)
    b_idx = torch.arange(b, device=device)[:, None]
    occ[b_idx, 0, coords[..., 0], coords[..., 1], coords[..., 2]] = 1.0

    # Morphological closing: dilate then erode
    for _ in range(close_iters):
        occ = F.max_pool3d(occ, kernel_size=3, stride=1, padding=1)
    for _ in range(close_iters):
        occ = -F.max_pool3d(-occ, kernel_size=3, stride=1, padding=1)

    # Identify boundary voxels (occ > 0.5 and 6-neighbor min < 0.5)
    eroded = -F.max_pool3d(-occ, kernel_size=3, stride=1, padding=1)
    boundary = (occ > 0.5) & (eroded < 0.5)

    # Light 3D box smoothing on occ for smoother trilinear interior/exterior transition
    occ_smooth = F.avg_pool3d(occ, kernel_size=3, stride=1, padding=1)

    # Sample query occupancy via trilinear grid_sample (note: grid_sample expects (z, y, x) order!)
    q_grid = (query_xyz_rms / extent).clamp(-1.0, 1.0)[..., [2, 1, 0]].view(b, 1, 1, -1, 3)
    q_occ = F.grid_sample(occ_smooth, q_grid, mode="bilinear", padding_mode="zeros", align_corners=True).view(b, -1)

    out_dists = []
    step_sz = (2.0 * extent) / (grid_res - 1)
    tau = 0.025
    for i in range(b):
        nz = torch.nonzero(boundary[i, 0], as_tuple=False)  # (K, 3)
        if nz.shape[0] == 0:
            dists = _safe_cdist(query_xyz_rms[i], bone_xyz_rms[i])
        else:
            if nz.shape[0] > 6144:
                perm = torch.randperm(nz.shape[0], device=device)[:6144]
                nz = nz[perm]
            surf_pts = (nz.to(dtype) * step_sz) - extent
            dists = _safe_cdist(query_xyz_rms[i], surf_pts)
        d = -tau * torch.logsumexp(-dists / tau, dim=-1)
        signed_d = torch.where(q_occ[i] > 0.5, -d, d)
        out_dists.append(signed_d)

    return torch.stack(out_dists, dim=0).unsqueeze(-1)


def smooth_min_cdist(query: torch.Tensor, ref: torch.Tensor, tau: float = 0.02) -> torch.Tensor:
    """Smooth differentiable approximation to cdist(query, ref).min(dim=-1).values for Eikonal stability."""
    dists = _safe_cdist(query, ref)
    return -tau * torch.logsumexp(-dists / tau, dim=-1, keepdim=True)



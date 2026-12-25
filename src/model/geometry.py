"""Shared Phase 19 geometric foundations: intrinsic RMS normalization, local frames, genus-0 outer hull, and Sinkhorn OT."""

from __future__ import annotations

from typing import Any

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


def _flood_fill_interior_holes(occ: torch.Tensor) -> torch.Tensor:
    """Fill enclosed 3D interior voids in binary occupancy (B, 1, G, G, G) using 6-connected exterior flood-fill."""
    empty = 1.0 - occ
    ext = torch.zeros_like(occ)
    ext[:, :, 0, :, :] = empty[:, :, 0, :, :]
    ext[:, :, -1, :, :] = empty[:, :, -1, :, :]
    ext[:, :, :, 0, :] = empty[:, :, :, 0, :]
    ext[:, :, :, -1, :] = empty[:, :, :, -1, :]
    ext[:, :, :, :, 0] = empty[:, :, :, :, 0]
    ext[:, :, :, :, -1] = empty[:, :, :, :, -1]

    max_steps = max(occ.shape[2], occ.shape[3], occ.shape[4]) * 2
    for step in range(max_steps):
        nbr = ext.clone()
        nbr[:, :, 1:, :, :] = torch.maximum(nbr[:, :, 1:, :, :], ext[:, :, :-1, :, :])
        nbr[:, :, :-1, :, :] = torch.maximum(nbr[:, :, :-1, :, :], ext[:, :, 1:, :, :])
        nbr[:, :, :, 1:, :] = torch.maximum(nbr[:, :, :, 1:, :], ext[:, :, :, :-1, :])
        nbr[:, :, :, :-1, :] = torch.maximum(nbr[:, :, :, :-1, :], ext[:, :, :, 1:, :])
        nbr[:, :, :, :, 1:] = torch.maximum(nbr[:, :, :, :, 1:], ext[:, :, :, :, :-1])
        nbr[:, :, :, :, :-1] = torch.maximum(nbr[:, :, :, :, :-1], ext[:, :, :, :, 1:])
        nxt = nbr * empty
        if (step + 1) % 8 == 0 and torch.equal(nxt, ext):
            break
        ext = nxt
    return 1.0 - ext


def compute_torso_core_mask(
    bone_xyz_rms: torch.Tensor,
    region_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """OST-099: Identify axial thoracic-pelvic torso core bone points (B, N) in RMS-normalized space.

    Excludes distal/mid limbs, thin tails, necks, jaws, beaks, and tusks so morphological closing
    only bridges the ribcage/pelvis cavity and never webs exterior air gaps.
    """
    b, n, _ = bone_xyz_rms.shape
    device = bone_xyz_rms.device
    masks = torch.zeros((b, n), dtype=torch.bool, device=device)

    for i in range(b):
        if region_ids is not None:
            rid = int(region_ids[i].item())
            # head_neck (1), forelimb (2), hindlimb (3) have no thoracic-pelvic cavity
            if rid in (1, 2, 3):
                continue

        pts = bone_xyz_rms[i]
        # 2D XY PCA for antero-posterior (AP) vs medio-lateral (ML) axes
        xy = pts[:, :2]
        xy_c = xy - xy.mean(dim=0, keepdim=True)
        cov = torch.matmul(xy_c.T, xy_c) / max(n - 1, 1)
        evals, evecs = torch.linalg.eigh(cov)
        u_ap = evecs[:, 1]
        u_ml = evecs[:, 0]

        ap = torch.matmul(xy_c, u_ap)
        ml = torch.matmul(xy_c, u_ml)
        z = pts[:, 2]

        ap_min, ap_max = ap.min(), ap.max()
        z_min, z_max = z.min(), z.max()
        ap_ext = (ap_max - ap_min).clamp(min=1e-4)
        z_ext = (z_max - z_min).clamp(min=1e-4)

        t_ap = (ap - ap_min) / ap_ext
        z_t = (z - z_min) / z_ext

        # Compact/spherical shapes (e.g. isolated ribcage or thorax_pelvis scan): keep full Z
        is_compact = (ap_ext < 1.30 * z_ext) or (region_ids is not None and int(region_ids[i].item()) == 4)
        if is_compact:
            z_pass = z_t >= 0.05
        else:
            # Standing/tall vs prone/flat: include lower ribcage, exclude legs
            z_thresh = 0.32 if (z_ext / ap_ext) >= 0.25 else 0.16
            z_pass = z_t >= z_thresh

        # Bin along AP axis (16 bins) and measure cross-sectional spread in upper body
        n_bins = 16
        spreads = torch.zeros(n_bins, device=device, dtype=pts.dtype)
        for k in range(n_bins):
            lo_k = k / float(n_bins)
            hi_k = (k + 1) / float(n_bins)
            in_bin = z_pass & (t_ap >= lo_k) & (t_ap <= hi_k if k == n_bins - 1 else t_ap < hi_k)
            cnt = int(in_bin.sum().item())
            if cnt >= max(6, n // 128):
                ml_std = ml[in_bin].std(unbiased=False)
                z_std = z[in_bin].std(unbiased=False)
                density_w = min(1.0, cnt / max(n / 24.0, 1.0))
                spreads[k] = torch.sqrt(ml_std**2 + z_std**2) * density_w

        max_sp = spreads.max()
        if max_sp <= 1e-5:
            masks[i] = z_pass
            continue

        # Keep contiguous core bins with >= 30% of peak spread, expanded by 1 bin on each end to include ribcage caps
        core_bins = spreads >= (0.30 * max_sp)
        if not is_compact:
            core_bins[0] = False
            core_bins[-1] = False
        if bool(core_bins.any()):
            nz_b = torch.nonzero(core_bins, as_tuple=False).squeeze(-1)
            k_lo = int(nz_b.min().item())
            k_hi = int(nz_b.max().item())
            if not is_compact:
                k_lo = max(1, k_lo - 1)
                k_hi = min(n_bins - 2, k_hi + 1)
            core_bins[k_lo : k_hi + 1] = True
        else:
            core_bins = spreads >= (0.25 * max_sp)

        bin_idx = (t_ap * n_bins).long().clamp(0, n_bins - 1)
        ap_pass = core_bins[bin_idx]
        m_i = z_pass & ap_pass
        if int(m_i.sum().item()) < 16:
            m_i = z_pass
        masks[i] = m_i

    return masks


def _compute_torso_obb(pts_torso: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute 2D-PCA oriented bounding box (mean_xy, u_ap, u_ml, obb_min, obb_max) for torso points."""
    xy = pts_torso[:, :2]
    mean_xy = xy.mean(dim=0)
    xy_c = xy - mean_xy.unsqueeze(0)
    cov = torch.matmul(xy_c.T, xy_c) / max(pts_torso.shape[0] - 1, 1)
    _, evecs = torch.linalg.eigh(cov)
    u_ap = evecs[:, 1]
    u_ml = evecs[:, 0]
    q_loc = torch.stack([torch.matmul(xy_c, u_ap), torch.matmul(xy_c, u_ml), pts_torso[:, 2]], dim=-1)
    return mean_xy, u_ap, u_ml, q_loc.min(dim=0).values, q_loc.max(dim=0).values


def compute_torso_obb_weight(
    query_xyz_rms: torch.Tensor,
    torso_obb: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None,
    falloff: float = 0.22,
) -> torch.Tensor:
    """Return smooth weight in [0, 1]: exact 1.0 inside torso OBB, decaying linearly to 0.0 at `falloff` outside."""
    if torso_obb is None:
        return torch.zeros(query_xyz_rms.shape[0], device=query_xyz_rms.device, dtype=query_xyz_rms.dtype)
    mean_xy, u_ap, u_ml, obb_min, obb_max = torso_obb
    xy_c = query_xyz_rms[:, :2] - mean_xy.unsqueeze(0)
    q_loc = torch.stack([torch.matmul(xy_c, u_ap), torch.matmul(xy_c, u_ml), query_xyz_rms[:, 2]], dim=-1)
    d_out = torch.clamp(torch.maximum(obb_min.unsqueeze(0) - q_loc, q_loc - obb_max.unsqueeze(0)), min=0.0)
    d_obb = torch.sqrt((d_out**2).sum(dim=-1) + 1e-12) - 1e-6
    d_obb = d_obb.clamp(min=0.0)
    return torch.clamp(1.0 - d_obb / max(falloff, 1e-4), 0.0, 1.0)


def precompute_bridged_volume_rms(
    bone_xyz_rms: torch.Tensor,
    grid_res: int = 80,
    close_iters: int | None = None,
    close_radius: float = 0.33,
    extent: float = 2.6,
    flood_fill: bool = True,
    torso_only: bool = False,
    region_ids: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Precompute morphologically-closed and hole-filled occupancy & surface points for bridged_sdf."""
    import torch.nn.functional as F

    b, n, _ = bone_xyz_rms.shape
    device = bone_xyz_rms.device
    dtype = bone_xyz_rms.dtype
    req_ext = float(bone_xyz_rms.abs().max().detach().item()) + 0.45
    extent = max(float(extent), req_ext)
    step_sz = (2.0 * extent) / (grid_res - 1)
    eff_close_radius = max(close_radius, 0.42) if torso_only else close_radius
    if close_iters is None:
        close_iters = max(2, int(round(eff_close_radius / step_sz)))

    torso_mask = compute_torso_core_mask(bone_xyz_rms, region_ids=region_ids) if torso_only else None
    torso_obbs: list[Any] = []

    occ = torch.zeros((b, 1, grid_res, grid_res, grid_res), device=device, dtype=dtype)
    for i in range(b):
        if torso_mask is not None:
            pts_i = bone_xyz_rms[i, torso_mask[i]]
            if pts_i.shape[0] < 16:
                torso_obbs.append(None)
                continue
            torso_obbs.append(_compute_torso_obb(pts_i))
        else:
            pts_i = bone_xyz_rms[i]
            torso_obbs.append(None)

        coords = ((pts_i + extent) / (2.0 * extent) * (grid_res - 1)).long().clamp(0, grid_res - 1)
        occ[i, 0, coords[:, 0], coords[:, 1], coords[:, 2]] = 1.0

    # OST-058: Isotropic 3D spherical morphological closing: dilate -> flood-fill -> erode
    r_vox = max(1, int(close_iters))
    ax = torch.arange(-r_vox, r_vox + 1, device=device, dtype=dtype)
    gx, gy, gz = torch.meshgrid(ax, ax, ax, indexing="ij")
    sphere = ((gx**2 + gy**2 + gz**2) <= (r_vox + 0.25) ** 2).to(dtype).view(1, 1, 2 * r_vox + 1, 2 * r_vox + 1, 2 * r_vox + 1)
    sphere_sum = float(sphere.sum().item())

    occ = (F.conv3d(occ, sphere, padding=r_vox) > 0.5).to(dtype)
    if flood_fill:
        occ = _flood_fill_interior_holes(occ)
    occ = (F.conv3d(occ, sphere, padding=r_vox) >= (sphere_sum - 0.5)).to(dtype)

    eroded = -F.max_pool3d(-occ, kernel_size=3, stride=1, padding=1)
    boundary = (occ > 0.5) & (eroded < 0.5)
    occ_smooth = F.avg_pool3d(occ, kernel_size=3, stride=1, padding=1)

    surf_pts_list: list[torch.Tensor | None] = []
    for i in range(b):
        nz = torch.nonzero(boundary[i, 0], as_tuple=False)
        if nz.shape[0] == 0:
            surf_pts_list.append(None)
        else:
            if nz.shape[0] > 6144:
                perm = torch.randperm(nz.shape[0], device=device)[:6144]
                nz = nz[perm]
            surf_pts_list.append((nz.to(dtype) * step_sz) - extent)

    return {
        "occ_smooth": occ_smooth,
        "surf_pts_list": surf_pts_list,
        "torso_obbs": torso_obbs,
        "torso_only": torso_only,
        "extent": extent,
    }


def compute_bridged_sdf_rms(
    bone_xyz_rms: torch.Tensor,
    query_xyz_rms: torch.Tensor,
    grid_res: int = 80,
    close_iters: int | None = None,
    close_radius: float = 0.33,
    extent: float = 2.6,
    flood_fill: bool = True,
    precomputed: dict[str, Any] | None = None,
    torso_only: bool = False,
    region_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fast GPU-native isotropic spherical-close + flood-fill bridged bone SDF (B, Q, 1) in RMS-normalized space."""
    import torch.nn.functional as F

    b = bone_xyz_rms.shape[0]
    if precomputed is None:
        precomputed = precompute_bridged_volume_rms(
            bone_xyz_rms,
            grid_res=grid_res,
            close_iters=close_iters,
            close_radius=close_radius,
            extent=extent,
            flood_fill=flood_fill,
            torso_only=torso_only,
            region_ids=region_ids,
        )

    occ_smooth = precomputed["occ_smooth"]
    surf_pts_list = precomputed["surf_pts_list"]
    torso_obbs = precomputed.get("torso_obbs", [None] * b)
    is_torso_only = bool(precomputed.get("torso_only", torso_only))
    ext_val = float(precomputed["extent"])

    # Sample query occupancy via trilinear grid_sample (grid_sample expects (z, y, x) order)
    q_grid = (query_xyz_rms / ext_val).clamp(-1.0, 1.0)[..., [2, 1, 0]].view(b, 1, 1, -1, 3)
    q_occ = F.grid_sample(occ_smooth, q_grid, mode="bilinear", padding_mode="zeros", align_corners=True).view(b, -1)

    out_dists = []
    tau = 0.025
    for i in range(b):
        surf_pts = surf_pts_list[i]
        t_obb = torso_obbs[i]
        if surf_pts is None:
            dists = _safe_cdist(query_xyz_rms[i], bone_xyz_rms[i])
            signed_d = -tau * torch.logsumexp(-dists / tau, dim=-1)
        else:
            dists = _safe_cdist(query_xyz_rms[i], surf_pts)
            d = -tau * torch.logsumexp(-dists / tau, dim=-1)
            signed_d = torch.tanh((0.5 - q_occ[i]) * 6.0) * d
            if is_torso_only:
                d_b = -tau * torch.logsumexp(-_safe_cdist(query_xyz_rms[i], bone_xyz_rms[i]) / tau, dim=-1)
                w_torso = compute_torso_obb_weight(query_xyz_rms[i], t_obb)
                signed_d = w_torso * signed_d + (1.0 - w_torso) * d_b
        out_dists.append(signed_d)

    return torch.stack(out_dists, dim=0).unsqueeze(-1)


def smooth_min_cdist(query: torch.Tensor, ref: torch.Tensor, tau: float = 0.02) -> torch.Tensor:
    """Smooth differentiable approximation to cdist(query, ref).min(dim=-1).values for Eikonal stability."""
    dists = _safe_cdist(query, ref)
    return -tau * torch.logsumexp(-dists / tau, dim=-1, keepdim=True)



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

    Uses 3D PCA so both horizontal quadrupeds/bipeds and upright-scanned birds are handled
    consistently, excluding distal/mid limbs, thin tails, necks, jaws, beaks, and tusks.
    """
    from src.data.traits import REGION_TO_ID

    non_torso_rids = (
        REGION_TO_ID["head_neck"],
        REGION_TO_ID["forelimb"],
        REGION_TO_ID["hindlimb"],
        REGION_TO_ID["tail"],
    )
    thorax_rid = REGION_TO_ID["thorax_pelvis"]

    b, n, _ = bone_xyz_rms.shape
    device = bone_xyz_rms.device
    masks = torch.zeros((b, n), dtype=torch.bool, device=device)

    for i in range(b):
        if region_ids is not None:
            rid = int(region_ids[i].item())
            if rid in non_torso_rids:
                continue

        with torch.amp.autocast(device_type=bone_xyz_rms.device.type, enabled=False):
            pts = bone_xyz_rms[i].float()
            pts_c = pts - pts.mean(dim=0, keepdim=True)
            cov = torch.matmul(pts_c.T, pts_c) / max(n - 1, 1)
            _, evecs = torch.linalg.eigh(cov)
        u0 = evecs[:, 2]  # Longest 3D principal axis (AP)
        u1 = evecs[:, 1]
        u2 = evecs[:, 0]

        ap = torch.matmul(pts_c, u0)
        c1 = torch.matmul(pts_c, u1)
        c2 = torch.matmul(pts_c, u2)
        z = pts[:, 2]

        ap_min, ap_max = ap.min(), ap.max()
        z_min, z_max = z.min(), z.max()
        ap_ext = (ap_max - ap_min).clamp(min=1e-4)
        z_ext = (z_max - z_min).clamp(min=1e-4)

        t_ap = (ap - ap_min) / ap_ext
        z_t = (z - z_min) / z_ext

        is_vertical = float(u0[2].abs().item()) >= 0.70
        is_compact = (ap_ext < 1.30 * torch.maximum(c1.max() - c1.min(), c2.max() - c2.min())) or (
            region_ids is not None and int(region_ids[i].item()) == thorax_rid
        )
        if is_compact or is_vertical:
            z_pass = torch.ones(n, dtype=torch.bool, device=device)
        else:
            z_thresh = 0.42 if (z_ext / ap_ext) >= 0.25 else 0.15
            z_pass = z_t >= z_thresh

        # Bin along 3D AP axis (16 bins) and measure cross-sectional spread
        n_bins = 16
        spreads = torch.zeros(n_bins, device=device, dtype=pts.dtype)
        for k in range(n_bins):
            lo_k = k / float(n_bins)
            hi_k = (k + 1) / float(n_bins)
            in_bin = z_pass & (t_ap >= lo_k) & (t_ap <= hi_k if k == n_bins - 1 else t_ap < hi_k)
            cnt = int(in_bin.sum().item())
            if cnt >= max(6, n // 128):
                s1 = c1[in_bin].std(unbiased=False)
                s2 = c2[in_bin].std(unbiased=False)
                density_w = min(1.0, cnt / max(n / 24.0, 1.0))
                spreads[k] = torch.sqrt(s1**2 + s2**2) * density_w

        max_sp = spreads.max()
        if max_sp <= 1e-5:
            masks[i] = z_pass
            continue

        core_bins = spreads >= (0.35 * max_sp)
        if not is_compact:
            core_bins[0] = False
            core_bins[-1] = False
        if bool(core_bins.any()):
            nz_b = torch.nonzero(core_bins, as_tuple=False).squeeze(-1)
            k_lo = int(nz_b.min().item())
            k_hi = int(nz_b.max().item())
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


def _compute_torso_obb(pts_torso: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute 3D-PCA oriented bounding box (mean_xyz, evecs, obb_min, obb_max) for torso points."""
    with torch.amp.autocast(device_type=pts_torso.device.type, enabled=False):
        pts_f = pts_torso.float()
        mean_xyz = pts_f.mean(dim=0)
        c = pts_f - mean_xyz.unsqueeze(0)
        cov = torch.matmul(c.T, c) / max(pts_f.shape[0] - 1, 1)
        _, evecs = torch.linalg.eigh(cov)
        q_loc = torch.matmul(c, evecs)
    return mean_xyz, evecs, q_loc.min(dim=0).values, q_loc.max(dim=0).values


def compute_torso_obb_weight(
    query_xyz_rms: torch.Tensor,
    torso_obb: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None,
    falloff: float = 0.08,
) -> torch.Tensor:
    """Return smooth weight in [0, 1]: exact 1.0 inside torso OBB, decaying linearly to 0.0 at `falloff` outside."""
    if torso_obb is None:
        return torch.zeros(query_xyz_rms.shape[0], device=query_xyz_rms.device, dtype=query_xyz_rms.dtype)
    mean_xyz, evecs, obb_min, obb_max = torso_obb
    with torch.amp.autocast(device_type=query_xyz_rms.device.type, enabled=False):
        q_loc = torch.matmul(query_xyz_rms.float() - mean_xyz.unsqueeze(0), evecs)
        d_out = torch.clamp(torch.maximum(obb_min.unsqueeze(0) - q_loc, q_loc - obb_max.unsqueeze(0)), min=0.0)
        d_obb = (torch.sqrt((d_out**2).sum(dim=-1) + 1e-12) - 1e-6).clamp(min=0.0)
    return torch.clamp(1.0 - d_obb / max(falloff, 1e-4), 0.0, 1.0).to(dtype=query_xyz_rms.dtype)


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
    eff_close_radius = max(close_radius, 0.42) if torso_only else close_radius

    torso_mask = compute_torso_core_mask(bone_xyz_rms, region_ids=region_ids) if torso_only else None
    torso_obbs: list[Any] = []
    extents: list[float] = []
    occ_smooth_list: list[torch.Tensor] = []
    surf_pts_list: list[torch.Tensor | None] = []

    for i in range(b):
        req_ext_i = float(bone_xyz_rms[i].abs().max().detach().item()) + 0.45
        ext_i = max(float(extent), req_ext_i)
        extents.append(ext_i)
        step_sz_i = (2.0 * ext_i) / (grid_res - 1)
        c_iters_i = max(2, int(round(eff_close_radius / step_sz_i))) if close_iters is None else int(close_iters)

        if torso_mask is not None:
            pts_i = bone_xyz_rms[i, torso_mask[i]]
            if pts_i.shape[0] < 16:
                torso_obbs.append(None)
                occ_smooth_list.append(torch.zeros((1, 1, grid_res, grid_res, grid_res), device=device, dtype=dtype))
                surf_pts_list.append(None)
                continue
            torso_obbs.append(_compute_torso_obb(pts_i))
        else:
            pts_i = bone_xyz_rms[i]
            torso_obbs.append(None)

        occ_i = torch.zeros((1, 1, grid_res, grid_res, grid_res), device=device, dtype=dtype)
        coords = ((pts_i + ext_i) / (2.0 * ext_i) * (grid_res - 1)).long().clamp(0, grid_res - 1)
        occ_i[0, 0, coords[:, 0], coords[:, 1], coords[:, 2]] = 1.0

        # OST-058: Isotropic 3D spherical morphological closing: dilate -> flood-fill -> erode
        r_vox = max(1, c_iters_i)
        ax = torch.arange(-r_vox, r_vox + 1, device=device, dtype=dtype)
        gx, gy, gz = torch.meshgrid(ax, ax, ax, indexing="ij")
        sphere = ((gx**2 + gy**2 + gz**2) <= (r_vox + 0.25) ** 2).to(dtype).view(1, 1, 2 * r_vox + 1, 2 * r_vox + 1, 2 * r_vox + 1)
        sphere_sum = float(sphere.sum().item())

        occ_i = (F.conv3d(occ_i, sphere, padding=r_vox) > 0.5).to(dtype)
        if flood_fill:
            if torso_only:
                in_x = occ_i.cummax(dim=2).values * occ_i.flip(2).cummax(dim=2).values.flip(2)
                in_y = occ_i.cummax(dim=3).values * occ_i.flip(3).cummax(dim=3).values.flip(3)
                in_z = occ_i.cummax(dim=4).values * occ_i.flip(4).cummax(dim=4).values.flip(4)
                occ_i = torch.maximum(occ_i, ((in_x + in_y + in_z) >= 2.0).to(dtype))
            occ_i = _flood_fill_interior_holes(occ_i)
        occ_i = (F.conv3d(occ_i, sphere, padding=r_vox) >= (sphere_sum - 0.5)).to(dtype)

        eroded_i = -F.max_pool3d(-occ_i, kernel_size=3, stride=1, padding=1)
        boundary_i = (occ_i > 0.5) & (eroded_i < 0.5)
        occ_smooth_list.append(F.avg_pool3d(occ_i, kernel_size=3, stride=1, padding=1))

        nz = torch.nonzero(boundary_i[0, 0], as_tuple=False)
        if nz.shape[0] == 0:
            surf_pts_list.append(None)
        else:
            if nz.shape[0] > 6144:
                perm = torch.randperm(nz.shape[0], device=device)[:6144]
                nz = nz[perm]
            surf_pts_list.append((nz.to(dtype) * step_sz_i) - ext_i)

    occ_smooth = torch.cat(occ_smooth_list, dim=0)
    return {
        "occ_smooth": occ_smooth,
        "surf_pts_list": surf_pts_list,
        "torso_obbs": torso_obbs,
        "torso_only": torso_only,
        "extent": max(extents),
        "extents": extents,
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
    extents = precomputed.get("extents") or [float(precomputed["extent"])] * b

    out_dists = []
    tau = 0.025
    for i in range(b):
        ext_val = float(extents[i])
        q_grid_i = (query_xyz_rms[i : i + 1] / ext_val).clamp(-1.0, 1.0)[..., [2, 1, 0]].view(1, 1, 1, -1, 3)
        q_occ_i = F.grid_sample(occ_smooth[i : i + 1], q_grid_i, mode="bilinear", padding_mode="zeros", align_corners=True).view(-1)
        surf_pts = surf_pts_list[i]
        t_obb = torso_obbs[i]
        if surf_pts is None:
            dists = _safe_cdist(query_xyz_rms[i], bone_xyz_rms[i])
            signed_d = -tau * torch.logsumexp(-dists / tau, dim=-1)
        else:
            dists = _safe_cdist(query_xyz_rms[i], surf_pts)
            d = -tau * torch.logsumexp(-dists / tau, dim=-1)
            signed_d = torch.tanh((0.5 - q_occ_i) * 6.0) * d
            if is_torso_only:
                d_b = -tau * torch.logsumexp(-_safe_cdist(query_xyz_rms[i], bone_xyz_rms[i]) / tau, dim=-1)
                w_torso = compute_torso_obb_weight(query_xyz_rms[i], t_obb)
                signed_d = w_torso * signed_d + (1.0 - w_torso) * d_b
        out_dists.append(signed_d)

    return torch.stack(out_dists, dim=0).unsqueeze(-1)


def smooth_min_sdf(a: torch.Tensor, b: torch.Tensor, k: float = 0.08) -> torch.Tensor:
    """OST-115: Eikonal-safe C^1 polynomial smooth-union (smin) of two SDF fields."""
    k_eff = max(float(k), 1e-4)
    h = torch.clamp(0.5 + 0.5 * (b - a) / k_eff, 0.0, 1.0)
    return b * (1.0 - h) + a * h - k_eff * h * (1.0 - h)


def smooth_min_cdist(query: torch.Tensor, ref: torch.Tensor, tau: float = 0.02) -> torch.Tensor:
    """Smooth differentiable approximation to cdist(query, ref).min(dim=-1).values for Eikonal stability."""
    dists = _safe_cdist(query, ref)
    return -tau * torch.logsumexp(-dists / tau, dim=-1, keepdim=True)



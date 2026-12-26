"""Phase 49 (OST-148): 48^3 3D U-Net Macro-SDF + Trilinear-Sampled Local Refinement Head."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.traits import BODY_REGIONS, MATERIAL_CLASSES, PRESERVATION_STATES
from src.model.geometry import _safe_cdist, compute_rms_params, normalize_by_rms


def trilinear_sample_3d(vol: torch.Tensor, grid_coords: torch.Tensor) -> torch.Tensor:
    """Arbitrary-order differentiable trilinear sampling from 5D volume (B, C, Gx, Gy, Gz).

    Uses elementary tensor gather + arithmetic instead of F.grid_sample so 2nd-order
    autograd (create_graph=True for Eikonal loss) works natively on CPU and CUDA.

    Args:
        vol: (B, C, Gx, Gy, Gz) tensor.
        grid_coords: (B, Q, 3) normalized coordinates in [-1, 1]^3 corresponding to (x, y, z).

    Returns:
        (B, Q, C) sampled values.
    """
    b, c, gx, gy, gz = vol.shape
    q = grid_coords.shape[1]
    coords = grid_coords.clamp(-1.0, 1.0)

    px = 0.5 * (coords[..., 0] + 1.0) * max(gx - 1, 1)
    py = 0.5 * (coords[..., 1] + 1.0) * max(gy - 1, 1)
    pz = 0.5 * (coords[..., 2] + 1.0) * max(gz - 1, 1)

    ix0 = torch.floor(px).long().clamp(0, max(gx - 2, 0))
    iy0 = torch.floor(py).long().clamp(0, max(gy - 2, 0))
    iz0 = torch.floor(pz).long().clamp(0, max(gz - 2, 0))

    ix1 = (ix0 + 1).clamp(max=gx - 1)
    iy1 = (iy0 + 1).clamp(max=gy - 1)
    iz1 = (iz0 + 1).clamp(max=gz - 1)

    wx1 = (px - ix0.to(px.dtype)).clamp(0.0, 1.0)
    wy1 = (py - iy0.to(py.dtype)).clamp(0.0, 1.0)
    wz1 = (pz - iz0.to(pz.dtype)).clamp(0.0, 1.0)
    wx0 = 1.0 - wx1
    wy0 = 1.0 - wy1
    wz0 = 1.0 - wz1

    vol_flat = vol.reshape(b, c, gx * gy * gz)
    stride_x = gy * gz
    stride_y = gz

    def _gather(ix: torch.Tensor, iy: torch.Tensor, iz: torch.Tensor) -> torch.Tensor:
        flat_idx = (ix * stride_x + iy * stride_y + iz).unsqueeze(1).expand(b, c, q)
        return torch.gather(vol_flat, 2, flat_idx)

    c000 = _gather(ix0, iy0, iz0)
    c001 = _gather(ix0, iy0, iz1)
    c010 = _gather(ix0, iy1, iz0)
    c011 = _gather(ix0, iy1, iz1)
    c100 = _gather(ix1, iy0, iz0)
    c101 = _gather(ix1, iy0, iz1)
    c110 = _gather(ix1, iy1, iz0)
    c111 = _gather(ix1, iy1, iz1)

    c00 = c000 * wz0.unsqueeze(1) + c001 * wz1.unsqueeze(1)
    c01 = c010 * wz0.unsqueeze(1) + c011 * wz1.unsqueeze(1)
    c10 = c100 * wz0.unsqueeze(1) + c101 * wz1.unsqueeze(1)
    c11 = c110 * wz0.unsqueeze(1) + c111 * wz1.unsqueeze(1)

    c0 = c00 * wy0.unsqueeze(1) + c01 * wy1.unsqueeze(1)
    c1 = c10 * wy0.unsqueeze(1) + c11 * wy1.unsqueeze(1)

    out = c0 * wx0.unsqueeze(1) + c1 * wx1.unsqueeze(1)  # (B, C, Q)
    return out.transpose(1, 2).contiguous()


def voxelize_skeleton_rms(
    bone_xyz_rms: torch.Tensor,
    grid_res: int = 48,
    extent: float = 2.6,
    dist_chunk_size: int = 16384,
) -> tuple[torch.Tensor, list[float]]:
    """Voxelize RMS-normalized bone points into (B, 2, G, G, G): [occupancy, coarse_unsigned_dist]."""
    b = bone_xyz_rms.shape[0]
    device = bone_xyz_rms.device
    dtype = bone_xyz_rms.dtype

    vox_list: list[torch.Tensor] = []
    extents: list[float] = []

    lin = torch.linspace(-1.0, 1.0, grid_res, device=device, dtype=dtype)
    gx, gy, gz = torch.meshgrid(lin, lin, lin, indexing="ij")
    unit_grid = torch.stack([gx, gy, gz], dim=-1).reshape(-1, 3)  # (G^3, 3)

    for i in range(b):
        pts_i = bone_xyz_rms[i]
        req_ext_i = float(pts_i.abs().max().detach().item()) + 0.45
        ext_i = max(float(extent), req_ext_i)
        extents.append(ext_i)

        occ_i = torch.zeros((grid_res, grid_res, grid_res), device=device, dtype=dtype)
        coords = ((pts_i + ext_i) / (2.0 * ext_i) * (grid_res - 1)).long().clamp(0, grid_res - 1)
        occ_i[coords[:, 0], coords[:, 1], coords[:, 2]] = 1.0

        grid_pts = unit_grid * ext_i
        dists_chunks = []
        n_vox = grid_pts.shape[0]
        for s in range(0, n_vox, dist_chunk_size):
            e = min(s + dist_chunk_size, n_vox)
            d = torch.cdist(grid_pts[s:e], pts_i, p=2).min(dim=-1).values
            dists_chunks.append(d)
        udist_i = torch.cat(dists_chunks, dim=0).reshape(grid_res, grid_res, grid_res)
        vox_list.append(torch.stack([occ_i, udist_i], dim=0))

    return torch.stack(vox_list, dim=0), extents


class _ConvBlock3d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, groups: int = 8) -> None:
        super().__init__()
        g = min(groups, out_ch)
        while out_ch % g != 0 and g > 1:
            g -= 1
        self.net = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.GroupNorm(g, out_ch),
            nn.SiLU(inplace=True),
            nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.GroupNorm(g, out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class UNetMacroSDF(nn.Module):
    """48^3 3D U-Net Macro-SDF + lightweight trilinear-sampled local refinement head."""

    def __init__(
        self,
        grid_res: int = 48,
        base_channels: int = 32,
        macro_feat_dim: int = 32,
        local_knn_k: int = 16,
        residual_scale: float = 0.15,
        num_clades: int = 7,
        num_regions: int = len(BODY_REGIONS),
        num_preservations: int = len(PRESERVATION_STATES),
        num_materials: int = len(MATERIAL_CLASSES),
        use_exposed_exclusion: bool = True,
    ) -> None:
        super().__init__()
        self.grid_res = grid_res
        self.macro_feat_dim = macro_feat_dim
        self.local_knn_k = local_knn_k
        self.residual_scale = residual_scale
        self.use_exposed_exclusion = use_exposed_exclusion

        c1, c2, c3, c4 = base_channels, base_channels * 2, base_channels * 4, base_channels * 8
        cond_dim = 64

        self.clade_embed = nn.Embedding(num_clades, cond_dim)
        self.region_embed = nn.Embedding(num_regions, cond_dim)
        self.preservation_embed = nn.Embedding(num_preservations, cond_dim)
        self.scale_prior_proj = nn.Linear(1, cond_dim)
        self.physical_scale_proj = nn.Linear(1, cond_dim)
        self.unknown_physical_scale = nn.Parameter(torch.zeros(1, cond_dim))
        self.trait_embeds = nn.ModuleList(
            [
                nn.Embedding(6, cond_dim),
                nn.Embedding(4, cond_dim),
                nn.Embedding(5, cond_dim),
                nn.Embedding(5, cond_dim),
                nn.Embedding(6, cond_dim),
            ]
        )
        self.cond_mlp = nn.Sequential(
            nn.Linear(cond_dim * 6, c4),
            nn.LayerNorm(c4),
            nn.SiLU(inplace=True),
            nn.Linear(c4, c4 * 2),
        )

        # 3D U-Net Encoder (48 -> 24 -> 12 -> 6)
        self.enc1 = _ConvBlock3d(2, c1)
        self.down1 = nn.Conv3d(c1, c2, kernel_size=2, stride=2)
        self.enc2 = _ConvBlock3d(c2, c2)
        self.down2 = nn.Conv3d(c2, c3, kernel_size=2, stride=2)
        self.enc3 = _ConvBlock3d(c3, c3)
        self.down3 = nn.Conv3d(c3, c4, kernel_size=2, stride=2)
        self.bottleneck = _ConvBlock3d(c4, c4)

        # 3D U-Net Decoder (6 -> 12 -> 24 -> 48)
        self.dec3 = _ConvBlock3d(c4 + c3, c3)
        self.dec2 = _ConvBlock3d(c3 + c2, c2)
        self.dec1 = _ConvBlock3d(c2 + c1, c1)

        self.macro_sdf_head = nn.Conv3d(c1, 1, kernel_size=3, padding=1)
        self.macro_feat_head = nn.Conv3d(c1, macro_feat_dim, kernel_size=1)

        # Lightweight local refinement head (macro_feat + local_knn_feat + q_rms)
        self.local_knn_mlp = nn.Sequential(
            nn.Linear(8, 32),
            nn.LayerNorm(32),
            nn.SiLU(inplace=True),
            nn.Linear(32, 32),
        )
        refine_in = macro_feat_dim + 32 + 3
        self.refine_trunk = nn.Sequential(
            nn.Linear(refine_in, 64),
            nn.LayerNorm(64),
            nn.SiLU(inplace=True),
            nn.Linear(64, 64),
            nn.SiLU(inplace=True),
        )
        self.refine_head = nn.Linear(64, 1)
        nn.init.normal_(self.refine_head.weight, std=1e-3)
        nn.init.zeros_(self.refine_head.bias)

        self.exposed_head = nn.Linear(64, 1)
        self.density_head = nn.Linear(64, 1)
        self.material_head = nn.Linear(64, num_materials)

    def encode_context(
        self,
        bone_xyz_norm: torch.Tensor,
        clade_ids: torch.Tensor | None = None,
        trait_ids: torch.Tensor | None = None,
        skin_pts: torch.Tensor | None = None,
        sample_z: bool = True,
        body_region_ids: torch.Tensor | None = None,
        scan_scale_prior: torch.Tensor | None = None,
        preservation_state_ids: torch.Tensor | None = None,
        log_physical_scale: torch.Tensor | None = None,
        has_physical_scale: torch.Tensor | None = None,
        bone_p_exposed: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        b = bone_xyz_norm.shape[0]
        device = bone_xyz_norm.device

        centroid, rms = compute_rms_params(bone_xyz_norm[..., :3])
        b_xyz_rms = normalize_by_rms(bone_xyz_norm[..., :3], centroid, rms)
        b_nrm_rms = bone_xyz_norm[..., 3:]

        if clade_ids is None:
            clade_ids = torch.zeros(b, dtype=torch.long, device=device)
        if body_region_ids is None:
            body_region_ids = torch.zeros(b, dtype=torch.long, device=device)
        if scan_scale_prior is None:
            scan_scale_prior = torch.ones((b, 1), dtype=bone_xyz_norm.dtype, device=device)
        if preservation_state_ids is None:
            preservation_state_ids = torch.zeros(b, dtype=torch.long, device=device)
        if trait_ids is None:
            trait_ids = torch.zeros((b, 5), dtype=torch.long, device=device)

        c_tok = self.clade_embed(clade_ids)
        r_tok = self.region_embed(body_region_ids)
        sc_tok = self.scale_prior_proj(torch.log(scan_scale_prior.clamp(min=1e-3)).view(b, 1))
        pres_tok = self.preservation_embed(preservation_state_ids)
        if log_physical_scale is None or has_physical_scale is None:
            phys_tok = self.unknown_physical_scale.expand(b, -1)
        else:
            phys_proj = self.physical_scale_proj(log_physical_scale.view(b, 1))
            unk = self.unknown_physical_scale.expand(b, -1)
            phys_tok = torch.where(has_physical_scale.bool().view(b, 1), phys_proj, unk)
        t_tok = torch.stack([emb(trait_ids[:, i]) for i, emb in enumerate(self.trait_embeds)], dim=1).mean(dim=1)

        cond_vec = torch.cat([c_tok, r_tok, sc_tok, pres_tok, phys_tok, t_tok], dim=-1)
        gamma_beta = self.cond_mlp(cond_vec)
        gamma, beta = gamma_beta.chunk(2, dim=-1)

        vox_in, extents = voxelize_skeleton_rms(b_xyz_rms, grid_res=self.grid_res)

        e1 = self.enc1(vox_in)
        e2 = self.enc2(self.down1(e1))
        e3 = self.enc3(self.down2(e2))
        bn = self.bottleneck(self.down3(e3))
        bn = bn * (1.0 + gamma.view(b, -1, 1, 1, 1)) + beta.view(b, -1, 1, 1, 1)

        d3 = self.dec3(torch.cat([F.interpolate(bn, size=e3.shape[2:], mode="trilinear", align_corners=True), e3], dim=1))
        d2 = self.dec2(torch.cat([F.interpolate(d3, size=e2.shape[2:], mode="trilinear", align_corners=True), e2], dim=1))
        d1 = self.dec1(torch.cat([F.interpolate(d2, size=e1.shape[2:], mode="trilinear", align_corners=True), e1], dim=1))

        macro_sdf_grid = self.macro_sdf_head(d1)
        macro_feat_grid = self.macro_feat_head(d1)

        return {
            "centroid": centroid,
            "rms": rms,
            "b_xyz_rms": b_xyz_rms,
            "b_nrm_rms": b_nrm_rms,
            "bone_p_exposed": bone_p_exposed,
            "vox_in": vox_in,
            "extents": extents,
            "macro_sdf_grid": macro_sdf_grid,
            "macro_feat_grid": macro_feat_grid,
        }

    def decode_queries(
        self,
        ctx: dict[str, Any],
        query_xyz: torch.Tensor,
        protrusion_mask: torch.Tensor | None = None,
        use_exposure_floor: bool = True,
        return_aux: bool = False,
        stop_grad_exposure: bool = True,
        external_p_exposed: torch.Tensor | None = None,
        hard_exclude_tau: float | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        q_rms = normalize_by_rms(query_xyz, ctx["centroid"], ctx["rms"])
        b, q_len, _ = q_rms.shape
        ext_t = torch.tensor(ctx["extents"], device=q_rms.device, dtype=q_rms.dtype).view(b, 1, 1)
        q_grid = (q_rms / ext_t).clamp(-1.0, 1.0)

        macro_sdf_q = trilinear_sample_3d(ctx["macro_sdf_grid"], q_grid).squeeze(-1)  # (B, Q)
        macro_feat_q = trilinear_sample_3d(ctx["macro_feat_grid"], q_grid)  # (B, Q, macro_feat_dim)

        b_xyz = ctx["b_xyz_rms"]
        b_nrm = ctx["b_nrm_rms"]
        k_eff = min(self.local_knn_k, b_xyz.shape[1])
        b_idx = torch.arange(b, device=q_rms.device)[:, None]
        knn_feats = []
        for qs in range(0, q_len, 1024):
            qe = min(qs + 1024, q_len)
            qc = q_rms[:, qs:qe]
            d_qb = torch.cdist(qc.detach(), b_xyz, p=2)
            nn_i = torch.topk(d_qb, k=k_eff, dim=-1, largest=False).indices
            nbr_xyz = b_xyz[b_idx.unsqueeze(-1), nn_i]
            nbr_nrm = b_nrm[b_idx.unsqueeze(-1), nn_i]
            dx = qc.unsqueeze(2) - nbr_xyz
            d_safe = torch.sqrt((dx**2).sum(dim=-1, keepdim=True) + 1e-6)
            n_dot = (dx * nbr_nrm).sum(dim=-1, keepdim=True)
            raw_f = torch.cat([dx, nbr_nrm, d_safe, n_dot], dim=-1)
            knn_feats.append(self.local_knn_mlp(raw_f).max(dim=2).values)
        local_feat_q = torch.cat(knn_feats, dim=1)

        h = self.refine_trunk(torch.cat([macro_feat_q, local_feat_q, q_rms], dim=-1))
        refine_delta = self.residual_scale * torch.tanh(self.refine_head(h).squeeze(-1))
        sdf_rms = macro_sdf_q + refine_delta

        exposed_logits = self.exposed_head(h).squeeze(-1)
        p_exposed = external_p_exposed if external_p_exposed is not None else torch.sigmoid(exposed_logits)
        p_exp_mod = p_exposed.detach() if (stop_grad_exposure and self.training) else p_exposed

        if use_exposure_floor and external_p_exposed is not None:
            exp_gate = torch.sigmoid(10.0 * (p_exp_mod - 0.50))
            sdf_rms = torch.where(exp_gate > 0.5, torch.clamp(sdf_rms, min=0.002), sdf_rms)

        b_exp = ctx.get("bone_p_exposed")
        if hard_exclude_tau is not None and b_exp is not None:
            dists_all = _safe_cdist(q_rms, b_xyz)
            exp_mask = (b_exp >= float(hard_exclude_tau)).unsqueeze(1)
            all_exp = exp_mask.all(dim=-1, keepdim=True)
            eff_mask = torch.where(all_exp, torch.zeros_like(exp_mask), exp_mask)
            if bool(eff_mask.any().item()):
                dists_endo = dists_all + eff_mask.to(dists_all.dtype) * 100.0
                dists_exp = dists_all + (~eff_mask).to(dists_all.dtype) * 100.0
                min_exp_dist = dists_exp.min(dim=-1).values
                min_endo_dist = dists_endo.min(dim=-1).values
                near_exp_surface = (min_exp_dist < min_endo_dist) & (min_exp_dist <= 0.06)
                sdf_rms = torch.where(near_exp_surface, torch.clamp(sdf_rms, min=0.002), sdf_rms)

        if protrusion_mask is not None:
            if protrusion_mask.shape[1] == b_xyz.shape[1]:
                nn_bone = torch.cdist(q_rms, b_xyz, p=2).argmin(dim=-1)
                near_prot = protrusion_mask.bool()[b_idx, nn_bone]
            else:
                near_prot = protrusion_mask.bool()
            sdf_rms = torch.where(near_prot, torch.clamp(sdf_rms, min=0.002), sdf_rms)

        pred_sdf = sdf_rms * ctx["rms"].squeeze(-1)

        if return_aux:
            aux: dict[str, torch.Tensor] = {
                "macro_sdf": macro_sdf_q,
                "refine_delta": refine_delta,
                "pred_density": torch.sigmoid(self.density_head(h).squeeze(-1)),
                "pred_material_logits": self.material_head(h),
                "pred_exposed_logits": exposed_logits,
            }
            return pred_sdf, aux
        return pred_sdf

    def forward(
        self,
        bone_xyz_norm: torch.Tensor,
        query_xyz: torch.Tensor,
        clade_ids: torch.Tensor | None = None,
        trait_ids: torch.Tensor | None = None,
        skin_pts: torch.Tensor | None = None,
        sample_z: bool = False,
        return_stats: bool = False,
        protrusion_mask: torch.Tensor | None = None,
        body_region_ids: torch.Tensor | None = None,
        scan_scale_prior: torch.Tensor | None = None,
        preservation_state_ids: torch.Tensor | None = None,
        log_physical_scale: torch.Tensor | None = None,
        has_physical_scale: torch.Tensor | None = None,
        bone_p_exposed: torch.Tensor | None = None,
        external_p_exposed: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, Any]]:
        ctx = self.encode_context(
            bone_xyz_norm,
            clade_ids=clade_ids,
            trait_ids=trait_ids,
            skin_pts=skin_pts,
            sample_z=sample_z,
            body_region_ids=body_region_ids,
            scan_scale_prior=scan_scale_prior,
            preservation_state_ids=preservation_state_ids,
            log_physical_scale=log_physical_scale,
            has_physical_scale=has_physical_scale,
            bone_p_exposed=bone_p_exposed,
        )
        if return_stats:
            pred_sdf, aux = self.decode_queries(
                ctx, query_xyz, protrusion_mask=protrusion_mask, return_aux=True, external_p_exposed=external_p_exposed
            )
            ctx.update(aux)
            return pred_sdf, ctx
        return self.decode_queries(
            ctx, query_xyz, protrusion_mask=protrusion_mask, external_p_exposed=external_p_exposed
        )

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

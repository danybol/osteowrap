"""Direct-SDF 3D TransUNet (48^3 U-Net + 6^3 Transformer bottleneck + trilinear local refinement) without d_bone(q) anchoring."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.traits import BODY_REGIONS, PRESERVATION_STATES


class ResBlock3D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv3d(in_ch, out_ch, 3, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(min(8, out_ch), out_ch)
        self.conv2 = nn.Conv3d(out_ch, out_ch, 3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(min(8, out_ch), out_ch)
        self.skip = nn.Conv3d(in_ch, out_ch, 1, bias=False) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.norm1(self.conv1(x)))
        h = self.norm2(self.conv2(h))
        return F.gelu(h + self.skip(x))


def voxelize_skeleton_grid(
    bone_pts: torch.Tensor,
    grid_res: int = 48,
    bound: float = 1.25,
) -> torch.Tensor:
    """Convert bone point cloud [B, N, 3] into a 2-channel 3D grid [B, 2, R, R, R]:
    ch0 = Gaussian bone occupancy, ch1 = normalized coarse unsigned distance to bone.
    """
    B, N, _ = bone_pts.shape
    device = bone_pts.device
    dtype = bone_pts.dtype

    coords = torch.linspace(-bound, bound, grid_res, device=device, dtype=dtype)
    gx, gy, gz = torch.meshgrid(coords, coords, coords, indexing="ij")
    grid_pts = torch.stack([gx, gy, gz], dim=-1).reshape(1, -1, 3)  # [1, R^3, 3]

    # Chunked cdist to keep memory bounded
    min_d = []
    chunk = 4096
    for i in range(0, grid_pts.shape[1], chunk):
        d = torch.cdist(grid_pts[:, i : i + chunk, :].expand(B, -1, -1), bone_pts)
        min_d.append(d.min(dim=-1).values)
    dist = torch.cat(min_d, dim=1).reshape(B, grid_res, grid_res, grid_res)

    voxel_size = (2.0 * bound) / max(grid_res - 1, 1)
    occ = torch.exp(-0.5 * (dist / (1.15 * voxel_size)) ** 2)
    dist_norm = (dist / bound).clamp(0.0, 2.0)
    return torch.stack([occ, dist_norm], dim=1)


class DirectMacroSDFNet(nn.Module):
    """48^3 3D TransUNet predicting a smooth macro-SDF directly (no d_bone(q) output anchoring)
    plus a trilinearly sampled local refinement head.
    """

    def __init__(
        self,
        grid_res: int = 48,
        bound: float = 1.25,
        base_ch: int = 32,
        d_model: int = 192,
        nhead: int = 6,
        num_bottleneck_layers: int = 3,
        num_freqs: int = 4,
        num_clades: int = 7,
        num_regions: int = len(BODY_REGIONS),
        num_preservations: int = len(PRESERVATION_STATES),
    ) -> None:
        super().__init__()
        self.grid_res = grid_res
        self.bound = bound
        self.num_freqs = num_freqs

        # Conditioning embeddings (including is_synthetic flag)
        self.clade_embed = nn.Embedding(num_clades, d_model)
        self.region_embed = nn.Embedding(num_regions, d_model)
        self.pres_embed = nn.Embedding(num_preservations, d_model)
        self.syn_embed = nn.Embedding(2, d_model)
        self.scale_proj = nn.Linear(1, d_model)
        self.trait_embeds = nn.ModuleList(
            [
                nn.Embedding(6, d_model),
                nn.Embedding(4, d_model),
                nn.Embedding(5, d_model),
                nn.Embedding(5, d_model),
                nn.Embedding(6, d_model),
            ]
        )

        # 48^3 -> 24^3 -> 12^3 -> 6^3 encoder
        self.enc1 = ResBlock3D(2, base_ch)
        self.down1 = nn.Conv3d(base_ch, base_ch * 2, 2, stride=2)
        self.enc2 = ResBlock3D(base_ch * 2, base_ch * 2)
        self.down2 = nn.Conv3d(base_ch * 2, base_ch * 4, 2, stride=2)
        self.enc3 = ResBlock3D(base_ch * 4, base_ch * 4)
        self.down3 = nn.Conv3d(base_ch * 4, d_model, 2, stride=2)

        # 6^3 = 216-token Transformer bottleneck with learned 3D pos embed
        b_res = grid_res // 8
        self.bottleneck_pos = nn.Parameter(torch.randn(1, b_res ** 3, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.bottleneck_tf = nn.TransformerEncoder(enc_layer, num_layers=num_bottleneck_layers)

        # 6^3 -> 12^3 -> 24^3 -> 48^3 decoder
        self.up3 = nn.ConvTranspose3d(d_model, base_ch * 4, 2, stride=2)
        self.dec3 = ResBlock3D(base_ch * 8, base_ch * 4)
        self.up2 = nn.ConvTranspose3d(base_ch * 4, base_ch * 2, 2, stride=2)
        self.dec2 = ResBlock3D(base_ch * 4, base_ch * 2)
        self.up1 = nn.ConvTranspose3d(base_ch * 2, base_ch, 2, stride=2)
        self.dec1 = ResBlock3D(base_ch * 2, base_ch)

        self.macro_sdf_head = nn.Conv3d(base_ch, 1, 3, padding=1)
        # Initialize macro_sdf bias near +0.1 so empty space starts outside
        nn.init.constant_(self.macro_sdf_head.bias, 0.1)

        # Local trilinear refinement head
        pos_dim = 3 + 3 * 2 * num_freqs
        self.refine_mlp = nn.Sequential(
            nn.Linear(base_ch + 1 + pos_dim + d_model, 128),
            nn.GELU(),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Linear(64, 2),  # [delta_sdf, exposed_logit]
        )

    def _fourier_pe(self, x: torch.Tensor) -> torch.Tensor:
        outs = [x]
        for i in range(self.num_freqs):
            freq = (2.0 ** i) * math.pi
            outs.append(torch.sin(freq * x))
            outs.append(torch.cos(freq * x))
        return torch.cat(outs, dim=-1)

    def _cond_vec(
        self,
        B: int,
        device: torch.device,
        clade_ids: torch.Tensor | None = None,
        trait_ids: torch.Tensor | None = None,
        body_region_ids: torch.Tensor | None = None,
        preservation_state_ids: torch.Tensor | None = None,
        scan_scale_prior: torch.Tensor | None = None,
        is_synthetic: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if clade_ids is None:
            clade_ids = torch.zeros(B, dtype=torch.long, device=device)
        if body_region_ids is None:
            body_region_ids = torch.ones(B, dtype=torch.long, device=device)
        if preservation_state_ids is None:
            preservation_state_ids = torch.zeros(B, dtype=torch.long, device=device)
        if is_synthetic is None:
            is_synthetic = torch.zeros(B, dtype=torch.long, device=device)
        if scan_scale_prior is None:
            scan_scale_prior = torch.ones(B, 1, dtype=torch.float32, device=device)
        if trait_ids is None:
            trait_ids = torch.zeros(B, 5, dtype=torch.long, device=device)

        cond = (
            self.clade_embed(clade_ids)
            + self.region_embed(body_region_ids)
            + self.pres_embed(preservation_state_ids)
            + self.syn_embed(is_synthetic.long())
            + self.scale_proj(scan_scale_prior.view(B, 1))
        )
        for i, emb in enumerate(self.trait_embeds):
            cond = cond + emb(trait_ids[:, i])
        return cond

    def encode_grid(
        self,
        bone_pts: torch.Tensor,
        clade_ids: torch.Tensor | None = None,
        trait_ids: torch.Tensor | None = None,
        body_region_ids: torch.Tensor | None = None,
        preservation_state_ids: torch.Tensor | None = None,
        scan_scale_prior: torch.Tensor | None = None,
        is_synthetic: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = bone_pts.shape[0]
        cond = self._cond_vec(
            B,
            bone_pts.device,
            clade_ids=clade_ids,
            trait_ids=trait_ids,
            body_region_ids=body_region_ids,
            preservation_state_ids=preservation_state_ids,
            scan_scale_prior=scan_scale_prior,
            is_synthetic=is_synthetic,
        )
        x0 = voxelize_skeleton_grid(bone_pts, grid_res=self.grid_res, bound=self.bound)
        e1 = self.enc1(x0)
        e2 = self.enc2(self.down1(e1))
        e3 = self.enc3(self.down2(e2))
        b_feat = self.down3(e3)  # [B, d_model, 6, 6, 6]

        B, C, D, H, W = b_feat.shape
        tokens = b_feat.flatten(2).transpose(1, 2) + self.bottleneck_pos  # [B, 216, d_model]
        tokens = torch.cat([cond.unsqueeze(1), tokens], dim=1)  # [B, 217, d_model]
        tokens = self.bottleneck_tf(tokens)
        b_out = tokens[:, 1:, :].transpose(1, 2).reshape(B, C, D, H, W)

        d3 = self.dec3(torch.cat([self.up3(b_out), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        macro_sdf_grid = self.macro_sdf_head(d1)  # [B, 1, R, R, R]
        return macro_sdf_grid, d1, cond

    def decode_queries(
        self,
        query_pts: torch.Tensor,
        macro_sdf_grid: torch.Tensor,
        feat_grid: torch.Tensor,
        cond: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Trilinearly sample macro_sdf_grid and feat_grid at query_pts [B, M, 3]."""
        B, M, _ = query_pts.shape
        # grid_sample expects (x, y, z) in [-1, 1] corresponding to (W, H, D) = (axis2, axis1, axis0)
        norm_pts = (query_pts / self.bound).clamp(-1.0, 1.0)
        gs_coords = norm_pts[..., [2, 1, 0]].view(B, M, 1, 1, 3)

        macro_q = F.grid_sample(macro_sdf_grid, gs_coords, mode="bilinear", align_corners=True).view(B, 1, M).transpose(1, 2)
        feat_q = F.grid_sample(feat_grid, gs_coords, mode="bilinear", align_corners=True).view(B, feat_grid.shape[1], M).transpose(1, 2)

        pe_q = self._fourier_pe(query_pts)
        cond_exp = cond.unsqueeze(1).expand(B, M, -1)
        refine_in = torch.cat([feat_q, macro_q, pe_q, cond_exp], dim=-1)
        refine_out = self.refine_mlp(refine_in)
        delta_sdf = 0.15 * torch.tanh(refine_out[..., 0:1])
        exposed_logits = refine_out[..., 1:2]
        pred_sdf = macro_q + delta_sdf
        return pred_sdf.squeeze(-1), macro_q.squeeze(-1), exposed_logits.squeeze(-1)

    def forward(
        self,
        bone_pts: torch.Tensor,
        query_pts: torch.Tensor,
        clade_ids: torch.Tensor | None = None,
        trait_ids: torch.Tensor | None = None,
        body_region_ids: torch.Tensor | None = None,
        preservation_state_ids: torch.Tensor | None = None,
        scan_scale_prior: torch.Tensor | None = None,
        is_synthetic: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        macro_grid, feat_grid, cond = self.encode_grid(
            bone_pts,
            clade_ids=clade_ids,
            trait_ids=trait_ids,
            body_region_ids=body_region_ids,
            preservation_state_ids=preservation_state_ids,
            scan_scale_prior=scan_scale_prior,
            is_synthetic=is_synthetic,
        )
        pred_sdf, macro_sdf, exposed_logits = self.decode_queries(query_pts, macro_grid, feat_grid, cond)
        return {
            "sdf": pred_sdf,
            "macro_sdf": macro_sdf,
            "exposed_logits": exposed_logits,
        }

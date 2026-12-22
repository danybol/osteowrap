"""Pure PyTorch Cross-Attention SDF Transformer (Option B, ~10.7M params) with clade conditioning."""

from __future__ import annotations

import torch
import torch.nn as nn

CLADE_TO_ID = {
    "unknown": 0,
    "aves": 1,
    "crocodylia": 2,
    "squamata": 3,
    "amphibia": 4,
    "mammalia": 5,
    "testudines": 6,
}


class CrossAttentionBlock(nn.Module):
    def __init__(self, d_model: int = 384, nhead: int = 8, dim_feedforward: int = 1536) -> None:
        super().__init__()
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, nhead, batch_first=True)
        self.norm_ff = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Linear(dim_feedforward, d_model),
        )

    def forward(self, q: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        qn = self.norm_q(q)
        kvn = self.norm_kv(kv)
        attn_out, _ = self.attn(qn, kvn, kvn, need_weights=False)
        q = q + attn_out
        q = q + self.ff(self.norm_ff(q))
        return q


import torch.nn.functional as F


def compute_bridged_sdf(
    bone_xyz: torch.Tensor,
    query_xyz: torch.Tensor,
    grid_res: int = 36,
    bound: float = 1.55,
    close_iters: int = 2,
) -> torch.Tensor:
    """Coarse morphological-close (bridged) bone-envelope SDF in pure PyTorch.

    Bridges ribcages, pelvises, and splayed joints so interior cavities have negative SDF.
    Returns shape (B, Q, 1).
    """
    b, _, _ = bone_xyz.shape
    device = bone_xyz.device
    step = (2.0 * bound) / (grid_res - 1)

    idx = torch.clamp(torch.round((bone_xyz + bound) / step).long(), 0, grid_res - 1)
    flat_idx = idx[..., 0] * (grid_res * grid_res) + idx[..., 1] * grid_res + idx[..., 2]
    occ = torch.zeros((b, grid_res * grid_res * grid_res), device=device, dtype=torch.float32)
    occ.scatter_(1, flat_idx, 1.0)
    occ_3d = occ.view(b, 1, grid_res, grid_res, grid_res)

    k = 1 + 2 * close_iters
    dil = F.max_pool3d(occ_3d, kernel_size=k, stride=1, padding=close_iters)
    closed = -F.max_pool3d(-dil, kernel_size=k, stride=1, padding=close_iters)

    # Boundary voxels of closed volume for unsigned distance
    eroded_1 = -F.max_pool3d(-closed, kernel_size=3, stride=1, padding=1)
    surf_mask = (closed - eroded_1).squeeze(1) > 0.5  # (B, G, G, G)

    lin = torch.linspace(-bound, bound, grid_res, device=device, dtype=torch.float32)
    gx, gy, gz = torch.meshgrid(lin, lin, lin, indexing="ij")
    grid_coords = torch.stack([gx, gy, gz], dim=-1)  # (G, G, G, 3)

    # Trilinear/nearest inside test at query_xyz
    q_norm = (query_xyz / bound).view(b, 1, 1, -1, 3)[..., [2, 1, 0]]
    inside = F.grid_sample(closed, q_norm, mode="nearest", align_corners=True).view(b, -1) > 0.5

    dists_out = []
    for bi in range(b):
        surf_pts = grid_coords[surf_mask[bi]]
        if surf_pts.numel() == 0:
            surf_pts = bone_xyz[bi]
        d = torch.cdist(query_xyz[bi], surf_pts, p=2).min(dim=-1).values
        dists_out.append(d)
    dist = torch.stack(dists_out, dim=0)  # (B, Q)
    sdf = torch.where(inside, -dist, dist)
    return sdf.unsqueeze(-1)


class CrossAttentionSDFTransformer(nn.Module):
    """Encodes bone point tokens + optional clade/trait tokens via Self-Attention and decodes SDF via Cross-Attention."""

    def __init__(
        self,
        d_model: int = 384,
        nhead: int = 8,
        num_encoder_layers: int = 4,
        num_decoder_layers: int = 2,
        dim_feedforward: int = 1536,
        num_tokens: int = 1024,
        num_freqs: int = 4,
        num_clades: int = 7,
        min_thickness: float | None = None,
        max_thickness: float | None = None,
        use_bridged_residual: bool = True,
    ) -> None:
        super().__init__()
        self.num_tokens = num_tokens
        self.num_freqs = num_freqs
        self.use_bridged_residual = use_bridged_residual
        self.min_thickness = (-0.20 if use_bridged_residual else 0.02) if min_thickness is None else min_thickness
        self.max_thickness = (0.35 if use_bridged_residual else 0.45) if max_thickness is None else max_thickness
        pos_dim = 3 + 3 * 2 * num_freqs
        q_extra = 2 if use_bridged_residual else 1

        self.clade_embed = nn.Embedding(num_clades, d_model)
        # 5 dinosaur-observable trait tokens: habitat(6), climate(4), diet(5), posture(5), size_tier(6)
        self.trait_embeds = nn.ModuleList(
            [
                nn.Embedding(6, d_model),
                nn.Embedding(4, d_model),
                nn.Embedding(5, d_model),
                nn.Embedding(5, d_model),
                nn.Embedding(6, d_model),
            ]
        )
        self.bone_embed = nn.Sequential(
            nn.Linear(pos_dim + 3, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_encoder_layers)

        self.query_embed = nn.Sequential(
            nn.Linear(pos_dim + q_extra, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.decoder_blocks = nn.ModuleList(
            [
                CrossAttentionBlock(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward)
                for _ in range(num_decoder_layers)
            ]
        )
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )

    def _encode_pos(self, xyz: torch.Tensor) -> torch.Tensor:
        feats = [xyz]
        for i in range(self.num_freqs):
            freq = (2.0**i) * torch.pi * xyz
            feats.append(torch.sin(freq))
            feats.append(torch.cos(freq))
        return torch.cat(feats, dim=-1)

    def forward(
        self,
        bone_xyz_norm: torch.Tensor,
        query_xyz: torch.Tensor,
        clade_ids: torch.Tensor | None = None,
        trait_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, n, _ = bone_xyz_norm.shape
        m = min(self.num_tokens, n)
        if m < n:
            idx = torch.linspace(0, n - 1, steps=m, device=bone_xyz_norm.device).long()
            bone_sub = bone_xyz_norm[:, idx, :]
        else:
            bone_sub = bone_xyz_norm

        b_xyz = bone_sub[..., :3]
        b_nrm = bone_sub[..., 3:]
        b_tok = self.bone_embed(torch.cat([self._encode_pos(b_xyz), b_nrm], dim=-1))

        if clade_ids is None:
            clade_ids = torch.zeros(b, dtype=torch.long, device=bone_xyz_norm.device)
        c_tok = self.clade_embed(clade_ids).unsqueeze(1)  # (B, 1, d_model)

        if trait_ids is None:
            trait_ids = torch.zeros((b, 5), dtype=torch.long, device=bone_xyz_norm.device)
        t_tok = torch.stack(
            [emb(trait_ids[:, i]) for i, emb in enumerate(self.trait_embeds)], dim=1
        )  # (B, 5, d_model)

        tokens = self.encoder(torch.cat([c_tok, t_tok, b_tok], dim=1))  # (B, M+6, d_model)

        min_bone_dist = torch.cdist(query_xyz, bone_xyz_norm[..., :3], p=2).min(dim=-1, keepdim=True).values  # (B, Q, 1)
        if self.use_bridged_residual:
            bridged_sdf = compute_bridged_sdf(bone_xyz_norm[..., :3], query_xyz)
            q_in = torch.cat([self._encode_pos(query_xyz), min_bone_dist, bridged_sdf], dim=-1)
            base_sdf = bridged_sdf.squeeze(-1)
        else:
            q_in = torch.cat([self._encode_pos(query_xyz), min_bone_dist], dim=-1)
            base_sdf = min_bone_dist.squeeze(-1)

        q_tok = self.query_embed(q_in)
        for blk in self.decoder_blocks:
            q_tok = blk(q_tok, tokens)

        span = self.max_thickness - self.min_thickness
        thickness = self.min_thickness + span * torch.sigmoid(self.head(q_tok).squeeze(-1))
        return base_sdf - thickness

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

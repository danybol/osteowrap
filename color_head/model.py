"""Stage 2 Surface Colour Transformer predicting per-location albedo from skin_pred.ply."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model.transformer import CLADE_TO_ID, CrossAttentionBlock


class SurfaceColourTransformer(nn.Module):
    """Encodes surface geometry tokens + clade/trait priors and decodes per-vertex (R, G, B) albedo."""

    def __init__(
        self,
        d_model: int = 384,
        nhead: int = 8,
        num_encoder_layers: int = 4,
        num_decoder_layers: int = 2,
        dim_feedforward: int = 1536,
        num_tokens: int = 512,
        num_freqs: int = 4,
        num_clades: int = len(CLADE_TO_ID),
    ) -> None:
        super().__init__()
        self.num_tokens = num_tokens
        self.num_freqs = num_freqs
        pos_dim = 3 + 3 * 2 * num_freqs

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

        self.surface_embed = nn.Sequential(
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
            nn.Linear(pos_dim + 3, d_model),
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
            nn.Linear(d_model, 3),
        )

    def _encode_pos(self, xyz: torch.Tensor) -> torch.Tensor:
        feats = [xyz]
        for i in range(self.num_freqs):
            freq = (2.0**i) * torch.pi * xyz
            feats.append(torch.sin(freq))
            feats.append(torch.cos(freq))
        return torch.cat(feats, dim=-1)

    def encode_surface(
        self,
        surface_xyz_nrm: torch.Tensor,
        clade_ids: torch.Tensor | None = None,
        trait_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, n, _ = surface_xyz_nrm.shape
        m = min(self.num_tokens, n)
        if m < n:
            idx = torch.linspace(0, n - 1, steps=m, device=surface_xyz_nrm.device).long()
            surf_sub = surface_xyz_nrm[:, idx, :]
        else:
            surf_sub = surface_xyz_nrm

        s_xyz = surf_sub[..., :3]
        s_nrm = surf_sub[..., 3:6]
        s_tok = self.surface_embed(torch.cat([self._encode_pos(s_xyz), s_nrm], dim=-1))

        if clade_ids is None:
            clade_ids = torch.zeros(b, dtype=torch.long, device=surface_xyz_nrm.device)
        c_tok = self.clade_embed(clade_ids).unsqueeze(1)

        if trait_ids is None:
            trait_ids = torch.zeros((b, 5), dtype=torch.long, device=surface_xyz_nrm.device)
        t_tok = torch.stack(
            [emb(trait_ids[:, i]) for i, emb in enumerate(self.trait_embeds)], dim=1
        )

        return self.encoder(torch.cat([c_tok, t_tok, s_tok], dim=1))

    def decode_queries(
        self,
        query_xyz_nrm: torch.Tensor,
        tokens: torch.Tensor,
    ) -> torch.Tensor:
        q_xyz = query_xyz_nrm[..., :3]
        q_nrm = query_xyz_nrm[..., 3:6]
        q_tok = self.query_embed(torch.cat([self._encode_pos(q_xyz), q_nrm], dim=-1))
        for blk in self.decoder_blocks:
            q_tok = blk(q_tok, tokens)
        return torch.sigmoid(self.head(q_tok))

    def forward(
        self,
        surface_xyz_nrm: torch.Tensor,
        query_xyz_nrm: torch.Tensor,
        clade_ids: torch.Tensor | None = None,
        trait_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        tokens = self.encode_surface(surface_xyz_nrm, clade_ids=clade_ids, trait_ids=trait_ids)
        return self.decode_queries(query_xyz_nrm, tokens)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def apply_conditioning_dropout(
    clade_ids: torch.Tensor,
    trait_ids: torch.Tensor,
    dropout_prob: float = 0.3,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Randomly replace clade_id and trait_ids with [UNKNOWN] (0) during training."""
    if dropout_prob <= 0.0:
        return clade_ids, trait_ids
    clade_mask = torch.rand(clade_ids.shape, device=clade_ids.device) < dropout_prob
    clade_out = torch.where(clade_mask, torch.zeros_like(clade_ids), clade_ids)
    trait_mask = torch.rand(trait_ids.shape, device=trait_ids.device) < dropout_prob
    trait_out = torch.where(trait_mask, torch.zeros_like(trait_ids), trait_ids)
    return clade_out, trait_out


def albedo_loss(
    pred_rgb: torch.Tensor,
    target_rgb: torch.Tensor,
    cos_weight: float = 0.1,
) -> torch.Tensor:
    """Smooth L1 albedo loss + small chromaticity cosine penalty to prevent muddy-grey collapse."""
    l1 = F.smooth_l1_loss(pred_rgb, target_rgb, beta=0.05)
    if cos_weight <= 0.0:
        return l1
    eps = 1e-4
    cos_sim = F.cosine_similarity(pred_rgb + eps, target_rgb + eps, dim=-1)
    cos_loss = (1.0 - cos_sim).mean()
    return l1 + cos_weight * cos_loss

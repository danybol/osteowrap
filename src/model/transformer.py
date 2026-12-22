"""Pure PyTorch Cross-Attention SDF Transformer (Option B, ~10.7M params)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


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


class CrossAttentionSDFTransformer(nn.Module):
    """Encodes bone point tokens via Self-Attention and decodes query SDF via Cross-Attention."""

    def __init__(
        self,
        d_model: int = 384,
        nhead: int = 8,
        num_encoder_layers: int = 4,
        num_decoder_layers: int = 2,
        dim_feedforward: int = 1536,
        num_tokens: int = 512,
        num_freqs: int = 4,
    ) -> None:
        super().__init__()
        self.num_tokens = num_tokens
        self.num_freqs = num_freqs
        pos_dim = 3 + 3 * 2 * num_freqs

        self.bone_embed = nn.Sequential(
            nn.Linear(pos_dim + 3, d_model),  # pos_enc(xyz) + normals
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
            nn.Linear(pos_dim + 1, d_model),  # pos_enc(query_xyz) + min_bone_dist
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

    def forward(self, bone_xyz_norm: torch.Tensor, query_xyz: torch.Tensor) -> torch.Tensor:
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
        b_tok = self.encoder(b_tok)  # (B, M, d_model)

        min_bone_dist = torch.cdist(query_xyz, b_xyz, p=2).min(dim=-1, keepdim=True).values  # (B, Q, 1)
        q_tok = self.query_embed(torch.cat([self._encode_pos(query_xyz), min_bone_dist], dim=-1))
        for blk in self.decoder_blocks:
            q_tok = blk(q_tok, b_tok)

        thickness = 0.45 * torch.sigmoid(self.head(q_tok).squeeze(-1))
        return min_bone_dist.squeeze(-1) - thickness

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

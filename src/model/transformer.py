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


class CrossAttentionSDFTransformer(nn.Module):
    """Encodes bone point tokens + optional clade token via Self-Attention and decodes SDF via Cross-Attention."""

    def __init__(
        self,
        d_model: int = 384,
        nhead: int = 8,
        num_encoder_layers: int = 4,
        num_decoder_layers: int = 2,
        dim_feedforward: int = 1536,
        num_tokens: int = 512,
        num_freqs: int = 4,
        num_clades: int = 7,
        min_thickness: float = 0.02,
        max_thickness: float = 0.45,
    ) -> None:
        super().__init__()
        self.num_tokens = num_tokens
        self.num_freqs = num_freqs
        self.min_thickness = min_thickness
        self.max_thickness = max_thickness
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
            nn.Linear(pos_dim + 1, d_model),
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
        q_tok = self.query_embed(torch.cat([self._encode_pos(query_xyz), min_bone_dist], dim=-1))
        for blk in self.decoder_blocks:
            q_tok = blk(q_tok, tokens)

        span = self.max_thickness - self.min_thickness
        thickness = self.min_thickness + span * torch.sigmoid(self.head(q_tok).squeeze(-1))
        return min_bone_dist.squeeze(-1) - thickness

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

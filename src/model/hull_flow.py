"""Track B (OST-025): Hull-to-Skin Flow-Matching Deformation from a guaranteed genus-0 outer hull."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import trimesh

from src.model.cvae_sdf import MultiScaleLocalBoneEncoder
from src.model.geometry import (
    compute_rms_params,
    generate_genus0_outer_hull,
    normalize_by_rms,
)
from src.model.transformer import CrossAttentionBlock


class HullToSkinFlowNet(nn.Module):
    """Predicts a continuous velocity field v_θ(x_t, t | bone, clade, traits) deforming a closed genus-0 hull onto skin."""

    def __init__(
        self,
        d_model: int = 256,
        nhead: int = 8,
        num_encoder_layers: int = 4,
        num_decoder_layers: int = 2,
        dim_feedforward: int = 1024,
        num_tokens: int = 512,
        num_freqs: int = 4,
        num_t_freqs: int = 4,
        num_clades: int = 7,
    ) -> None:
        super().__init__()
        self.num_tokens = num_tokens
        self.num_freqs = num_freqs
        self.num_t_freqs = num_t_freqs

        self.bone_encoder = MultiScaleLocalBoneEncoder(d_model=d_model, num_anchors=num_tokens)
        self.clade_embed = nn.Embedding(num_clades, d_model)
        self.trait_embeds = nn.ModuleList(
            [
                nn.Embedding(6, d_model),
                nn.Embedding(4, d_model),
                nn.Embedding(5, d_model),
                nn.Embedding(5, d_model),
                nn.Embedding(6, d_model),
            ]
        )

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_encoder_layers, enable_nested_tensor=False)

        pos_dim = 3 + 3 * 2 * num_freqs
        t_dim = 1 + 2 * num_t_freqs
        self.query_embed = nn.Sequential(
            nn.Linear(pos_dim + 1 + 3 + t_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.decoder_blocks = nn.ModuleList(
            [
                CrossAttentionBlock(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward)
                for _ in range(num_decoder_layers)
            ]
        )
        self.vel_head = nn.Sequential(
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

    def _encode_time(self, t: torch.Tensor) -> torch.Tensor:
        # t: (B, Q, 1)
        feats = [t]
        for i in range(self.num_t_freqs):
            freq = (2.0**i) * torch.pi * t
            feats.append(torch.sin(freq))
            feats.append(torch.cos(freq))
        return torch.cat(feats, dim=-1)

    def encode_bone(
        self,
        bone_xyz_norm: torch.Tensor,
        clade_ids: torch.Tensor | None = None,
        trait_ids: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        b = bone_xyz_norm.shape[0]
        device = bone_xyz_norm.device

        centroid, rms = compute_rms_params(bone_xyz_norm[..., :3])
        b_xyz_rms = normalize_by_rms(bone_xyz_norm[..., :3], centroid, rms)
        bone_rms = torch.cat([b_xyz_rms, bone_xyz_norm[..., 3:]], dim=-1)

        anchor_xyz, anchor_frames, b_tok = self.bone_encoder(bone_rms)

        if clade_ids is None:
            clade_ids = torch.zeros(b, dtype=torch.long, device=device)
        c_tok = self.clade_embed(clade_ids).unsqueeze(1)

        if trait_ids is None:
            trait_ids = torch.zeros((b, 5), dtype=torch.long, device=device)
        t_toks = torch.stack([emb(trait_ids[:, i]) for i, emb in enumerate(self.trait_embeds)], dim=1)

        tokens = self.encoder(torch.cat([c_tok, t_toks, b_tok], dim=1))
        return {
            "centroid": centroid,
            "rms": rms,
            "b_xyz_rms": b_xyz_rms,
            "anchor_xyz": anchor_xyz,
            "anchor_frames": anchor_frames,
            "tokens": tokens,
        }

    def velocity(
        self,
        ctx: dict[str, torch.Tensor],
        x_t: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        """Predict velocity dx/dt at points `x_t` (B, Q, 3) and time `t` (B,) or (B, Q, 1)."""
        b, q, _ = x_t.shape
        if t.ndim == 1:
            t_exp = t.view(b, 1, 1).expand(b, q, 1)
        elif t.ndim == 2:
            t_exp = t.unsqueeze(-1)
        else:
            t_exp = t

        x_rms = normalize_by_rms(x_t, ctx["centroid"], ctx["rms"])
        min_bone_dist = torch.cdist(x_rms, ctx["b_xyz_rms"], p=2).min(dim=-1, keepdim=True).values

        a_dists = torch.cdist(x_rms, ctx["anchor_xyz"], p=2)
        nn_idx = a_dists.argmin(dim=-1)
        b_idx = torch.arange(b, device=x_rms.device)[:, None]
        nn_anchor = ctx["anchor_xyz"][b_idx, nn_idx]
        nn_frame = ctx["anchor_frames"][b_idx, nn_idx]
        local_q = torch.einsum("bqj,bqji->bqi", x_rms - nn_anchor, nn_frame)

        q_in = torch.cat(
            [self._encode_pos(x_rms), min_bone_dist, local_q, self._encode_time(t_exp)],
            dim=-1,
        )
        q_tok = self.query_embed(q_in)
        for blk in self.decoder_blocks:
            q_tok = blk(q_tok, ctx["tokens"])

        vel_rms = self.vel_head(q_tok)
        return vel_rms * ctx["rms"]

    def forward(
        self,
        bone_xyz_norm: torch.Tensor,
        x_t: torch.Tensor,
        t: torch.Tensor,
        clade_ids: torch.Tensor | None = None,
        trait_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        ctx = self.encode_bone(bone_xyz_norm, clade_ids=clade_ids, trait_ids=trait_ids)
        return self.velocity(ctx, x_t, t)

    @torch.no_grad()
    def deform_hull(
        self,
        bone_xyz_norm: torch.Tensor,
        clade_ids: torch.Tensor | None = None,
        trait_ids: torch.Tensor | None = None,
        subdivisions: int = 4,
        steps: int = 16,
        margin: float = 0.28,
    ) -> list[trimesh.Trimesh]:
        """Integrate the learned flow ODE from t=0 (genus-0 outer hull) to t=1 (predicted skin)."""
        ctx = self.encode_bone(bone_xyz_norm, clade_ids=clade_ids, trait_ids=trait_ids)
        b = bone_xyz_norm.shape[0]
        device = bone_xyz_norm.device

        hulls = [
            generate_genus0_outer_hull(
                bone_xyz_norm[i, :, :3].detach().cpu().numpy(),
                subdivisions=subdivisions,
                margin=margin,
            )
            for i in range(b)
        ]
        x = torch.stack(
            [torch.from_numpy(h.vertices.astype(np.float32)).to(device) for h in hulls],
            dim=0,
        )  # (B, V, 3)

        dt = 1.0 / steps
        for s in range(steps):
            t0 = torch.full((b,), s * dt, device=device, dtype=x.dtype)
            t_mid = torch.full((b,), (s + 0.5) * dt, device=device, dtype=x.dtype)
            k1 = self.velocity(ctx, x, t0)
            k2 = self.velocity(ctx, x + 0.5 * dt * k1, t_mid)
            x = x + dt * k2

        out_meshes = []
        verts_np = x.detach().cpu().numpy()
        for i, h in enumerate(hulls):
            out_meshes.append(trimesh.Trimesh(vertices=verts_np[i], faces=h.faces.copy(), process=False))
        return out_meshes

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

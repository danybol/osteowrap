"""Track A (OST-024): CVAE + Eikonal-Regularized Neural SDF with RMS normalization & local-frame multi-scale attention."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model.geometry import build_orthonormal_frames, compute_rms_params, normalize_by_rms
from src.model.transformer import CrossAttentionBlock


class MultiScaleLocalBoneEncoder(nn.Module):
    """Encodes bone points using local orthonormal frames at fine (k=8) and coarse (k=32) scales."""

    def __init__(self, d_model: int = 256, num_anchors: int = 512, k_fine: int = 8, k_coarse: int = 32) -> None:
        super().__init__()
        self.num_anchors = num_anchors
        self.k_fine = k_fine
        self.k_coarse = k_coarse

        # Per-neighbor feature: local_offset (3) + normal_dot_frame (3) + dist (1) = 7
        self.fine_mlp = nn.Sequential(
            nn.Linear(7, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64, d_model // 2),
        )
        self.coarse_mlp = nn.Sequential(
            nn.Linear(7, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64, d_model // 2),
        )
        self.fuse = nn.Sequential(
            nn.Linear(d_model + 6, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

    def _gather_scale(
        self,
        anchor_xyz: torch.Tensor,
        anchor_frames: torch.Tensor,
        xyz: torch.Tensor,
        normals: torch.Tensor,
        k: int,
        mlp: nn.Module,
    ) -> torch.Tensor:
        b, m, _ = anchor_xyz.shape
        dists = torch.cdist(anchor_xyz, xyz, p=2)  # (B, M, N)
        knn_d, knn_idx = torch.topk(dists, k=min(k, xyz.shape[1]), dim=-1, largest=False)
        batch_idx = torch.arange(b, device=xyz.device)[:, None, None]

        nbr_xyz = xyz[batch_idx, knn_idx] - anchor_xyz.unsqueeze(2)  # (B, M, k, 3)
        nbr_nrm = normals[batch_idx, knn_idx]  # (B, M, k, 3)

        # Project into anchor's orthonormal frame (B, M, 3, 3) -> columns are [t1, t2, n]
        local_xyz = torch.einsum("bmkj,bmji->bmki", nbr_xyz, anchor_frames)
        local_nrm = torch.einsum("bmkj,bmji->bmki", nbr_nrm, anchor_frames)
        feats = torch.cat([local_xyz, local_nrm, knn_d.unsqueeze(-1)], dim=-1)  # (B, M, k, 7)
        return mlp(feats).max(dim=2).values  # (B, M, D/2)

    def forward(self, bone_xyz_norm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # bone_xyz_norm: (B, N, 6) in RMS-normalized coords
        b, n, _ = bone_xyz_norm.shape
        xyz = bone_xyz_norm[..., :3]
        normals = bone_xyz_norm[..., 3:]

        m = min(self.num_anchors, n)
        if m < n:
            idx = torch.linspace(0, n - 1, steps=m, device=xyz.device).long()
            anchor_xyz = xyz[:, idx, :]
            anchor_nrm = normals[:, idx, :]
        else:
            anchor_xyz = xyz
            anchor_nrm = normals

        frames = build_orthonormal_frames(anchor_nrm)  # (B, M, 3, 3)
        f_fine = self._gather_scale(anchor_xyz, frames, xyz, normals, self.k_fine, self.fine_mlp)
        f_coarse = self._gather_scale(anchor_xyz, frames, xyz, normals, self.k_coarse, self.coarse_mlp)
        tokens = self.fuse(torch.cat([f_fine, f_coarse, anchor_xyz, anchor_nrm], dim=-1))
        return anchor_xyz, frames, tokens


class CVAEEikonalSDF(nn.Module):
    """Conditional VAE + Multi-Scale Local-Frame Cross-Attention SDF with Eikonal regularization."""

    def __init__(
        self,
        d_model: int = 256,
        nhead: int = 8,
        num_encoder_layers: int = 4,
        num_decoder_layers: int = 2,
        dim_feedforward: int = 1024,
        num_tokens: int = 512,
        num_freqs: int = 4,
        num_clades: int = 7,
        z_dim: int = 16,
        min_thickness: float = 0.02,
        max_thickness: float = 0.70,
    ) -> None:
        super().__init__()
        self.num_tokens = num_tokens
        self.num_freqs = num_freqs
        self.z_dim = z_dim
        self.min_thickness = min_thickness
        self.max_thickness = max_thickness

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

        # Conditional prior p(z | bone_summary, clade, traits)
        self.prior_net = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, z_dim * 2),
        )

        # Posterior q(z | bone_summary, skin_pts)
        self.skin_pt_mlp = nn.Sequential(
            nn.Linear(3, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64, d_model),
        )
        self.post_net = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, z_dim * 2),
        )

        self.z_proj = nn.Sequential(
            nn.Linear(z_dim, d_model),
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
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_encoder_layers, enable_nested_tensor=False)

        pos_dim = 3 + 3 * 2 * num_freqs
        # Query features: pos_enc(q_rms) + min_bone_dist + local_offset_in_nearest_anchor_frame(3)
        self.query_embed = nn.Sequential(
            nn.Linear(pos_dim + 1 + 3, d_model),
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

    def _reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor, deterministic: bool = False) -> torch.Tensor:
        logvar = logvar.clamp(-8.0, 4.0)
        if deterministic:
            return mu
        std = torch.exp(0.5 * logvar)
        return mu + std * torch.randn_like(std)

    def encode_context(
        self,
        bone_xyz_norm: torch.Tensor,
        clade_ids: torch.Tensor | None = None,
        trait_ids: torch.Tensor | None = None,
        skin_pts: torch.Tensor | None = None,
        sample_z: bool = True,
    ) -> dict[str, torch.Tensor]:
        b = bone_xyz_norm.shape[0]
        device = bone_xyz_norm.device

        centroid, rms = compute_rms_params(bone_xyz_norm[..., :3])
        b_xyz_rms = normalize_by_rms(bone_xyz_norm[..., :3], centroid, rms)
        bone_rms = torch.cat([b_xyz_rms, bone_xyz_norm[..., 3:]], dim=-1)

        anchor_xyz, anchor_frames, b_tok = self.bone_encoder(bone_rms)

        if clade_ids is None:
            clade_ids = torch.zeros(b, dtype=torch.long, device=device)
        c_tok = self.clade_embed(clade_ids)  # (B, D)

        if trait_ids is None:
            trait_ids = torch.zeros((b, 5), dtype=torch.long, device=device)
        t_toks = torch.stack([emb(trait_ids[:, i]) for i, emb in enumerate(self.trait_embeds)], dim=1)  # (B, 5, D)

        bone_summary = b_tok.mean(dim=1)
        prior_stats = self.prior_net(torch.cat([bone_summary, c_tok, t_toks.mean(dim=1)], dim=-1))
        prior_mu, prior_logvar = prior_stats.chunk(2, dim=-1)

        if skin_pts is not None:
            s_rms = normalize_by_rms(skin_pts, centroid, rms)
            s_summary = self.skin_pt_mlp(s_rms).max(dim=1).values
            post_stats = self.post_net(torch.cat([bone_summary, s_summary], dim=-1))
            post_mu, post_logvar = post_stats.chunk(2, dim=-1)
            z = self._reparameterize(post_mu, post_logvar, deterministic=not sample_z)
        else:
            post_mu, post_logvar = prior_mu, prior_logvar
            z = self._reparameterize(prior_mu, prior_logvar, deterministic=not sample_z)

        z_tok = self.z_proj(z).unsqueeze(1)
        tokens = self.encoder(torch.cat([z_tok, c_tok.unsqueeze(1), t_toks, b_tok], dim=1))

        return {
            "centroid": centroid,
            "rms": rms,
            "b_xyz_rms": b_xyz_rms,
            "anchor_xyz": anchor_xyz,
            "anchor_frames": anchor_frames,
            "tokens": tokens,
            "prior_mu": prior_mu,
            "prior_logvar": prior_logvar,
            "post_mu": post_mu,
            "post_logvar": post_logvar,
        }

    def decode_queries(self, ctx: dict[str, torch.Tensor], query_xyz: torch.Tensor) -> torch.Tensor:
        q_rms = normalize_by_rms(query_xyz, ctx["centroid"], ctx["rms"])
        min_bone_dist = torch.cdist(q_rms, ctx["b_xyz_rms"], p=2).min(dim=-1, keepdim=True).values  # (B, Q, 1)

        # Nearest anchor local-frame offset
        a_dists = torch.cdist(q_rms, ctx["anchor_xyz"], p=2)
        nn_idx = a_dists.argmin(dim=-1)  # (B, Q)
        b_idx = torch.arange(q_rms.shape[0], device=q_rms.device)[:, None]
        nn_anchor = ctx["anchor_xyz"][b_idx, nn_idx]  # (B, Q, 3)
        nn_frame = ctx["anchor_frames"][b_idx, nn_idx]  # (B, Q, 3, 3)
        local_q = torch.einsum("bqj,bqji->bqi", q_rms - nn_anchor, nn_frame)

        q_tok = self.query_embed(torch.cat([self._encode_pos(q_rms), min_bone_dist, local_q], dim=-1))
        if query_xyz.requires_grad:
            from torch.nn.attention import SDPBackend, sdpa_kernel

            with sdpa_kernel(SDPBackend.MATH):
                for blk in self.decoder_blocks:
                    q_tok = blk(q_tok, ctx["tokens"])
        else:
            for blk in self.decoder_blocks:
                q_tok = blk(q_tok, ctx["tokens"])

        span = self.max_thickness - self.min_thickness
        thickness = self.min_thickness + span * torch.sigmoid(self.head(q_tok).squeeze(-1))
        sdf_rms = min_bone_dist.squeeze(-1) - thickness
        return sdf_rms * ctx["rms"].squeeze(-1)

    def forward(
        self,
        bone_xyz_norm: torch.Tensor,
        query_xyz: torch.Tensor,
        clade_ids: torch.Tensor | None = None,
        trait_ids: torch.Tensor | None = None,
        skin_pts: torch.Tensor | None = None,
        sample_z: bool = False,
        return_stats: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        ctx = self.encode_context(
            bone_xyz_norm,
            clade_ids=clade_ids,
            trait_ids=trait_ids,
            skin_pts=skin_pts,
            sample_z=sample_z,
        )
        pred_sdf = self.decode_queries(ctx, query_xyz)
        if return_stats:
            return pred_sdf, ctx
        return pred_sdf

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

"""Lightweight k-NN PointNet-style encoder + conditioned SDF/occupancy MLP decoder."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def knn_gather(query: torch.Tensor, ref: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Find k nearest neighbors in `ref` (B, N, 3) for each point in `query` (B, Q, 3)."""
    dists = torch.cdist(query, ref, p=2)  # (B, Q, N)
    knn_d, knn_idx = torch.topk(dists, k=min(k, ref.shape[1]), dim=-1, largest=False)
    return knn_d, knn_idx


class BoneEncoder(nn.Module):
    """Encodes (B, N, 6) bone XYZ+normals into anchor coords, local features, and a global code."""

    def __init__(self, latent_dim: int = 128, k: int = 16, num_anchors: int = 512) -> None:
        super().__init__()
        self.k = k
        self.num_anchors = num_anchors

        self.point_mlp = nn.Sequential(
            nn.Linear(6, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.GELU(),
        )
        self.local_mlp = nn.Sequential(
            nn.Linear(latent_dim + 3, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, latent_dim),
        )
        self.global_mlp = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.GELU(),
        )

    def forward(self, bone_xyz_norm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # bone_xyz_norm: (B, N, 6)
        b, n, _ = bone_xyz_norm.shape
        xyz = bone_xyz_norm[..., :3]
        feat = self.point_mlp(bone_xyz_norm)  # (B, N, D)

        m = min(self.num_anchors, n)
        if m < n:
            idx = torch.linspace(0, n - 1, steps=m, device=xyz.device).long()
            anchor_xyz = xyz[:, idx, :]
        else:
            anchor_xyz = xyz

        _, knn_idx = knn_gather(anchor_xyz, xyz, self.k)  # (B, M, k)
        batch_idx = torch.arange(b, device=xyz.device)[:, None, None]
        nbr_xyz = xyz[batch_idx, knn_idx] - anchor_xyz.unsqueeze(2)  # (B, M, k, 3)
        nbr_feat = feat[batch_idx, knn_idx]  # (B, M, k, D)
        local_in = torch.cat([nbr_feat, nbr_xyz], dim=-1)
        local_feat = self.local_mlp(local_in).max(dim=2).values  # (B, M, D)

        global_feat = self.global_mlp(local_feat.max(dim=1).values)  # (B, D)
        return anchor_xyz, local_feat, global_feat


class OsteoWrapNet(nn.Module):
    """Predicts signed distance (or occupancy logit) at 3D query points conditioned on bone geometry."""

    def __init__(
        self,
        latent_dim: int = 128,
        local_k: int = 16,
        hidden_dim: int = 256,
        num_anchors: int = 512,
        num_freqs: int = 4,
    ) -> None:
        super().__init__()
        self.num_freqs = num_freqs
        self.encoder = BoneEncoder(latent_dim=latent_dim, k=local_k, num_anchors=num_anchors)
        pos_dim = 3 + 3 * 2 * num_freqs + 1  # xyz + sin/cos freqs + min_bone_dist
        in_dim = pos_dim + latent_dim * 2
        self.fc_in = nn.Linear(in_dim, hidden_dim)
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(hidden_dim),
                    nn.GELU(),
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.GELU(),
                    nn.Linear(hidden_dim, hidden_dim),
                )
                for _ in range(3)
            ]
        )
        self.fc_out = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def _encode_pos(self, xyz: torch.Tensor) -> torch.Tensor:
        feats = [xyz]
        for i in range(self.num_freqs):
            freq = (2.0**i) * torch.pi * xyz
            feats.append(torch.sin(freq))
            feats.append(torch.cos(freq))
        return torch.cat(feats, dim=-1)

    def forward(self, bone_xyz_norm: torch.Tensor, query_xyz: torch.Tensor) -> torch.Tensor:
        anchor_xyz, local_feat, global_feat = self.encoder(bone_xyz_norm)
        b, q, _ = query_xyz.shape

        min_bone_dist, _ = knn_gather(query_xyz, bone_xyz_norm[..., :3], k=1)  # (B, Q, 1)
        knn_d, knn_idx = knn_gather(query_xyz, anchor_xyz, k=8)  # (B, Q, 8)
        weights = 1.0 / (knn_d + 1e-4)
        weights = weights / weights.sum(dim=-1, keepdim=True)  # (B, Q, 8)

        batch_idx = torch.arange(b, device=query_xyz.device)[:, None, None]
        nbr_local = local_feat[batch_idx, knn_idx]  # (B, Q, 8, D)
        interp_local = (nbr_local * weights.unsqueeze(-1)).sum(dim=2)  # (B, Q, D)

        global_exp = global_feat.unsqueeze(1).expand(b, q, -1)
        pos_feat = self._encode_pos(query_xyz)
        x = torch.cat([pos_feat, min_bone_dist, interp_local, global_exp], dim=-1)
        h = self.fc_in(x)
        for blk in self.blocks:
            h = h + blk(h)
        thickness = F.softplus(self.fc_out(h).squeeze(-1))
        return min_bone_dist.squeeze(-1) - thickness  # (B, Q)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

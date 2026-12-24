"""Phase 32 is_exposed predictors: Approach A (geometric heuristic) & Approach B (standalone bone classifier)."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial import cKDTree

from src.model.geometry import compute_bridged_sdf_rms, normalize_by_rms, precompute_bridged_volume_rms


def predict_exposed_geometric_heuristic(
    bone_points: np.ndarray,
    bone_normals: np.ndarray,
    query_points: np.ndarray,
    bridged_grid_res: int = 64,
    sigma_dist: float = 0.020,
) -> np.ndarray:
    """Approach A: Pure geometric / protrusion / cavity-suppression heuristic for is_exposed.

    Combines:
      1. Proximity gate: exp(-(min_bone_dist / sigma_dist)^2)
      2. Cavity suppression via bridged_sdf: suppresses points inside bridged ribcage/pelvis voids
      3. Outward normal alignment: prefers points on the outward side of nearest bone normal
      4. Local bone density: mildly boosts dense fine structures (teeth, claws, beak tips)
    Returns scores in [0, 1] for each query point.
    """
    b_pts = np.asarray(bone_points, dtype=np.float32)
    b_nrm = np.asarray(bone_normals, dtype=np.float32)
    q_pts = np.asarray(query_points, dtype=np.float32)

    bt = cKDTree(b_pts)
    bd, nn = bt.query(q_pts, k=1)

    # 1. Proximity gate
    g_dist = np.exp(-((bd / max(sigma_dist, 1e-4)) ** 2))

    # 2. Bridged-hull protrusion (suppresses interior cavities)
    b_t = torch.from_numpy(b_pts).unsqueeze(0)
    q_t = torch.from_numpy(q_pts).unsqueeze(0)
    cent = b_t.mean(dim=1, keepdim=True)
    rms = torch.sqrt(((b_t - cent) ** 2).sum(dim=-1).mean(dim=1, keepdim=True)).unsqueeze(-1).clamp(min=1e-4)
    b_rms = normalize_by_rms(b_t, cent, rms)
    q_rms = normalize_by_rms(q_t, cent, rms)
    bvol = precompute_bridged_volume_rms(b_rms, grid_res=bridged_grid_res, close_radius=0.33, flood_fill=True)
    bsdf = compute_bridged_sdf_rms(
        b_rms, q_rms, grid_res=bridged_grid_res, close_radius=0.33, flood_fill=True, precomputed=bvol
    ).squeeze(0).squeeze(-1).numpy()
    bd_rms = bd / float(rms.item())
    prot_margin = bsdf - bd_rms
    g_prot = 1.0 / (1.0 + np.exp(-np.clip((prot_margin + 0.02) / 0.04, -20.0, 20.0)))

    # 3. Outward normal alignment
    q_vec = q_pts - b_pts[nn]
    q_norm = np.linalg.norm(q_vec, axis=-1, keepdims=True)
    q_dir = q_vec / np.clip(q_norm, 1e-6, None)
    dot = np.sum(q_dir * b_nrm[nn], axis=-1)
    g_out = np.where(q_norm.squeeze(-1) < 1e-5, 1.0, 0.55 + 0.45 * np.clip(dot, 0.0, 1.0))

    # 4. Local bone point density (inverse normalized kNN radius)
    dists_b, _ = bt.query(b_pts, k=min(24, len(b_pts)))
    knn_r = dists_b[:, -1]
    r_med = max(float(np.median(knn_r)), 1e-4)
    g_dens = 1.0 / (1.0 + 0.25 * (knn_r[nn] / r_med))

    score = g_dist * g_prot * g_out * g_dens
    return np.clip(score, 0.0, 1.0).astype(np.float32)


class StandaloneBoneExposureNet(nn.Module):
    """Approach B: Lightweight standalone bone-point + query-proximity exposure classifier.

    Completely decoupled from SDF regression so SDF gradients cannot hijack exposure predictions.
    Predicts per-bone-point exposure logit from global + local bone geometry + clade/region tokens,
    then modulates by query-to-bone proximity and outward alignment.
    """

    def __init__(self, d_model: int = 128, num_clades: int = 8, num_regions: int = 6) -> None:
        super().__init__()
        self.clade_emb = nn.Embedding(num_clades, d_model)
        self.region_emb = nn.Embedding(num_regions, d_model)
        self.bone_mlp = nn.Sequential(
            nn.Linear(10, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=d_model * 2, dropout=0.1, batch_first=True, norm_first=True
        )
        self.bone_encoder = nn.TransformerEncoder(enc_layer, num_layers=3)
        self.bone_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )
        # Query-level refinement from (min_bone_dist, bridged_sdf, outward_dot, bone_prob_nn)
        self.query_head = nn.Sequential(
            nn.Linear(5, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )

    @staticmethod
    def compute_bone_features(bone_xyz: torch.Tensor, bone_nrm: torch.Tensor) -> torch.Tensor:
        """Compute (B, N, 10) rotation/translation-aware local+global bone features."""
        cent = bone_xyz.mean(dim=1, keepdim=True)
        rms = torch.sqrt(((bone_xyz - cent) ** 2).sum(dim=-1).mean(dim=1, keepdim=True)).unsqueeze(-1).clamp(min=1e-4)
        b_rms = (bone_xyz - cent) / rms
        rad = torch.linalg.norm(b_rms, dim=-1, keepdim=True)
        rad_dir = b_rms / rad.clamp(min=1e-5)
        rad_dot = (bone_nrm * rad_dir).sum(dim=-1, keepdim=True)
        # 10 features: b_rms(3), b_nrm(3), rad(1), rad_dot(1), b_rms_z(1), abs_x(1)
        return torch.cat([b_rms, bone_nrm, rad, rad_dot, b_rms[..., 2:3], b_rms[..., 0:1].abs()], dim=-1)

    def forward_bone(
        self,
        bone_xyz: torch.Tensor,
        bone_nrm: torch.Tensor,
        clade_ids: torch.Tensor | None = None,
        region_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, n_pts, _ = bone_xyz.shape
        if clade_ids is None:
            clade_ids = torch.zeros(bsz, dtype=torch.long, device=bone_xyz.device)
        if region_ids is None:
            region_ids = torch.zeros(bsz, dtype=torch.long, device=bone_xyz.device)

        feats = self.compute_bone_features(bone_xyz, bone_nrm)
        h = self.bone_mlp(feats)
        cond = (self.clade_emb(clade_ids) + self.region_emb(region_ids)).unsqueeze(1)
        h = h + cond
        # Subsample 512 anchor tokens for global context if N is large
        if n_pts > 512:
            step = max(1, n_pts // 512)
            anchors = h[:, ::step, :][:, :512, :]
        else:
            anchors = h
        ctx = self.bone_encoder(anchors).mean(dim=1, keepdim=True).expand(-1, n_pts, -1)
        return self.bone_head(torch.cat([h, ctx], dim=-1)).squeeze(-1)

    def forward_queries(
        self,
        bone_xyz: torch.Tensor,
        bone_nrm: torch.Tensor,
        query_xyz: torch.Tensor,
        clade_ids: torch.Tensor | None = None,
        region_ids: torch.Tensor | None = None,
        bridged_sdf: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bone_logits = self.forward_bone(bone_xyz, bone_nrm, clade_ids=clade_ids, region_ids=region_ids)
        bone_probs = torch.sigmoid(bone_logits)

        dists = torch.cdist(query_xyz, bone_xyz, p=2)
        min_bd, nn_idx = dists.min(dim=-1)
        b_idx = torch.arange(query_xyz.shape[0], device=query_xyz.device)[:, None]
        nn_b_xyz = bone_xyz[b_idx, nn_idx]
        nn_b_nrm = bone_nrm[b_idx, nn_idx]
        nn_b_prob = bone_probs[b_idx, nn_idx]

        q_vec = query_xyz - nn_b_xyz
        q_dir = q_vec / torch.linalg.norm(q_vec, dim=-1, keepdim=True).clamp(min=1e-5)
        out_dot = (q_dir * nn_b_nrm).sum(dim=-1)

        if bridged_sdf is None:
            bsdf = min_bd
        else:
            bsdf = bridged_sdf.squeeze(-1)

        q_feats = torch.stack(
            [
                min_bd,
                (min_bd / 0.025).clamp(max=10.0),
                bsdf - min_bd,
                out_dot,
                nn_b_prob,
            ],
            dim=-1,
        )
        q_logits = self.query_head(q_feats).squeeze(-1)
        return q_logits, bone_logits

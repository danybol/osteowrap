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
    """Approach B (v2, OST-087): Rotation-invariant standalone bone-surface exposure classifier.

    Completely decoupled from SDF regression and free of `min_bd` shortcuts in `query_head`:
    1. `forward_bone` scores each bone point from rotation-invariant local kNN geometry
       (thinness, normal variance, local convexity), bridged-hull protrusion, and clade/region context.
    2. `forward_queries` refines the nearest bone point's logit using ONLY unit-consistent
       bridged-hull protrusion (`bsdf_rms - min_bd_rms`) and outward normal alignment (`out_dot`),
       then applies a smooth proximity envelope `exp(-(min_bd / prox_sigma)^2)`.
    """

    def __init__(self, d_model: int = 128, num_clades: int = 8, num_regions: int = 6, prox_sigma: float = 0.035) -> None:
        super().__init__()
        self.prox_sigma = prox_sigma
        self.clade_emb = nn.Embedding(num_clades, d_model)
        self.region_emb = nn.Embedding(num_regions, d_model)
        self.bone_mlp = nn.Sequential(
            nn.Linear(8, d_model),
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
        # Query-level refinement WITHOUT min_bd shortcut: [nn_b_logit, prot_margin_rms, out_dot]
        self.query_head = nn.Sequential(
            nn.Linear(3, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )

    @staticmethod
    @torch.no_grad()
    def compute_bone_features(
        bone_xyz: torch.Tensor,
        bone_nrm: torch.Tensor,
        bridged_vol: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute (B, N, 8) rotation/translation-invariant local + hull-protrusion bone features."""
        cent = bone_xyz.mean(dim=1, keepdim=True)
        rms = torch.sqrt(((bone_xyz - cent) ** 2).sum(dim=-1).mean(dim=1, keepdim=True)).unsqueeze(-1).clamp(min=1e-4)
        b_rms = (bone_xyz - cent) / rms
        rad = torch.linalg.norm(b_rms, dim=-1, keepdim=True)
        rad_dir = b_rms / rad.clamp(min=1e-5)
        rad_dot = (bone_nrm * rad_dir).sum(dim=-1, keepdim=True)

        if bridged_vol is None:
            bridged_vol = precompute_bridged_volume_rms(b_rms, grid_res=64, close_radius=0.33, flood_fill=True)
        bsdf_bone = compute_bridged_sdf_rms(
            b_rms, b_rms, grid_res=64, close_radius=0.33, flood_fill=True, precomputed=bridged_vol
        )

        # Fast GPU kNN local geometry (thinness, curvature/normal-var, convexity)
        n_pts = b_rms.shape[1]
        k = min(25, n_pts)
        # Subsample reference pool if N > 4096 to keep memory < 300MB
        if n_pts > 4096:
            step = max(1, n_pts // 4096)
            ref_xyz = b_rms[:, ::step, :][:, :4096, :]
            ref_nrm = bone_nrm[:, ::step, :][:, :4096, :]
        else:
            ref_xyz = b_rms
            ref_nrm = bone_nrm

        d_mat = torch.cdist(b_rms, ref_xyz, p=2)
        knn_d, knn_idx = torch.topk(d_mat, k=k, dim=-1, largest=False)
        k8 = min(8, k - 1)
        r8 = knn_d[:, :, k8 : k8 + 1]
        r24 = knn_d[:, :, -1:]
        r24_med = r24.median(dim=1, keepdim=True).values.clamp(min=1e-4)
        knn_r8_rel = (r8 / r24_med).clamp(max=5.0)
        knn_r24_rel = (r24 / r24_med).clamp(max=5.0)

        b_idx = torch.arange(b_rms.shape[0], device=b_rms.device)[:, None, None]
        nbr_xyz = ref_xyz[b_idx, knn_idx]  # (B, N, k, 3)
        nbr_nrm = ref_nrm[b_idx, knn_idx]  # (B, N, k, 3)
        mean_nrm = nbr_nrm.mean(dim=2)
        nrm_var = (1.0 - torch.linalg.norm(mean_nrm, dim=-1, keepdim=True)).clamp(0.0, 1.0)
        disp = nbr_xyz - b_rms.unsqueeze(2)
        conv = -((disp * bone_nrm.unsqueeze(2)).sum(dim=-1).mean(dim=-1, keepdim=True)) / r24.clamp(min=1e-4)
        conv = conv.clamp(-2.0, 2.0)
        hull_prot = (bsdf_bone > -0.02).float()

        return torch.cat(
            [rad, rad_dot, bsdf_bone, knn_r8_rel, knn_r24_rel, nrm_var, conv, hull_prot],
            dim=-1,
        )

    def forward_bone(
        self,
        bone_xyz: torch.Tensor,
        bone_nrm: torch.Tensor,
        clade_ids: torch.Tensor | None = None,
        region_ids: torch.Tensor | None = None,
        bridged_vol: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, n_pts, _ = bone_xyz.shape
        if clade_ids is None:
            clade_ids = torch.zeros(bsz, dtype=torch.long, device=bone_xyz.device)
        if region_ids is None:
            region_ids = torch.zeros(bsz, dtype=torch.long, device=bone_xyz.device)

        feats = self.compute_bone_features(bone_xyz, bone_nrm, bridged_vol=bridged_vol)
        h = self.bone_mlp(feats)
        cond = (self.clade_emb(clade_ids) + self.region_emb(region_ids)).unsqueeze(1)
        h = h + cond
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
        bridged_vol: torch.Tensor | None = None,
        bone_logits: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if bone_logits is None:
            bone_logits = self.forward_bone(
                bone_xyz, bone_nrm, clade_ids=clade_ids, region_ids=region_ids, bridged_vol=bridged_vol
            )

        cent = bone_xyz.mean(dim=1, keepdim=True)
        rms = torch.sqrt(((bone_xyz - cent) ** 2).sum(dim=-1).mean(dim=1, keepdim=True)).clamp(min=1e-4)

        dists = torch.cdist(query_xyz, bone_xyz, p=2)
        min_bd, nn_idx = dists.min(dim=-1)
        b_idx = torch.arange(query_xyz.shape[0], device=query_xyz.device)[:, None]
        nn_b_xyz = bone_xyz[b_idx, nn_idx]
        nn_b_nrm = bone_nrm[b_idx, nn_idx]
        nn_b_logit = bone_logits[b_idx, nn_idx]

        q_vec = query_xyz - nn_b_xyz
        q_dir = q_vec / torch.linalg.norm(q_vec, dim=-1, keepdim=True).clamp(min=1e-5)
        out_dot = (q_dir * nn_b_nrm).sum(dim=-1)

        min_bd_rms = min_bd / rms
        if bridged_sdf is None:
            prot_margin = torch.zeros_like(min_bd_rms)
        else:
            prot_margin = bridged_sdf.squeeze(-1) - min_bd_rms

        q_feats = torch.stack([nn_b_logit, prot_margin, out_dot], dim=-1)
        q_logits = nn_b_logit + 0.5 * self.query_head(q_feats).squeeze(-1)
        return q_logits, bone_logits

    def predict_probs(
        self,
        bone_xyz: torch.Tensor,
        bone_nrm: torch.Tensor,
        query_xyz: torch.Tensor,
        clade_ids: torch.Tensor | None = None,
        region_ids: torch.Tensor | None = None,
        bridged_sdf: torch.Tensor | None = None,
        bridged_vol: torch.Tensor | None = None,
        bone_logits: torch.Tensor | None = None,
        core_suppress: bool = True,
    ) -> torch.Tensor:
        """Predict calibrated exposure probabilities with fixed Gaussian proximity envelope and core suppression."""
        q_logits, _ = self.forward_queries(
            bone_xyz,
            bone_nrm,
            query_xyz,
            clade_ids=clade_ids,
            region_ids=region_ids,
            bridged_sdf=bridged_sdf,
            bridged_vol=bridged_vol,
            bone_logits=bone_logits,
        )
        min_bd = torch.cdist(query_xyz, bone_xyz, p=2).min(dim=-1).values
        prox = torch.exp(-((min_bd / max(self.prox_sigma, 1e-4)) ** 2))
        probs = torch.sigmoid(q_logits) * prox
        if core_suppress:
            cent = bone_xyz.mean(dim=1, keepdim=True)
            rms = torch.sqrt(((bone_xyz - cent) ** 2).sum(dim=-1).mean(dim=1, keepdim=True)).clamp(min=1e-4)
            q_rad_rms = torch.linalg.norm((query_xyz - cent) / rms.unsqueeze(-1), dim=-1)
            gate = torch.sigmoid((q_rad_rms - 0.95) / 0.12)
            probs = (probs * gate * 1.4).clamp(0.0, 1.0)
        return probs

"""Loss functions and geometric evaluation metrics for osteowrap."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def clamped_sdf_loss(
    pred_sdf: torch.Tensor,
    target_sdf: torch.Tensor,
    clamp_val: float = 0.2,
) -> torch.Tensor:
    """Smooth L1 loss against clamped target SDF values (avoids zero-grad dead zones on pred_sdf)."""
    tgt_c = torch.clamp(target_sdf, -clamp_val, clamp_val)
    return F.smooth_l1_loss(pred_sdf, tgt_c, beta=0.05)


def occupancy_bce_loss(
    pred_logits: torch.Tensor,
    target_occ: torch.Tensor,
) -> torch.Tensor:
    return F.binary_cross_entropy_with_logits(pred_logits, target_occ)


def chamfer_distance(pts_a: torch.Tensor, pts_b: torch.Tensor) -> torch.Tensor:
    """Symmetric Chamfer L2 distance between (B, N, 3) and (B, M, 3) point clouds."""
    dists = torch.cdist(pts_a, pts_b, p=2)  # (B, N, M)
    d_ab = dists.min(dim=2).values.mean(dim=1)
    d_ba = dists.min(dim=1).values.mean(dim=1)
    return (d_ab + d_ba).mean()

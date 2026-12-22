"""Loss functions and geometric evaluation metrics for osteowrap."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def clamped_sdf_loss(
    pred_sdf: torch.Tensor,
    target_sdf: torch.Tensor,
    clamp_val: float = 0.2,
    under_weight: float = 2.0,
) -> torch.Tensor:
    """Surface-weighted asymmetric Smooth L1 loss (penalizes under-prediction inside GT flesh)."""
    per_pt = F.smooth_l1_loss(pred_sdf, target_sdf, beta=0.05, reduction="none")
    weights = torch.where(target_sdf.abs() <= clamp_val, 1.0, 0.2)
    if under_weight != 1.0:
        under_mask = (target_sdf < 0.0) & (pred_sdf > target_sdf)
        weights = torch.where(under_mask, weights * under_weight, weights)
    return (per_pt * weights).mean()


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

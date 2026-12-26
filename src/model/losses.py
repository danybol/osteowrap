"""Loss functions and geometric evaluation metrics for osteowrap."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def clamped_sdf_loss(
    pred_sdf: torch.Tensor,
    target_sdf: torch.Tensor,
    clamp_val: float = 0.2,
    under_weight: float = 1.0,
    loss_mask: torch.Tensor | None = None,
    point_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Surface-weighted Smooth L1 loss with optional asymmetric penalty and crop-boundary masking."""
    per_pt = F.smooth_l1_loss(pred_sdf, target_sdf, beta=0.05, reduction="none")
    weights = torch.where(target_sdf.abs() <= clamp_val, 1.0, 0.2)
    if under_weight != 1.0:
        under_mask = (target_sdf < 0.0) & (pred_sdf > target_sdf)
        weights = torch.where(under_mask, weights * under_weight, weights)
    if point_weights is not None:
        weights = weights * point_weights.to(per_pt.dtype)
    if loss_mask is not None:
        m = loss_mask.to(per_pt.dtype)
        return (per_pt * weights * m).sum() / m.sum().clamp(min=1.0)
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


def eikonal_loss(
    pred_sdf: torch.Tensor,
    query_pts: torch.Tensor,
    loss_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Eikonal regularization: E[(||∇_x f(x)||_2 - 1)^2] with optional crop-boundary masking."""
    grads = torch.autograd.grad(
        outputs=pred_sdf.sum(),
        inputs=query_pts,
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]
    grad_norm = torch.sqrt((grads**2).sum(dim=-1) + 1e-8)
    sq_err = (grad_norm - 1.0) ** 2
    if loss_mask is not None:
        m = loss_mask.to(sq_err.dtype)
        return (sq_err * m).sum() / m.sum().clamp(min=1.0)
    return sq_err.mean()


def kl_divergence_gaussians(
    post_mu: torch.Tensor,
    post_logvar: torch.Tensor,
    prior_mu: torch.Tensor,
    prior_logvar: torch.Tensor,
    free_bits: float = 0.05,
) -> torch.Tensor:
    """KL(q(z|x,y) || p(z|x)) with per-dimension free-bits floor to prevent posterior collapse."""
    post_lv = post_logvar.clamp(-8.0, 4.0)
    prior_lv = prior_logvar.clamp(-8.0, 4.0)
    kl_per_dim = 0.5 * (
        prior_lv - post_lv + (torch.exp(post_lv) + (post_mu - prior_mu) ** 2) / torch.exp(prior_lv) - 1.0
    )
    return torch.clamp(kl_per_dim, min=free_bits).sum(dim=-1).mean()


def alpha_void_prior_loss(
    alpha: torch.Tensor,
    min_bone_dist: torch.Tensor,
    bridged_sdf: torch.Tensor,
    is_exposed: torch.Tensor | None = None,
    loss_mask: torch.Tensor | None = None,
    dist_thresh: float = 0.18,
) -> torch.Tensor:
    """OST-054: Soft prior encouraging alpha(q) -> 1.0 (bridged_sdf) in deep interior voids."""
    void_w = torch.sigmoid((min_bone_dist.detach() - dist_thresh) / 0.05) * (bridged_sdf.detach() < 0.0).float()
    if is_exposed is not None:
        void_w = void_w * (1.0 - is_exposed.detach()).clamp(0.0, 1.0)
    if loss_mask is not None:
        void_w = void_w * loss_mask.to(void_w.dtype)
    denom = void_w.sum()
    if denom <= 1e-6:
        return alpha.sum() * 0.0
    return (((1.0 - alpha) ** 2) * void_w).sum() / denom


def focal_bce_with_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    pos_weight: float = 35.0,
    gamma: float = 2.0,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """OST-061: Focal BCE with positive-class weighting for imbalanced protrusion exposure."""
    pw = torch.tensor([pos_weight], device=logits.device, dtype=logits.dtype)
    bce = F.binary_cross_entropy_with_logits(logits, targets, pos_weight=pw, reduction="none")
    if gamma > 0.0:
        p = torch.sigmoid(logits)
        pt = torch.where(targets > 0.5, p, 1.0 - p)
        bce = bce * ((1.0 - pt).clamp(min=1e-4) ** gamma)
    if mask is not None:
        m = mask.to(bce.dtype)
        return (bce * m).sum() / m.sum().clamp(min=1.0)
    return bce.mean()


def soft_dice_loss_with_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor | None = None,
    eps: float = 1e-4,
) -> torch.Tensor:
    """Soft Dice loss on binary logits to directly optimize F1/PR-AUC under class imbalance."""
    probs = torch.sigmoid(logits)
    t = targets.to(probs.dtype)
    if mask is not None:
        m = mask.to(probs.dtype)
        probs = probs * m
        t = t * m
    inter = (probs * t).sum(dim=-1)
    denom = probs.sum(dim=-1) + t.sum(dim=-1)
    dice = (2.0 * inter + eps) / (denom + eps)
    return (1.0 - dice).mean()


def exposure_ranking_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    hard_neg_mask: torch.Tensor | None = None,
    margin: float = 1.5,
) -> torch.Tensor:
    """Pairwise margin ranking loss pushing positive exposed logits above hard negative logits."""
    losses = []
    for b in range(logits.shape[0]):
        pos = logits[b][targets[b] > 0.5]
        neg_m = targets[b] <= 0.5
        if hard_neg_mask is not None:
            neg_m = neg_m & hard_neg_mask[b]
        neg = logits[b][neg_m]
        if len(pos) == 0 or len(neg) == 0:
            continue
        if len(pos) > 256:
            pos = pos[torch.randperm(len(pos), device=logits.device)[:256]]
        if len(neg) > 512:
            neg = neg[torch.randperm(len(neg), device=logits.device)[:512]]
        p_sub = pos.unsqueeze(1)
        n_sub = neg.unsqueeze(0)
        losses.append(F.relu(margin - (p_sub - n_sub)).mean())
    if not losses:
        return logits.sum() * 0.0
    return torch.stack(losses).mean()




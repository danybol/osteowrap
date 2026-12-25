"""Unit tests for OST-099 torso-only part-aware cavity proxy."""

from __future__ import annotations

import numpy as np
import torch

from src.model.geometry import compute_bridged_sdf_rms, compute_torso_core_mask, precompute_bridged_volume_rms
from src.model.hybrid_sdf import HybridHullEikonalSDF


def _make_synthetic_quadruped() -> torch.Tensor:
    rng = np.random.default_rng(123)
    # Hollow spherical ribcage centered at (0, 0, 0.35), r=0.40
    rib = rng.normal(size=(900, 3)).astype(np.float32)
    rib /= np.linalg.norm(rib, axis=-1, keepdims=True)
    rib = rib * 0.40 + np.array([0.0, 0.0, 0.35], dtype=np.float32)

    # Anterior jaw/snout at x in [-1.1, -0.5], thin
    jaw = np.column_stack([
        rng.uniform(-1.1, -0.55, 160),
        rng.uniform(-0.08, 0.08, 160),
        rng.uniform(0.15, 0.35, 160),
    ]).astype(np.float32)

    # Posterior thin tail at x in [0.55, 1.3]
    tail = np.column_stack([
        rng.uniform(0.55, 1.3, 160),
        rng.uniform(-0.05, 0.05, 160),
        rng.uniform(0.25, 0.38, 160),
    ]).astype(np.float32)

    # Four separated legs at z in [-0.7, -0.05]
    legs = []
    for lx, ly in [(-0.25, -0.22), (-0.25, 0.22), (0.25, -0.22), (0.25, 0.22)]:
        leg = np.column_stack([
            rng.normal(lx, 0.03, 150),
            rng.normal(ly, 0.03, 150),
            rng.uniform(-0.70, -0.05, 150),
        ]).astype(np.float32)
        legs.append(leg)

    pts = np.vstack([rib, jaw, tail] + legs)
    return torch.from_numpy(pts).unsqueeze(0)


def test_ost099_torso_core_mask_and_zero_webbing() -> None:
    bone_rms = _make_synthetic_quadruped()
    mask = compute_torso_core_mask(bone_rms)
    assert mask.shape == (1, bone_rms.shape[1])

    # Ribcage (first 900 pts) should be mostly selected; jaw (900:1060), tail (1060:1220), legs (1220:) mostly excluded
    rib_frac = float(mask[0, :900].float().mean())
    jaw_frac = float(mask[0, 900:1060].float().mean())
    tail_frac = float(mask[0, 1060:1220].float().mean())
    leg_frac = float(mask[0, 1220:].float().mean())
    assert rib_frac > 0.60, f"rib_frac too low: {rib_frac}"
    assert jaw_frac < 0.25, f"jaw_frac too high: {jaw_frac}"
    assert tail_frac < 0.15, f"tail_frac too high: {tail_frac}"
    assert leg_frac < 0.30, f"leg_frac too high: {leg_frac}"

    # full_body (1) must be non-empty; head_neck (2) and forelimb (4) partial scans must have empty torso mask
    from src.data.traits import REGION_TO_ID
    mask_full = compute_torso_core_mask(bone_rms, region_ids=torch.tensor([REGION_TO_ID["full_body"]]))
    mask_head = compute_torso_core_mask(bone_rms, region_ids=torch.tensor([REGION_TO_ID["head_neck"]]))
    mask_limb = compute_torso_core_mask(bone_rms, region_ids=torch.tensor([REGION_TO_ID["forelimb"]]))
    assert int(mask_full.sum()) > 100
    assert int(mask_head.sum()) == 0
    assert int(mask_limb.sum()) == 0

    # Check bridged_sdf: ribcage center must be bridged (< -0.05), inter-leg & jaw-to-foot gaps must be > +0.10
    queries = torch.tensor(
        [
            [
                [0.0, 0.0, 0.35],    # ribcage center -> bridged (< -0.05)
                [0.0, 0.0, -0.45],   # inter-leg air gap -> NOT bridged (> +0.10)
                [-0.65, 0.0, -0.15], # jaw-to-forelimb air gap -> NOT bridged (> +0.10)
            ]
        ],
        dtype=torch.float32,
    )
    pre = precompute_bridged_volume_rms(bone_rms, grid_res=80, close_radius=0.33, flood_fill=True, torso_only=True)
    sdf = compute_bridged_sdf_rms(bone_rms, queries, precomputed=pre, torso_only=True)
    assert float(sdf[0, 0, 0]) < -0.05, f"Ribcage center not bridged: {float(sdf[0, 0, 0])}"
    assert float(sdf[0, 1, 0]) > 0.10, f"Inter-leg air gap webbed: {float(sdf[0, 1, 0])}"
    assert float(sdf[0, 2, 0]) > 0.10, f"Jaw-to-forelimb air gap webbed: {float(sdf[0, 2, 0])}"


def test_ost099_hybrid_sdf_torso_only_forward_and_alpha_gate() -> None:
    bone_pts = _make_synthetic_quadruped()
    bone_nrm = torch.zeros_like(bone_pts)
    bone_nrm[..., 2] = 1.0
    bone_in = torch.cat([bone_pts, bone_nrm], dim=-1)

    model = HybridHullEikonalSDF(
        d_model=64,
        nhead=4,
        num_encoder_layers=1,
        num_decoder_layers=1,
        dim_feedforward=128,
        num_tokens=64,
        num_freqs=4,
        min_thickness=0.002,
        gate_thickness_by_alpha=True,
        torso_only_bridged=True,
    )
    model.eval()
    ctx = model.encode_context(bone_in, sample_z=False)

    # Query at inter-leg gap (far from torso) vs ribcage center
    q = torch.tensor([[[0.0, 0.0, 0.35], [0.0, 0.0, -0.55]]], dtype=torch.float32)
    sdf, aux = model.decode_queries(ctx, q, return_aux=True)
    assert torch.isfinite(sdf).all()
    # Alpha at distal inter-leg gap must be strongly suppressed (< 0.05)
    assert float(aux["alpha"][0, 1]) < 0.05


def test_ost099_vertical_bird_torso_mask() -> None:
    """Verify 3D-PCA torso mask works when specimen is scanned upright (head-to-tail along Z)."""
    rng = np.random.default_rng(77)
    # Upright hollow ribcage centered at (0, 0, 0.1), r=0.35
    rib = rng.normal(size=(800, 3)).astype(np.float32)
    rib /= np.linalg.norm(rib, axis=-1, keepdims=True)
    rib = rib * 0.35 + np.array([0.0, 0.0, 0.10], dtype=np.float32)
    # Neck + beak at top Z in [0.6, 1.3]
    head = np.column_stack([rng.normal(0.0, 0.04, 150), rng.normal(0.0, 0.04, 150), rng.uniform(0.6, 1.3, 150)]).astype(np.float32)
    # Feet/tail at bottom Z in [-1.1, -0.5]
    feet = np.column_stack([rng.normal(0.0, 0.04, 150), rng.normal(0.0, 0.04, 150), rng.uniform(-1.1, -0.5, 150)]).astype(np.float32)

    pts = torch.from_numpy(np.vstack([rib, head, feet])).unsqueeze(0)
    mask = compute_torso_core_mask(pts)
    assert float(mask[0, :800].float().mean()) > 0.70
    assert float(mask[0, 800:950].float().mean()) < 0.25
    assert float(mask[0, 950:].float().mean()) < 0.25

    pre = precompute_bridged_volume_rms(pts, grid_res=80, close_radius=0.33, flood_fill=True, torso_only=True)
    q = torch.tensor([[[0.0, 0.0, 0.10]]], dtype=torch.float32)
    sdf = compute_bridged_sdf_rms(pts, q, precomputed=pre, torso_only=True)
    assert float(sdf[0, 0, 0]) < -0.05


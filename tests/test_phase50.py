"""Unit tests for Phase 50 synthetic quadruped ingestion, augmentation, and DirectMacroSDFNet (OST-155, OST-156)."""

from __future__ import annotations

import numpy as np
import torch
import trimesh

from src.data.build_dataset import DEFAULT_SPECIES_HOLDOUT
from src.data.ingest_synthetic import (
    SYNTHETIC_CATALOG,
    augment_synthetic_pair,
    enforce_bone_containment,
    ensure_watertight_skin,
)
from src.model.direct_sdf import DirectMacroSDFNet, voxelize_skeleton_grid


def test_ost155_watertight_containment_and_augmentation():
    # Synthetic quadruped proxy: elongated bone capsule inside larger torso-like skin ellipsoid
    bone = trimesh.creation.capsule(height=1.2, radius=0.08)
    skin = trimesh.creation.icosphere(subdivisions=3, radius=0.35)
    skin.vertices[:, 2] *= 2.4  # elongate along z to match capsule

    s_wt = ensure_watertight_skin(skin, grid_res=64)
    assert s_wt.is_watertight

    s_cont = enforce_bone_containment(bone, s_wt, margin=0.02, grid_res=64)
    assert s_cont.is_watertight

    b_pts, _ = trimesh.sample.sample_surface(bone, 500)
    inside = s_cont.contains(b_pts)
    assert float(inside.mean()) >= 0.98

    rng = np.random.default_rng(123)
    b_aug, s_aug = augment_synthetic_pair(bone, s_cont, rng, body_condition=0.25, pose_bend=0.05)
    assert s_aug.is_watertight
    b_aug_pts, _ = trimesh.sample.sample_surface(b_aug, 500)
    assert float(s_aug.contains(b_aug_pts).mean()) >= 0.95


def test_ost155_synthetic_isolated_from_real_val_holdout():
    for item in SYNTHETIC_CATALOG:
        assert item["id"].startswith("syn_")
        sp = item["species"].lower()
        assert not any(h in sp for h in DEFAULT_SPECIES_HOLDOUT)


def test_ost156_direct_macro_sdf_forward_and_eikonal_grad():
    torch.manual_seed(0)
    model = DirectMacroSDFNet(grid_res=24, base_ch=16, d_model=48, nhead=4, num_bottleneck_layers=1)
    bone_pts = torch.randn(2, 256, 3) * 0.4
    query_pts = (torch.randn(2, 64, 3) * 0.5).requires_grad_(True)
    is_syn = torch.tensor([0, 1], dtype=torch.long)

    grid = voxelize_skeleton_grid(bone_pts, grid_res=24, bound=1.25)
    assert grid.shape == (2, 2, 24, 24, 24)

    out = model(bone_pts, query_pts, is_synthetic=is_syn)
    assert out["sdf"].shape == (2, 64)
    assert out["macro_sdf"].shape == (2, 64)
    assert out["exposed_logits"].shape == (2, 64)

    grad = torch.autograd.grad(
        out["sdf"].sum(),
        query_pts,
        create_graph=True,
    )[0]
    assert grad.shape == (2, 64, 3)
    assert torch.isfinite(grad).all()
    assert float(grad.abs().sum()) > 0.0

"""Unit tests for Phase 38 (OST-102..105): Stratified token sampling, PE annealing & local kNN bypass."""

from __future__ import annotations

import torch

from src.model.cvae_sdf import MultiScaleLocalBoneEncoder, sample_stratified_bone_anchors
from src.model.hybrid_sdf import HybridHullEikonalSDF


def test_ost102_stratified_sampling_covers_sparse_distal_roi() -> None:
    torch.manual_seed(0)
    # Dense torso cluster (4000 pts) + sparse high-curvature distal tip (100 pts)
    torso_xyz = torch.randn(1, 4000, 3) * 0.25
    torso_nrm = torch.zeros_like(torso_xyz)
    torso_nrm[..., 2] = 1.0  # flat normal

    # Distal thin structure at x in [1.2, 1.8] with varying normals
    t = torch.linspace(0.0, 1.0, 100).view(1, 100, 1)
    distal_xyz = torch.cat([1.2 + 0.6 * t, 0.05 * torch.sin(10 * t), 0.05 * torch.cos(10 * t)], dim=-1)
    distal_nrm = torch.cat([torch.zeros_like(t), torch.sin(20 * t), torch.cos(20 * t)], dim=-1)

    xyz = torch.cat([torso_xyz, distal_xyz], dim=1)
    nrm = torch.cat([torso_nrm, distal_nrm], dim=1)

    idx = sample_stratified_bone_anchors(xyz, nrm, num_anchors=512)
    assert idx.shape == (1, 512)
    assert len(torch.unique(idx)) == 512  # no duplicates

    distal_selected = int((idx >= 4000).sum().item())
    # Uniform linspace would pick ~12 distal points; stratified FPS+curv should pick many more (>= 40)
    assert distal_selected >= 40, f"Expected >=40 distal tokens, got {distal_selected}"


def test_ost102_encoder_stratified_forward() -> None:
    enc = MultiScaleLocalBoneEncoder(d_model=64, num_anchors=128, anchor_sampling="stratified")
    bone = torch.randn(2, 512, 6)
    bone[..., 3:] = torch.nn.functional.normalize(bone[..., 3:], dim=-1)
    anchor_xyz, frames, tokens = enc(bone)
    assert anchor_xyz.shape == (2, 128, 3)
    assert frames.shape == (2, 128, 3, 3)
    assert tokens.shape == (2, 128, 64)


def test_ost102_hybrid_sdf_stratified_forward() -> None:
    model = HybridHullEikonalSDF(
        d_model=64,
        nhead=4,
        num_encoder_layers=1,
        num_decoder_layers=1,
        dim_feedforward=128,
        num_tokens=128,
        num_freqs=6,
        anchor_sampling="stratified",
        torso_only_bridged=True,
        gate_thickness_by_alpha=True,
    )
    bone = torch.randn(1, 512, 6)
    bone[..., 3:] = torch.nn.functional.normalize(bone[..., 3:], dim=-1)
    ctx = model.encode_context(bone, sample_z=False)
    q = torch.randn(1, 64, 3)
    sdf = model.decode_queries(ctx, q)
    assert sdf.shape == (1, 64)
    assert torch.isfinite(sdf).all()


def test_ost103_pe_anneal_zeros_high_freqs_early() -> None:
    model = HybridHullEikonalSDF(d_model=64, nhead=4, num_encoder_layers=1, num_decoder_layers=1, num_freqs=6)
    xyz = torch.randn(1, 16, 3)
    model.set_pe_progress(0.0)
    pe_early = model._encode_pos(xyz)
    # Freqs 4 and 5 (last 2*6 = 12 dims) should be zeroed at progress=0.0
    assert torch.allclose(pe_early[..., -12:], torch.zeros_like(pe_early[..., -12:]))
    model.set_pe_progress(1.0)
    pe_late = model._encode_pos(xyz)
    assert pe_late[..., -12:].abs().max().item() > 0.1


def test_ost104_local_knn_bypass_forward_and_grad() -> None:
    model = HybridHullEikonalSDF(
        d_model=64,
        nhead=4,
        num_encoder_layers=1,
        num_decoder_layers=1,
        dim_feedforward=128,
        num_tokens=128,
        num_freqs=6,
        anchor_sampling="stratified",
        torso_only_bridged=True,
        gate_thickness_by_alpha=True,
        use_local_knn_bypass=True,
        local_knn_k=24,
    )
    bone = torch.randn(1, 512, 6)
    bone[..., 3:] = torch.nn.functional.normalize(bone[..., 3:], dim=-1)
    ctx = model.encode_context(bone, sample_z=False)
    q = torch.randn(1, 64, 3, requires_grad=True)
    sdf = model.decode_queries(ctx, q)
    assert sdf.shape == (1, 64)
    sdf.sum().backward()
    assert q.grad is not None and torch.isfinite(q.grad).all()


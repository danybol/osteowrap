"""Phase 46 unit tests: inference-time hard d_bone exclusion and SDF >= 0 enforcement."""

from __future__ import annotations

import torch

from src.model.hybrid_sdf import HybridHullEikonalSDF


def test_ost138_hard_d_bone_exclusion_and_sdf_nonneg() -> None:
    torch.manual_seed(0)
    model = HybridHullEikonalSDF(
        d_model=32,
        nhead=4,
        num_encoder_layers=1,
        num_decoder_layers=1,
        dim_feedforward=64,
        num_tokens=32,
        num_freqs=2,
        query_mode="two_stage_knn",
        local_knn_k=8,
        zero_alpha=True,
        smin_fallback=False,
        use_semantic_exposure=False,
    )
    model.eval()

    # Create a synthetic bone cloud: endoskeleton cluster at x <= 0, exposed tusk at x >= 0.4
    n_endo = 96
    n_exp = 32
    endo_pts = torch.rand(1, n_endo, 3) * 0.2 - torch.tensor([0.2, 0.1, 0.1])
    exp_pts = torch.rand(1, n_exp, 3) * 0.05 + torch.tensor([0.45, 0.0, 0.0])
    b_xyz = torch.cat([endo_pts, exp_pts], dim=1)
    b_nrm = torch.zeros_like(b_xyz)
    b_nrm[..., 2] = 1.0
    bone_in = torch.cat([b_xyz, b_nrm], dim=-1)

    b_p_exp = torch.cat([torch.zeros(1, n_endo), torch.full((1, n_exp), 0.72)], dim=1)
    ctx = model.encode_context(bone_in, sample_z=False, bone_p_exposed=b_p_exp)

    # Query points right on the exposed tusk vs inside the endoskeleton
    q_tusk = exp_pts[:, :8, :].clone()
    q_endo = endo_pts[:, :8, :].clone()
    q_all = torch.cat([q_tusk, q_endo], dim=1)

    with torch.no_grad():
        sdf_no_excl = model.decode_queries(ctx, q_all, hard_exclude_tau=None)
        sdf_excl_65 = model.decode_queries(ctx, q_all, hard_exclude_tau=0.65)
        sdf_excl_80 = model.decode_queries(ctx, q_all, hard_exclude_tau=0.80)

    # Without exclusion, tusk surface has negative SDF (wrapped in flesh)
    assert (sdf_no_excl[:, :8] < 0.0).all()
    # With tau=0.65 (< 0.72), tusk points are excluded from d_bone and clamped >= 0
    assert (sdf_excl_65[:, :8] >= 0.0).all()
    # Endoskeleton interior remains negative
    assert (sdf_excl_65[:, 8:] < 0.0).all()
    # With tau=0.80 (> 0.72), tusk is NOT excluded
    assert (sdf_excl_80[:, :8] < 0.0).all()


def test_ost138_all_exposed_guard() -> None:
    torch.manual_seed(1)
    model = HybridHullEikonalSDF(
        d_model=32,
        nhead=4,
        num_encoder_layers=1,
        num_decoder_layers=1,
        dim_feedforward=64,
        num_tokens=16,
        num_freqs=2,
        query_mode="two_stage_knn",
        local_knn_k=8,
        zero_alpha=True,
        smin_fallback=False,
        use_semantic_exposure=False,
    )
    model.eval()
    b_xyz = torch.randn(1, 64, 3) * 0.2
    b_nrm = torch.zeros_like(b_xyz)
    b_nrm[..., 0] = 1.0
    bone_in = torch.cat([b_xyz, b_nrm], dim=-1)
    b_p_exp = torch.ones(1, 64)
    ctx = model.encode_context(bone_in, sample_z=False, bone_p_exposed=b_p_exp)
    q = torch.zeros(1, 8, 3)
    with torch.no_grad():
        sdf = model.decode_queries(ctx, q, hard_exclude_tau=0.50)
    assert torch.isfinite(sdf).all()
    assert sdf.abs().max().item() < 5.0


def test_ost140_combined_track_a_and_b_forward_backward() -> None:
    torch.manual_seed(2)
    model = HybridHullEikonalSDF(
        d_model=32,
        nhead=4,
        num_encoder_layers=1,
        num_decoder_layers=1,
        dim_feedforward=64,
        num_tokens=16,
        num_freqs=4,
        query_mode="two_stage_knn",
        local_knn_k=8,
        zero_alpha=True,
        smin_fallback=False,
        use_spherical_visibility=True,
        sv_num_rays=16,
        use_semantic_exposure=True,
    )
    b_xyz = torch.randn(1, 64, 3) * 0.3
    b_nrm = torch.zeros_like(b_xyz)
    b_nrm[..., 2] = 1.0
    bone_in = torch.cat([b_xyz, b_nrm], dim=-1)
    q = (torch.randn(1, 32, 3) * 0.4).requires_grad_(True)
    b_p_exp = torch.zeros(1, 64)
    b_p_exp[:, :8] = 0.9
    pred, ctx = model(bone_in, q, sample_z=True, return_stats=True, bone_p_exposed=b_p_exp)
    assert pred.shape == (1, 32)
    assert "sv_ao_hit" in ctx
    loss = pred.pow(2).mean()
    loss.backward()
    assert q.grad is not None and torch.isfinite(q.grad).all()


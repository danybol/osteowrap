"""Unit tests for Phase 42 (OST-119): GPU ray-cast Spherical Visibility & L<=2 SH cavity encoder."""

from __future__ import annotations

import time

import torch

from src.model.hybrid_sdf import HybridHullEikonalSDF
from src.model.spherical_visibility import SPHERICAL_VIS_DIM, compute_spherical_visibility_sh


def _random_so3(seed: int = 42) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    a = torch.randn(3, 3, generator=g)
    q, r = torch.linalg.qr(a)
    d = torch.sign(torch.diag(r))
    q = q * d.unsqueeze(0)
    if torch.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q


def test_ost119_rotation_equivariance_and_invariance() -> None:
    from src.model.spherical_visibility import eval_real_sh_basis_l2, fibonacci_sphere_directions

    torch.manual_seed(7)
    rot = _random_so3(123)

    # 1. Exact SO(3) equivariance of the L<=2 SH projection operator
    dirs, _ = fibonacci_sphere_directions(num_rays=48)
    signal = torch.rand(1, 48)
    y1 = eval_real_sh_basis_l2(dirs)
    y2 = eval_real_sh_basis_l2(dirs @ rot.t())
    sh1 = torch.matmul(signal, y1)
    sh2 = torch.matmul(signal, y2)
    assert torch.allclose(sh1[..., 0], sh2[..., 0], atol=1e-5)
    assert torch.allclose(torch.linalg.norm(sh1[..., 1:4], dim=-1), torch.linalg.norm(sh2[..., 1:4], dim=-1), atol=1e-5)
    assert torch.allclose(torch.linalg.norm(sh1[..., 4:9], dim=-1), torch.linalg.norm(sh2[..., 4:9], dim=-1), atol=1e-5)
    v1_xyz = sh1[..., [3, 1, 2]]
    v2_xyz = sh2[..., [3, 1, 2]]
    assert torch.allclose(v1_xyz @ rot.t(), v2_xyz, atol=1e-5)

    # 2. Ray-cast visibility invariance on a bone cloud under SO(3) rotation
    bone = torch.randn(1, 1024, 3) * 0.6
    q = torch.randn(1, 24, 3) * 0.4
    out1 = compute_spherical_visibility_sh(bone, q, num_rays=64, r_hit=0.08, t_max=1.25)
    assert out1["features"].shape == (1, 24, SPHERICAL_VIS_DIM)
    assert torch.isfinite(out1["features"]).all()
    assert (out1["ao_hit"] >= 0.0).all() and (out1["ao_hit"] <= 1.0).all()
    assert (out1["both_hit_frac"] >= 0.0).all() and (out1["both_hit_frac"] <= 1.0).all()

    out2 = compute_spherical_visibility_sh(bone @ rot.t(), q @ rot.t(), num_rays=64, r_hit=0.08, t_max=1.25)
    assert (out1["ao_hit"] - out2["ao_hit"]).abs().mean() < 0.05
    assert (out1["both_hit_frac"] - out2["both_hit_frac"]).abs().mean() < 0.08
    assert (out1["features"][..., 13:17] - out2["features"][..., 13:17]).abs().mean() < 0.15


def test_ost119_torso_cavity_vs_limb_gap_separation() -> None:
    # Synthetic closed ribcage shell (radius 0.5) vs one-sided folded wing / exterior limb gap
    phi = torch.linspace(0.0, 2.0 * torch.pi, 32)
    cost = torch.linspace(-0.95, 0.95, 24)
    pp, cc = torch.meshgrid(phi, cost, indexing="ij")
    sint = torch.sqrt(torch.clamp(1.0 - cc * cc, min=0.0))
    shell = torch.stack([sint * torch.cos(pp), sint * torch.sin(pp), cc], dim=-1).reshape(-1, 3) * 0.5

    # One-sided / open limb-gap arc (only x > 0.25, y in [-0.25, 0.25])
    wing = shell[shell[:, 0] > 0.20]

    q_torso = torch.tensor([[[0.0, 0.0, 0.0]]])
    q_gap = torch.tensor([[[0.0, 0.0, 0.0]]])

    sv_torso = compute_spherical_visibility_sh(shell.unsqueeze(0), q_torso, num_rays=48, r_hit=0.08, t_max=1.25)
    sv_gap = compute_spherical_visibility_sh(wing.unsqueeze(0), q_gap, num_rays=48, r_hit=0.08, t_max=1.25)

    assert float(sv_torso["ao_hit"].item()) > 0.85
    assert float(sv_torso["both_hit_frac"].item()) > 0.75
    assert float(sv_gap["ao_hit"].item()) < 0.35
    assert float(sv_gap["both_hit_frac"].item()) < 0.05


def test_ost119_hybrid_sdf_two_stage_knn_spherical_vis_eikonal() -> None:
    model = HybridHullEikonalSDF(
        d_model=64,
        nhead=4,
        num_encoder_layers=1,
        num_decoder_layers=1,
        dim_feedforward=128,
        num_tokens=64,
        num_freqs=6,
        anchor_sampling="stratified",
        local_knn_k=16,
        query_mode="two_stage_knn",
        zero_alpha=True,
        smin_fallback=False,
        use_spherical_visibility=True,
        sv_num_rays=48,
    )
    assert model.query_embed[0].in_features == 3 + 3 * 2 * 2 + 1 + SPHERICAL_VIS_DIM + 3

    bone = torch.randn(2, 256, 6)
    bone[..., 3:] = torch.nn.functional.normalize(bone[..., 3:], dim=-1)
    ctx = model.encode_context(bone, sample_z=False)
    assert ctx["bridged_vol"] is None

    q = torch.randn(2, 32, 3, requires_grad=True)
    t0 = time.perf_counter()
    sdf, aux = model.decode_queries(ctx, q, return_aux=True)
    dt = time.perf_counter() - t0
    assert dt < 10.0
    assert sdf.shape == (2, 32)
    assert "sv_ao_hit" in aux and "sv_both_hit" in aux
    assert "bridged_sdf" not in aux
    assert torch.isfinite(sdf).all()

    grad = torch.autograd.grad(sdf.sum(), q, create_graph=True)[0]
    eikonal = ((grad.norm(dim=-1) - 1.0) ** 2).mean()
    eikonal.backward()
    assert q.grad is not None and torch.isfinite(q.grad).all()

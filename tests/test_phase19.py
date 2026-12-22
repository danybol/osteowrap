"""Unit tests for Phase 19 architectures: shared RMS/frame/hull geometry, Track A (CVAE+Eikonal), Track B (Hull Flow)."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from src.model.cvae_sdf import CVAEEikonalSDF
from src.model.geometry import (
    build_orthonormal_frames,
    compute_rms_params,
    generate_genus0_outer_hull,
    normalize_by_rms,
    sinkhorn_ot_match,
)
from src.model.hull_flow import HullToSkinFlowNet
from src.model.losses import clamped_sdf_loss, eikonal_loss, kl_divergence_gaussians


def test_rms_and_orthonormal_frames() -> None:
    pts = torch.randn(2, 128, 3) * 3.0 + 5.0
    c, r = compute_rms_params(pts)
    normed = normalize_by_rms(pts, c, r)
    assert torch.allclose(normed.mean(dim=1), torch.zeros(2, 3), atol=1e-5)
    rms_after = torch.sqrt((normed**2).sum(dim=-1).mean(dim=1))
    assert torch.allclose(rms_after, torch.ones(2), atol=1e-4)

    nrm = torch.randn(2, 32, 3)
    frames = build_orthonormal_frames(nrm)
    assert frames.shape == (2, 32, 3, 3)
    eye = torch.eye(3).view(1, 1, 3, 3).expand(2, 32, 3, 3)
    assert torch.allclose(torch.matmul(frames.transpose(-1, -2), frames), eye, atol=1e-5)
    assert torch.allclose(torch.linalg.det(frames), torch.ones(2, 32), atol=1e-5)


def test_genus0_hull_and_sinkhorn() -> None:
    rng = np.random.default_rng(0)
    bone = rng.uniform(-0.8, 0.8, size=(512, 3)).astype(np.float32)
    hull = generate_genus0_outer_hull(bone, subdivisions=3, margin=0.25)
    assert hull.is_watertight
    assert hull.euler_number == 2  # genus-0 closed surface
    assert hull.contains(bone).all()

    x0 = torch.from_numpy(hull.vertices.astype(np.float32)).unsqueeze(0)[:, :256]
    x1 = torch.randn(1, 256, 3) * 0.5
    matched = sinkhorn_ot_match(x0, x1)
    assert matched.shape == x0.shape
    assert torch.isfinite(matched).all()


def test_track_a_cvae_eikonal_forward_and_overfit() -> None:
    torch.manual_seed(0)
    model = CVAEEikonalSDF(d_model=128, nhead=4, num_encoder_layers=2, num_decoder_layers=1, dim_feedforward=256, num_tokens=64)
    assert model.count_parameters() < 20_000_000

    # Synthetic sphere bone r=0.5, skin r=0.75
    bone_pts = F.normalize(torch.randn(1, 128, 3), dim=-1) * 0.5
    bone_nrm = F.normalize(bone_pts, dim=-1)
    bone_in = torch.cat([bone_pts, bone_nrm], dim=-1)
    skin_pts = F.normalize(torch.randn(1, 128, 3), dim=-1) * 0.75

    q_pts = (torch.rand(1, 256, 3) * 2.0 - 1.0).requires_grad_(True)
    q_sdf = (q_pts.detach().norm(dim=-1) - 0.75)

    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    first_loss = None
    last_loss = None
    for _ in range(15):
        opt.zero_grad()
        pred_sdf, ctx = model(bone_in, q_pts, skin_pts=skin_pts, sample_z=True, return_stats=True)
        loss_sdf = clamped_sdf_loss(pred_sdf, q_sdf)
        loss_eik = eikonal_loss(pred_sdf, q_pts)
        loss_kl = kl_divergence_gaussians(ctx["post_mu"], ctx["post_logvar"], ctx["prior_mu"], ctx["prior_logvar"])
        loss = loss_sdf + 0.05 * loss_eik + 0.01 * loss_kl
        loss.backward()
        opt.step()
        if first_loss is None:
            first_loss = float(loss.item())
        last_loss = float(loss.item())

    assert first_loss is not None and last_loss is not None
    assert last_loss < first_loss

    # Prior inference without skin_pts
    with torch.no_grad():
        pred_prior = model(bone_in, q_pts.detach(), sample_z=False)
        assert pred_prior.shape == (1, 256)


def test_track_b_hull_flow_forward_and_deform() -> None:
    torch.manual_seed(0)
    model = HullToSkinFlowNet(d_model=128, nhead=4, num_encoder_layers=2, num_decoder_layers=1, dim_feedforward=256, num_tokens=64)
    assert model.count_parameters() < 20_000_000

    bone_pts = F.normalize(torch.randn(1, 128, 3), dim=-1) * 0.5
    bone_nrm = F.normalize(bone_pts, dim=-1)
    bone_in = torch.cat([bone_pts, bone_nrm], dim=-1)
    skin_pts = F.normalize(torch.randn(1, 128, 3), dim=-1) * 0.75

    hull = generate_genus0_outer_hull(bone_pts[0].numpy(), subdivisions=2, margin=0.25)
    x0 = torch.from_numpy(hull.vertices.astype(np.float32)).unsqueeze(0)
    x1 = sinkhorn_ot_match(x0, skin_pts)

    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    first_loss = None
    last_loss = None
    for _ in range(15):
        t = torch.rand(1)
        x_t = (1.0 - t.view(1, 1, 1)) * x0 + t.view(1, 1, 1) * x1
        u_t = x1 - x0
        opt.zero_grad()
        v_pred = model(bone_in, x_t, t)
        loss = F.smooth_l1_loss(v_pred, u_t, beta=0.05)
        loss.backward()
        opt.step()
        if first_loss is None:
            first_loss = float(loss.item())
        last_loss = float(loss.item())

    assert first_loss is not None and last_loss is not None
    assert last_loss < first_loss

    meshes = model.deform_hull(bone_in, subdivisions=2, steps=4)
    assert len(meshes) == 1
    assert meshes[0].is_watertight
    assert meshes[0].euler_number == 2


def test_hybrid_sdf_forward_and_overfit() -> None:
    from src.model.hybrid_sdf import HybridHullEikonalSDF

    torch.manual_seed(0)
    model = HybridHullEikonalSDF(d_model=128, nhead=4, num_encoder_layers=2, num_decoder_layers=1, dim_feedforward=256, num_tokens=64)
    assert model.count_parameters() < 20_000_000

    bone_pts = F.normalize(torch.randn(1, 128, 3), dim=-1) * 0.5
    bone_nrm = F.normalize(bone_pts, dim=-1)
    bone_in = torch.cat([bone_pts, bone_nrm], dim=-1)
    skin_pts = F.normalize(torch.randn(1, 128, 3), dim=-1) * 0.75

    q_pts = (torch.rand(1, 128, 3) * 2.0 - 1.0).requires_grad_(True)
    q_sdf = (q_pts.detach().norm(dim=-1) - 0.75)

    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    first_loss, last_loss = None, None
    for _ in range(10):
        opt.zero_grad()
        pred_sdf, ctx = model(bone_in, q_pts, skin_pts=skin_pts, sample_z=True, return_stats=True)
        loss = clamped_sdf_loss(pred_sdf, q_sdf, under_weight=1.35) + 0.05 * eikonal_loss(pred_sdf, q_pts)
        loss.backward()
        opt.step()
        if first_loss is None:
            first_loss = float(loss.item())
        last_loss = float(loss.item())

    assert first_loss is not None and last_loss is not None
    assert last_loss < first_loss


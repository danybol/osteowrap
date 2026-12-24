"""Unit tests for Phase 27 Track D: CoarseToFineShellNet (OST-065)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from src.model.geometry import normalize_by_rms
from src.model.losses import chamfer_distance, clamped_sdf_loss, eikonal_loss
from src.model.shell_sdf import CoarseToFineShellNet


def test_track_d_shell_sdf_forward_and_overfit() -> None:
    torch.manual_seed(0)
    model = CoarseToFineShellNet(
        d_model=128,
        nhead=4,
        num_encoder_layers=2,
        num_decoder_layers=1,
        dim_feedforward=256,
        num_tokens=64,
        hull_subdiv=2,
    )
    assert model.count_parameters() < 20_000_000

    # Synthetic sphere bone r=0.5, skin r=0.75
    bone_pts = F.normalize(torch.randn(1, 128, 3), dim=-1) * 0.5
    bone_nrm = F.normalize(bone_pts, dim=-1)
    bone_in = torch.cat([bone_pts, bone_nrm], dim=-1)
    skin_pts = F.normalize(torch.randn(1, 128, 3), dim=-1) * 0.75

    q_pts = (torch.rand(1, 128, 3) * 2.0 - 1.0).requires_grad_(True)
    q_sdf = q_pts.detach().norm(dim=-1) - 0.75

    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    first_loss, last_loss = None, None
    for _ in range(12):
        opt.zero_grad()
        pred_sdf, ctx = model(bone_in, q_pts, return_stats=True)
        skin_rms = normalize_by_rms(skin_pts, ctx["centroid"], ctx["rms"])
        l_shell = chamfer_distance(ctx["shell_verts_rms"], skin_rms)
        l_sdf = clamped_sdf_loss(pred_sdf, q_sdf, under_weight=1.35)
        l_eik = eikonal_loss(pred_sdf, q_pts)
        loss = l_sdf + 0.25 * l_shell + 0.05 * l_eik
        loss.backward()
        opt.step()
        if first_loss is None:
            first_loss = float(loss.item())
        last_loss = float(loss.item())

    assert first_loss is not None and last_loss is not None
    assert last_loss < first_loss

    with torch.no_grad():
        pred_eval = model(bone_in, q_pts.detach())
        assert pred_eval.shape == (1, 128)
        assert torch.isfinite(pred_eval).all()

"""Phase 41 tests: OST-115 (Eikonal-safe smin torso union) & OST-116 (exposed-structure exclusion)."""

from __future__ import annotations

import torch

from src.model.geometry import smooth_min_sdf
from src.model.hybrid_sdf import HybridHullEikonalSDF


def _make_torso_and_tusk_bone(n_torso: int = 192, n_tusk: int = 48) -> tuple[torch.Tensor, torch.Tensor]:
    """Synthetic quadruped-like torso shell + protruding anterior tusk cluster."""
    g = torch.Generator().manual_seed(41)
    # Torso: hollow ribcage cylinder along Z in [-0.4, 0.4], radius ~0.35
    theta = torch.rand(n_torso, generator=g) * (2.0 * torch.pi)
    z_torso = (torch.rand(n_torso, generator=g) - 0.5) * 0.8
    r_torso = 0.35 + 0.02 * torch.randn(n_torso, generator=g)
    torso_xyz = torch.stack([r_torso * torch.cos(theta), r_torso * torch.sin(theta), z_torso], dim=-1)

    # Tusk: protruding along +Z from 0.6 to 1.2
    z_tusk = torch.linspace(0.6, 1.2, n_tusk)
    tusk_xyz = torch.stack(
        [
            0.05 * torch.ones(n_tusk),
            0.02 * torch.randn(n_tusk),
            z_tusk,
        ],
        dim=-1,
    )
    xyz = torch.cat([torso_xyz, tusk_xyz], dim=0)
    nrm = xyz / torch.linalg.norm(xyz, dim=-1, keepdim=True).clamp(min=1e-6)
    bone = torch.cat([xyz, nrm], dim=-1).unsqueeze(0)  # (1, N, 6)

    bone_p_exp = torch.cat(
        [torch.zeros(n_torso, dtype=torch.float32), torch.ones(n_tusk, dtype=torch.float32) * 0.95],
        dim=0,
    ).unsqueeze(0)
    return bone, bone_p_exp


def test_ost115_smooth_min_sdf_properties() -> None:
    a = torch.tensor([-0.5, 0.0, 0.5, 0.02], dtype=torch.float32, requires_grad=True)
    b = torch.tensor([0.5, 0.0, -0.5, 0.03], dtype=torch.float32, requires_grad=True)
    out = smooth_min_sdf(a, b, k=0.08)

    assert torch.all(out <= torch.minimum(a, b) + 1e-6)
    # Far apart (|a-b|=1.0 > k=0.08): equals exact min
    assert torch.isclose(out[0], a[0], atol=1e-6)
    assert torch.isclose(out[2], b[2], atol=1e-6)
    # Equal inputs (a=b=0): equals -k/4
    assert torch.isclose(out[1], torch.tensor(-0.08 / 4.0), atol=1e-6)

    grad_a, grad_b = torch.autograd.grad(out.sum(), (a, b), create_graph=True)
    assert torch.isfinite(grad_a).all() and torch.isfinite(grad_b).all()


def test_ost115_smin_fallback_fills_torso_cavity_and_eikonal_safe() -> None:
    bone, _ = _make_torso_and_tusk_bone()
    model = HybridHullEikonalSDF(
        d_model=64,
        nhead=4,
        num_encoder_layers=1,
        num_decoder_layers=1,
        dim_feedforward=128,
        num_tokens=32,
        bridged_grid_res=48,
        torso_only_bridged=True,
        query_mode="two_stage_knn",
        zero_alpha=True,
        smin_fallback=True,
        smin_k=0.08,
    )
    model.eval()

    ctx = model.encode_context(bone, sample_z=False)
    # Query at torso center (0, 0, 0) where bone_dist ~0.35 > thickness, bridged_sdf < 0
    q_center = torch.tensor([[[0.0, 0.0, 0.0]]], dtype=torch.float32, requires_grad=True)
    sdf_smin, aux = model.decode_queries(ctx, q_center, return_aux=True)

    # Compare against smin_fallback=False
    model.smin_fallback = False
    sdf_no_smin = model.decode_queries(ctx, q_center)
    assert sdf_smin.item() < sdf_no_smin.item(), "smin_fallback should pull torso-core cavity SDF inward"
    assert torch.isfinite(aux["bridged_sdf"]).all()

    # Eikonal second-order gradient check
    model.smin_fallback = True
    q_batch = torch.randn(1, 16, 3, requires_grad=True) * 0.4
    pred = model.decode_queries(ctx, q_batch)
    g = torch.autograd.grad(pred.sum(), q_batch, create_graph=True)[0]
    eik_loss = ((torch.linalg.norm(g, dim=-1) - 1.0) ** 2).mean()
    assert torch.isfinite(g).all()
    assert torch.isfinite(eik_loss)
    eik_loss.backward()


def test_ost116_exposed_structure_exclusion_and_gate() -> None:
    bone, bone_p_exp = _make_torso_and_tusk_bone()

    m_excl = HybridHullEikonalSDF(
        d_model=64,
        nhead=4,
        num_encoder_layers=1,
        num_decoder_layers=1,
        dim_feedforward=128,
        num_tokens=32,
        bridged_grid_res=48,
        torso_only_bridged=False,
        query_mode="two_stage_knn",
        zero_alpha=True,
        smin_fallback=True,
        use_exposed_exclusion=True,
    )
    m_excl.eval()

    ctx_excl = m_excl.encode_context(bone, bone_p_exposed=bone_p_exp, sample_z=False)
    m_excl.use_exposed_exclusion = False
    ctx_no_excl = m_excl.encode_context(bone, bone_p_exposed=bone_p_exp, sample_z=False)
    m_excl.use_exposed_exclusion = True

    # Query near distal tusk tip (0.05, 0.0, 1.15)
    q_tusk = torch.tensor([[[0.05, 0.0, 1.15]]], dtype=torch.float32)
    _, aux_excl = m_excl.decode_queries(
        ctx_excl, q_tusk, external_p_exposed=torch.tensor([[0.95]]), return_aux=True
    )
    _, aux_no_excl = m_excl.decode_queries(
        ctx_no_excl, q_tusk, external_p_exposed=torch.tensor([[0.95]]), return_aux=True
    )

    # Excluding exposed points from bridged_vol means bridged_sdf at tusk tip is positive (outside torso),
    # whereas including them pulls bridged_sdf negative/smaller.
    assert aux_excl["bridged_sdf"].item() > aux_no_excl["bridged_sdf"].item()

    # Thickness suppression via exp_gate: exposed query has much smaller thickness than unexposed query
    _, aux_unexp = m_excl.decode_queries(
        ctx_excl, q_tusk, external_p_exposed=torch.tensor([[0.05]]), return_aux=True
    )
    assert aux_excl["thickness"].item() < 0.2 * aux_unexp["thickness"].item()

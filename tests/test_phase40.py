"""Unit tests for Phase 40 (OST-111, OST-113): Unified kNN-Query & Two-Stage kNN Transformer."""

from __future__ import annotations

import torch

from src.model.hybrid_sdf import HybridHullEikonalSDF


def _make_model(query_mode: str) -> HybridHullEikonalSDF:
    return HybridHullEikonalSDF(
        d_model=64,
        nhead=4,
        num_encoder_layers=1,
        num_decoder_layers=1,
        dim_feedforward=128,
        num_tokens=64,
        num_freqs=6,
        anchor_sampling="stratified",
        torso_only_bridged=True,
        gate_thickness_by_alpha=True,
        local_knn_k=16,
        query_mode=query_mode,
        zero_alpha=True,
    )


def test_ost111_unified_knn_low_pass_pe_and_shapes() -> None:
    model = _make_model("unified_knn")
    assert model.zero_alpha is True
    assert model._query_pe_freqs == 2
    assert model.query_embed[0].in_features == 3 + 3 * 2 * 2 + 2 + 3

    bone = torch.randn(2, 256, 6)
    bone[..., 3:] = torch.nn.functional.normalize(bone[..., 3:], dim=-1)
    ctx = model.encode_context(bone, sample_z=False)
    q = torch.randn(2, 32, 3, requires_grad=True)
    sdf, aux = model.decode_queries(ctx, q, return_aux=True)

    assert sdf.shape == (2, 32)
    assert aux["alpha"].shape == (2, 32)
    assert torch.all(aux["alpha"] == 0.0)
    assert aux["thickness"].shape == (2, 32)
    assert torch.isfinite(sdf).all()

    grad = torch.autograd.grad(sdf.sum(), q, create_graph=True)[0]
    eikonal = ((grad.norm(dim=-1) - 1.0) ** 2).mean()
    eikonal.backward()
    assert q.grad is not None and torch.isfinite(q.grad).all()


def test_ost113_two_stage_knn_forward_and_eikonal_grad() -> None:
    model = _make_model("two_stage_knn")
    assert model._query_pe_freqs == 2

    bone = torch.randn(2, 256, 6)
    bone[..., 3:] = torch.nn.functional.normalize(bone[..., 3:], dim=-1)
    ctx = model.encode_context(bone, sample_z=False)
    q = torch.randn(2, 32, 3, requires_grad=True)
    sdf, aux = model.decode_queries(ctx, q, return_aux=True)

    assert sdf.shape == (2, 32)
    assert aux["alpha"].shape == (2, 32)
    assert torch.isfinite(sdf).all()

    grad = torch.autograd.grad(sdf.sum(), q, create_graph=True)[0]
    eikonal = ((grad.norm(dim=-1) - 1.0) ** 2).mean()
    eikonal.backward()
    assert q.grad is not None and torch.isfinite(q.grad).all()


def test_ost109_smin_fallback_eikonal_safe() -> None:
    model = _make_model("unified_knn")
    model.zero_alpha = True
    model.smin_fallback = True
    model.smin_k = 0.08
    bone = torch.randn(1, 256, 6)
    bone[..., 3:] = torch.nn.functional.normalize(bone[..., 3:], dim=-1)
    ctx = model.encode_context(bone, sample_z=False)
    q = torch.randn(1, 32, 3, requires_grad=True)
    sdf, aux = model.decode_queries(ctx, q, return_aux=True)
    assert sdf.shape == (1, 32)
    assert torch.isfinite(sdf).all()
    grad = torch.autograd.grad(sdf.sum(), q, create_graph=True)[0]
    eikonal = ((grad.norm(dim=-1) - 1.0) ** 2).mean()
    eikonal.backward()
    assert q.grad is not None and torch.isfinite(q.grad).all()


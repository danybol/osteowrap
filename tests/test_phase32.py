"""Phase 32 unit tests for is_exposed benchmark, geometric baseline, standalone classifier, and losses."""

from __future__ import annotations

import numpy as np
import torch

from src.eval.benchmark_is_exposed import compute_pr_auc, compute_roc_auc, compute_slice_metrics
from src.model.exposure_baselines import StandaloneBoneExposureNet, predict_exposed_geometric_heuristic
from src.model.hybrid_sdf import HybridHullEikonalSDF
from src.model.losses import exposure_ranking_loss, soft_dice_loss_with_logits


def test_metrics_and_geometric_baseline() -> None:
    y = np.array([1, 1, 0, 0, 0], dtype=bool)
    s = np.array([0.9, 0.7, 0.4, 0.2, 0.1], dtype=np.float32)
    assert compute_pr_auc(y, s) > 0.99
    assert compute_roc_auc(y, s) > 0.99
    m = compute_slice_metrics(y, s)
    assert m["best_f1"] > 0.99

    rng = np.random.default_rng(0)
    b_pts = rng.normal(0, 0.3, size=(256, 3)).astype(np.float32)
    b_nrm = b_pts / np.clip(np.linalg.norm(b_pts, axis=-1, keepdims=True), 1e-6, None)
    q_pts = rng.normal(0, 0.4, size=(128, 3)).astype(np.float32)
    scores = predict_exposed_geometric_heuristic(b_pts, b_nrm, q_pts, bridged_grid_res=24)
    assert scores.shape == (128,)
    assert float(scores.min()) >= 0.0 and float(scores.max()) <= 1.0


def test_standalone_exposure_net_and_losses() -> None:
    net = StandaloneBoneExposureNet(d_model=32)
    b_xyz = torch.randn(2, 128, 3)
    b_nrm = torch.nn.functional.normalize(b_xyz, dim=-1)
    q_xyz = torch.randn(2, 64, 3)
    q_logits, b_logits = net.forward_queries(b_xyz, b_nrm, q_xyz)
    assert q_logits.shape == (2, 64)
    assert b_logits.shape == (2, 128)

    tgt = (torch.rand(2, 64) > 0.8).float()
    l_d = soft_dice_loss_with_logits(q_logits, tgt)
    l_r = exposure_ranking_loss(q_logits, tgt, hard_neg_mask=torch.ones_like(tgt, dtype=torch.bool))
    assert torch.isfinite(l_d) and torch.isfinite(l_r)
    (l_d + l_r).backward()


def test_hybrid_stop_grad_exposure() -> None:
    model = HybridHullEikonalSDF(d_model=64, nhead=4, num_encoder_layers=1, num_decoder_layers=1, bridged_grid_res=24)
    model.train()
    bone = torch.randn(1, 128, 6)
    q = torch.randn(1, 32, 3)
    ctx = model.encode_context(bone, sample_z=False)
    sdf, aux = model.decode_queries(ctx, q, use_exposure_floor=True, return_aux=True, stop_grad_exposure=True)
    # Backprop ONLY through sdf: exposed_head weights must receive zero gradient!
    sdf.sum().backward()
    for p in model.exposed_head.parameters():
        assert p.grad is None or float(p.grad.abs().max()) == 0.0


def test_external_p_exposed_wiring() -> None:
    from src.eval.eval_png_suite import _predict_external_exposure, _prepare_exposure_ctx

    sdf_model = HybridHullEikonalSDF(d_model=64, nhead=4, num_encoder_layers=1, num_decoder_layers=1, bridged_grid_res=24)
    exp_model = StandaloneBoneExposureNet(d_model=32)
    sdf_model.eval()
    exp_model.eval()

    b_pts = torch.randn(1, 128, 3)
    b_nrm = torch.nn.functional.normalize(b_pts, dim=-1)
    bone = torch.cat([b_pts, b_nrm], dim=-1)
    q = b_pts[:, :32, :].clone()
    cid = torch.zeros(1, dtype=torch.long)
    rid = torch.zeros(1, dtype=torch.long)

    with torch.no_grad():
        ctx = sdf_model.encode_context(bone, clade_ids=cid, body_region_ids=rid, sample_z=False)
        exp_ctx = _prepare_exposure_ctx(b_pts, b_nrm, cid, rid)
        p_ext = _predict_external_exposure(exp_model, exp_ctx, q)
        assert p_ext.shape == (1, 32)
        assert float(p_ext.min()) >= 0.0 and float(p_ext.max()) <= 1.0

        sdf_ext, aux_ext = sdf_model.decode_queries(
            ctx, q, use_exposure_floor=True, return_aux=True, external_p_exposed=p_ext
        )
        sdf_zero = sdf_model.decode_queries(
            ctx, q, use_exposure_floor=True, external_p_exposed=torch.zeros_like(p_ext)
        )
        assert sdf_ext.shape == (1, 32)
        assert torch.isfinite(sdf_ext).all()
        assert not torch.allclose(sdf_ext, sdf_zero)


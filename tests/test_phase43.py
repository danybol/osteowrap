"""Unit tests for Phase 43 (OST-123): Zero-Shot Multi-View Semantic Exposed-Structure Tagging."""

from __future__ import annotations

import numpy as np

from src.model.semantic_exposure import (
    EXPOSED_SEMANTIC_CLASSES,
    MultiViewSemanticExposureTagger,
    render_canonical_views,
)


def _make_mammuthus_proxy() -> tuple[np.ndarray, np.ndarray]:
    """Synthetic Mammuthus proxy: torso+skull ellipsoid + two protruding curved tusks."""
    rng = np.random.default_rng(11)
    # Axial/limb body (1500 pts) inside [-0.6, 0.4] x [-0.35, 0.35] x [-0.4, 0.4]
    phi = rng.uniform(0.0, 2.0 * np.pi, 1500)
    cost = rng.uniform(-1.0, 1.0, 1500)
    sint = np.sqrt(1.0 - cost * cost)
    body = np.stack([0.55 * sint * np.cos(phi) - 0.1, 0.32 * sint * np.sin(phi), 0.38 * cost], axis=-1)

    # Two protruding anterior tusks (300 pts) extending from x=0.45 to x=1.05
    t = np.linspace(0.0, 1.0, 150)
    tusk_l = np.stack([0.45 + 0.60 * t, np.full_like(t, 0.16), -0.05 + 0.35 * (t**2)], axis=-1)
    tusk_r = np.stack([0.45 + 0.60 * t, np.full_like(t, -0.16), -0.05 + 0.35 * (t**2)], axis=-1)
    tusks = np.concatenate([tusk_l, tusk_r], axis=0)
    tusks += rng.normal(scale=0.01, size=tusks.shape)

    pts = np.concatenate([body, tusks], axis=0).astype(np.float32)
    gt_exposed = np.zeros(len(pts), dtype=bool)
    gt_exposed[len(body) :] = True
    return pts, gt_exposed


def _make_trex_proxy() -> tuple[np.ndarray, np.ndarray]:
    """Synthetic T. rex proxy: skull/body + exposed jaw teeth."""
    rng = np.random.default_rng(29)
    phi = rng.uniform(0.0, 2.0 * np.pi, 1400)
    cost = rng.uniform(-1.0, 1.0, 1400)
    sint = np.sqrt(1.0 - cost * cost)
    body = np.stack([0.65 * sint * np.cos(phi) - 0.15, 0.25 * sint * np.sin(phi), 0.30 * cost], axis=-1)

    # Protruding tooth row along anterior jaw (x in [0.45, 0.78], z in [-0.20, -0.05])
    teeth_list = []
    for k in range(12):
        x0 = 0.45 + 0.028 * k
        for side in (-0.10, 0.10):
            tz = np.linspace(-0.06, -0.22, 16)
            tx = np.full_like(tz, x0)
            ty = np.full_like(tz, side)
            teeth_list.append(np.stack([tx, ty, tz], axis=-1))
    teeth = np.concatenate(teeth_list, axis=0) + rng.normal(scale=0.004, size=(12 * 2 * 16, 3))

    pts = np.concatenate([body, teeth], axis=0).astype(np.float32)
    gt_exposed = np.zeros(len(pts), dtype=bool)
    gt_exposed[len(body) :] = True
    return pts, gt_exposed


def _run_proxy_isolation_check(pts: np.ndarray, gt_exposed: np.ndarray) -> tuple[float, float]:
    render = render_canonical_views(pts, num_views=10, image_size=256, splat_radius=2)
    assert len(render.images) == 10

    def _mock_2d_segmenter(images: list[np.ndarray], prompts: tuple[str, ...]) -> list[np.ndarray]:
        del prompts
        masks: list[np.ndarray] = []
        for v_idx, vid_map in enumerate(render.pix_to_vert):
            m = np.zeros(vid_map.shape, dtype=np.float32)
            fg = vid_map >= 0
            # Ground-truth 2D projection of exposed structures + 1-view false positive noise
            is_gt = np.zeros_like(fg)
            is_gt[fg] = gt_exposed[vid_map[fg]]
            m[is_gt] = 0.92
            if v_idx == 0:
                # Inject a strong single-view hallucination on axial bone in view 0 only
                h, w = m.shape
                m[h // 3 : h // 2, w // 4 : w // 2] = 0.95
            masks.append(m)
        return masks

    tagger = MultiViewSemanticExposureTagger(
        num_views=10,
        image_size=256,
        min_visible_views=2,
        consensus_thresh=0.45,
        segmenter_fn=_mock_2d_segmenter,
    )
    out = tagger.tag_points(pts)
    pred = out["is_exposed"]
    tp = float(np.sum(pred & gt_exposed))
    fp = float(np.sum(pred & (~gt_exposed)))
    recall = tp / max(float(np.sum(gt_exposed)), 1.0)
    fp_rate = fp / max(float(np.sum(~gt_exposed)), 1.0)
    return recall, fp_rate


def test_ost123_mammuthus_tusk_and_trex_teeth_isolation() -> None:
    assert "tusk" in EXPOSED_SEMANTIC_CLASSES and "teeth" in EXPOSED_SEMANTIC_CLASSES

    m_pts, m_gt = _make_mammuthus_proxy()
    m_rec, m_fp = _run_proxy_isolation_check(m_pts, m_gt)
    assert m_rec >= 0.85, f"Mammuthus tusk recall too low: {m_rec:.3f}"
    assert m_fp < 0.02, f"Mammuthus axial/limb FP rate >= 2%: {m_fp:.4f}"

    t_pts, t_gt = _make_trex_proxy()
    t_rec, t_fp = _run_proxy_isolation_check(t_pts, t_gt)
    assert t_rec >= 0.80, f"T. rex teeth recall too low: {t_rec:.3f}"
    assert t_fp < 0.02, f"T. rex axial/limb FP rate >= 2%: {t_fp:.4f}"


def test_ost124_endoskeleton_only_dbone_and_qa_containment() -> None:
    import torch
    import trimesh
    from src.eval.qa_suite import check_endoskeleton_containment
    from src.model.hybrid_sdf import HybridHullEikonalSDF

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
        use_semantic_exposure=True,
    )
    assert model.local_knn_mlp[0].in_features == 9

    # Endoskeletal points at origin, exposed tusk tip at x=2.0
    b_xyz = torch.zeros(1, 64, 3)
    b_xyz[0, :48] = torch.randn(48, 3) * 0.1
    b_xyz[0, 48:] = torch.tensor([2.0, 0.0, 0.0]) + torch.randn(16, 3) * 0.02
    b_nrm = torch.zeros_like(b_xyz)
    b_nrm[..., 2] = 1.0
    bone_in = torch.cat([b_xyz, b_nrm], dim=-1)
    b_exp = torch.zeros(1, 64)
    b_exp[0, 48:] = 1.0

    ctx = model.encode_context(bone_in, sample_z=False, bone_p_exposed=b_exp)
    q_tip = torch.tensor([[[2.0, 0.0, 0.0]]], requires_grad=True)
    sdf_tip, aux_tip = model.decode_queries(ctx, q_tip, return_aux=True)
    # min_bone_dist must ignore the exposed tusk tip at x=2.0 and measure distance to endoskeleton at ~0
    assert float(aux_tip["min_bone_dist"].item()) > 1.5
    assert torch.isfinite(sdf_tip).all()

    skin = trimesh.creation.icosphere(subdivisions=2, radius=0.5)
    b_pts_np = b_xyz[0].numpy()
    res = check_endoskeleton_containment(skin, b_pts_np, p_exposed=b_exp[0].numpy())
    assert res["endo_containment_rate"] >= 0.97
    assert res["exposed_protrusion_rate"] >= 0.95
    assert res["status"] == "PASS"

"""Unit tests for OST-052 automated numerical mesh & field QA suite."""

from __future__ import annotations

import numpy as np
import torch
import trimesh

from src.eval.qa_suite import (
    check_alpha_smoothness,
    check_connected_components,
    check_exposure_contrast,
    check_orientation_and_aspect,
    check_surface_roughness,
    format_qa_markdown,
    run_qa_for_specimen,
)
from src.model.hybrid_sdf import HybridHullEikonalSDF


def test_qa_connected_components_and_roughness() -> None:
    # Single clean sphere should PASS connected components
    main_body = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
    cc_clean = check_connected_components(main_body)
    assert cc_clean["num_components"] == 1
    assert cc_clean["floating_island_vol_pct"] == 0.0
    assert cc_clean["status"] == "PASS"

    # Add a 5% floating island -> FAIL
    island = trimesh.creation.icosphere(subdivisions=2, radius=0.38)
    island.apply_translation([2.5, 0.0, 0.0])
    combined = trimesh.util.concatenate([main_body, island])
    cc_dirty = check_connected_components(combined)
    assert cc_dirty["num_components"] == 2
    assert cc_dirty["floating_island_vol_pct"] > 2.0
    assert cc_dirty["status"] == "FAIL"

    sr = check_surface_roughness(main_body)
    assert sr["laplacian_energy_mean"] > 0.0
    assert sr["normal_var_mean_rad"] > 0.0
    assert sr["status"] in ("PASS", "WARN")


def test_qa_orientation_exposure_and_alpha() -> None:
    bone = trimesh.creation.box(extents=[2.0, 0.5, 0.5])
    skin = trimesh.creation.box(extents=[2.2, 0.7, 0.7])
    oa = check_orientation_and_aspect(bone, skin)
    assert oa["axis_cos_sim"] > 0.99
    assert oa["status"] == "PASS"

    p_exp = np.full(100, 0.05, dtype=np.float32)
    ant_mask = np.zeros(100, dtype=bool)
    ant_mask[:15] = True
    p_exp[ant_mask] = 0.65
    ex = check_exposure_contrast(p_exp, ant_mask, before_vol=1.0, after_vol=0.85)
    assert ex["status"] == "PASS"
    assert ex["protrusion_vol_delta_pct"] > 10.0

    model = HybridHullEikonalSDF(d_model=64, nhead=4, num_encoder_layers=1, num_decoder_layers=1, dim_feedforward=128, num_tokens=32)
    model.eval()
    bone_in = torch.randn(1, 128, 6)
    ctx = model.encode_context(bone_in, sample_z=False)
    al = check_alpha_smoothness(model, ctx, torch.device("cpu"), bone.sample(64))
    assert "alpha_grad_rms" in al
    assert al["status"] in ("PASS", "WARN", "FAIL")

    res = run_qa_for_specimen(bone, skin, model=model, ctx=ctx, device=torch.device("cpu"), p_exposed=p_exp, anterior_mask=ant_mask)
    assert res["overall_status"] in ("PASS", "WARN", "FAIL")
    assert "cavity_bridging" in res["checks"]
    md = format_qa_markdown({"TestDino": res})
    assert "OST-052" in md and "TestDino" in md


def test_ost053_bridged_sdf_flood_fill_and_precompute() -> None:
    from src.model.geometry import compute_bridged_sdf_rms, precompute_bridged_volume_rms

    # Hollow spherical ribcage shell at r=0.75 with 2048 points
    rng = np.random.default_rng(7)
    pts = rng.normal(size=(1, 2048, 3)).astype(np.float32)
    pts /= np.linalg.norm(pts, axis=-1, keepdims=True)
    bone_rms = torch.from_numpy(pts * 0.75)

    queries = torch.tensor([[[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]]], dtype=torch.float32)
    pre = precompute_bridged_volume_rms(bone_rms, grid_res=80, close_radius=0.33, flood_fill=True)
    sdf = compute_bridged_sdf_rms(bone_rms, queries, precomputed=pre)
    # Center of hollow ribcage must be negative (bridged & flood-filled), exterior positive
    assert float(sdf[0, 0, 0]) < -0.1
    assert float(sdf[0, 1, 0]) > 0.3


def test_ost054_alpha_void_prior_loss() -> None:
    from src.model.losses import alpha_void_prior_loss

    alpha_low = torch.tensor([[0.1, 0.1, 0.1]], dtype=torch.float32)
    alpha_high = torch.tensor([[0.99, 0.99, 0.99]], dtype=torch.float32)
    min_b = torch.tensor([[0.40, 0.05, 0.40]], dtype=torch.float32)
    bridged = torch.tensor([[-0.25, -0.01, 0.20]], dtype=torch.float32)
    exposed = torch.tensor([[0.0, 0.0, 0.0]], dtype=torch.float32)

    l_low = alpha_void_prior_loss(alpha_low, min_b, bridged, is_exposed=exposed)
    l_high = alpha_void_prior_loss(alpha_high, min_b, bridged, is_exposed=exposed)
    assert float(l_low) > 0.5
    assert float(l_high) < 1e-3

    # Exposed point should not be penalized
    l_exp = alpha_void_prior_loss(alpha_low, min_b, bridged, is_exposed=torch.ones_like(exposed))
    assert float(l_exp) == 0.0


def test_ost055_cavity_bridging_gate() -> None:
    from src.eval.qa_suite import check_cavity_bridging

    bone = trimesh.creation.box(extents=[2.0, 0.8, 0.8])
    solid_skin = trimesh.creation.box(extents=[2.2, 1.0, 1.0])
    cb_pass = check_cavity_bridging(bone, solid_skin)
    assert cb_pass["torso_hull_fill_ratio"] > 0.9
    assert cb_pass["status"] == "PASS"

    # Tiny offset skin that leaves the torso hull empty -> FAIL
    hollow_skin = trimesh.creation.box(extents=[0.2, 0.2, 0.2])
    hollow_skin.apply_translation([2.0, 0.0, 0.0])
    cb_fail = check_cavity_bridging(bone, hollow_skin)
    assert cb_fail["torso_hull_fill_ratio"] < 0.2
    assert cb_fail["status"] == "FAIL"

    # GT SDF mode
    rng = np.random.default_rng(1)
    q_pts = rng.uniform(-1.0, 1.0, size=(200, 3)).astype(np.float32)
    q_sdf = np.full(200, -0.1, dtype=np.float32)
    pred_q_sdf = np.full(200, -0.1, dtype=np.float32)
    cb_gt = check_cavity_bridging(bone, solid_skin, q_pts=q_pts, q_sdf=q_sdf, pred_q_sdf=pred_q_sdf)
    assert cb_gt["fn_source"] == "gt_sdf"
    assert cb_gt["deep_cavity_fn"] == 0.0


def test_ost063_z_banding_and_boundary_clip() -> None:
    from src.eval.qa_suite import check_boundary_clip, check_z_banding

    sphere = trimesh.creation.icosphere(subdivisions=3, radius=0.8)
    zb = check_z_banding(sphere)
    assert 0.65 <= zb["z_vs_xy_ratio"] <= 1.35
    assert zb["status"] == "PASS"

    # Inside padded bounds -> PASS
    bc_ok = check_boundary_clip(sphere, grid_min=-1.5, grid_max=1.5)
    assert bc_ok["is_watertight"] is True
    assert bc_ok["clipped_vert_pct"] == 0.0
    assert bc_ok["status"] == "PASS"

    # Touching boundary -> FAIL
    bc_clip = check_boundary_clip(sphere, grid_min=-0.8, grid_max=0.8)
    assert bc_clip["clipped_vert_pct"] > 0.0
    assert bc_clip["status"] == "FAIL"


def test_ost057_and_ost061_sampling_and_focal_loss() -> None:
    from src.eval.eval_png_suite import sample_bone_points
    from src.model.losses import focal_bce_with_logits

    mesh = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
    pts_u, nrm_u = sample_bone_points(mesh, 128, mode="uniform")
    pts_c, nrm_c = sample_bone_points(mesh, 128, mode="curvature")
    assert pts_u.shape == (128, 3) and nrm_u.shape == (128, 3)
    assert pts_c.shape == (128, 3) and nrm_c.shape == (128, 3)

    logits = torch.tensor([[0.0, -2.0, 2.0]], dtype=torch.float32)
    targets = torch.tensor([[1.0, 0.0, 1.0]], dtype=torch.float32)
    loss = focal_bce_with_logits(logits, targets, pos_weight=35.0, gamma=2.0)
    assert torch.isfinite(loss) and float(loss) > 0.0


def test_ost096_anti_webbing_and_concavity_fp() -> None:
    from src.eval.qa_suite import check_air_gap_webbing, check_cross_section_limb_separation
    from src.eval.val_diagnostic import compute_3d_scorecard

    # Two separated legs under a torso
    leg_l = trimesh.creation.cylinder(radius=0.06, height=0.8, sections=12)
    leg_l.apply_translation([-0.3, 0.0, -0.4])
    leg_r = trimesh.creation.cylinder(radius=0.06, height=0.8, sections=12)
    leg_r.apply_translation([0.3, 0.0, -0.4])
    torso = trimesh.creation.box(extents=[0.8, 0.4, 0.3])
    torso.apply_translation([0.0, 0.0, 0.15])
    bone = trimesh.util.concatenate([leg_l, leg_r, torso])

    # Clean separated skin: 2 separate leg sleeves + torso
    s_l = trimesh.creation.cylinder(radius=0.09, height=0.82, sections=12)
    s_l.apply_translation([-0.3, 0.0, -0.4])
    s_r = trimesh.creation.cylinder(radius=0.09, height=0.82, sections=12)
    s_r.apply_translation([0.3, 0.0, -0.4])
    s_t = trimesh.creation.box(extents=[0.85, 0.45, 0.35])
    s_t.apply_translation([0.0, 0.0, 0.15])
    clean_skin = trimesh.util.concatenate([s_l, s_r, s_t])

    ls_clean = check_cross_section_limb_separation(bone, clean_skin, n_slices=4, grid_res=48)
    assert ls_clean["limb_slices_evaluated"] > 0
    assert ls_clean["limb_separation_ratio"] >= 0.99
    assert ls_clean["status"] == "PASS"

    aw_clean = check_air_gap_webbing(bone, clean_skin, n_pairs=60)
    assert aw_clean["air_gap_webbing_rate"] <= 0.08
    assert aw_clean["status"] == "PASS"

    # Webbed skin: one giant box fusing both legs
    webbed_skin = trimesh.creation.box(extents=[0.9, 0.45, 1.2])
    webbed_skin.apply_translation([0.0, 0.0, -0.25])
    ls_web = check_cross_section_limb_separation(bone, webbed_skin, n_slices=4, grid_res=48)
    assert ls_web["merged_slice_frac"] > 0.5
    assert ls_web["status"] in ("WARN", "FAIL")

    aw_web = check_air_gap_webbing(bone, webbed_skin, n_pairs=60)
    assert aw_web["air_gap_webbing_rate"] > 0.20
    assert aw_web["status"] == "FAIL"

    # Exterior-Concavity FP Rate
    gx = gy = gz = np.linspace(-1.0, 1.0, 16, dtype=np.float32)
    xx, yy, zz = np.meshgrid(gx, gy, gz, indexing="ij")
    gpts = np.stack([xx, yy, zz], axis=-1).reshape(-1, 3)
    q_pts = np.random.default_rng(0).uniform(-0.8, 0.8, size=(400, 3)).astype(np.float32)
    q_sdf = np.linalg.norm(q_pts, axis=1) - 0.3  # GT sphere r=0.3
    bridged_grid = (np.linalg.norm(gpts, axis=1) - 0.7).reshape(16, 16, 16)  # bridged r=0.7
    pred_bad = (np.linalg.norm(gpts, axis=1) - 0.65).reshape(16, 16, 16)  # over-inflated
    pred_good = (np.linalg.norm(gpts, axis=1) - 0.30).reshape(16, 16, 16)  # exact

    gt_s = trimesh.creation.icosphere(subdivisions=2, radius=0.3)
    b_pts = gt_s.sample(128)
    b_exp = np.zeros(128, dtype=bool)
    sc_bad = compute_3d_scorecard(gt_s, gt_s, b_pts, q_pts, q_sdf, b_exp, grid_axes=(gx, gy, gz), pred_grid=pred_bad, bridged_grid=bridged_grid)
    sc_good = compute_3d_scorecard(gt_s, gt_s, b_pts, q_pts, q_sdf, b_exp, grid_axes=(gx, gy, gz), pred_grid=pred_good, bridged_grid=bridged_grid)
    assert sc_bad["ext_concavity_fp"] > 0.7
    assert sc_good["ext_concavity_fp"] < 0.05




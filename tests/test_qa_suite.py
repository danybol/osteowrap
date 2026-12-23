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
    md = format_qa_markdown({"TestDino": res})
    assert "OST-052" in md and "TestDino" in md

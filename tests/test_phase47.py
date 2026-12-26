"""Phase 47 unit tests: OST-143 anterior-cranial exposure guard and QA containment threshold/cap."""

from __future__ import annotations

import numpy as np
import torch
import trimesh

from src.eval.eval_png_suite import _predict_external_exposure, _prepare_exposure_ctx, compute_anterior_cutoff
from src.eval.qa_suite import check_endoskeleton_containment
from src.model.exposure_baselines import StandaloneBoneExposureNet


def test_ost143_anterior_exposure_guard_blocks_posterior_hindlegs() -> None:
    torch.manual_seed(0)
    exp_model = StandaloneBoneExposureNet(d_model=32)
    exp_model.eval()

    # Anterior tusks at y in [-1.0, -0.7], torso at y in [-0.3, 0.3], posterior hindlegs at y in [0.6, 1.0]
    ant_pts = torch.tensor([[0.0, -0.9, 0.0], [0.0, -0.8, 0.0]], dtype=torch.float32)
    mid_pts = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.1, 0.0]], dtype=torch.float32)
    post_pts = torch.tensor([[0.0, 0.8, 0.0], [0.0, 0.9, 0.0]], dtype=torch.float32)
    b_pts = torch.cat([ant_pts, mid_pts, post_pts], dim=0).unsqueeze(0)
    b_nrm = torch.zeros_like(b_pts)
    b_nrm[..., 2] = 1.0
    clade = torch.tensor([0], dtype=torch.long)
    reg = torch.tensor([1], dtype=torch.long)

    h_ax, x_cut = compute_anterior_cutoff(b_pts.squeeze(0).numpy(), q=0.35)
    assert h_ax == 1
    assert -0.8 < x_cut < 0.0

    with torch.no_grad():
        ectx = _prepare_exposure_ctx(
            b_pts, b_nrm, clade, reg, exposure_model=exp_model, anterior_exposure_guard=True, anterior_quantile=0.35
        )
        probs = _predict_external_exposure(exp_model, ectx, b_pts).squeeze(0).numpy()
    # Anterior points retain > 0 probability; posterior points are strictly zeroed
    assert np.all(probs[:2] > 0.0)
    assert np.all(probs[2:] == 0.0)


def test_ost143_containment_flags_bare_hindlegs_and_excess_exposed() -> None:
    # Skin sphere only wraps the anterior half (x <= 0), leaving posterior hindlegs (x in [0.5, 0.9]) bare
    skin = trimesh.creation.icosphere(subdivisions=3, radius=0.4)
    skin.apply_translation([-0.3, 0.0, 0.0])

    endo_front = np.linspace(-0.4, -0.2, 50)[:, None] * np.array([[1.0, 0.0, 0.0]])
    hindlegs = np.linspace(0.5, 0.9, 50)[:, None] * np.array([[1.0, 0.0, 0.0]])
    b_pts = np.vstack([endo_front, hindlegs])

    # With posterior guard (hindlegs p_exp=0), bare hindlegs MUST fail containment
    p_guarded = np.zeros(len(b_pts), dtype=np.float32)
    res_guarded = check_endoskeleton_containment(skin, b_pts, p_exposed=p_guarded, thresh=0.65)
    assert res_guarded["endo_containment_rate"] == 0.5
    assert res_guarded["status"] == "FAIL"

    # If >25% of points are flagged exposed (50%), status cannot PASS even if remaining endoskeleton is 100% inside
    p_leaked = np.concatenate([np.zeros(50), np.ones(50)]).astype(np.float32)
    res_leaked = check_endoskeleton_containment(skin, b_pts, p_exposed=p_leaked, thresh=0.65)
    assert res_leaked["status"] != "PASS"

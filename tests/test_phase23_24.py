"""Unit tests for Phase 23 (OST-039 CT intensity & Density/Material head) and Phase 24 (OST-040..041 preservation & scale tokens)."""

from __future__ import annotations

import numpy as np
import torch
import trimesh

from src.data.build_dataset import sample_specimen_npz
from src.data.extract_envelopes import normalize_ct_intensity, sample_density_at_world_pts
from src.data.traits import PRESERVATION_TO_ID
from src.model.hybrid_sdf import HybridHullEikonalSDF


def test_ct_intensity_normalization_and_density_fields() -> None:
    # 1. HU-calibrated volume
    hu_vol = np.full((16, 16, 16), -1000.0, dtype=np.float32)
    hu_vol[4:12, 4:12, 4:12] = 50.0     # soft tissue -> ~0.2
    hu_vol[6:10, 6:10, 6:10] = 1200.0   # cortical bone -> ~0.6
    hu_vol[7:9, 7:9, 7:9] = 3000.0      # enamel -> 1.0
    norm_hu, mode_hu = normalize_ct_intensity(hu_vol)
    assert mode_hu == "hu_calibrated"
    assert np.isclose(norm_hu[5, 5, 5], 0.2, atol=0.02)
    assert np.isclose(norm_hu[6, 6, 6], 0.6, atol=0.02)
    assert np.isclose(norm_hu[8, 8, 8], 1.0, atol=0.02)

    # 2. Relative-intensity micro-CT volume
    rel_vol = np.full((16, 16, 16), 100.0, dtype=np.float32)
    skin_m = np.zeros_like(rel_vol, dtype=bool)
    bone_m = np.zeros_like(rel_vol, dtype=bool)
    skin_m[4:12, 4:12, 4:12] = True
    bone_m[6:10, 6:10, 6:10] = True
    rel_vol[skin_m] = 500.0
    rel_vol[bone_m] = 2000.0
    norm_rel, mode_rel = normalize_ct_intensity(rel_vol, skin_mask=skin_m, bone_mask=bone_m)
    assert mode_rel == "relative_intensity"
    assert np.isclose(norm_rel[5, 5, 5], 0.2, atol=0.05)

    sampled = sample_density_at_world_pts(norm_hu, (1.0, 1.0, 1.0), np.array([[5.0, 5.0, 5.0]], dtype=np.float32))
    assert np.isclose(sampled[0], 0.2, atol=0.02)

    # 3. Mesh-only vs CT-density npz
    bone = trimesh.creation.icosphere(subdivisions=2, radius=0.4)
    skin = trimesh.creation.icosphere(subdivisions=2, radius=0.6)
    rng = np.random.default_rng(11)
    npz_mesh = sample_specimen_npz(
        bone, skin, n_bone=256, n_query=512, rng=rng,
        preservation_state="fresh_live", physical_scale_m=1.2,
    )
    assert bool(npz_mesh["has_density_gt"]) is False
    assert int(npz_mesh["preservation_state_id"]) == PRESERVATION_TO_ID["fresh_live"]
    assert bool(npz_mesh["has_physical_scale"]) is True
    assert np.isclose(float(npz_mesh["log_physical_scale"]), np.log(1.2), atol=1e-4)

    q_dens = np.full(512, 0.2, dtype=np.float32)
    npz_ct = sample_specimen_npz(bone, skin, n_bone=256, n_query=512, rng=rng, query_density=q_dens)
    assert bool(npz_ct["has_density_gt"]) is True
    assert np.all(npz_ct["query_material"] == 1)


def test_hybrid_density_material_and_preservation_scale_tokens() -> None:
    model = HybridHullEikonalSDF(d_model=64, nhead=4, num_encoder_layers=1, num_decoder_layers=1, dim_feedforward=128, num_tokens=32)
    bone = torch.randn(2, 64, 6)
    bone[..., 3:] = torch.nn.functional.normalize(bone[..., 3:], dim=-1)
    q = torch.randn(2, 16, 3)
    pred_sdf, ctx = model(
        bone,
        q,
        return_stats=True,
        preservation_state_ids=torch.tensor([1, 3]),
        log_physical_scale=torch.tensor([0.5, -1.2]),
        has_physical_scale=torch.tensor([True, False]),
    )
    assert pred_sdf.shape == (2, 16)
    assert ctx["pred_density"].shape == (2, 16)
    assert ctx["pred_material_logits"].shape == (2, 16, 4)
    assert ctx["pred_exposed_logits"].shape == (2, 16)


def test_ost074_compute_is_exposed_labels() -> None:
    from src.data.build_dataset import compute_is_exposed_labels

    bone_d = np.array([0.005, 0.005, 0.005, 0.050, 0.005], dtype=np.float32)
    sdf = np.array([0.002, 0.030, -0.050, -0.005, -0.005], dtype=np.float32)
    # 0: on surface & near bone -> exposed
    # 1: far outside skin in air (sdf=0.030) -> NOT exposed
    # 2: deep inside flesh (sdf=-0.050) -> NOT exposed
    # 3: near surface but far from bone -> NOT exposed geometrically
    # 4: on surface & near bone -> exposed
    exp_geom = compute_is_exposed_labels(bone_d, sdf, query_density=None)
    assert exp_geom.tolist() == [True, False, False, False, True]

    # Density-assisted exposure should catch enamel/keratin (~0.60 < 0.72) near surface, not far in air
    dens = np.array([0.20, 0.65, 0.65, 0.60, 0.20], dtype=np.float32)
    exp_dens = compute_is_exposed_labels(bone_d, sdf, query_density=dens)
    assert exp_dens.tolist() == [True, False, False, True, True]


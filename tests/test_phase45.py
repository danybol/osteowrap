"""Unit tests for Phase 45 (OST-133..137) code-review bugfixes and unified helpers."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import trimesh

from src.data.build_dataset import resolve_split_indices, synthetic_crop_specimen
from src.eval.qa_suite import (
    check_alpha_smoothness,
    check_cavity_bridging,
    check_endoskeleton_containment,
)
from src.model.checkpoint import (
    build_bbox_padded_grid,
    extract_mesh_from_sdf_grid,
    load_model_from_checkpoint,
)
from src.model.geometry import precompute_bridged_volume_rms
from src.model.hybrid_sdf import HybridHullEikonalSDF


def test_ost133_synthetic_crop_preserves_extra_query_label_alignment() -> None:
    rng = np.random.default_rng(45)
    # Elongated box along X so PCA primary axis is X
    bone_pts = np.column_stack([
        rng.uniform(-1.0, 1.0, 512),
        rng.uniform(-0.1, 0.1, 512),
        rng.uniform(-0.1, 0.1, 512),
    ]).astype(np.float32)
    bone_nrm = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (512, 1))
    q_pts = np.column_stack([
        rng.uniform(-1.0, 1.0, 1024),
        rng.uniform(-0.2, 0.2, 1024),
        rng.uniform(-0.2, 0.2, 1024),
    ]).astype(np.float32)
    q_sdf = (np.abs(q_pts[:, 1]) - 0.1).astype(np.float32)
    # Encode X-coordinate sign into q_exposed so any misalignment is immediately detectable
    q_exposed = (q_pts[:, 0] > 0.0).astype(np.float32)

    _, _, q_out, _, _, reg, _, sliced = synthetic_crop_specimen(
        bone_pts,
        bone_nrm,
        q_pts,
        q_sdf,
        rng=rng,
        extra_query_arrays={"q_exposed": q_exposed},
    )
    assert reg in ("head_neck", "thorax_pelvis", "tail", "full_body")
    expected = (q_out[:, 0] > 0.0).astype(np.float32)
    assert np.array_equal(sliced["q_exposed"], expected)


def test_ost133_exp_gate_active_with_bone_p_exposed() -> None:
    model = HybridHullEikonalSDF(
        d_model=64,
        nhead=4,
        num_encoder_layers=1,
        num_decoder_layers=1,
        dim_feedforward=128,
        num_tokens=32,
        bridged_grid_res=48,
        query_mode="two_stage_knn",
        zero_alpha=True,
        smin_fallback=True,
        use_exposed_exclusion=True,
    )
    model.eval()
    b_xyz = torch.randn(1, 64, 3) * 0.3
    b_xyz[0, 0] = torch.tensor([1.0, 0.0, 0.0])
    b_nrm = torch.zeros_like(b_xyz)
    b_nrm[..., 2] = 1.0
    bone_in = torch.cat([b_xyz, b_nrm], dim=-1)

    b_exp_hi = torch.zeros(1, 64)
    b_exp_hi[0, 0] = 1.0
    b_exp_lo = torch.zeros(1, 64)

    ctx_hi = model.encode_context(bone_in, bone_p_exposed=b_exp_hi, sample_z=False)
    ctx_lo = model.encode_context(bone_in, bone_p_exposed=b_exp_lo, sample_z=False)
    q = torch.tensor([[[1.0, 0.0, 0.0]]], dtype=torch.float32)
    _, aux_hi = model.decode_queries(ctx_hi, q, return_aux=True)
    _, aux_lo = model.decode_queries(ctx_lo, q, return_aux=True)
    assert aux_hi["thickness"].item() < 0.25 * aux_lo["thickness"].item()


def test_ost133_per_specimen_bridged_extent() -> None:
    # Specimen 0 is compact (max ~0.5), Specimen 1 is elongated (max ~4.0)
    b = torch.zeros(2, 64, 3)
    b[0] = torch.randn(64, 3) * 0.2
    b[1] = torch.randn(64, 3) * 0.2
    b[1, 0, 0] = 4.0
    pre = precompute_bridged_volume_rms(b, grid_res=32, flood_fill=False)
    assert len(pre["extents"]) == 2
    assert pre["extents"][0] < pre["extents"][1]


def test_ost134_case_insensitive_clade_holdout(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    specs = []
    for name, clade in [("sp1", "aves"), ("sp2", "Crocodylia"), ("sp3", "mammalia")]:
        (raw_dir / name).mkdir(parents=True)
        (raw_dir / name / "metadata.json").write_text(json.dumps({"clade": clade, "taxon": name}))
        specs.append(tmp_path / "meshes" / name)
    val_idx, _ = resolve_split_indices(specs, raw_dir, split_mode="clade_holdout", val_fraction=0.2, rng=np.random.default_rng(0))
    assert val_idx == {0, 1}


def test_ost135_unified_checkpoint_and_mc_extraction(tmp_path: Path) -> None:
    kwargs = {"d_model": 64, "nhead": 4, "num_encoder_layers": 1, "num_decoder_layers": 1, "dim_feedforward": 128, "num_tokens": 32, "query_mode": "two_stage_knn", "zero_alpha": True}
    m = HybridHullEikonalSDF(**kwargs)
    ckpt = tmp_path / "test_ckpt.pt"
    torch.save({"model_state_dict": m.state_dict(), "model_kwargs": kwargs, "arch": "hybrid_sdf"}, ckpt)

    loaded, arch, _ = load_model_from_checkpoint(ckpt, torch.device("cpu"))
    assert arch == "hybrid_sdf"
    assert getattr(loaded, "query_mode", None) == "two_stage_knn"
    assert getattr(loaded, "zero_alpha", False) is True

    pts, g_min, step = build_bbox_padded_grid(np.array([[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]], dtype=np.float32), grid_res=24, pad=0.45)
    sdf = (np.linalg.norm(pts, axis=1) - 0.5).reshape(24, 24, 24)
    mesh = extract_mesh_from_sdf_grid(sdf, g_min, step, smooth_sdf_sigma=0.35, taubin_iters=4)
    assert mesh is not None and mesh.is_watertight and len(mesh.faces) > 20


def test_ost136_qa_suite_zero_alpha_and_non_watertight() -> None:
    m = HybridHullEikonalSDF(d_model=64, nhead=4, num_encoder_layers=1, num_decoder_layers=1, dim_feedforward=128, num_tokens=32, zero_alpha=True)
    res_alpha = check_alpha_smoothness(m, {}, torch.device("cpu"), np.zeros((16, 3), dtype=np.float32))
    assert res_alpha["status"] == "PASS"

    # Non-watertight open sphere (missing 1 face) should still evaluate containment via signed_distance
    sphere = trimesh.creation.icosphere(subdivisions=2, radius=0.5)
    open_sphere = trimesh.Trimesh(vertices=sphere.vertices, faces=sphere.faces[:-1], process=False)
    assert not open_sphere.is_watertight
    b_pts = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]], dtype=np.float32)
    res_c = check_endoskeleton_containment(open_sphere, b_pts)
    assert res_c["endo_containment_rate"] == 1.0

    # Upright bird proxy in check_cavity_bridging
    bone = trimesh.creation.icosphere(subdivisions=2, radius=0.4)
    skin = trimesh.creation.icosphere(subdivisions=2, radius=0.6)
    res_cb = check_cavity_bridging(bone, skin)
    assert res_cb["torso_hull_fill_ratio"] > 0.9

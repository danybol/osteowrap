"""Unit and overfit tests for Phase 18 (OST-023) Surface Colour & Albedo Prediction."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
import torch
import trimesh

from color_head.build_albedo_dataset import (
    build_albedo_dataset,
    extract_surface_albedo,
    infer_clade_from_text,
    is_clean_animal_asset,
)
from color_head.infer_color import (
    export_colored_glb,
    predict_vertex_albedo,
    render_colored_preview,
)
from color_head.model import (
    SurfaceColourTransformer,
    albedo_loss,
    apply_conditioning_dropout,
)


def _make_countershaded_textured_sphere() -> trimesh.Trimesh:
    mesh = trimesh.creation.icosphere(subdivisions=2, radius=2.0)
    mesh.apply_translation([3.0, -1.0, 2.0])

    # Spherical UVs: v=1 at +z (dorsal), v=0 at -z (ventral)
    centered = mesh.vertices - mesh.vertices.mean(axis=0)
    r = np.linalg.norm(centered, axis=1, keepdims=True)
    u = (np.arctan2(centered[:, 1], centered[:, 0]) / (2.0 * np.pi)) % 1.0
    v = np.clip((centered[:, 2:3] / np.maximum(r, 1e-6) + 1.0) * 0.5, 0.0, 1.0)[:, 0]
    uv = np.stack([u, v], axis=-1).astype(np.float32)

    # Procedural albedo texture: top rows (v -> 1, y=0) dark forest green, bottom rows (v -> 0, y=H-1) light tan
    h, w = 64, 64
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    for y in range(h):
        t = 1.0 - (y / (h - 1))  # 1 at top (dorsal), 0 at bottom (ventral)
        arr[y, :, 0] = int(round((0.85 - 0.65 * t) * 255))
        arr[y, :, 1] = int(round((0.80 - 0.35 * t) * 255))
        arr[y, :, 2] = int(round((0.65 - 0.45 * t) * 255))
    tex = Image.fromarray(arr, mode="RGB")

    mat = trimesh.visual.material.PBRMaterial(baseColorTexture=tex)
    mesh.visual = trimesh.visual.TextureVisuals(uv=uv, material=mat)
    return mesh


def test_objaverse_filter_and_clade() -> None:
    assert is_clean_animal_asset({"name": "Nile Crocodile", "num_objects": 1, "objaverse_pp_quality": 0.9})
    assert not is_clean_animal_asset({"name": "Cartoon Dino Toy", "num_objects": 1})
    assert not is_clean_animal_asset({"name": "Crocodile", "is_multi_object": True})
    assert not is_clean_animal_asset({"name": "Iguana", "objaverse_pp_quality": 0.2})

    assert infer_clade_from_text("American Alligator") == "crocodylia"
    assert infer_clade_from_text("Golden Eagle") == "aves"
    assert infer_clade_from_text("Green Iguana") == "squamata"


def test_barycentric_albedo_sampling_and_dataset_builder(tmp_path: Path) -> None:
    mesh = _make_countershaded_textured_sphere()
    sample = extract_surface_albedo(mesh, n_points=1024, seed=42)

    assert sample["surface_points"].shape == (1024, 3)
    assert sample["surface_normals"].shape == (1024, 3)
    assert sample["surface_albedo"].shape == (1024, 3)
    assert np.linalg.norm(sample["surface_points"], axis=1).max() <= 1.001
    assert 0.0 <= sample["surface_albedo"].min() <= sample["surface_albedo"].max() <= 1.0

    # Dorsal (z > 0.4) should be darker in R than ventral (z < -0.4)
    dorsal = sample["surface_albedo"][sample["surface_points"][:, 2] > 0.4]
    ventral = sample["surface_albedo"][sample["surface_points"][:, 2] < -0.4]
    assert dorsal[:, 0].mean() < ventral[:, 0].mean() - 0.2

    # End-to-end directory dataset builder
    raw_dir = tmp_path / "raw"
    spec_dir = raw_dir / "croc_01"
    spec_dir.mkdir(parents=True)
    mesh.export(spec_dir / "croc.glb")
    (spec_dir / "metadata.json").write_text('{"name": "Alligator", "taxon": "Alligator_mississippiensis", "num_objects": 1}')

    out_dir = tmp_path / "npz"
    counts = build_albedo_dataset(raw_dir, out_dir, n_points=512, val_fraction=0.0, seed=42)
    assert counts["processed"] == 1
    assert counts["train"] == 1
    npz_data = np.load(out_dir / "train" / "croc_01.npz")
    assert int(npz_data["clade_id"]) == 2  # crocodylia
    assert npz_data["trait_ids"].shape == (5,)


def test_surface_colour_transformer_budget_and_dropout() -> None:
    model = SurfaceColourTransformer()
    n_params = model.count_parameters()
    assert 5_000_000 <= n_params <= 15_000_000

    surf_in = torch.randn(2, 256, 6)
    q_in = torch.randn(2, 128, 6)
    clade_ids = torch.tensor([2, 1], dtype=torch.long)
    trait_ids = torch.tensor([[3, 1, 1, 3, 4], [1, 2, 3, 2, 2]], dtype=torch.long)

    out = model(surf_in, q_in, clade_ids=clade_ids, trait_ids=trait_ids)
    assert out.shape == (2, 128, 3)
    assert 0.0 <= float(out.min()) <= float(out.max()) <= 1.0

    torch.manual_seed(0)
    c_drop, t_drop = apply_conditioning_dropout(
        torch.ones(100, dtype=torch.long),
        torch.ones((100, 5), dtype=torch.long),
        dropout_prob=0.3,
    )
    assert 10 < int((c_drop == 0).sum()) < 50
    assert 80 < int((t_drop == 0).sum()) < 220


def test_single_specimen_overfit_and_glb_export(tmp_path: Path) -> None:
    torch.manual_seed(0)
    mesh = _make_countershaded_textured_sphere()
    sample = extract_surface_albedo(mesh, n_points=512, seed=42)

    surf_in = torch.from_numpy(
        np.concatenate([sample["surface_points"], sample["surface_normals"]], axis=-1)
    ).unsqueeze(0)
    target_rgb = torch.from_numpy(sample["surface_albedo"]).unsqueeze(0)

    model = SurfaceColourTransformer(
        d_model=64,
        nhead=4,
        num_encoder_layers=2,
        num_decoder_layers=1,
        dim_feedforward=128,
        num_tokens=128,
    )
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    initial_loss = None
    final_loss = None
    for _ in range(100):
        opt.zero_grad()
        pred = model(surf_in, surf_in)
        loss = albedo_loss(pred, target_rgb)
        loss.backward()
        opt.step()
        if initial_loss is None:
            initial_loss = float(loss.item())
        final_loss = float(loss.item())

    assert initial_loss is not None and final_loss is not None
    assert final_loss < initial_loss * 0.35

    v_rgb = predict_vertex_albedo(mesh, model, clade="crocodylia", n_context=256)
    assert v_rgb.shape == (len(mesh.vertices), 3)

    out_glb = tmp_path / "colored_skin.glb"
    out_png = tmp_path / "colored_preview.png"
    export_colored_glb(mesh, v_rgb, out_glb)
    render_colored_preview(mesh, v_rgb, out_png)

    assert out_glb.exists() and out_glb.stat().st_size > 100
    assert out_png.exists() and out_png.stat().st_size > 1000

    reloaded = trimesh.load(out_glb, force="mesh")
    assert hasattr(reloaded.visual, "vertex_colors")
    assert len(reloaded.visual.vertex_colors) == len(mesh.vertices)

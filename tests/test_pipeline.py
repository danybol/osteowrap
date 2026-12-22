"""Unit tests: normalization, dataset sampling, model shapes, and single-specimen overfit."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from skimage.measure import marching_cubes
import torch
import trimesh

from src.data.build_dataset import normalize_pair, sample_specimen_npz
from src.model.losses import chamfer_distance, clamped_sdf_loss
from src.model.network import OsteoWrapNet
from src.model.transformer import CrossAttentionSDFTransformer


def test_normalize_and_sample_shapes() -> None:
    bone = trimesh.creation.icosphere(subdivisions=2, radius=2.5)
    bone.apply_translation([10.0, -5.0, 3.0])
    skin = trimesh.creation.icosphere(subdivisions=2, radius=3.5)
    skin.apply_translation([10.0, -5.0, 3.0])

    b_norm, s_norm, _, radius = normalize_pair(bone, skin)
    assert abs(radius - 2.5) < 1e-3
    assert np.linalg.norm(b_norm.vertices, axis=1).max() <= 1.001

    sample = sample_specimen_npz(b_norm, s_norm, n_bone=512, n_query=1024)
    assert sample["bone_points"].shape == (512, 3)
    assert sample["bone_normals"].shape == (512, 3)
    assert sample["query_points"].shape == (1024, 3)
    assert sample["query_sdf"].shape == (1024,)
    assert sample["query_occ"].shape == (1024,)
    # Inside flesh should have negative SDF and occ == 1
    inside = sample["query_occ"] > 0.5
    assert inside.any() and (~inside).any()
    assert np.all(sample["query_sdf"][inside] < 0.0)


def test_model_param_budget_and_overfit_marching_cubes() -> None:
    torch.manual_seed(0)
    bone = trimesh.creation.icosphere(subdivisions=2, radius=0.6)
    skin = trimesh.creation.icosphere(subdivisions=3, radius=0.9)
    b_norm, s_norm, _, _ = normalize_pair(bone, skin)
    sample = sample_specimen_npz(b_norm, s_norm, n_bone=512, n_query=2048)

    bone_in = torch.from_numpy(
        np.concatenate([sample["bone_points"], sample["bone_normals"]], axis=-1)
    ).unsqueeze(0)
    q_pts = torch.from_numpy(sample["query_points"]).unsqueeze(0)
    q_sdf = torch.from_numpy(sample["query_sdf"]).unsqueeze(0)

    model = OsteoWrapNet(latent_dim=64, local_k=12, hidden_dim=128, num_anchors=128)
    assert model.count_parameters() < 20_000_000

    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    initial_loss = None
    final_loss = None
    for _ in range(200):
        opt.zero_grad()
        pred = model(bone_in, q_pts)
        loss = clamped_sdf_loss(pred, q_sdf, clamp_val=0.2)
        loss.backward()
        opt.step()
        if initial_loss is None:
            initial_loss = float(loss.item())
        final_loss = float(loss.item())

    assert initial_loss is not None and final_loss is not None
    assert final_loss < initial_loss * 0.35

    # Reconstruct skin via marching cubes on a 24^3 grid
    grid = np.linspace(-1.8, 1.8, 24, dtype=np.float32)
    xx, yy, zz = np.meshgrid(grid, grid, grid, indexing="ij")
    pts = np.stack([xx, yy, zz], axis=-1).reshape(1, -1, 3)
    with torch.no_grad():
        sdf_grid = model(bone_in, torch.from_numpy(pts)).reshape(24, 24, 24).numpy()

    assert sdf_grid.min() < 0.0 < sdf_grid.max()
    verts, faces, _, _ = marching_cubes(sdf_grid, level=0.0)
    assert len(verts) > 50 and len(faces) > 50

    cd = chamfer_distance(
        torch.from_numpy(b_norm.sample(256).astype(np.float32)).unsqueeze(0),
        torch.from_numpy(s_norm.sample(256).astype(np.float32)).unsqueeze(0),
    )
    assert float(cd.item()) > 0.0


def test_transformer_param_budget_and_forward() -> None:
    from src.data.traits import encode_traits, resolve_traits

    model = CrossAttentionSDFTransformer()
    n_params = model.count_parameters()
    assert 5_000_000 <= n_params <= 15_000_000
    bone_in = torch.randn(1, 512, 6)
    q_pts = torch.randn(1, 256, 3)
    res = resolve_traits("Alligator_mississippiensis", "crocodylia")
    trait_ids = torch.tensor([encode_traits(res["traits"])], dtype=torch.long)
    clade_ids = torch.tensor([2], dtype=torch.long)
    out = model(bone_in, q_pts, clade_ids=clade_ids, trait_ids=trait_ids)
    assert out.shape == (1, 256)
    out_unk = model(bone_in, q_pts)
    assert out_unk.shape == (1, 256)
    assert not torch.allclose(out, out_unk)


def test_asymmetric_loss_and_bridged_high_density() -> None:
    target = torch.tensor([[-0.10, -0.10]])
    pred_under = torch.tensor([[-0.02, -0.02]])  # under-predicted inside GT flesh
    pred_over = torch.tensor([[-0.18, -0.18]])   # over-predicted by same delta
    loss_under = clamped_sdf_loss(pred_under, target, under_weight=2.0)
    loss_over = clamped_sdf_loss(pred_over, target, under_weight=2.0)
    assert float(loss_under.item()) > float(loss_over.item()) * 1.5

    # Percentile-radius normalization
    bone = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
    skin = trimesh.creation.icosphere(subdivisions=2, radius=1.4)
    _, _, _, r95 = normalize_pair(bone, skin, radius_percentile=95.0)
    assert abs(r95 - 1.0) < 1e-3

    # High-density bone points (8192) with bridged residual
    model = CrossAttentionSDFTransformer(num_tokens=1024, use_bridged_residual=True)
    assert 5_000_000 <= model.count_parameters() <= 15_000_000
    bone_dense = torch.randn(1, 8192, 6) * 0.5
    q_pts = torch.randn(1, 128, 3) * 0.5
    out = model(bone_dense, q_pts)
    assert out.shape == (1, 128)


def test_reveal_spin_gif(tmp_path: Path) -> None:
    from PIL import Image
    from src.visualize import build_reveal_spin_gif

    bone = trimesh.creation.icosphere(subdivisions=1, radius=0.4)
    skin = trimesh.creation.icosphere(subdivisions=1, radius=0.6)
    bone_p = tmp_path / "bone.ply"
    skin_p = tmp_path / "skin.ply"
    out_gif = tmp_path / "reveal.gif"
    bone.export(bone_p)
    skin.export(skin_p)

    res = build_reveal_spin_gif(
        out_gif=out_gif,
        bone_path=bone_p,
        env_path=skin_p,
        taubin_iters=0,
        title="TestDino",
        palette="trex",
        n_skel=2,
        n_reveal=2,
        n_solidify=2,
        n_orbit=2,
        subdivide_skin=False,
    )
    assert res.exists()
    with Image.open(res) as im:
        assert getattr(im, "n_frames", 1) == 8


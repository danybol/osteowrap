"""Phase 49 (OST-148) unit tests for UNetMacroSDF: voxelization, Eikonal gradient flow, and base-field independence."""

from __future__ import annotations

from pathlib import Path

import torch

from src.model.checkpoint import load_model_from_checkpoint
from src.model.losses import eikonal_loss
from src.model.unet_macro_sdf import UNetMacroSDF, trilinear_sample_3d, voxelize_skeleton_rms


def _make_sphere_bone(n_pts: int = 256, radius: float = 0.5) -> torch.Tensor:
    phi = torch.linspace(0.0, 2.0 * torch.pi, n_pts)
    z = torch.linspace(-0.8, 0.8, n_pts)
    r_xy = torch.sqrt((1.0 - z**2).clamp(min=0.05))
    x = radius * r_xy * torch.cos(phi)
    y = radius * r_xy * torch.sin(phi)
    pts = torch.stack([x, y, z * radius], dim=-1)
    nrm = pts / pts.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    return torch.cat([pts, nrm], dim=-1).unsqueeze(0)  # (1, N, 6)


def test_voxelization_occupancy_and_udist() -> None:
    bone_in = _make_sphere_bone(256)
    vox, extents = voxelize_skeleton_rms(bone_in[..., :3], grid_res=48)
    assert vox.shape == (1, 2, 48, 48, 48)
    assert len(extents) == 1 and extents[0] >= 2.6
    occ = vox[0, 0]
    udist = vox[0, 1]
    assert occ.min() >= 0.0 and occ.max() <= 1.0
    assert occ.sum() > 10.0
    assert udist.min() >= 0.0
    # Occupied voxels must have much smaller unsigned distance than far corner voxels
    assert float(udist[occ > 0.5].mean()) < float(udist[0, 0, 0])


def test_trilinear_sample_and_eikonal_second_order_grad_flow() -> None:
    torch.manual_seed(42)
    model = UNetMacroSDF(grid_res=48, base_channels=16, macro_feat_dim=16)
    assert model.count_parameters() < 20_000_000

    bone_in = _make_sphere_bone(256)
    q = (torch.rand(1, 64, 3) * 1.4 - 0.7).requires_grad_(True)
    pred_sdf, ctx = model(bone_in, q, return_stats=True)
    assert pred_sdf.shape == (1, 64)
    assert ctx["macro_sdf_grid"].shape == (1, 1, 48, 48, 48)

    l_eik = eikonal_loss(pred_sdf, q)
    assert torch.isfinite(l_eik)
    (pred_sdf.abs().mean() + 0.05 * l_eik).backward()

    # Verify gradients flow to BOTH 3D U-Net weights and local refinement head
    unet_grad = model.macro_sdf_head.weight.grad
    enc_grad = model.enc1.net[0].weight.grad
    refine_grad = model.refine_trunk[0].weight.grad
    assert unet_grad is not None and unet_grad.abs().sum() > 0
    assert enc_grad is not None and enc_grad.abs().sum() > 0
    assert refine_grad is not None and refine_grad.abs().sum() > 0


def test_base_field_independence_from_dbone() -> None:
    torch.manual_seed(7)
    model = UNetMacroSDF(grid_res=48, base_channels=16, macro_feat_dim=16)
    model.eval()
    bone_in = _make_sphere_bone(256)
    q = torch.rand(1, 32, 3) * 1.2 - 0.6

    with torch.no_grad():
        ctx = model.encode_context(bone_in)
        sdf_before, aux_before = model.decode_queries(ctx, q, return_aux=True)

        # Shift the 3D U-Net macro_sdf_grid by +0.25 RMS: pred_sdf must shift by exactly +0.25 * rms
        # because macro_sdf is the sole base field (refine_head only depends on macro_feat + local_knn).
        ctx_shifted = dict(ctx)
        ctx_shifted["macro_sdf_grid"] = ctx["macro_sdf_grid"] + 0.25
        sdf_after, aux_after = model.decode_queries(ctx_shifted, q, return_aux=True)

        expected_delta = 0.25 * ctx["rms"].squeeze(-1)
        assert torch.allclose(sdf_after - sdf_before, expected_delta, atol=1e-5)
        assert torch.allclose(aux_after["refine_delta"], aux_before["refine_delta"], atol=1e-6)


def test_hard_exclude_tau_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    model = UNetMacroSDF(grid_res=48, base_channels=16, macro_feat_dim=16)
    model.eval()
    bone_in = _make_sphere_bone(128)
    bone_exp = torch.zeros(1, 128)
    bone_exp[:, :32] = 0.90  # Mark first 32 points as exposed

    with torch.no_grad():
        ctx = model.encode_context(bone_in, bone_p_exposed=bone_exp)
        # Force negative macro_sdf everywhere to verify hard_exclude_tau clamps near exposed points >= +0.002 * rms
        ctx["macro_sdf_grid"] = torch.full_like(ctx["macro_sdf_grid"], -0.20)
        q_exp = bone_in[:, :16, :3].clone()
        sdf_exp = model.decode_queries(ctx, q_exp, hard_exclude_tau=0.65)
        assert bool((sdf_exp > 0.0).all())

    ckpt_path = tmp_path / "unet_macro.pt"
    torch.save(
        {
            "arch": "unet_macro_sdf",
            "model_kwargs": {"grid_res": 48, "base_channels": 16, "macro_feat_dim": 16},
            "model_state_dict": model.state_dict(),
        },
        ckpt_path,
    )
    loaded, arch, _ = load_model_from_checkpoint(ckpt_path, torch.device("cpu"))
    assert arch == "unet_macro_sdf"
    assert isinstance(loaded, UNetMacroSDF)

"""Run zero-shot soft-tissue envelope inference on a dinosaur skeleton mesh."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import trimesh

from src.data.traits import PRESERVATION_STATES, REGION_TO_ID, TRAIT_KEYS, encode_traits
from src.model.checkpoint import (
    build_bbox_padded_grid,
    extract_mesh_from_sdf_grid,
    load_model_from_checkpoint,
)
from src.model.transformer import CLADE_TO_ID


def render_side_by_side(
    bone_mesh: trimesh.Trimesh,
    env_mesh: trimesh.Trimesh,
    out_png: Path,
    title: str = "Zero-Shot Dinosaur Envelope",
) -> None:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    b_pts = bone_mesh.sample(4000)
    e_pts = env_mesh.sample(4000)

    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    axes[0].scatter(b_pts[:, 0], b_pts[:, 2], s=1.5, c="#374151", alpha=0.7)
    axes[0].set_title("Raw Skeleton (XZ)")
    axes[0].set_aspect("equal")
    axes[0].axis("off")

    axes[1].scatter(e_pts[:, 0], e_pts[:, 2], s=1.5, c="#3b82f6", alpha=0.25, label="predicted flesh")
    axes[1].scatter(b_pts[:, 0], b_pts[:, 2], s=1.5, c="#ef4444", alpha=0.6, label="skeleton")
    axes[1].set_title("Predicted Soft-Tissue Envelope (XZ)")
    axes[1].set_aspect("equal")
    axes[1].axis("off")
    axes[1].legend(loc="upper right", markerscale=4)

    fig.suptitle(title, fontsize=13)
    plt.tight_layout()
    plt.savefig(out_png, dpi=160)
    plt.close(fig)


def infer_mesh(
    mesh_path: Path,
    ckpt_path: Path,
    out_ply: Path,
    out_png: Path,
    grid_res: int = 160,
    arch: str = "hybrid_sdf",
    clade: str = "unknown",
    traits: dict[str, str] | None = None,
    smooth_sdf_sigma: float = 0.35,
    taubin_iters: int = 4,
    smin_fallback: bool = False,
    smin_k: float = 0.08,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bone_mesh = trimesh.load(mesh_path, force="mesh")
    centroid = bone_mesh.vertices.mean(axis=0)
    radius = float(np.linalg.norm(bone_mesh.vertices - centroid, axis=1).max())
    if radius < 1e-6:
        raise ValueError(f"Degenerate bone mesh with zero radius: {mesh_path}")

    b_norm = bone_mesh.copy()
    b_norm.vertices = (bone_mesh.vertices - centroid) / radius
    b_pts, b_fidx = trimesh.sample.sample_surface(b_norm, 8192)
    b_nrm = np.nan_to_num(b_norm.face_normals[b_fidx], nan=0.0)
    bone_in = torch.from_numpy(np.concatenate([b_pts, b_nrm], axis=-1).astype(np.float32)).unsqueeze(0).to(device)
    clade_id = torch.tensor([CLADE_TO_ID.get(clade.lower(), 0)], dtype=torch.long, device=device)
    trait_ids = torch.tensor([encode_traits(traits)], dtype=torch.long, device=device)
    reg_id = torch.tensor([REGION_TO_ID["full_body"]], dtype=torch.long, device=device)
    pres_id = torch.tensor([PRESERVATION_STATES.index("fresh_live")], dtype=torch.long, device=device)

    model, resolved_arch, _ = load_model_from_checkpoint(ckpt_path, device, arch=arch)
    if smin_fallback and hasattr(model, "smin_fallback"):
        model.smin_fallback = True
        model.smin_k = float(smin_k)

    pts, g_min, step = build_bbox_padded_grid(b_norm.vertices, grid_res=grid_res, pad=0.45)

    preds = []
    with torch.no_grad():
        if resolved_arch in ("cvae_sdf", "hybrid_sdf", "shell_sdf"):
            enc_kw: dict[str, torch.Tensor | bool] = {"clade_ids": clade_id, "trait_ids": trait_ids, "sample_z": False}
            if resolved_arch in ("hybrid_sdf", "shell_sdf"):
                enc_kw["body_region_ids"] = reg_id
                enc_kw["preservation_state_ids"] = pres_id
            ctx = model.encode_context(bone_in, **enc_kw)
        for i in range(0, len(pts), 8192):
            chunk = torch.from_numpy(pts[i : i + 8192]).unsqueeze(0).to(device)
            if resolved_arch in ("cvae_sdf", "hybrid_sdf", "shell_sdf"):
                preds.append(model.decode_queries(ctx, chunk).squeeze(0).cpu().numpy())
            elif resolved_arch == "transformer":
                preds.append(model(bone_in, chunk, clade_ids=clade_id, trait_ids=trait_ids).squeeze(0).cpu().numpy())
            else:
                preds.append(model(bone_in, chunk).squeeze(0).cpu().numpy())
    sdf_grid = np.concatenate(preds, axis=0).reshape(grid_res, grid_res, grid_res)
    env_mesh = extract_mesh_from_sdf_grid(
        sdf_grid,
        grid_min=g_min,
        step=step,
        smooth_sdf_sigma=smooth_sdf_sigma,
        taubin_iters=taubin_iters,
        prune_islands=True,
    )
    if env_mesh is None:
        raise RuntimeError(
            f"Predicted SDF grid does not cross 0.0 (range [{sdf_grid.min():.4f}, {sdf_grid.max():.4f}])."
        )
    env_mesh.vertices = env_mesh.vertices * radius + centroid
    out_ply.parent.mkdir(parents=True, exist_ok=True)
    env_mesh.export(out_ply)
    trait_desc = ", ".join(f"{k}={v}" for k, v in (traits or {}).items() if v != "unknown")
    subtitle = f"{clade}; {trait_desc}" if trait_desc else clade
    render_side_by_side(bone_mesh, env_mesh, out_png, title=f"{mesh_path.stem} ({subtitle})")
    print(f"Exported {out_ply} and {out_png}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mesh", required=True)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--arch", choices=["pointnet", "transformer", "cvae_sdf", "hybrid_sdf", "shell_sdf"], default="hybrid_sdf")
    parser.add_argument("--clade", default="unknown", help="Clade prior: unknown, aves, crocodylia, squamata, amphibia, mammalia, testudines")
    parser.add_argument("--habitat", default="unknown")
    parser.add_argument("--climate", default="unknown")
    parser.add_argument("--diet", default="unknown")
    parser.add_argument("--posture", default="unknown")
    parser.add_argument("--size-tier", default="unknown")
    parser.add_argument("--traits-preset", choices=["none", "triceratops"], default="none")
    parser.add_argument("--out-ply", default="outputs/dino_envelope.ply")
    parser.add_argument("--out-png", default="outputs/dino_side_by_side.png")
    parser.add_argument("--grid-res", type=int, default=160)
    parser.add_argument("--smooth-sdf-sigma", type=float, default=0.35)
    parser.add_argument("--taubin-iters", type=int, default=4)
    parser.add_argument("--smin-fallback", action="store_true")
    parser.add_argument("--smin-k", type=float, default=0.08)
    args = parser.parse_args()
    traits = {k: "unknown" for k in TRAIT_KEYS}
    if args.traits_preset == "triceratops":
        traits = {
            "habitat": "terrestrial",
            "climate": "temperate",
            "diet": "herbivore",
            "posture": "quadruped",
            "size_tier": "giant",
        }
    for k, val in [
        ("habitat", args.habitat),
        ("climate", args.climate),
        ("diet", args.diet),
        ("posture", args.posture),
        ("size_tier", args.size_tier),
    ]:
        if val != "unknown":
            traits[k] = val
    infer_mesh(
        Path(args.mesh),
        Path(args.ckpt),
        Path(args.out_ply),
        Path(args.out_png),
        args.grid_res,
        args.arch,
        args.clade,
        traits=traits,
        smooth_sdf_sigma=args.smooth_sdf_sigma,
        taubin_iters=args.taubin_iters,
        smin_fallback=args.smin_fallback,
        smin_k=args.smin_k,
    )


if __name__ == "__main__":
    main()

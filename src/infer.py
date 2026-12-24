"""Run zero-shot soft-tissue envelope inference on a dinosaur skeleton mesh."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from skimage.measure import marching_cubes
import torch
import trimesh

from src.data.traits import TRAIT_KEYS, encode_traits
from src.model.cvae_sdf import CVAEEikonalSDF
from src.model.hybrid_sdf import HybridHullEikonalSDF
from src.model.network import OsteoWrapNet
from src.model.transformer import CLADE_TO_ID, CrossAttentionSDFTransformer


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
    grid_res: int = 144,
    arch: str = "transformer",
    clade: str = "unknown",
    traits: dict[str, str] | None = None,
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

    if arch == "transformer":
        model: torch.nn.Module = CrossAttentionSDFTransformer().to(device)
    elif arch == "cvae_sdf":
        model = CVAEEikonalSDF().to(device)
    elif arch == "hybrid_sdf":
        model = HybridHullEikonalSDF().to(device)
    else:
        model = OsteoWrapNet().to(device)
    state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state["model_state_dict"])
    model.eval()

    b_center = 0.5 * (b_norm.bounds[0] + b_norm.bounds[1])
    half_span = float((b_norm.bounds[1] - b_norm.bounds[0]).max()) * 0.5 + 0.45
    gx = np.linspace(b_center[0] - half_span, b_center[0] + half_span, grid_res, dtype=np.float32)
    gy = np.linspace(b_center[1] - half_span, b_center[1] + half_span, grid_res, dtype=np.float32)
    gz = np.linspace(b_center[2] - half_span, b_center[2] + half_span, grid_res, dtype=np.float32)
    xx, yy, zz = np.meshgrid(gx, gy, gz, indexing="ij")
    pts = np.stack([xx, yy, zz], axis=-1).reshape(-1, 3)

    preds = []
    with torch.no_grad():
        if arch in ("cvae_sdf", "hybrid_sdf"):
            ctx = model.encode_context(bone_in, clade_ids=clade_id, trait_ids=trait_ids, sample_z=False)
        for i in range(0, len(pts), 4096):
            chunk = torch.from_numpy(pts[i : i + 4096]).unsqueeze(0).to(device)
            if arch in ("cvae_sdf", "hybrid_sdf"):
                preds.append(model.decode_queries(ctx, chunk).squeeze(0).cpu().numpy())
            elif arch == "transformer":
                preds.append(model(bone_in, chunk, clade_ids=clade_id, trait_ids=trait_ids).squeeze(0).cpu().numpy())
            else:
                preds.append(model(bone_in, chunk).squeeze(0).cpu().numpy())
    sdf_grid = np.concatenate(preds, axis=0).reshape(grid_res, grid_res, grid_res)
    from scipy.ndimage import binary_fill_holes, gaussian_filter
    sdf_grid = gaussian_filter(sdf_grid, sigma=0.75)
    inside = sdf_grid <= 0.0
    hollow_air = binary_fill_holes(inside) & (~inside)
    if np.any(hollow_air):
        sdf_grid = np.where(hollow_air, -np.maximum(np.abs(sdf_grid), 0.01), sdf_grid)

    if not (sdf_grid.min() < 0.0 < sdf_grid.max()):
        raise RuntimeError(
            f"Predicted SDF grid does not cross 0.0 (range [{sdf_grid.min():.4f}, {sdf_grid.max():.4f}])."
        )
    pad_val = float(max(sdf_grid.max(), 0.05))
    sdf_padded = np.pad(sdf_grid, 1, mode="constant", constant_values=pad_val)
    verts, faces, _, _ = marching_cubes(sdf_padded, level=0.0)
    step = (2.0 * half_span) / (grid_res - 1)
    verts_norm = (verts - 1.0) * step + np.array([gx[0], gy[0], gz[0]], dtype=np.float32)
    verts_world = verts_norm * radius + centroid

    env_mesh = trimesh.Trimesh(vertices=verts_world, faces=faces, process=True)
    comps = env_mesh.split(only_watertight=False)
    if len(comps) > 1:
        vols = [float(abs(c.volume)) if c.is_watertight else float(abs(c.area) * 1e-3) for c in comps]
        env_mesh = comps[int(np.argmax(vols))]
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
    parser.add_argument("--arch", choices=["pointnet", "transformer", "cvae_sdf", "hybrid_sdf"], default="hybrid_sdf")
    parser.add_argument("--clade", default="unknown", help="Clade prior: unknown, aves, crocodylia, squamata, amphibia")
    parser.add_argument("--habitat", default="unknown")
    parser.add_argument("--climate", default="unknown")
    parser.add_argument("--diet", default="unknown")
    parser.add_argument("--posture", default="unknown")
    parser.add_argument("--size-tier", default="unknown")
    parser.add_argument("--traits-preset", choices=["none", "triceratops"], default="none")
    parser.add_argument("--out-ply", default="outputs/dino_envelope.ply")
    parser.add_argument("--out-png", default="outputs/dino_side_by_side.png")
    parser.add_argument("--grid-res", type=int, default=144)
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
    )


if __name__ == "__main__":
    main()

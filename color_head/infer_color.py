"""Stage 2 inference: predict per-vertex albedo on skin_pred.ply and export seam-free coloured .glb & PNG."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
import torch
import trimesh
from trimesh import smoothing

from color_head.build_albedo_dataset import normalize_mesh
from color_head.model import SurfaceColourTransformer
from src.data.traits import TRAIT_KEYS, encode_traits
from src.model.transformer import CLADE_TO_ID


def smooth_skin_mesh(skin_mesh: trimesh.Trimesh, taubin_iters: int = 12) -> trimesh.Trimesh:
    """Apply Taubin smoothing to remove marching-cubes voxel stair-stepping while preserving volume."""
    out = skin_mesh.copy()
    if taubin_iters > 0 and len(out.vertices) > 0 and len(out.faces) > 0:
        smoothing.filter_taubin(out, lamb=0.5, nu=-0.53, iterations=taubin_iters)
    return out


def predict_vertex_albedo(
    skin_mesh: trimesh.Trimesh,
    model: SurfaceColourTransformer,
    clade: str = "unknown",
    traits: dict[str, str] | None = None,
    n_context: int = 8192,
    chunk_size: int = 4096,
    device: torch.device | None = None,
) -> np.ndarray:
    """Evaluate SurfaceColourTransformer on every vertex of skin_mesh to avoid UV seam artifacts."""
    device = device or next(model.parameters()).device
    normed, _, _ = normalize_mesh(skin_mesh)

    ctx_pts, ctx_fidx = trimesh.sample.sample_surface(normed, n_context)
    ctx_nrm = np.nan_to_num(normed.face_normals[ctx_fidx], nan=0.0)
    surf_in = (
        torch.from_numpy(np.concatenate([ctx_pts, ctx_nrm], axis=-1).astype(np.float32))
        .unsqueeze(0)
        .to(device)
    )

    v_xyz = normed.vertices.astype(np.float32)
    v_nrm = np.nan_to_num(normed.vertex_normals, nan=0.0).astype(np.float32)
    v_in = np.concatenate([v_xyz, v_nrm], axis=-1)

    clade_id = torch.tensor([CLADE_TO_ID.get(clade.lower(), 0)], dtype=torch.long, device=device)
    trait_ids = torch.tensor([encode_traits(traits)], dtype=torch.long, device=device)

    model.eval()
    preds = []
    with torch.no_grad():
        tokens = model.encode_surface(surf_in, clade_ids=clade_id, trait_ids=trait_ids)
        for i in range(0, len(v_in), chunk_size):
            q = torch.from_numpy(v_in[i : i + chunk_size]).unsqueeze(0).to(device)
            preds.append(model.decode_queries(q, tokens).squeeze(0).cpu().numpy())

    return np.clip(np.concatenate(preds, axis=0), 0.0, 1.0).astype(np.float32)


def export_colored_glb(
    skin_mesh: trimesh.Trimesh,
    vertex_rgb: np.ndarray,
    out_glb: Path,
    bone_mesh: trimesh.Trimesh | None = None,
) -> None:
    """Export seam-free vertex-coloured .glb (plus optional skeleton node)."""
    if len(vertex_rgb) != len(skin_mesh.vertices):
        raise ValueError(f"Expected {len(skin_mesh.vertices)} vertex colours, got {len(vertex_rgb)}")

    rgba = np.zeros((len(skin_mesh.vertices), 4), dtype=np.uint8)
    rgba[:, :3] = np.clip(np.round(vertex_rgb * 255.0), 0, 255).astype(np.uint8)
    rgba[:, 3] = 255

    skin_c = skin_mesh.copy()
    skin_c.visual = trimesh.visual.ColorVisuals(mesh=skin_c, vertex_colors=rgba)

    out_glb.parent.mkdir(parents=True, exist_ok=True)
    if bone_mesh is not None:
        bone_c = bone_mesh.copy()
        bone_c.visual = trimesh.visual.ColorVisuals(
            mesh=bone_c,
            face_colors=np.tile(np.array([230, 214, 184, 255], dtype=np.uint8), (len(bone_c.faces), 1)),
        )
        scene = trimesh.Scene({"coloured_skin": skin_c, "skeleton": bone_c})
        scene.export(out_glb)
    else:
        skin_c.export(out_glb)


def render_colored_preview(
    skin_mesh: trimesh.Trimesh,
    vertex_rgb: np.ndarray,
    out_png: Path,
    title: str = "OsteoWrap Stage 2 — Predicted Surface Albedo",
) -> None:
    """Render a 2-angle studio-lit preview of the vertex-coloured mesh."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    tris = skin_mesh.vertices[skin_mesh.faces]
    face_rgb = vertex_rgb[skin_mesh.faces].mean(axis=1)

    light = np.array([0.4, 0.5, 0.77])
    light /= np.linalg.norm(light)
    shade = np.clip(0.4 + 0.6 * np.abs(skin_mesh.face_normals @ light), 0.25, 1.0)[:, None]
    face_rgba = np.ones((len(tris), 4), dtype=np.float32)
    face_rgba[:, :3] = np.clip(face_rgb * shade, 0.0, 1.0)

    fig = plt.figure(figsize=(12, 5.5), facecolor="#0f172a")
    center = skin_mesh.vertices.mean(axis=0)
    span = (skin_mesh.vertices.max(axis=0) - skin_mesh.vertices.min(axis=0)).max() * 0.55

    for idx, (elev, azim, sub) in enumerate(((18, -55, "3/4 Lateral"), (15, 125, "Opposite 3/4")), start=1):
        ax = fig.add_subplot(1, 2, idx, projection="3d", facecolor="#0f172a")
        ax.add_collection3d(Poly3DCollection(tris, facecolors=face_rgba, linewidths=0.0, edgecolor="none"))
        ax.set_xlim(center[0] - span, center[0] + span)
        ax.set_ylim(center[1] - span, center[1] + span)
        ax.set_zlim(center[2] - span, center[2] + span)
        ax.view_init(elev=elev, azim=azim)
        ax.set_box_aspect([1, 1, 1])
        ax.set_axis_off()
        ax.set_title(sub, fontsize=11, color="#e2e8f0", pad=4)

    fig.suptitle(title, fontsize=13, color="#f8fafc", y=0.96)
    plt.tight_layout()
    plt.savefig(out_png, dpi=160, facecolor="#0f172a")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict per-vertex albedo on skin_pred.ply.")
    parser.add_argument("--skin-mesh", required=True, type=Path)
    parser.add_argument("--ckpt", required=True, type=Path)
    parser.add_argument("--out-glb", required=True, type=Path)
    parser.add_argument("--out-png", type=Path, default=None)
    parser.add_argument("--bone-mesh", type=Path, default=None)
    parser.add_argument("--clade", default="unknown")
    parser.add_argument("--habitat", default="unknown")
    parser.add_argument("--climate", default="unknown")
    parser.add_argument("--diet", default="unknown")
    parser.add_argument("--posture", default="unknown")
    parser.add_argument("--size-tier", default="unknown")
    parser.add_argument("--taubin-iters", type=int, default=12)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    skin_mesh = trimesh.load(args.skin_mesh, force="mesh")
    skin_mesh = smooth_skin_mesh(skin_mesh, taubin_iters=args.taubin_iters)
    bone_mesh = trimesh.load(args.bone_mesh, force="mesh") if args.bone_mesh else None

    model = SurfaceColourTransformer().to(device)
    state = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(state["model_state_dict"])

    traits = {
        k: getattr(args, k) if hasattr(args, k) else "unknown"
        for k in TRAIT_KEYS
    }
    vertex_rgb = predict_vertex_albedo(skin_mesh, model, clade=args.clade, traits=traits, device=device)
    export_colored_glb(skin_mesh, vertex_rgb, args.out_glb, bone_mesh=bone_mesh)
    if args.out_png:
        render_colored_preview(skin_mesh, vertex_rgb, args.out_png)
    print(f"Exported {args.out_glb}" + (f" and {args.out_png}" if args.out_png else ""))


if __name__ == "__main__":
    main()

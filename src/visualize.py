"""Friendly Dinosaur Visualization: Taubin smoothing, studio-lit cutaway PNG, turntable GIF, .glb & HTML viewer."""

from __future__ import annotations

import argparse
import base64
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
from PIL import Image
import trimesh
from trimesh import smoothing


def _decimate_for_render(mesh: trimesh.Trimesh, max_faces: int = 8000) -> trimesh.Trimesh:
    if len(mesh.faces) <= max_faces:
        return mesh
    try:
        import fast_simplification
        ratio = 1.0 - (max_faces / float(len(mesh.faces)))
        v, f = fast_simplification.simplify(
            mesh.vertices, mesh.faces, target_reduction=float(np.clip(ratio, 0.05, 0.96))
        )
        return trimesh.Trimesh(vertices=v, faces=f, process=True)
    except Exception:
        return mesh


def _render_view(
    ax: plt.Axes,
    bone: trimesh.Trimesh,
    skin: trimesh.Trimesh,
    elev: float,
    azim: float,
    title: str = "",
) -> None:
    s_verts = skin.vertices
    s_tris = s_verts[skin.faces]
    b_verts = bone.vertices
    b_tris = b_verts[bone.faces]

    # Simple directional studio shading by face normal dot light
    light = np.array([0.4, 0.5, 0.77])
    light /= np.linalg.norm(light)

    s_norm = skin.face_normals
    s_shade = np.clip(0.35 + 0.65 * np.abs(s_norm @ light), 0.2, 1.0)
    s_colors = np.zeros((len(s_tris), 4), dtype=np.float32)
    s_colors[:, 0] = 0.55 * s_shade
    s_colors[:, 1] = 0.72 * s_shade
    s_colors[:, 2] = 0.88 * s_shade
    s_colors[:, 3] = 0.34  # translucent flesh cutaway

    b_norm = bone.face_normals
    b_shade = np.clip(0.35 + 0.65 * np.abs(b_norm @ light), 0.2, 1.0)
    b_colors = np.zeros((len(b_tris), 4), dtype=np.float32)
    b_colors[:, 0] = 0.90 * b_shade
    b_colors[:, 1] = 0.84 * b_shade
    b_colors[:, 2] = 0.72 * b_shade
    b_colors[:, 3] = 0.95

    ax.add_collection3d(Poly3DCollection(b_tris, facecolors=b_colors, linewidths=0.0, edgecolor="none"))
    ax.add_collection3d(Poly3DCollection(s_tris, facecolors=s_colors, linewidths=0.0, edgecolor="none"))

    all_v = np.vstack([s_verts, b_verts])
    center = all_v.mean(axis=0)
    span = (all_v.max(axis=0) - all_v.min(axis=0)).max() * 0.55
    ax.set_xlim(center[0] - span, center[0] + span)
    ax.set_ylim(center[1] - span, center[1] + span)
    ax.set_zlim(center[2] - span, center[2] + span)
    ax.view_init(elev=elev, azim=azim)
    ax.set_box_aspect([1, 1, 1])
    ax.set_axis_off()
    if title:
        ax.set_title(title, fontsize=11, color="#e2e8f0", pad=4)


def export_glb(bone: trimesh.Trimesh, skin: trimesh.Trimesh, out_glb: Path) -> None:
    bone_c = bone.copy()
    skin_c = skin.copy()
    bone_c.visual = trimesh.visual.ColorVisuals(
        mesh=bone_c, face_colors=np.tile(np.array([230, 214, 184, 255], dtype=np.uint8), (len(bone_c.faces), 1))
    )
    skin_c.visual = trimesh.visual.ColorVisuals(
        mesh=skin_c, face_colors=np.tile(np.array([110, 175, 225, 115], dtype=np.uint8), (len(skin_c.faces), 1))
    )
    scene = trimesh.Scene({"skeleton": bone_c, "soft_tissue_envelope": skin_c})
    out_glb.parent.mkdir(parents=True, exist_ok=True)
    scene.export(out_glb)


def export_html_viewer(glb_path: Path, out_html: Path, title: str = "OsteoWrap 3D Showcase") -> None:
    import html as html_lib

    safe_title = html_lib.escape(title)
    glb_b64 = base64.b64encode(glb_path.read_bytes()).decode("ascii")
    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>{safe_title}</title>
  <style>
    body {{ margin: 0; background: #0f172a; color: #e2e8f0; font-family: system-ui, sans-serif; overflow: hidden; }}
    #hud {{ position: fixed; top: 14px; left: 16px; z-index: 10; background: rgba(15,23,42,0.75); padding: 10px 14px; border-radius: 10px; border: 1px solid #334155; }}
    h1 {{ margin: 0 0 4px 0; font-size: 15px; }}
    p {{ margin: 0; font-size: 12px; color: #94a3b8; }}
  </style>
  <script type="module" src="https://ajax.googleapis.com/ajax/libs/model-viewer/3.5.0/model-viewer.min.js"></script>
</head>
<body>
  <div id="hud">
    <h1>{safe_title}</h1>
    <p>Drag to orbit · Scroll to zoom · Translucent flesh over fossil bone</p>
  </div>
  <model-viewer
    src="data:model/gltf-binary;base64,{glb_b64}"
    camera-controls auto-rotate shadow-intensity="1"
    style="width:100vw;height:100vh;background:#0f172a;">
  </model-viewer>
</body>
</html>
"""
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html)


def build_showcase(
    bone_path: Path,
    env_path: Path,
    out_dir: Path,
    taubin_iters: int = 12,
) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    bone = trimesh.load(bone_path, force="mesh")
    skin = trimesh.load(env_path, force="mesh")

    smoothing.filter_taubin(skin, lamb=0.5, nu=-0.53, iterations=taubin_iters)
    trimesh.repair.fix_normals(skin)

    bone_r = _decimate_for_render(bone, max_faces=6000)
    skin_r = _decimate_for_render(skin, max_faces=6000)

    # 1. Multi-angle studio cutaway PNG
    fig = plt.figure(figsize=(14, 7), facecolor="#0f172a")
    views = [(20, 35, "3/4 Front"), (15, 125, "Side"), (85, 0, "Top"), (20, 215, "3/4 Rear")]
    for idx, (elev, azim, lbl) in enumerate(views, start=1):
        ax = fig.add_subplot(2, 2, idx, projection="3d", facecolor="#0f172a")
        _render_view(ax, bone_r, skin_r, elev=elev, azim=azim, title=lbl)
    fig.suptitle(f"OsteoWrap Showcase — {bone_path.stem}", color="#f8fafc", fontsize=14, y=0.98)
    plt.tight_layout()
    showcase_png = out_dir / "dino_showcase.png"
    plt.savefig(showcase_png, dpi=160, facecolor="#0f172a")
    plt.close(fig)

    # 2. Turntable GIF
    frames: list[Image.Image] = []
    for az in range(0, 360, 20):
        fig = plt.figure(figsize=(5, 5), facecolor="#0f172a")
        ax = fig.add_subplot(111, projection="3d", facecolor="#0f172a")
        _render_view(ax, bone_r, skin_r, elev=20, azim=float(az))
        plt.tight_layout()
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())
        frames.append(Image.fromarray(buf).convert("RGB"))
        plt.close(fig)
    turntable_gif = out_dir / "dino_turntable.gif"
    frames[0].save(turntable_gif, save_all=True, append_images=frames[1:], duration=110, loop=0)

    # 3. GLB + HTML 3D viewer
    showcase_glb = out_dir / "dino_showcase.glb"
    export_glb(bone_r, skin_r, showcase_glb)
    viewer_html = out_dir / "dino_viewer.html"
    export_html_viewer(showcase_glb, viewer_html, title=f"OsteoWrap — {bone_path.stem}")

    return {
        "png": showcase_png,
        "gif": turntable_gif,
        "glb": showcase_glb,
        "html": viewer_html,
    }


def render_val_comparison(
    ckpt_path: Path,
    dataset_dir: Path,
    meshes_dir: Path,
    out_png: Path,
    arch: str = "transformer",
    grid_res: int = 52,
) -> Path:
    """Standard model sanity check: side-by-side Real CT Skin vs. Predicted Skin on held-out val set."""
    from skimage.measure import marching_cubes
    import torch
    from src.data.build_dataset import normalize_pair
    from src.model.network import OsteoWrapNet
    from src.model.transformer import CrossAttentionSDFTransformer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model: torch.nn.Module = (
        CrossAttentionSDFTransformer().to(device) if arch == "transformer" else OsteoWrapNet().to(device)
    )
    model.load_state_dict(torch.load(ckpt_path, map_location=device)["model_state_dict"])
    model.eval()

    val_ids = sorted([p.stem for p in (dataset_dir / "val").glob("*.npz")])
    if not val_ids:
        raise RuntimeError(f"No validation .npz files found in {dataset_dir / 'val'}")

    g = np.linspace(-1.55, 1.55, grid_res, dtype=np.float32)
    xx, yy, zz = np.meshgrid(g, g, g, indexing="ij")
    grid_pts = np.stack([xx, yy, zz], axis=-1).reshape(-1, 3)
    step = (g[-1] - g[0]) / (grid_res - 1)

    fig, axes = plt.subplots(len(val_ids), 3, figsize=(14, 4.2 * len(val_ids)), facecolor="#0f172a")
    if len(val_ids) == 1:
        axes = np.expand_dims(axes, 0)

    for row, vid in enumerate(val_ids):
        bone_raw = trimesh.load(meshes_dir / vid / "bone.ply", force="mesh")
        skin_raw = trimesh.load(meshes_dir / vid / "skin.ply", force="mesh")
        b_norm, s_norm, _, _ = normalize_pair(bone_raw, skin_raw)

        with np.load(dataset_dir / "val" / f"{vid}.npz") as npz:
            bone_in = torch.from_numpy(
                np.concatenate([npz["bone_points"], npz["bone_normals"]], axis=-1)
            ).unsqueeze(0).to(device)
            c_id = int(npz["clade_id"]) if "clade_id" in npz else 0
            t_ids = npz["trait_ids"].astype(np.int64) if "trait_ids" in npz else np.zeros(5, dtype=np.int64)
            clade_in = torch.tensor([c_id], dtype=torch.long, device=device)
            trait_in = torch.from_numpy(t_ids).unsqueeze(0).to(device)

        preds = []
        with torch.no_grad():
            for i in range(0, len(grid_pts), 4096):
                c = torch.from_numpy(grid_pts[i : i + 4096]).unsqueeze(0).to(device)
                if arch == "transformer":
                    preds.append(model(bone_in, c, clade_ids=clade_in, trait_ids=trait_in).squeeze(0).cpu().numpy())
                else:
                    preds.append(model(bone_in, c).squeeze(0).cpu().numpy())
        sdf_grid = np.concatenate(preds, axis=0).reshape(grid_res, grid_res, grid_res)
        if sdf_grid.min() < 0.0 < sdf_grid.max():
            level = 0.0
        else:
            level = float(0.5 * (sdf_grid.min() + sdf_grid.max()))
        if sdf_grid.max() > sdf_grid.min() + 1e-6:
            verts, faces, _, _ = marching_cubes(sdf_grid, level=level)
            pred_mesh = trimesh.Trimesh(vertices=verts * step + g[0], faces=faces, process=True)
            smoothing.filter_taubin(pred_mesh, lamb=0.5, nu=-0.53, iterations=8)
        else:
            pred_mesh = trimesh.Trimesh()

        b_pts = b_norm.sample(2500)
        gt_pts = s_norm.sample(3000)
        if len(pred_mesh.faces) > 0 and pred_mesh.area > 0:
            pr_pts = pred_mesh.sample(3000)
            d = torch.cdist(torch.from_numpy(pr_pts).float(), torch.from_numpy(gt_pts).float(), p=2)
            cd = float((d.min(dim=1).values.mean() + d.min(dim=0).values.mean()).item())
        else:
            pr_pts = np.zeros((0, 3), dtype=np.float32)
            cd = float("nan")

        titles = [f"{vid} — Real CT Skin + Bone", f"{vid} — Predicted Skin + Bone", f"{vid} — Overlay (CD={cd:.4f})"]
        for col, ax in enumerate(axes[row]):
            ax.set_facecolor("#0f172a")
            if col == 0:
                ax.scatter(gt_pts[:, 0], gt_pts[:, 2], s=1.8, c="#22c55e", alpha=0.30, label="Real Skin")
                ax.scatter(b_pts[:, 0], b_pts[:, 2], s=1.5, c="#f8fafc", alpha=0.55, label="Bone")
            elif col == 1:
                ax.scatter(pr_pts[:, 0], pr_pts[:, 2], s=1.8, c="#38bdf8", alpha=0.30, label="Pred Skin")
                ax.scatter(b_pts[:, 0], b_pts[:, 2], s=1.5, c="#f8fafc", alpha=0.55, label="Bone")
            else:
                ax.scatter(gt_pts[:, 0], gt_pts[:, 2], s=1.6, c="#22c55e", alpha=0.25, label="Real Skin")
                ax.scatter(pr_pts[:, 0], pr_pts[:, 2], s=1.6, c="#38bdf8", alpha=0.25, label="Pred Skin")
            ax.set_title(titles[col], color="#e2e8f0", fontsize=10)
            ax.set_aspect("equal")
            ax.axis("off")
            if row == 0:
                ax.legend(loc="upper right", markerscale=4, fontsize=8)

    fig.suptitle(f"Held-Out Validation Sanity Check ({arch})", color="#f8fafc", fontsize=13, y=0.995)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_png, dpi=150, facecolor="#0f172a")
    plt.close(fig)
    return out_png


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bone", default=None)
    parser.add_argument("--envelope", default=None)
    parser.add_argument("--out-dir", default="outputs")
    parser.add_argument("--taubin-iters", type=int, default=12)
    parser.add_argument("--val-compare", action="store_true", help="Run standard val real-vs-pred sanity check")
    parser.add_argument("--ckpt", default="outputs/checkpoints/osteowrap-transformer-mvp.pt")
    parser.add_argument("--arch", choices=["pointnet", "transformer"], default="transformer")
    parser.add_argument("--dataset-dir", default="data/dataset")
    parser.add_argument("--meshes-dir", default="data/meshes")
    args = parser.parse_args()

    if args.val_compare:
        out = render_val_comparison(
            Path(args.ckpt), Path(args.dataset_dir), Path(args.meshes_dir),
            Path(args.out_dir) / "val_pred_vs_real.png", arch=args.arch,
        )
        print(f"val_compare: {out}")
        return

    if not args.bone or not args.envelope:
        parser.error("--bone and --envelope are required unless --val-compare is set.")

    res = build_showcase(Path(args.bone), Path(args.envelope), Path(args.out_dir), args.taubin_iters)
    for k, v in res.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()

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
        mesh=bone_c, face_colors=np.tile([230, 214, 184, 255], (len(bone_c.faces), 1))
    )
    skin_c.visual = trimesh.visual.ColorVisuals(
        mesh=skin_c, face_colors=np.tile([110, 175, 225, 115], (len(skin_c.faces), 1))
    )
    scene = trimesh.Scene({"skeleton": bone_c, "soft_tissue_envelope": skin_c})
    out_glb.parent.mkdir(parents=True, exist_ok=True)
    scene.export(out_glb)


def export_html_viewer(glb_path: Path, out_html: Path, title: str = "OsteoWrap 3D Showcase") -> None:
    glb_b64 = base64.b64encode(glb_path.read_bytes()).decode("ascii")
    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>{title}</title>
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
    <h1>{title}</h1>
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bone", required=True)
    parser.add_argument("--envelope", required=True)
    parser.add_argument("--out-dir", default="outputs")
    parser.add_argument("--taubin-iters", type=int, default=12)
    args = parser.parse_args()

    res = build_showcase(Path(args.bone), Path(args.envelope), Path(args.out_dir), args.taubin_iters)
    for k, v in res.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()

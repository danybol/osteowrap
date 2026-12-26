"""OST-042: Visual side-by-side, translucent silhouette, cross-section overlay & turntable comparison suite (eval/reference only)."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
from PIL import Image
import trimesh


def co_register_meshes(
    bone_mesh: trimesh.Trimesh,
    skin_mesh: trimesh.Trimesh,
    ref_mesh: trimesh.Trimesh | None = None,
) -> tuple[trimesh.Trimesh, trimesh.Trimesh, trimesh.Trimesh]:
    """Center and scale bone, predicted skin, and reference mesh into matching [-1, 1]^3 space."""
    center = bone_mesh.vertices.mean(axis=0)
    scale = max(float(np.linalg.norm(bone_mesh.vertices - center, axis=1).max()), 1e-5)

    b_out = bone_mesh.copy()
    s_out = skin_mesh.copy()
    b_out.vertices = (bone_mesh.vertices - center) / scale
    s_out.vertices = (skin_mesh.vertices - center) / scale

    if ref_mesh is None:
        # Fallback evaluation baseline: bone convex hull (MCH proxy)
        r_out = b_out.convex_hull
    else:
        r_out = ref_mesh.copy()
        rc = r_out.vertices.mean(axis=0)
        rs = max(float(np.linalg.norm(r_out.vertices - rc, axis=1).max()), 1e-5)
        r_out.vertices = (r_out.vertices - rc) / rs
    return b_out, s_out, r_out


def _decimate(mesh: trimesh.Trimesh, max_faces: int = 4500) -> trimesh.Trimesh:
    if len(mesh.faces) <= max_faces:
        return mesh
    import fast_simplification

    ratio = 1.0 - (max_faces / float(len(mesh.faces)))
    v, f = fast_simplification.simplify(
        mesh.vertices, mesh.faces, target_reduction=float(np.clip(ratio, 0.05, 0.96))
    )
    return trimesh.Trimesh(vertices=v, faces=f, process=True)


def _plot_3d_panel(
    ax,
    bone: trimesh.Trimesh,
    skin: trimesh.Trimesh | None,
    ref: trimesh.Trimesh | None,
    elev: float,
    azim: float,
    title: str,
) -> None:
    b_pts = bone.sample(2500)
    ax.scatter(b_pts[:, 0], b_pts[:, 1], b_pts[:, 2], s=0.5, c="#374151", alpha=0.55)

    if skin is not None and len(skin.faces) > 0:
        sm = _decimate(skin, 4000)
        poly = Poly3DCollection(sm.vertices[sm.faces], alpha=0.40, linewidths=0.05, edgecolors="#1d4ed8")
        poly.set_facecolor("#60a5fa")
        ax.add_collection3d(poly)

    if ref is not None and len(ref.faces) > 0:
        rm = _decimate(ref, 2500)
        poly_r = Poly3DCollection(rm.vertices[rm.faces], alpha=0.14, linewidths=0.15, edgecolors="#dc2626")
        poly_r.set_facecolor("#fca5a5")
        ax.add_collection3d(poly_r)

    lim = 1.15
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_zlim(-lim, lim)
    ax.set_box_aspect([1, 1, 1])
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()
    ax.set_title(title, fontsize=9, pad=3)


def render_4view_comparison(
    bone: trimesh.Trimesh,
    skin: trimesh.Trimesh,
    ref: trimesh.Trimesh,
    out_png: Path,
    label: str = "Specimen",
) -> Path:
    """Render front, lateral, dorsal, and 3/4 side-by-side + overlay views."""
    views = [("Front", 5, 0), ("Lateral", 5, -90), ("Dorsal", 85, -90), ("3/4", 20, -55)]
    fig = plt.figure(figsize=(16, 10.5), facecolor="white")
    for col, (vname, elev, azim) in enumerate(views):
        ax1 = fig.add_subplot(3, 4, col + 1, projection="3d")
        _plot_3d_panel(ax1, bone, skin, None, elev, azim, f"OsteoWrap ({vname})")

        ax2 = fig.add_subplot(3, 4, 4 + col + 1, projection="3d")
        _plot_3d_panel(ax2, bone, None, ref, elev, azim, f"Manual/MCH Ref ({vname})")

        ax3 = fig.add_subplot(3, 4, 8 + col + 1, projection="3d")
        _plot_3d_panel(ax3, bone, skin, ref, elev, azim, f"Overlay ({vname})")

    fig.suptitle(f"Phase 25 Manual Reconstruction Comparison — {label}", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=160)
    plt.close(fig)
    return out_png


def render_cross_section_overlays(
    bone: trimesh.Trimesh,
    skin: trimesh.Trimesh,
    ref: trimesh.Trimesh,
    out_png: Path,
    label: str = "Specimen",
) -> Path:
    """Render 2D axial/sagittal/coronal cross-section slices comparing bone, osteowrap, and reference."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), facecolor="white")
    planes = [
        ("Sagittal (Y≈0)", 0, 2, 1),
        ("Coronal (Z≈0)", 0, 1, 2),
        ("Axial (X≈0)", 1, 2, 0),
    ]
    b_pts = bone.sample(15000)
    s_pts = skin.sample(20000)
    r_pts = ref.sample(20000)

    for ax, (pname, i, j, slice_ax) in zip(axes, planes):
        bm = np.abs(b_pts[:, slice_ax]) < 0.08
        sm = np.abs(s_pts[:, slice_ax]) < 0.06
        rm = np.abs(r_pts[:, slice_ax]) < 0.06
        if rm.any():
            ax.scatter(r_pts[rm, i], r_pts[rm, j], s=3.5, c="#ef4444", alpha=0.45, label="Manual/MCH Ref")
        if sm.any():
            ax.scatter(s_pts[sm, i], s_pts[sm, j], s=3.5, c="#2563eb", alpha=0.55, label="OsteoWrap Skin")
        if bm.any():
            ax.scatter(b_pts[bm, i], b_pts[bm, j], s=2.5, c="#111827", alpha=0.80, label="Bone")
        ax.set_title(pname, fontsize=10)
        ax.set_aspect("equal")
        ax.set_xlim(-1.15, 1.15)
        ax.set_ylim(-1.15, 1.15)
        ax.grid(alpha=0.2)
    axes[0].legend(loc="upper right", markerscale=2.5, fontsize=8)
    fig.suptitle(f"Cross-Section Silhouette Overlays — {label}", fontsize=12, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=160)
    plt.close(fig)
    return out_png


def render_turntable_gif(
    bone: trimesh.Trimesh,
    skin: trimesh.Trimesh,
    ref: trimesh.Trimesh,
    out_gif: Path,
    n_frames: int = 18,
    label: str = "Specimen",
) -> Path:
    frames = []
    for k in range(n_frames):
        azim = -90.0 + (360.0 * k / n_frames)
        fig = plt.figure(figsize=(6, 5.5), facecolor="white")
        ax = fig.add_subplot(111, projection="3d")
        _plot_3d_panel(ax, bone, skin, ref, elev=18.0, azim=azim, title=f"{label} (Blue=OsteoWrap, Red=Ref)")
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
        frames.append(Image.fromarray(buf))
        plt.close(fig)
    out_gif.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(out_gif, save_all=True, append_images=frames[1:], duration=120, loop=0)
    return out_gif


def export_comparison_html(out_html: Path, label: str, img_4view: str, img_slices: str, gif_name: str) -> Path:
    html = f"""<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><title>OsteoWrap Manual Comparison — {label}</title>
<style>body{{font-family:system-ui,sans-serif;max-width:1200px;margin:24px auto;padding:0 16px;background:#f8fafc;color:#0f172a}}
.card{{background:#fff;border-radius:10px;padding:16px;margin-bottom:20px;box-shadow:0 1px 4px rgba(0,0,0,.08)}}
img{{max-width:100%;border-radius:6px}}</style></head>
<body><h1>Phase 25 Manual Reconstruction Comparison: {label}</h1>
<div class="card"><h2>4-View Side-by-Side &amp; Overlay</h2><img src="{img_4view}" alt="4-view"></div>
<div class="card"><h2>Cross-Section Silhouette Overlays</h2><img src="{img_slices}" alt="slices"></div>
<div class="card"><h2>360° Turntable Overlay</h2><img src="{gif_name}" alt="turntable"></div>
</body></html>"""
    out_html.write_text(html)
    return out_html


def main() -> None:
    parser = argparse.ArgumentParser(description="OST-042: Visual comparison vs manual/MCH reference")
    parser.add_argument("--bone", required=True)
    parser.add_argument("--skin", required=True)
    parser.add_argument("--ref", default=None, help="Optional manual/artist reference mesh (.ply/.glb/.obj)")
    parser.add_argument("--label", default="Specimen")
    parser.add_argument("--out-dir", default="outputs/manual_comparison")
    args = parser.parse_args()

    bone = trimesh.load(args.bone, force="mesh")
    skin = trimesh.load(args.skin, force="mesh")
    ref = trimesh.load(args.ref, force="mesh") if args.ref else None
    b_reg, s_reg, r_reg = co_register_meshes(bone, skin, ref)

    out_dir = Path(args.out_dir)
    slug = args.label.lower().replace(" ", "_")
    p_4v = render_4view_comparison(b_reg, s_reg, r_reg, out_dir / f"{slug}_4view.png", label=args.label)
    p_sl = render_cross_section_overlays(b_reg, s_reg, r_reg, out_dir / f"{slug}_slices.png", label=args.label)
    p_gif = render_turntable_gif(b_reg, s_reg, r_reg, out_dir / f"{slug}_turntable.gif", label=args.label)
    p_html = export_comparison_html(out_dir / f"{slug}_comparison.html", args.label, p_4v.name, p_sl.name, p_gif.name)
    print(f"Saved OST-042 visual suite: {p_4v}, {p_sl}, {p_gif}, {p_html}")


if __name__ == "__main__":
    main()

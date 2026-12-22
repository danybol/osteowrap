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


def _fbm_3d(pts: np.ndarray, freqs: tuple[float, ...], seed: int = 42) -> np.ndarray:
    """Deterministic multi-octave 3D trigonometric noise in [-1, 1]."""
    rng = np.random.default_rng(seed)
    out = np.zeros(len(pts), dtype=np.float32)
    amp = 1.0
    total_amp = 0.0
    for f in freqs:
        dirs = rng.normal(size=(6, 3)).astype(np.float32)
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True) + 1e-8
        phases = rng.uniform(0, 2 * np.pi, size=(6,)).astype(np.float32)
        proj = (pts @ dirs.T) * f + phases
        out += amp * np.sin(proj).mean(axis=1)
        total_amp += amp
        amp *= 0.55
    return out / max(total_amp, 1e-6)


def _compute_textured_skin(skin: trimesh.Trimesh, palette: str = "ceratopsian") -> np.ndarray:
    """Compute studio-lit, anatomically countershaded, pebble/fur-textured hide RGB."""
    s_tris = skin.vertices[skin.faces]
    centers = s_tris.mean(axis=1).astype(np.float32)
    normals = skin.face_normals.astype(np.float32)

    c_min = centers.min(axis=0)
    c_max = centers.max(axis=0)
    c_span = np.maximum(c_max - c_min, 1e-5)
    pts_n = (centers - c_min) / c_span.max()
    z_norm = np.clip((centers[:, 2] - c_min[2]) / c_span[2], 0.0, 1.0)

    macro = _fbm_3d(pts_n, (5.0, 9.5, 17.0), seed=7)
    micro = _fbm_3d(pts_n, (38.0, 68.0, 110.0), seed=19)

    bump_x = _fbm_3d(pts_n + np.array([0.005, 0, 0], dtype=np.float32), (45.0, 85.0), seed=31)
    bump_y = _fbm_3d(pts_n + np.array([0, 0.005, 0], dtype=np.float32), (45.0, 85.0), seed=37)
    bump_z = _fbm_3d(pts_n + np.array([0, 0, 0.005], dtype=np.float32), (45.0, 85.0), seed=41)
    perturbed = normals + 0.22 * np.stack([bump_x, bump_y, bump_z], axis=1)
    perturbed /= np.linalg.norm(perturbed, axis=1, keepdims=True) + 1e-8

    dorsal_t = np.clip(0.65 * z_norm + 0.35 * (normals[:, 2] * 0.5 + 0.5) + 0.08 * macro, 0.0, 1.0)

    if palette == "trex":
        ventral_rgb = np.array([0.60, 0.54, 0.43], dtype=np.float32)
        flank_rgb = np.array([0.39, 0.36, 0.27], dtype=np.float32)
        dorsal_rgb = np.array([0.24, 0.25, 0.21], dtype=np.float32)
    elif palette == "mammuthus":
        ventral_rgb = np.array([0.48, 0.36, 0.27], dtype=np.float32)
        flank_rgb = np.array([0.38, 0.27, 0.19], dtype=np.float32)
        dorsal_rgb = np.array([0.25, 0.17, 0.12], dtype=np.float32)
    else:  # ceratopsian / default
        ventral_rgb = np.array([0.65, 0.58, 0.45], dtype=np.float32)
        flank_rgb = np.array([0.46, 0.43, 0.32], dtype=np.float32)
        dorsal_rgb = np.array([0.30, 0.34, 0.25], dtype=np.float32)

    albedo = np.zeros((len(centers), 3), dtype=np.float32)
    low = dorsal_t < 0.5
    t_lo = (dorsal_t[low] / 0.5)[:, None]
    albedo[low] = (1.0 - t_lo) * ventral_rgb + t_lo * flank_rgb
    t_hi = ((dorsal_t[~low] - 0.5) / 0.5)[:, None]
    albedo[~low] = (1.0 - t_hi) * flank_rgb + t_hi * dorsal_rgb

    if palette == "mammuthus":
        fur = np.sin(pts_n[:, 0] * 140.0 + macro * 6.0) * 0.5 + 0.5
        albedo *= 1.0 + 0.14 * micro[:, None] + 0.10 * (fur[:, None] - 0.5)
    else:
        stripes = np.sin(pts_n[:, 1] * 24.0 + macro * 4.0) * 0.5 + 0.5
        albedo *= 1.0 + 0.13 * micro[:, None] + 0.08 * (stripes[:, None] - 0.5)
    albedo = np.clip(albedo, 0.0, 1.0)

    key_light = np.array([0.45, -0.45, 0.77], dtype=np.float32)
    key_light /= np.linalg.norm(key_light)
    fill_light = np.array([-0.6, 0.55, 0.45], dtype=np.float32)
    fill_light /= np.linalg.norm(fill_light)
    shade = np.clip(
        0.26 + 0.68 * np.clip(perturbed @ key_light, 0.0, 1.0) + 0.24 * np.clip(perturbed @ fill_light, 0.0, 1.0),
        0.18,
        1.15,
    )
    return np.clip(albedo * shade[:, None], 0.0, 1.0)


def build_reveal_spin_gif(
    out_gif: Path,
    bone_path: Path | None = None,
    env_path: Path | None = None,
    showcase_glb: Path | None = None,
    taubin_iters: int = 12,
    title: str | None = None,
    palette: str = "ceratopsian",
    duration_ms: int = 100,
    n_skel: int = 24,
    n_reveal: int = 36,
    n_solidify: int = 24,
    n_orbit: int = 60,
    subdivide_skin: bool = True,
) -> Path:
    """Render a slow 4-stage GIF: skeleton -> translucent sweep -> solid textured hide -> 360° spin."""
    if showcase_glb is not None:
        scene = trimesh.load(showcase_glb)
        bone_r = _decimate_for_render(scene.geometry["skeleton"], max_faces=6000)
        skin_r = _decimate_for_render(scene.geometry["soft_tissue_envelope"], max_faces=6000)
        label = title or showcase_glb.stem
    elif bone_path is not None and env_path is not None:
        bone = trimesh.load(bone_path, force="mesh")
        skin = trimesh.load(env_path, force="mesh")
        if taubin_iters > 0:
            smoothing.filter_taubin(skin, lamb=0.5, nu=-0.53, iterations=taubin_iters)
        trimesh.repair.fix_normals(skin)
        bone_r = _decimate_for_render(bone, max_faces=6000)
        skin_r = _decimate_for_render(skin, max_faces=6000)
        label = title or bone_path.stem
    else:
        raise ValueError("Provide either showcase_glb or both bone_path and env_path.")

    skin_hi = skin_r.subdivide() if subdivide_skin else skin_r
    trimesh.repair.fix_normals(skin_hi)

    b_tris = bone_r.vertices[bone_r.faces]
    s_tris = skin_hi.vertices[skin_hi.faces]

    light = np.array([0.4, 0.5, 0.77], dtype=np.float32)
    light /= np.linalg.norm(light)
    b_shade = np.clip(0.35 + 0.65 * np.abs(bone_r.face_normals @ light), 0.2, 1.0)
    b_base_rgb = np.stack([0.90 * b_shade, 0.84 * b_shade, 0.72 * b_shade], axis=1).astype(np.float32)

    s_shade = np.clip(0.35 + 0.65 * np.abs(skin_hi.face_normals @ light), 0.2, 1.0)
    s_ghost_rgb = np.stack([0.50 * s_shade, 0.74 * s_shade, 0.94 * s_shade], axis=1).astype(np.float32)
    s_tex_rgb = _compute_textured_skin(skin_hi, palette=palette)

    ext = skin_hi.bounds[1] - skin_hi.bounds[0]
    sweep_axis = 0 if ext[0] >= ext[1] else 1
    tri_coord = s_tris[:, :, sweep_axis].mean(axis=1)
    c_min, c_max = float(tri_coord.min()), float(tri_coord.max())
    tri_t = (c_max - tri_coord) / max(c_max - c_min, 1e-6)

    all_v = np.vstack([skin_hi.vertices, bone_r.vertices])
    center = all_v.mean(axis=0)
    span = (all_v.max(axis=0) - all_v.min(axis=0)).max() * 0.38

    total_frames = n_skel + n_reveal + n_solidify + n_orbit
    band_width = 0.14
    frames: list[Image.Image] = []

    for i in range(total_frames):
        if i < n_skel:
            azim = 25.0 + 30.0 * (i / max(n_skel - 1, 1))
            bone_alpha, skin_mode, p = 0.96, "none", 0.0
            subtitle = f"1/4 · Fossil Skeleton ({label})"
        elif i < n_skel + n_reveal:
            p = (i - n_skel + 1) / float(max(n_reveal, 1))
            azim = 55.0 + 50.0 * p
            bone_alpha, skin_mode = 0.96, "reveal"
            subtitle = f"2/4 · Translucent Soft-Tissue Envelope ({int(round(p * 100))}%)"
        elif i < n_skel + n_reveal + n_solidify:
            p = (i - (n_skel + n_reveal) + 1) / float(max(n_solidify, 1))
            azim = 105.0 + 35.0 * p
            bone_alpha, skin_mode = 0.96 * (1.0 - p), "solidify"
            subtitle = f"3/4 · Solidifying & Texturing Hide ({int(round(p * 100))}%)"
        else:
            p = (i - (n_skel + n_reveal + n_solidify)) / float(max(n_orbit, 1))
            azim = 140.0 + 360.0 * p
            bone_alpha, skin_mode = 0.0, "solid"
            subtitle = f"4/4 · Full 360° Textured {label}"

        fig = plt.figure(figsize=(7.2, 5.4), dpi=100, facecolor="#0f172a")
        ax = fig.add_subplot(111, projection="3d", facecolor="#0f172a")
        fig.subplots_adjust(left=0.0, right=1.0, top=0.90, bottom=0.0)

        if bone_alpha > 0.02:
            b_cols = np.column_stack([b_base_rgb, np.full(len(b_tris), bone_alpha, dtype=np.float32)])
            ax.add_collection3d(Poly3DCollection(b_tris, facecolors=b_cols, linewidths=0.0, edgecolor="none"))

        if skin_mode == "reveal":
            front = p * (1.0 + band_width)
            alpha_scale = np.clip((front - tri_t) / band_width, 0.0, 1.0)
            mask = alpha_scale > 0.01
            if np.any(mask):
                cols = np.column_stack([s_ghost_rgb[mask], 0.38 * alpha_scale[mask]])
                ax.add_collection3d(Poly3DCollection(s_tris[mask], facecolors=cols, linewidths=0.0, edgecolor="none"))
        elif skin_mode == "solidify":
            rgb = (1.0 - p) * s_ghost_rgb + p * s_tex_rgb
            alpha = 0.38 + (1.0 - 0.38) * p
            cols = np.column_stack([rgb, np.full(len(s_tris), alpha, dtype=np.float32)])
            ax.add_collection3d(Poly3DCollection(s_tris, facecolors=cols, linewidths=0.0, edgecolor="none"))
        elif skin_mode == "solid":
            cols = np.column_stack([s_tex_rgb, np.ones(len(s_tris), dtype=np.float32)])
            ax.add_collection3d(Poly3DCollection(s_tris, facecolors=cols, linewidths=0.0, edgecolor="none"))

        ax.set_xlim(center[0] - span, center[0] + span)
        ax.set_ylim(center[1] - span, center[1] + span)
        ax.set_zlim(center[2] - span, center[2] + span)
        ax.view_init(elev=18.0, azim=azim)
        ax.set_box_aspect([1, 1, 1])
        ax.set_axis_off()

        fig.suptitle(f"OsteoWrap — {subtitle}", color="#f8fafc", fontsize=12, y=0.95)
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())
        frames.append(Image.fromarray(buf).convert("RGB"))
        plt.close(fig)

    out_gif.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(out_gif, save_all=True, append_images=frames[1:], duration=duration_ms, loop=0, optimize=True)
    return out_gif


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
    parser.add_argument("--showcase-glb", default=None, help="Existing showcase .glb with skeleton & soft_tissue_envelope")
    parser.add_argument("--out-dir", default="outputs")
    parser.add_argument("--out-gif", default=None, help="Output path for --reveal-gif")
    parser.add_argument("--taubin-iters", type=int, default=12)
    parser.add_argument("--reveal-gif", action="store_true", help="Render slow skeleton -> textured skin 360 spin GIF")
    parser.add_argument("--title", default=None, help="Display title for --reveal-gif")
    parser.add_argument("--palette", choices=["ceratopsian", "trex", "mammuthus"], default="ceratopsian")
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

    if args.reveal_gif:
        out_gif = Path(args.out_gif) if args.out_gif else Path(args.out_dir) / "dino_reveal_spin.gif"
        if args.showcase_glb:
            out = build_reveal_spin_gif(
                out_gif=out_gif,
                showcase_glb=Path(args.showcase_glb),
                taubin_iters=args.taubin_iters,
                title=args.title,
                palette=args.palette,
            )
        elif args.bone and args.envelope:
            out = build_reveal_spin_gif(
                out_gif=out_gif,
                bone_path=Path(args.bone),
                env_path=Path(args.envelope),
                taubin_iters=args.taubin_iters,
                title=args.title,
                palette=args.palette,
            )
        else:
            parser.error("--reveal-gif requires --showcase-glb or both --bone and --envelope.")
        print(f"reveal_gif: {out}")
        return

    if not args.bone or not args.envelope:
        parser.error("--bone and --envelope are required unless --val-compare or --reveal-gif is set.")

    res = build_showcase(Path(args.bone), Path(args.envelope), Path(args.out_dir), args.taubin_iters)
    for k, v in res.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()

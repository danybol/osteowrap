"""OST-046 & OST-047: Standardized readable PNG eval suite (multi-angle overviews, zoomed close-ups, exposure modulation & metrics)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import fast_simplification
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes
import torch
import trimesh

from src.data.traits import GENUS_TRAIT_PRIORS, encode_traits
from src.model.hybrid_sdf import HybridHullEikonalSDF
from src.model.transformer import CLADE_TO_ID
from src.visualize import _compute_textured_skin


def _decimate(mesh: trimesh.Trimesh, max_faces: int = 18000) -> trimesh.Trimesh:
    if len(mesh.faces) <= max_faces:
        return mesh
    ratio = 1.0 - (max_faces / float(len(mesh.faces)))
    v, f = fast_simplification.simplify(
        mesh.vertices, mesh.faces, target_reduction=float(np.clip(ratio, 0.05, 0.96))
    )
    return trimesh.Trimesh(vertices=v, faces=f, process=True)


def _plot_panel(
    ax,
    bone: trimesh.Trimesh,
    skin: trimesh.Trimesh | None,
    elev: float,
    azim: float,
    center: np.ndarray,
    span: float,
    title: str,
    palette: str = "ceratopsian",
    solid: bool = False,
    skin_alpha: float = 0.36,
) -> None:
    light = np.array([0.4, 0.5, 0.77], dtype=np.float32)
    light /= np.linalg.norm(light)

    if not solid:
        b_shade = np.clip(0.35 + 0.65 * np.abs(bone.face_normals @ light), 0.2, 1.0)
        b_rgb = np.stack([0.90 * b_shade, 0.84 * b_shade, 0.72 * b_shade, np.full(len(b_shade), 0.95)], axis=1)
        ax.add_collection3d(Poly3DCollection(bone.vertices[bone.faces], facecolors=b_rgb, linewidths=0.0, edgecolor="none"))

    if skin is not None and len(skin.faces) > 0:
        if solid:
            s_rgb = _compute_textured_skin(skin, palette=palette)
            cols = np.column_stack([s_rgb, np.ones(len(s_rgb), dtype=np.float32)])
        else:
            s_shade = np.clip(0.35 + 0.65 * np.abs(skin.face_normals @ light), 0.2, 1.0)
            cols = np.stack([0.45 * s_shade, 0.72 * s_shade, 0.95 * s_shade, np.full(len(s_shade), skin_alpha)], axis=1)
        ax.add_collection3d(Poly3DCollection(skin.vertices[skin.faces], facecolors=cols, linewidths=0.0, edgecolor="none"))

    ax.set_xlim(center[0] - span, center[0] + span)
    ax.set_ylim(center[1] - span, center[1] + span)
    ax.set_zlim(center[2] - span, center[2] + span)
    ax.view_init(elev=elev, azim=azim)
    ax.set_box_aspect([1, 1, 1])
    ax.set_axis_off()
    ax.set_title(title, color="#f8fafc", fontsize=10, pad=4)


def _crop_mesh(mesh: trimesh.Trimesh, center: np.ndarray, half_size: float) -> trimesh.Trimesh:
    if len(mesh.faces) == 0:
        return mesh
    tri_c = mesh.vertices[mesh.faces].mean(axis=1)
    mask = np.all(np.abs(tri_c - center[None, :]) <= half_size * 1.35, axis=1)
    idx = np.where(mask)[0]
    if len(idx) == 0:
        return trimesh.Trimesh()
    return mesh.submesh([idx], append=True, repair=False)


def render_overview_png(
    bone: trimesh.Trimesh,
    skin: trimesh.Trimesh,
    out_png: Path,
    label: str,
    palette: str,
) -> Path:
    """Render 2x5 multi-angle overview (Lateral, Front, Rear, Dorsal, 3/4) in translucent & solid modes."""
    b_r = _decimate(bone, 18000)
    s_r = _decimate(skin, 18000)
    all_v = np.vstack([s_r.vertices, b_r.vertices])
    center = all_v.mean(axis=0)
    span = (all_v.max(axis=0) - all_v.min(axis=0)).max() * 0.48

    views = [
        ("Lateral", 12, 0),
        ("Front", 12, -90),
        ("Rear", 12, 90),
        ("Dorsal", 86, -90),
        ("3/4", 20, -45),
    ]
    fig = plt.figure(figsize=(20, 8.5), facecolor="#0f172a")
    for col, (vname, elev, azim) in enumerate(views):
        ax1 = fig.add_subplot(2, 5, col + 1, projection="3d", facecolor="#0f172a")
        _plot_panel(ax1, b_r, s_r, elev, azim, center, span, f"Cutaway · {vname}", palette=palette, solid=False)

        ax2 = fig.add_subplot(2, 5, 5 + col + 1, projection="3d", facecolor="#0f172a")
        _plot_panel(ax2, b_r, s_r, elev, azim, center, span, f"Solid · {vname}", palette=palette, solid=True)

    fig.suptitle(f"OST-047 Overview — {label}", color="#f8fafc", fontsize=14, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=140, facecolor="#0f172a")
    plt.close(fig)
    return out_png


def render_feature_closeups_png(
    bone: trimesh.Trimesh,
    skin: trimesh.Trimesh,
    out_png: Path,
    label: str,
    palette: str,
    regions: list[tuple[str, np.ndarray, float, float, float]],
) -> Path:
    """Render 2x3 zoomed-in anatomical feature close-ups."""
    b_r = _decimate(bone, 24000)
    s_r = _decimate(skin, 24000)
    fig = plt.figure(figsize=(16, 10), facecolor="#0f172a")
    for idx, (rname, rcenter, rspan, elev, azim) in enumerate(regions[:6]):
        ax = fig.add_subplot(2, 3, idx + 1, projection="3d", facecolor="#0f172a")
        bc = _crop_mesh(b_r, rcenter, rspan)
        sc = _crop_mesh(s_r, rcenter, rspan)
        _plot_panel(ax, bc, sc, elev, azim, rcenter, rspan, rname, palette=palette, solid=False, skin_alpha=0.40)

    fig.suptitle(f"OST-047 Anatomical Close-Ups — {label}", color="#f8fafc", fontsize=14, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=140, facecolor="#0f172a")
    plt.close(fig)
    return out_png


def compute_mesh_metrics(bone: trimesh.Trimesh, skin: trimesh.Trimesh) -> dict[str, Any]:
    b_pts, _ = trimesh.sample.sample_surface(bone, 8000)
    s_pts, _ = trimesh.sample.sample_surface(skin, 12000)
    tree = cKDTree(s_pts)
    dists, _ = tree.query(b_pts, k=1)
    return {
        "bone_verts": int(len(bone.vertices)),
        "bone_faces": int(len(bone.faces)),
        "skin_verts": int(len(skin.vertices)),
        "skin_faces": int(len(skin.faces)),
        "is_watertight": bool(skin.is_watertight),
        "volume_norm": float(skin.volume) if skin.is_watertight else float(abs(skin.volume)),
        "area_norm": float(skin.area),
        "bounds_min": skin.bounds[0].round(4).tolist(),
        "bounds_max": skin.bounds[1].round(4).tolist(),
        "thickness_p10": float(np.quantile(dists, 0.10)),
        "thickness_p50": float(np.quantile(dists, 0.50)),
        "thickness_p90": float(np.quantile(dists, 0.90)),
        "thickness_mean": float(np.mean(dists)),
    }


def _local_mc(
    model: HybridHullEikonalSDF,
    ctx: dict[str, torch.Tensor],
    device: torch.device,
    center: np.ndarray,
    half_span: float,
    grid_res: int = 128,
    use_exposure_floor: bool = True,
) -> trimesh.Trimesh | None:
    gx = np.linspace(center[0] - half_span, center[0] + half_span, grid_res, dtype=np.float32)
    gy = np.linspace(center[1] - half_span, center[1] + half_span, grid_res, dtype=np.float32)
    gz = np.linspace(center[2] - half_span, center[2] + half_span, grid_res, dtype=np.float32)
    xx, yy, zz = np.meshgrid(gx, gy, gz, indexing="ij")
    pts = np.stack([xx, yy, zz], axis=-1).reshape(-1, 3)
    preds = []
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
        for i in range(0, len(pts), 65536):
            chunk = torch.from_numpy(pts[i : i + 65536]).unsqueeze(0).to(device)
            p = model.decode_queries(ctx, chunk, use_exposure_floor=use_exposure_floor).squeeze(0).float().cpu().numpy()
            preds.append(p)
    grid = np.concatenate(preds, axis=0).reshape(grid_res, grid_res, grid_res)
    if not (grid.min() < 0.0 < grid.max()):
        return None
    verts, faces, _, _ = marching_cubes(grid, level=0.0)
    step = (2.0 * half_span) / (grid_res - 1)
    verts = verts * step + np.array([gx[0], gy[0], gz[0]], dtype=np.float32)
    return trimesh.Trimesh(vertices=verts, faces=faces, process=True)


def run_ost046_exposure_check(
    model: HybridHullEikonalSDF,
    device: torch.device,
    trex_path: Path,
    mammoth_path: Path,
    out_dir: Path,
) -> dict[str, Any]:
    """OST-046: Before/after visual close-ups of T. rex teeth and Mammuthus tusks for is_exposed floor modulation."""
    cases = [
        {
            "slug": "trex_jaws",
            "label": "T. rex Skull & Teeth",
            "path": trex_path,
            "clade": "crocodylia",
            "traits": GENUS_TRAIT_PRIORS["tyrannosaurus"],
            "zoom_quantile": (0.15, 0.85),  # anterior skull
            "elev": 14,
            "azim": 15,
        },
        {
            "slug": "mammuthus_tusks",
            "label": "Mammuthus Skull & Tusks",
            "path": mammoth_path,
            "clade": "mammalia",
            "traits": {"habitat": "terrestrial", "climate": "temperate", "diet": "herbivore", "posture": "quadruped", "size_tier": "giant"},
            "zoom_quantile": (0.10, 0.50),
            "elev": 16,
            "azim": 20,
        },
    ]

    fig = plt.figure(figsize=(16, 10), facecolor="#0f172a")
    results: dict[str, Any] = {}

    for row, c in enumerate(cases):
        raw = trimesh.load(c["path"], force="mesh")
        centroid = raw.vertices.mean(axis=0)
        radius = float(np.linalg.norm(raw.vertices - centroid, axis=1).max())
        b_norm = raw.copy()
        b_norm.vertices = (raw.vertices - centroid) / radius
        b_pts, b_fidx = trimesh.sample.sample_surface(b_norm, 8192)
        b_nrm = np.nan_to_num(b_norm.face_normals[b_fidx], nan=0.0)
        bone_in = torch.from_numpy(np.concatenate([b_pts, b_nrm], axis=-1).astype(np.float32)).unsqueeze(0).to(device)
        clade_id = torch.tensor([CLADE_TO_ID[c["clade"]]], dtype=torch.long, device=device)
        trait_ids = torch.tensor([encode_traits(c["traits"])], dtype=torch.long, device=device)

        with torch.no_grad():
            ctx = model.encode_context(bone_in, clade_ids=clade_id, trait_ids=trait_ids, sample_z=False)
            _, aux = model.decode_queries(
                ctx, torch.from_numpy(b_pts.astype(np.float32)).unsqueeze(0).to(device), return_aux=True
            )
            p_exp = torch.sigmoid(aux["pred_exposed_logits"]).squeeze(0).cpu().numpy()
            p_den = aux["pred_density"].squeeze(0).cpu().numpy()

        # Find anterior/protrusion center: min Y for smithsonian meshes (-Y forward)
        ant_mask = b_pts[:, 1] <= np.quantile(b_pts[:, 1], 0.12)
        zoom_center = b_pts[ant_mask].mean(axis=0)
        zoom_span = 0.35

        m_before = _local_mc(model, ctx, device, zoom_center, zoom_span, grid_res=128, use_exposure_floor=False)
        m_after = _local_mc(model, ctx, device, zoom_center, zoom_span, grid_res=128, use_exposure_floor=True)
        b_crop = _crop_mesh(_decimate(b_norm, 20000), zoom_center, zoom_span)

        ax1 = fig.add_subplot(2, 3, row * 3 + 1, projection="3d", facecolor="#0f172a")
        _plot_panel(ax1, b_crop, _decimate(m_before, 15000) if m_before else None, c["elev"], c["azim"], zoom_center, zoom_span, f"{c['label']}\nBefore (fixed 0.02 floor)")

        ax2 = fig.add_subplot(2, 3, row * 3 + 2, projection="3d", facecolor="#0f172a")
        _plot_panel(ax2, b_crop, _decimate(m_after, 15000) if m_after else None, c["elev"], c["azim"], zoom_center, zoom_span, f"{c['label']}\nAfter (OST-039 is_exposed)")

        ax3 = fig.add_subplot(2, 3, row * 3 + 3, projection="3d", facecolor="#0f172a")
        local_idx = np.all(np.abs(b_pts - zoom_center[None, :]) <= zoom_span * 1.2, axis=1)
        pts_loc = b_pts[local_idx]
        sc = ax3.scatter(pts_loc[:, 0], pts_loc[:, 1], pts_loc[:, 2], c=p_exp[local_idx], cmap="inferno", vmin=0.0, vmax=1.0, s=4)
        ax3.set_xlim(zoom_center[0] - zoom_span, zoom_center[0] + zoom_span)
        ax3.set_ylim(zoom_center[1] - zoom_span, zoom_center[1] + zoom_span)
        ax3.set_zlim(zoom_center[2] - zoom_span, zoom_center[2] + zoom_span)
        ax3.view_init(elev=c["elev"], azim=c["azim"])
        ax3.set_box_aspect([1, 1, 1])
        ax3.set_axis_off()
        ax3.set_title(f"{c['label']}\np_exposed (mean={p_exp[local_idx].mean():.3f})", color="#f8fafc", fontsize=10)

        results[c["slug"]] = {
            "p_exposed_global_mean": float(p_exp.mean()),
            "p_exposed_anterior_mean": float(p_exp[local_idx].mean()),
            "p_exposed_anterior_max": float(p_exp[local_idx].max()),
            "pred_density_global_mean": float(p_den.mean()),
            "pred_density_anterior_mean": float(p_den[local_idx].mean()),
            "before_vol": float(abs(m_before.volume)) if m_before else 0.0,
            "after_vol": float(abs(m_after.volume)) if m_after else 0.0,
        }

    fig.suptitle("OST-046: is_exposed Flesh-Floor Modulation on T. rex Teeth & Mammuthus Tusks", color="#f8fafc", fontsize=14, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_png = out_dir / "ost046_exposure_closeups.png"
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=140, facecolor="#0f172a")
    plt.close(fig)
    (out_dir / "ost046_exposure_metrics.json").write_text(json.dumps(results, indent=2))
    return results

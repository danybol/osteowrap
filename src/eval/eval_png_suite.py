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

from src.data.traits import GENUS_TRAIT_PRIORS, REGION_TO_ID, encode_traits
from src.model.exposure_baselines import StandaloneBoneExposureNet
from src.model.geometry import compute_bridged_sdf_rms, normalize_by_rms, precompute_bridged_volume_rms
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
    ax.set_box_aspect([1, 1, 1], zoom=1.20)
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
    b_r = _decimate(bone, 18000).copy()
    s_r = _decimate(skin, 18000).copy()

    # OST-048: Align longest horizontal axis (XY PCA) to Y so Lateral/Front/Rear are consistent across species
    b_xy = b_r.vertices[:, :2] - b_r.vertices[:, :2].mean(axis=0)
    evals, evecs = np.linalg.eigh(np.cov(b_xy.T))
    major_xy = evecs[:, np.argmax(evals)]
    # Rotate so major_xy maps to (0, 1) (Y-axis)
    angle = np.arctan2(major_xy[0], major_xy[1])
    c, s = np.cos(angle), np.sin(angle)
    rot_z = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    b_r.vertices = b_r.vertices @ rot_z.T
    s_r.vertices = s_r.vertices @ rot_z.T

    all_v = np.vstack([s_r.vertices, b_r.vertices])
    center = 0.5 * (all_v.min(axis=0) + all_v.max(axis=0))
    span = (all_v.max(axis=0) - all_v.min(axis=0)).max() * 0.44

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


def compute_anterior_cutoff(b_pts: np.ndarray, q: float = 0.35) -> tuple[int, float]:
    """Return (longest_horizontal_axis, quantile_cutoff) isolating the anterior cranial/tusk region."""
    ext = b_pts.max(axis=0) - b_pts.min(axis=0)
    h_ax = 0 if ext[0] >= ext[1] else 1
    x_cut = float(np.quantile(b_pts[:, h_ax], q))
    return h_ax, x_cut


def _prepare_exposure_ctx(
    bone_pts: torch.Tensor,
    bone_nrm: torch.Tensor,
    clade_id: torch.Tensor,
    region_id: torch.Tensor,
    exposure_model: StandaloneBoneExposureNet | None = None,
    anterior_exposure_guard: bool = False,
    anterior_quantile: float = 0.35,
) -> dict[str, Any]:
    cent = bone_pts.mean(dim=1, keepdim=True)
    rms = torch.sqrt(((bone_pts - cent) ** 2).sum(dim=-1).mean(dim=1, keepdim=True)).unsqueeze(-1).clamp(min=1e-4)
    b_rms = normalize_by_rms(bone_pts, cent, rms)
    bvol = precompute_bridged_volume_rms(b_rms, grid_res=64, close_radius=0.33, flood_fill=True)
    bone_logits = (
        exposure_model.forward_bone(bone_pts, bone_nrm, clade_ids=clade_id, region_ids=region_id, bridged_vol=bvol)
        if exposure_model is not None
        else None
    )
    h_ax: int | None = None
    x_cut: float | None = None
    if anterior_exposure_guard:
        h_ax, x_cut = compute_anterior_cutoff(bone_pts.squeeze(0).detach().cpu().numpy(), q=anterior_quantile)
        if bone_logits is not None:
            ant_b = bone_pts[..., h_ax] <= x_cut
            bone_logits = torch.where(ant_b, bone_logits, torch.full_like(bone_logits, -12.0))
    return {
        "bone_pts": bone_pts,
        "bone_nrm": bone_nrm,
        "clade_id": clade_id,
        "region_id": region_id,
        "cent": cent,
        "rms": rms,
        "b_rms": b_rms,
        "bvol": bvol,
        "bone_logits": bone_logits,
        "h_ax": h_ax,
        "x_cut": x_cut,
    }


def _predict_external_exposure(
    exposure_model: StandaloneBoneExposureNet,
    exp_ctx: dict[str, Any],
    query_pts: torch.Tensor,
) -> torch.Tensor:
    q_rms = normalize_by_rms(query_pts, exp_ctx["cent"], exp_ctx["rms"])
    bsdf = compute_bridged_sdf_rms(
        exp_ctx["b_rms"],
        q_rms,
        grid_res=64,
        close_radius=0.33,
        flood_fill=True,
        precomputed=exp_ctx["bvol"],
    )
    probs = exposure_model.predict_probs(
        exp_ctx["bone_pts"],
        exp_ctx["bone_nrm"],
        query_pts,
        clade_ids=exp_ctx["clade_id"],
        region_ids=exp_ctx["region_id"],
        bridged_sdf=bsdf,
        bridged_vol=exp_ctx["bvol"],
        bone_logits=exp_ctx.get("bone_logits"),
    )
    if exp_ctx.get("h_ax") is not None and exp_ctx.get("x_cut") is not None:
        ant_mask = query_pts[..., int(exp_ctx["h_ax"])] <= float(exp_ctx["x_cut"])
        probs = probs * ant_mask.to(probs.dtype)
    return probs


def _local_mc(
    model: HybridHullEikonalSDF,
    ctx: dict[str, torch.Tensor],
    device: torch.device,
    center: np.ndarray,
    half_span: float,
    grid_res: int = 128,
    use_exposure_floor: bool = True,
    exposure_model: StandaloneBoneExposureNet | None = None,
    exp_ctx: dict[str, Any] | None = None,
    hard_exclude_tau: float | None = None,
) -> trimesh.Trimesh | None:
    gx = np.linspace(center[0] - half_span, center[0] + half_span, grid_res, dtype=np.float32)
    gy = np.linspace(center[1] - half_span, center[1] + half_span, grid_res, dtype=np.float32)
    gz = np.linspace(center[2] - half_span, center[2] + half_span, grid_res, dtype=np.float32)
    xx, yy, zz = np.meshgrid(gx, gy, gz, indexing="ij")
    pts = np.stack([xx, yy, zz], axis=-1).reshape(-1, 3)
    preds = []
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
        for i in range(0, len(pts), 32768):
            chunk = torch.from_numpy(pts[i : i + 32768]).unsqueeze(0).to(device)
            ext_p = (
                _predict_external_exposure(exposure_model, exp_ctx, chunk)
                if (use_exposure_floor and exposure_model is not None and exp_ctx is not None)
                else None
            )
            p = (
                model.decode_queries(
                    ctx,
                    chunk,
                    use_exposure_floor=use_exposure_floor,
                    external_p_exposed=ext_p,
                    hard_exclude_tau=hard_exclude_tau if use_exposure_floor else None,
                )
                .squeeze(0)
                .float()
                .cpu()
                .numpy()
            )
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
    exposure_model: StandaloneBoneExposureNet | None = None,
    hard_exclude_tau: float | None = None,
    sem_tagger: Any | None = None,
    semantic_exposure_targets: tuple[str, ...] = (),
) -> dict[str, Any]:
    """OST-046: Before/after visual close-ups of T. rex teeth and Mammuthus tusks for is_exposed floor modulation."""
    cases = [
        {
            "slug": "trex_jaws",
            "target_slug": "trex",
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
            "target_slug": "mammuthus",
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
    reg_id = torch.tensor([REGION_TO_ID["full_body"]], dtype=torch.long, device=device)

    for row, c in enumerate(cases):
        raw = trimesh.load(c["path"], force="mesh")
        centroid = raw.vertices.mean(axis=0)
        radius = float(np.linalg.norm(raw.vertices - centroid, axis=1).max())
        b_norm = raw.copy()
        b_norm.vertices = (raw.vertices - centroid) / radius
        b_pts, b_fidx = trimesh.sample.sample_surface(b_norm, 8192)
        b_nrm = np.nan_to_num(b_norm.face_normals[b_fidx], nan=0.0)
        b_pts_t = torch.from_numpy(b_pts.astype(np.float32)).unsqueeze(0).to(device)
        b_nrm_t = torch.from_numpy(b_nrm.astype(np.float32)).unsqueeze(0).to(device)
        bone_in = torch.cat([b_pts_t, b_nrm_t], dim=-1)
        clade_id = torch.tensor([CLADE_TO_ID[c["clade"]]], dtype=torch.long, device=device)
        trait_ids = torch.tensor([encode_traits(c["traits"])], dtype=torch.long, device=device)

        use_sem_here = sem_tagger is not None and (
            c["target_slug"] in semantic_exposure_targets or getattr(model, "use_semantic_exposure", False)
        )
        sem_p_exp_t = None
        if use_sem_here:
            sem_out = sem_tagger.tag_points(b_pts, normals=b_nrm)
            sem_p_exp_t = torch.from_numpy(sem_out["is_exposed"].astype(np.float32)).unsqueeze(0).to(device)

        with torch.no_grad():
            use_ext_here = (exposure_model is not None) and (not use_sem_here)
            exp_ctx = (
                _prepare_exposure_ctx(
                    b_pts_t,
                    b_nrm_t,
                    clade_id,
                    reg_id,
                    exposure_model=exposure_model,
                    anterior_exposure_guard=(hard_exclude_tau is not None),
                )
                if use_ext_here
                else None
            )
            bone_p_exp = (
                _predict_external_exposure(exposure_model, exp_ctx, b_pts_t)
                if (use_ext_here and exp_ctx is not None)
                else sem_p_exp_t
            )
            ctx_base = model.encode_context(
                bone_in, clade_ids=clade_id, trait_ids=trait_ids, sample_z=False, bone_p_exposed=None
            )
            _, aux = model.decode_queries(ctx_base, b_pts_t, return_aux=True)
            if bone_p_exp is not None:
                p_exp_t = bone_p_exp
            else:
                p_exp_t = torch.sigmoid(aux["pred_exposed_logits"])
            p_exp = p_exp_t.squeeze(0).cpu().numpy()
            p_den = aux["pred_density"].squeeze(0).cpu().numpy()
            ctx_after = (
                model.encode_context(
                    bone_in, clade_ids=clade_id, trait_ids=trait_ids, sample_z=False, bone_p_exposed=p_exp_t
                )
                if (bone_p_exp is not None or hard_exclude_tau is not None)
                else ctx_base
            )

        # Find anterior/protrusion center along longest horizontal axis (-min end)
        ext = b_pts.max(axis=0) - b_pts.min(axis=0)
        h_ax = 0 if ext[0] >= ext[1] else 1
        ant_mask = b_pts[:, h_ax] <= np.quantile(b_pts[:, h_ax], 0.12)
        zoom_center = b_pts[ant_mask].mean(axis=0)
        zoom_span = 0.35

        m_before = _local_mc(model, ctx_base, device, zoom_center, zoom_span, grid_res=128, use_exposure_floor=False)
        m_after = _local_mc(
            model,
            ctx_after,
            device,
            zoom_center,
            zoom_span,
            grid_res=128,
            use_exposure_floor=True,
            exposure_model=exposure_model,
            exp_ctx=exp_ctx,
            hard_exclude_tau=hard_exclude_tau,
        )
        m_tight_before = _local_mc(model, ctx_base, device, zoom_center, 0.18, grid_res=96, use_exposure_floor=False)
        m_tight_after = _local_mc(
            model,
            ctx_after,
            device,
            zoom_center,
            0.18,
            grid_res=96,
            use_exposure_floor=True,
            exposure_model=exposure_model,
            exp_ctx=exp_ctx,
            hard_exclude_tau=hard_exclude_tau,
        )
        b_crop = _crop_mesh(_decimate(b_norm, 20000), zoom_center, zoom_span)

        ax1 = fig.add_subplot(2, 3, row * 3 + 1, projection="3d", facecolor="#0f172a")
        _plot_panel(ax1, b_crop, _decimate(m_before, 15000) if m_before else None, c["elev"], c["azim"], zoom_center, zoom_span, f"{c['label']}\nBefore (fixed 0.02 floor)")

        after_tag = (
            f"Hard excl tau={hard_exclude_tau:.2f}"
            if hard_exclude_tau is not None
            else ("Approach B is_exposed" if exposure_model is not None else "OST-039 is_exposed")
        )
        if use_sem_here:
            after_tag += " + CLIPSeg"
        ax2 = fig.add_subplot(2, 3, row * 3 + 2, projection="3d", facecolor="#0f172a")
        _plot_panel(ax2, b_crop, _decimate(m_after, 15000) if m_after else None, c["elev"], c["azim"], zoom_center, zoom_span, f"{c['label']}\nAfter ({after_tag})")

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
            "tight_before_vol": float(abs(m_tight_before.volume)) if m_tight_before else 0.0,
            "tight_after_vol": float(abs(m_tight_after.volume)) if m_tight_after else 0.0,
        }

    fig.suptitle("OST-046: is_exposed Flesh-Floor Modulation on T. rex Teeth & Mammuthus Tusks", color="#f8fafc", fontsize=14, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_png = out_dir / "ost046_exposure_closeups.png"
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=140, facecolor="#0f172a")
    plt.close(fig)
    (out_dir / "ost046_exposure_metrics.json").write_text(json.dumps(results, indent=2))
    return results


def prune_floating_islands(mesh: trimesh.Trimesh, min_vol_frac: float = 0.01, keep_largest_only: bool = True) -> trimesh.Trimesh:
    """OST-048: Remove detached floating shards/wisps (keep largest component or >= min_vol_frac)."""
    if len(mesh.faces) == 0:
        return mesh
    comps = mesh.split(only_watertight=False)
    if len(comps) <= 1:
        return mesh
    vols = [float(abs(c.volume)) if c.is_watertight else float(abs(c.area) * 1e-3) for c in comps]
    if keep_largest_only:
        return comps[int(np.argmax(vols))]
    max_v = max(vols)
    kept = [c for c, v in zip(comps, vols) if v >= max_v * min_vol_frac]
    if not kept:
        kept = [comps[int(np.argmax(vols))]]
    if len(kept) == 1:
        return kept[0]
    return trimesh.util.concatenate(kept)


def _auto_feature_regions(b_norm: trimesh.Trimesh) -> list[tuple[str, np.ndarray, float, float, float]]:
    """Select 6 anatomical close-up regions (Anterior/Skull, Mid-Torso, Pelvis, Tail/Posterior, Dorsal, Distal Limbs)."""
    v = b_norm.vertices
    ext = v.max(axis=0) - v.min(axis=0)
    # Longest horizontal axis (X or Y)
    horiz_axis = 0 if ext[0] >= ext[1] else 1
    azim_side = -90.0 if horiz_axis == 0 else 0.0
    azim_front = 0.0 if horiz_axis == 0 else -90.0

    # Anterior 15%, Mid 40-60%, Posterior 85%, Lower 15% (distal limbs)
    q15 = np.quantile(v[:, horiz_axis], 0.12)
    q85 = np.quantile(v[:, horiz_axis], 0.88)
    z_lo = np.quantile(v[:, 2], 0.15)
    z_hi = np.quantile(v[:, 2], 0.85)

    ant_pts = v[v[:, horiz_axis] <= q15]
    post_pts = v[v[:, horiz_axis] >= q85]
    limb_pts = v[v[:, 2] <= z_lo]
    dorsal_pts = v[v[:, 2] >= z_hi]
    mid_mask = (v[:, horiz_axis] > np.quantile(v[:, horiz_axis], 0.35)) & (v[:, horiz_axis] < np.quantile(v[:, horiz_axis], 0.65))
    mid_pts = v[mid_mask] if mid_mask.sum() > 10 else v
    pelvis_mask = (v[:, horiz_axis] > np.quantile(v[:, horiz_axis], 0.60)) & (v[:, horiz_axis] < np.quantile(v[:, horiz_axis], 0.82))
    pelvis_pts = v[pelvis_mask] if pelvis_mask.sum() > 10 else v

    return [
        ("Anterior / Skull & Teeth/Tusks", ant_pts.mean(axis=0), 0.34, 14, azim_front + 20),
        ("Torso & Ribcage", mid_pts.mean(axis=0), 0.42, 12, azim_side),
        ("Pelvis & Hindlimb Root", pelvis_pts.mean(axis=0), 0.38, 14, azim_side),
        ("Posterior / Tail Base", post_pts.mean(axis=0), 0.38, 14, azim_side),
        ("Dorsal Ridge / Spine", dorsal_pts.mean(axis=0), 0.42, 55, azim_side),
        ("Distal Limbs", limb_pts.mean(axis=0), 0.38, 12, azim_side),
    ]


def sample_bone_points(
    mesh: trimesh.Trimesh,
    n_pts: int,
    mode: str = "uniform",
) -> tuple[np.ndarray, np.ndarray]:
    """OST-057: Sample bone surface points uniformly or with curvature weighting."""
    if mode != "curvature" or len(mesh.faces) < 16:
        b_pts, b_fidx = trimesh.sample.sample_surface(mesh, n_pts)
        b_nrm = np.nan_to_num(mesh.face_normals[b_fidx], nan=0.0)
        return b_pts, b_nrm

    # Oversample 3x uniformly, then weight by local normal variation (curvature proxy)
    b_pts_pool, b_fidx_pool = trimesh.sample.sample_surface(mesh, n_pts * 3)
    b_nrm_pool = np.nan_to_num(mesh.face_normals[b_fidx_pool], nan=0.0)
    # Use face area + adjacent face angle to weight high-curvature regions (teeth, tusks, claws)
    face_curv = np.ones(len(mesh.faces), dtype=np.float64)
    if len(mesh.face_adjacency) > 0:
        adj = mesh.face_adjacency
        ang = mesh.face_adjacency_angles
        np.add.at(face_curv, adj[:, 0], ang)
        np.add.at(face_curv, adj[:, 1], ang)
    w = np.clip(face_curv[b_fidx_pool], 0.5, 6.0)
    probs = w / w.sum()
    rng = np.random.default_rng(42)
    sel = rng.choice(len(b_pts_pool), size=n_pts, replace=False, p=probs)
    return b_pts_pool[sel], b_nrm_pool[sel]


def run_full_eval_suite(
    ckpt_path: Path,
    targets_dir: Path,
    out_dir: Path,
    grid_res: int = 128,
    n_bone_pts: int = 4096,
    prune_islands: bool = False,
    smooth_sdf_sigma: float = 0.0,
    taubin_iters: int = 0,
    bone_sampling: str = "uniform",
    exposure_ckpt_path: Path | None = None,
    smin_fallback: bool = False,
    smin_k: float = 0.08,
    hard_exclude_tau: float | None = None,
    semantic_exposure_targets: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Run OST-047 overviews/closeups + OST-046 exposure + OST-052/055/063 automated QA across all available targets."""
    from scipy.ndimage import gaussian_filter

    from src.data.traits import BODY_REGIONS, PRESERVATION_STATES, REGION_TO_ID
    from src.eval.qa_suite import format_qa_markdown, run_qa_for_specimen
    from src.model.checkpoint import load_model_from_checkpoint

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _, _ = load_model_from_checkpoint(ckpt_path, device)
    if smin_fallback and hasattr(model, "smin_fallback"):
        model.smin_fallback = True
        model.smin_k = float(smin_k)

    exposure_model: StandaloneBoneExposureNet | None = None
    if exposure_ckpt_path is not None:
        exp_state = torch.load(exposure_ckpt_path, map_location=device)
        exp_kwargs = exp_state.get("model_kwargs", {"d_model": 128})
        exposure_model = StandaloneBoneExposureNet(**exp_kwargs).to(device)
        exposure_model.load_state_dict(exp_state["model_state_dict"])
        exposure_model.eval()

    sem_tagger = None
    if (getattr(model, "use_semantic_exposure", False) or len(semantic_exposure_targets) > 0) and exposure_model is None:
        from src.model.semantic_exposure import MultiViewSemanticExposureTagger

        sem_tagger = MultiViewSemanticExposureTagger(device=str(device))

    target_specs = [
        {
            "slug": "trex",
            "label": "T. rex (Smithsonian)",
            "file": "smithsonian_trex.glb",
            "clade": "crocodylia",
            "traits": GENUS_TRAIT_PRIORS["tyrannosaurus"],
            "palette": "trex",
        },
        {
            "slug": "triceratops",
            "label": "Triceratops (Smithsonian)",
            "file": "smithsonian_triceratops.ply",
            "clade": "crocodylia",
            "traits": GENUS_TRAIT_PRIORS["triceratops"],
            "palette": "ceratopsian",
        },
        {
            "slug": "brachyceratops",
            "label": "Brachyceratops (Smithsonian)",
            "file": "smithsonian_brachyceratops.glb",
            "clade": "crocodylia",
            "traits": GENUS_TRAIT_PRIORS["triceratops"],
            "palette": "ceratopsian",
        },
        {
            "slug": "mammuthus",
            "label": "Mammuthus (Smithsonian)",
            "file": "smithsonian_mammuthus.glb",
            "clade": "mammalia",
            "traits": {"habitat": "terrestrial", "climate": "temperate", "diet": "herbivore", "posture": "quadruped", "size_tier": "giant"},
            "palette": "mammuthus",
        },
    ]

    pres_id = torch.tensor([PRESERVATION_STATES.index("fresh_live")], dtype=torch.long, device=device)
    reg_id = torch.tensor([REGION_TO_ID["full_body"]], dtype=torch.long, device=device)

    qa_report: dict[str, Any] = {}
    metrics_report: dict[str, Any] = {}
    out_dir.mkdir(parents=True, exist_ok=True)

    ost046_res: dict[str, Any] = {}
    trex_p = targets_dir / "smithsonian_trex.glb"
    mammoth_p = targets_dir / "smithsonian_mammuthus.glb"
    if trex_p.exists() and mammoth_p.exists():
        ost046_res = run_ost046_exposure_check(
            model,
            device,
            trex_p,
            mammoth_p,
            out_dir,
            exposure_model=exposure_model,
            hard_exclude_tau=hard_exclude_tau,
            sem_tagger=sem_tagger,
            semantic_exposure_targets=semantic_exposure_targets,
        )

    for spec in target_specs:
        mesh_path = targets_dir / spec["file"]
        if not mesh_path.exists():
            continue
        raw = trimesh.load(mesh_path, force="mesh")
        centroid = raw.vertices.mean(axis=0)
        radius = float(np.linalg.norm(raw.vertices - centroid, axis=1).max())
        b_norm = raw.copy()
        b_norm.vertices = (raw.vertices - centroid) / radius

        # OST-056: Isotropic bbox-centered padded grid to prevent tail-tip clipping
        b_center = 0.5 * (b_norm.bounds[0] + b_norm.bounds[1])
        half_span = float((b_norm.bounds[1] - b_norm.bounds[0]).max()) * 0.5 + 0.45
        gx = np.linspace(b_center[0] - half_span, b_center[0] + half_span, grid_res, dtype=np.float32)
        gy = np.linspace(b_center[1] - half_span, b_center[1] + half_span, grid_res, dtype=np.float32)
        gz = np.linspace(b_center[2] - half_span, b_center[2] + half_span, grid_res, dtype=np.float32)
        xx, yy, zz = np.meshgrid(gx, gy, gz, indexing="ij")
        grid_pts = np.stack([xx, yy, zz], axis=-1).reshape(-1, 3)
        step = (2.0 * half_span) / (grid_res - 1)
        g_min = np.array([gx[0], gy[0], gz[0]], dtype=np.float64)
        g_max = np.array([gx[-1], gy[-1], gz[-1]], dtype=np.float64)

        b_pts, b_nrm = sample_bone_points(b_norm, n_bone_pts, mode=bone_sampling)
        b_pts_t = torch.from_numpy(b_pts.astype(np.float32)).unsqueeze(0).to(device)
        b_nrm_t = torch.from_numpy(b_nrm.astype(np.float32)).unsqueeze(0).to(device)
        bone_in = torch.cat([b_pts_t, b_nrm_t], dim=-1)
        clade_id = torch.tensor([CLADE_TO_ID[spec["clade"]]], dtype=torch.long, device=device)
        trait_ids = torch.tensor([encode_traits(spec["traits"])], dtype=torch.long, device=device)

        use_sem_here = sem_tagger is not None and (
            spec["slug"] in semantic_exposure_targets or getattr(model, "use_semantic_exposure", False)
        )
        sem_p_exp_t = None
        if use_sem_here:
            sem_out = sem_tagger.tag_points(b_pts, normals=b_nrm)
            sem_p_exp_t = torch.from_numpy(sem_out["is_exposed"].astype(np.float32)).unsqueeze(0).to(device)

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            use_ext_here = (exposure_model is not None) and (not use_sem_here)
            exp_ctx = (
                _prepare_exposure_ctx(
                    b_pts_t,
                    b_nrm_t,
                    clade_id,
                    reg_id,
                    exposure_model=exposure_model,
                    anterior_exposure_guard=(hard_exclude_tau is not None),
                )
                if use_ext_here
                else None
            )
            bone_p_exp = (
                _predict_external_exposure(exposure_model, exp_ctx, b_pts_t)
                if (use_ext_here and exp_ctx is not None)
                else sem_p_exp_t
            )
            ctx = model.encode_context(
                bone_in,
                clade_ids=clade_id,
                trait_ids=trait_ids,
                body_region_ids=reg_id,
                preservation_state_ids=pres_id,
                sample_z=False,
                bone_p_exposed=bone_p_exp,
            )
            if bone_p_exp is None and hard_exclude_tau is not None:
                _, aux_b = model.decode_queries(ctx, b_pts_t, return_aux=True)
                p_exp_t = torch.sigmoid(aux_b["pred_exposed_logits"])
                ctx = model.encode_context(
                    bone_in,
                    clade_ids=clade_id,
                    trait_ids=trait_ids,
                    body_region_ids=reg_id,
                    preservation_state_ids=pres_id,
                    sample_z=False,
                    bone_p_exposed=p_exp_t,
                )
                p_exp = p_exp_t.squeeze(0).float().cpu().numpy()
            elif bone_p_exp is not None:
                p_exp = bone_p_exp.squeeze(0).float().cpu().numpy()
            else:
                _, aux_b = model.decode_queries(ctx, b_pts_t, return_aux=True)
                p_exp = torch.sigmoid(aux_b["pred_exposed_logits"]).squeeze(0).float().cpu().numpy()

            preds = []
            for i in range(0, len(grid_pts), 32768):
                chunk = torch.from_numpy(grid_pts[i : i + 32768]).unsqueeze(0).to(device)
                ext_p = (
                    _predict_external_exposure(exposure_model, exp_ctx, chunk)
                    if (exposure_model is not None and exp_ctx is not None)
                    else None
                )
                preds.append(
                    model.decode_queries(
                        ctx,
                        chunk,
                        use_exposure_floor=True,
                        external_p_exposed=ext_p,
                        hard_exclude_tau=hard_exclude_tau,
                    )
                    .squeeze(0)
                    .float()
                    .cpu()
                    .numpy()
                )

        from scipy.ndimage import binary_fill_holes

        sdf_grid = np.concatenate(preds, axis=0).reshape(grid_res, grid_res, grid_res)
        if smooth_sdf_sigma > 0.0:
            sdf_grid = gaussian_filter(sdf_grid, sigma=smooth_sdf_sigma)
        inside = sdf_grid <= 0.0
        hollow_air = binary_fill_holes(inside) & (~inside)
        if np.any(hollow_air):
            sdf_grid = np.where(hollow_air, -np.maximum(np.abs(sdf_grid), 0.01), sdf_grid)
        pad_val = float(max(sdf_grid.max(), 0.05))
        sdf_padded = np.pad(sdf_grid, 1, mode="constant", constant_values=pad_val)
        verts, faces, _, _ = marching_cubes(sdf_padded, level=0.0)
        verts = (verts - 1.0) * step + g_min.astype(np.float32)
        skin = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
        if prune_islands:
            skin = prune_floating_islands(skin, min_vol_frac=0.01)
        if taubin_iters > 0:
            trimesh.smoothing.filter_taubin(skin, lamb=0.5, nu=-0.53, iterations=taubin_iters)

        skin.export(out_dir / f"{spec['slug']}_skin.ply")
        render_overview_png(b_norm, skin, out_dir / f"ost047_{spec['slug']}_overview.png", spec["label"], spec["palette"])
        regions = _auto_feature_regions(b_norm)
        render_feature_closeups_png(
            b_norm, skin, out_dir / f"ost047_{spec['slug']}_closeups.png", spec["label"], spec["palette"], regions
        )

        # Anterior mask along longest horizontal axis
        ext = b_pts.max(axis=0) - b_pts.min(axis=0)
        h_ax = 0 if ext[0] >= ext[1] else 1
        ant_mask = b_pts[:, h_ax] <= np.quantile(b_pts[:, h_ax], 0.12)
        b_vol = ost046_res.get("trex_jaws" if spec["slug"] == "trex" else "mammuthus_tusks", {}).get("before_vol")
        a_vol = ost046_res.get("trex_jaws" if spec["slug"] == "trex" else "mammuthus_tusks", {}).get("after_vol")
        tb_vol = ost046_res.get("trex_jaws" if spec["slug"] == "trex" else "mammuthus_tusks", {}).get("tight_before_vol")
        ta_vol = ost046_res.get("trex_jaws" if spec["slug"] == "trex" else "mammuthus_tusks", {}).get("tight_after_vol")

        qa_report[spec["slug"]] = run_qa_for_specimen(
            b_norm,
            skin,
            model=model,
            ctx=ctx,
            device=device,
            b_pts=b_pts,
            p_exposed=p_exp,
            anterior_mask=ant_mask,
            before_vol=b_vol if spec["slug"] in ("trex", "mammuthus") else None,
            after_vol=a_vol if spec["slug"] in ("trex", "mammuthus") else None,
            grid_min=g_min,
            grid_max=g_max,
            tight_before_vol=tb_vol if spec["slug"] in ("trex", "mammuthus") else None,
            tight_after_vol=ta_vol if spec["slug"] in ("trex", "mammuthus") else None,
            slug=spec["slug"],
            exposure_thresh=hard_exclude_tau if hard_exclude_tau is not None else 0.50,
        )
        metrics_report[spec["slug"]] = compute_mesh_metrics(b_norm, skin)
        print(f"[{spec['slug']}] QA={qa_report[spec['slug']]['overall_status']} | faces={len(skin.faces)} | wt={skin.is_watertight}")
        import gc
        del sdf_grid, preds, skin
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    (out_dir / "ost052_qa_report.json").write_text(json.dumps(qa_report, indent=2))
    md_text = format_qa_markdown(qa_report)
    (out_dir / "ost052_qa_report.md").write_text(md_text)
    (out_dir / "ost047_metrics.json").write_text(json.dumps(metrics_report, indent=2))
    print("\n" + md_text)
    return qa_report


def main() -> None:
    parser = argparse.ArgumentParser(description="OST-046, OST-047 & OST-052 Automated PNG & Numerical QA Suite")
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--exposure-ckpt", type=Path, default=None)
    parser.add_argument("--targets-dir", type=Path, default=Path("data/fossils"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/eval_suite"))
    parser.add_argument("--grid-res", type=int, default=128)
    parser.add_argument("--n-bone-pts", type=int, default=4096)
    parser.add_argument("--prune-islands", action="store_true")
    parser.add_argument("--smooth-sdf-sigma", type=float, default=0.0)
    parser.add_argument("--taubin-iters", type=int, default=0)
    parser.add_argument("--bone-sampling", choices=["uniform", "curvature"], default="uniform")
    parser.add_argument("--smin-fallback", action="store_true")
    parser.add_argument("--smin-k", type=float, default=0.08)
    parser.add_argument("--hard-exclude-tau", type=float, default=None, help="OST-138: Hard d_bone exclusion threshold for p_exposed")
    parser.add_argument("--semantic-exposure-targets", default="", help="Comma-separated target slugs (e.g. trex) for zero-shot 2D->3D semantic masks")
    args = parser.parse_args()
    sem_targets = tuple(s.strip() for s in args.semantic_exposure_targets.split(",") if s.strip())
    run_full_eval_suite(
        ckpt_path=args.ckpt,
        targets_dir=args.targets_dir,
        out_dir=args.out_dir,
        grid_res=args.grid_res,
        n_bone_pts=args.n_bone_pts,
        prune_islands=args.prune_islands,
        smooth_sdf_sigma=args.smooth_sdf_sigma,
        taubin_iters=args.taubin_iters,
        bone_sampling=args.bone_sampling,
        exposure_ckpt_path=args.exposure_ckpt,
        smin_fallback=args.smin_fallback,
        smin_k=args.smin_k,
        hard_exclude_tau=args.hard_exclude_tau,
        semantic_exposure_targets=sem_targets,
    )


if __name__ == "__main__":
    main()


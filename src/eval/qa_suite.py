"""OST-052: Automated numerical mesh & field QA suite (JSON + PASS/WARN/FAIL gates)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import trimesh


def _gate(val: float, pass_ok: bool, warn_ok: bool) -> str:
    if pass_ok:
        return "PASS"
    if warn_ok:
        return "WARN"
    return "FAIL"


def check_connected_components(skin: trimesh.Trimesh) -> dict[str, Any]:
    """(1) Connected-component count & floating-island volume %."""
    if len(skin.faces) == 0:
        return {
            "num_components": 0,
            "largest_comp_vol_pct": 0.0,
            "floating_island_vol_pct": 100.0,
            "num_tiny_islands": 0,
            "status": "FAIL",
        }
    comps = skin.split(only_watertight=False)
    vols = []
    for c in comps:
        v = float(abs(c.volume)) if c.is_watertight else float(abs(c.area) * 1e-3)
        if v <= 1e-12:
            v = float(len(c.faces)) * 1e-9
        vols.append(v)
    vols_arr = np.sort(np.array(vols, dtype=np.float64))[::-1]
    total = float(vols_arr.sum())
    largest_pct = float(100.0 * vols_arr[0] / max(total, 1e-12))
    island_pct = float(max(0.0, 100.0 - largest_pct))
    tiny_count = int(np.sum((vols_arr / max(total, 1e-12)) < 0.005))
    num_comp = len(comps)
    status = _gate(
        island_pct,
        pass_ok=(num_comp == 1 or (island_pct <= 0.1 and num_comp <= 2)),
        warn_ok=(island_pct <= 2.0 and num_comp <= 5),
    )
    return {
        "num_components": num_comp,
        "largest_comp_vol_pct": round(largest_pct, 4),
        "floating_island_vol_pct": round(island_pct, 4),
        "num_tiny_islands": tiny_count,
        "status": status,
    }


def check_surface_roughness(skin: trimesh.Trimesh) -> dict[str, Any]:
    """(2) Surface roughness / Laplacian curvature energy & normal-variation score (lumpiness proxy)."""
    if len(skin.faces) < 4 or len(skin.vertices) < 4:
        return {
            "laplacian_energy_mean": 0.0,
            "laplacian_energy_p95": 0.0,
            "normal_var_mean_rad": 0.0,
            "normal_var_p95_rad": 0.0,
            "sharp_crease_pct": 0.0,
            "status": "FAIL",
        }

    # Use largest component to avoid degenerate tiny fragments skewing edge stats
    comps = skin.split(only_watertight=False)
    mesh = max(comps, key=lambda m: len(m.faces)) if len(comps) > 1 else skin

    verts = np.asarray(mesh.vertices, dtype=np.float64)
    edges = np.asarray(mesh.edges_unique, dtype=np.int64)
    e_vecs = verts[edges[:, 1]] - verts[edges[:, 0]]
    mean_edge = float(np.mean(np.linalg.norm(e_vecs, axis=1)))
    mean_edge = max(mean_edge, 1e-8)

    n_v = len(verts)
    nbr_sum = np.zeros_like(verts)
    nbr_cnt = np.zeros(n_v, dtype=np.float64)
    np.add.at(nbr_sum, edges[:, 0], verts[edges[:, 1]])
    np.add.at(nbr_sum, edges[:, 1], verts[edges[:, 0]])
    np.add.at(nbr_cnt, edges[:, 0], 1.0)
    np.add.at(nbr_cnt, edges[:, 1], 1.0)
    valid = nbr_cnt > 0
    lap = np.zeros_like(verts)
    lap[valid] = verts[valid] - (nbr_sum[valid] / nbr_cnt[valid, None])
    lap_norm = np.linalg.norm(lap[valid], axis=1) / mean_edge

    lap_mean = float(np.mean(lap_norm)) if len(lap_norm) > 0 else 0.0
    lap_p95 = float(np.quantile(lap_norm, 0.95)) if len(lap_norm) > 0 else 0.0

    angles = np.asarray(mesh.face_adjacency_angles, dtype=np.float64)
    if len(angles) > 0:
        nrm_mean = float(np.mean(angles))
        nrm_p95 = float(np.quantile(angles, 0.95))
        sharp_pct = float(np.mean(angles > np.deg2rad(35.0)) * 100.0)
    else:
        nrm_mean = nrm_p95 = sharp_pct = 0.0

    status = _gate(
        lap_mean,
        pass_ok=(lap_mean < 0.14 and nrm_mean < 0.24),
        warn_ok=(lap_mean < 0.24 and nrm_mean < 0.36),
    )
    return {
        "laplacian_energy_mean": round(lap_mean, 5),
        "laplacian_energy_p95": round(lap_p95, 5),
        "normal_var_mean_rad": round(nrm_mean, 5),
        "normal_var_p95_rad": round(nrm_p95, 5),
        "sharp_crease_pct": round(sharp_pct, 3),
        "status": status,
    }


def check_alpha_smoothness(
    model: Any,
    ctx: dict[str, torch.Tensor],
    device: torch.device,
    sample_pts: np.ndarray,
    eps: float = 0.02,
) -> dict[str, Any]:
    """(3) alpha(q) spatial gradient smoothness via finite differences around near-surface points."""
    if not hasattr(model, "decode_queries"):
        return {"alpha_mean": 0.0, "alpha_std": 0.0, "alpha_grad_rms": 0.0, "alpha_grad_p95": 0.0, "status": "WARN"}
    if getattr(model, "zero_alpha", False):
        return {"alpha_mean": 0.0, "alpha_std": 0.0, "alpha_grad_rms": 0.0, "alpha_grad_p95": 0.0, "status": "PASS"}

    n_pts = min(1024, len(sample_pts))
    idx = np.linspace(0, len(sample_pts) - 1, n_pts, dtype=int)
    base = sample_pts[idx].astype(np.float32)

    # 3-axis finite difference
    offsets = np.eye(3, dtype=np.float32) * eps
    grads_sq = np.zeros(n_pts, dtype=np.float64)
    alpha_center = None

    def _eval_alpha(pts_np: np.ndarray) -> np.ndarray:
        outs = []
        with torch.no_grad():
            for i in range(0, len(pts_np), 4096):
                q = torch.from_numpy(pts_np[i : i + 4096]).unsqueeze(0).to(device)
                _, aux = model.decode_queries(ctx, q, return_aux=True)
                if "alpha" in aux:
                    outs.append(aux["alpha"].squeeze(0).float().cpu().numpy())
                else:
                    return np.zeros(len(pts_np), dtype=np.float32)
        return np.concatenate(outs, axis=0)

    alpha_center = _eval_alpha(base)
    if alpha_center is None or np.all(alpha_center == 0.0):
        return {"alpha_mean": 0.0, "alpha_std": 0.0, "alpha_grad_rms": 0.0, "alpha_grad_p95": 0.0, "status": "WARN"}

    for axis in range(3):
        a_pos = _eval_alpha(base + offsets[axis][None, :])
        a_neg = _eval_alpha(base - offsets[axis][None, :])
        da = (a_pos - a_neg) / (2.0 * eps)
        grads_sq += da.astype(np.float64) ** 2

    grad_mag = np.sqrt(grads_sq)
    grad_rms = float(np.sqrt(np.mean(grads_sq)))
    grad_p95 = float(np.quantile(grad_mag, 0.95))
    status = _gate(grad_rms, pass_ok=(grad_rms < 3.5), warn_ok=(grad_rms < 6.0))
    return {
        "alpha_mean": round(float(np.mean(alpha_center)), 4),
        "alpha_std": round(float(np.std(alpha_center)), 4),
        "alpha_grad_rms": round(grad_rms, 4),
        "alpha_grad_p95": round(grad_p95, 4),
        "status": status,
    }


def check_exposure_contrast(
    p_exposed: np.ndarray,
    anterior_mask: np.ndarray,
    before_vol: float | None = None,
    after_vol: float | None = None,
) -> dict[str, Any]:
    """(4) Anterior vs global p_exposed contrast & protrusion volume delta."""
    g_mean = float(np.mean(p_exposed))
    ant = p_exposed[anterior_mask] if np.any(anterior_mask) else p_exposed
    a_mean = float(np.mean(ant))
    a_p95 = float(np.quantile(ant, 0.95))
    a_max = float(np.max(ant))
    contrast = float(a_mean / max(g_mean, 1e-4))

    vol_delta_pct = None
    if before_vol is not None and after_vol is not None and before_vol > 1e-8:
        vol_delta_pct = float((before_vol - after_vol) / before_vol * 100.0)

    status = _gate(
        a_mean,
        pass_ok=(a_mean >= 0.25 and contrast >= 1.5) or (a_p95 >= 0.45 and contrast >= 1.5),
        warn_ok=(a_mean >= 0.12 or a_p95 >= 0.22),
    )
    out: dict[str, Any] = {
        "p_exposed_global_mean": round(g_mean, 4),
        "p_exposed_anterior_mean": round(a_mean, 4),
        "p_exposed_anterior_p95": round(a_p95, 4),
        "p_exposed_anterior_max": round(a_max, 4),
        "exposure_contrast": round(contrast, 3),
        "status": status,
    }
    if vol_delta_pct is not None:
        out["protrusion_vol_delta_pct"] = round(vol_delta_pct, 3)
    return out


def select_fossil_exposure_roi(b_pts: np.ndarray, slug: str = "") -> tuple[np.ndarray, np.ndarray]:
    """OST-086: Tag exposed-structure ROI (tusks/teeth/horns) vs buried torso/skull control points."""
    ext = b_pts.max(axis=0) - b_pts.min(axis=0)
    h_ax = 0 if ext[0] >= ext[1] else 1
    q_ant = np.quantile(b_pts[:, h_ax], 0.14)
    ant = b_pts[:, h_ax] <= q_ant
    # Control: mid-body torso/skull away from anterior protrusion
    q_mid_lo = np.quantile(b_pts[:, h_ax], 0.35)
    q_mid_hi = np.quantile(b_pts[:, h_ax], 0.75)
    ctrl = (b_pts[:, h_ax] >= q_mid_lo) & (b_pts[:, h_ax] <= q_mid_hi)

    if "mammuthus" in slug.lower() and np.any(ant):
        # Distal tusks protrude anteriorly and laterally from midline
        x_med = float(np.median(b_pts[ant, 0]))
        tusk_mask = ant & (np.abs(b_pts[:, 0] - x_med) >= 0.04)
        if np.sum(tusk_mask) >= 32:
            return tusk_mask, ctrl
    return ant, ctrl


def compute_roi_exposure_metrics(
    b_pts: np.ndarray,
    skin: trimesh.Trimesh,
    p_exposed: np.ndarray,
    roi_mask: np.ndarray,
    ctrl_mask: np.ndarray,
    tight_before_vol: float | None = None,
    tight_after_vol: float | None = None,
    slug: str = "",
) -> dict[str, Any]:
    """OST-086: Visually grounded ROI exposure gap, distal sheath thickness, and inter-tusk bridging check."""
    from scipy.spatial import cKDTree

    roi_pts = b_pts[roi_mask] if np.any(roi_mask) else b_pts
    roi_p = p_exposed[roi_mask] if np.any(roi_mask) else p_exposed
    ctrl_p = p_exposed[ctrl_mask] if np.any(ctrl_mask) else p_exposed

    roi_mean = float(np.mean(roi_p))
    ctrl_mean = float(np.mean(ctrl_p))
    gap = roi_mean - ctrl_mean
    ratio = roi_mean / max(ctrl_mean, 1e-4)

    sheath_p50 = 0.0
    sheath_mean = 0.0
    if len(skin.faces) > 0 and len(roi_pts) > 0:
        s_pts, _ = trimesh.sample.sample_surface(skin, 20000)
        dists, _ = cKDTree(s_pts).query(roi_pts, k=1)
        sheath_p50 = float(np.median(dists))
        sheath_mean = float(np.mean(dists))

    inter_tusk_bridged = None
    if "mammuthus" in slug.lower() and len(roi_pts) >= 20 and skin.is_watertight:
        x_med = float(np.median(roi_pts[:, 0]))
        left = roi_pts[roi_pts[:, 0] < x_med - 0.05]
        right = roi_pts[roi_pts[:, 0] > x_med + 0.05]
        if len(left) >= 5 and len(right) >= 5:
            p_l = left.mean(axis=0)
            p_r = right.mean(axis=0)
            ts = np.linspace(0.25, 0.75, 17)[:, None]
            chord = p_l[None, :] * (1.0 - ts) + p_r[None, :] * ts
            inter_tusk_bridged = float(np.mean(skin.contains(chord)))

    tight_delta = None
    if tight_before_vol is not None and tight_after_vol is not None and tight_before_vol > 1e-8:
        tight_delta = float((tight_before_vol - tight_after_vol) / tight_before_vol * 100.0)

    status = _gate(
        gap,
        pass_ok=(gap >= 0.25 and ratio >= 1.8),
        warn_ok=(gap >= 0.10 and ratio >= 1.25),
    )
    out: dict[str, Any] = {
        "roi_p_exposed_mean": round(roi_mean, 4),
        "ctrl_p_exposed_mean": round(ctrl_mean, 4),
        "roi_p_exposed_gap": round(gap, 4),
        "roi_contrast": round(ratio, 3),
        "roi_sheath_p50": round(sheath_p50, 4),
        "roi_sheath_mean": round(sheath_mean, 4),
        "status": status,
    }
    if tight_delta is not None:
        out["tight_roi_vol_delta_pct"] = round(tight_delta, 3)
    if inter_tusk_bridged is not None:
        out["inter_tusk_bridged_frac"] = round(inter_tusk_bridged, 3)
    return out


def check_orientation_and_aspect(bone: trimesh.Trimesh, skin: trimesh.Trimesh) -> dict[str, Any]:
    """(5) Principal-axis orientation & aspect-ratio sanity check + bone containment."""
    if len(bone.vertices) < 4 or len(skin.vertices) < 4:
        return {"axis_cos_sim": 0.0, "aspect_ratio_match": 0.0, "status": "FAIL"}
    b_v = np.asarray(bone.sample(2048) if len(bone.faces) > 0 else bone.vertices, dtype=np.float64)
    s_v = np.asarray(skin.sample(2048) if len(skin.faces) > 0 else skin.vertices, dtype=np.float64)

    def _pca(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        c = v - v.mean(axis=0)
        cov = np.cov(c.T)
        evals, evecs = np.linalg.eigh(cov)
        order = np.argsort(evals)[::-1]
        return np.sqrt(np.maximum(evals[order], 1e-12)), evecs[:, order]

    b_std, b_axes = _pca(b_v)
    s_std, s_axes = _pca(s_v)
    axis_cos = float(abs(np.dot(b_axes[:, 0], s_axes[:, 0])))

    b_ar = float(b_std[0] / max(b_std[1], 1e-8))
    s_ar = float(s_std[0] / max(s_std[1], 1e-8))
    ar_match = float(s_ar / max(b_ar, 1e-8))

    b_ext = b_v.max(axis=0) - b_v.min(axis=0)
    s_ext = s_v.max(axis=0) - s_v.min(axis=0)
    ext_ratio = (s_ext / np.maximum(b_ext, 1e-8)).round(3).tolist()

    status = _gate(
        axis_cos,
        pass_ok=(axis_cos >= 0.92 and 0.65 <= ar_match <= 1.30),
        warn_ok=(axis_cos >= 0.80 and 0.50 <= ar_match <= 1.50),
    )
    return {
        "axis_cos_sim": round(axis_cos, 4),
        "bone_aspect_1_2": round(b_ar, 3),
        "skin_aspect_1_2": round(s_ar, 3),
        "aspect_ratio_match": round(ar_match, 3),
        "skin_to_bone_extent_xyz": ext_ratio,
        "status": status,
    }


def check_cavity_bridging(
    bone: trimesh.Trimesh,
    skin: trimesh.Trimesh,
    b_pts: np.ndarray | None = None,
    q_pts: np.ndarray | None = None,
    q_sdf: np.ndarray | None = None,
    pred_q_sdf: np.ndarray | None = None,
    n_samples: int = 1200,
    seed: int = 42,
) -> dict[str, Any]:
    """(6) OST-055: Cavity-bridging gate (torso/pelvis convex-hull fill ratio + Mid-Flesh / Deep-Cavity FN)."""
    from scipy.spatial import cKDTree

    if len(bone.vertices) < 8 or len(skin.faces) < 4:
        return {
            "torso_hull_fill_ratio": 0.0,
            "mid_flesh_fn": 1.0,
            "deep_cavity_fn": 1.0,
            "fn_source": "degenerate",
            "status": "FAIL",
        }

    b_v = np.asarray(bone.vertices, dtype=np.float64)
    from src.model.geometry import compute_torso_core_mask

    pts_src = np.asarray(b_pts, dtype=np.float32) if b_pts is not None else b_v.astype(np.float32)
    t_mask = compute_torso_core_mask(torch.from_numpy(pts_src).unsqueeze(0)).squeeze(0).numpy()
    torso_v = pts_src[t_mask].astype(np.float64)
    if len(torso_v) < 8:
        torso_v = b_v

    hull = trimesh.Trimesh(vertices=torso_v, process=False).convex_hull
    rng = np.random.default_rng(seed)
    bmin, bmax = hull.bounds[0], hull.bounds[1]
    interior_batches = []
    collected = 0
    for _ in range(12):
        cand = rng.uniform(bmin, bmax, size=(n_samples * 2, 3))
        inside_h = hull.contains(cand)
        if np.any(inside_h):
            pts_in = cand[inside_h]
            interior_batches.append(pts_in)
            collected += len(pts_in)
            if collected >= n_samples:
                break

    if collected >= 20:
        interior = np.vstack(interior_batches)[:n_samples]
    else:
        surf_h, _ = trimesh.sample.sample_surface(hull, n_samples)
        radii = rng.uniform(0.05, 0.90, size=(n_samples, 1))
        interior = hull.centroid[None, :] + (surf_h - hull.centroid[None, :]) * radii

    if skin.is_watertight:
        in_skin = skin.contains(interior)
    else:
        in_skin = trimesh.proximity.signed_distance(skin, interior) >= 0.0

    fill_ratio = float(np.mean(in_skin))

    if b_pts is None:
        if len(bone.faces) > 0:
            b_pts, _ = trimesh.sample.sample_surface(bone, 4096)
        else:
            b_pts = b_v

    tree_b = cKDTree(np.asarray(b_pts, dtype=np.float64))
    min_b_int, _ = tree_b.query(interior, k=1)

    mid_mask = (min_b_int >= 0.08) & (min_b_int < 0.20)
    deep_mask = min_b_int >= 0.20
    hull_mid_fn = float(1.0 - np.mean(in_skin[mid_mask])) if np.sum(mid_mask) >= 10 else float(1.0 - fill_ratio)
    hull_deep_fn = float(1.0 - np.mean(in_skin[deep_mask])) if np.sum(deep_mask) >= 10 else float(1.0 - fill_ratio)

    fn_source = "torso_hull"
    mid_fn = hull_mid_fn
    deep_fn = hull_deep_fn

    if q_pts is not None and q_sdf is not None and pred_q_sdf is not None:
        min_b_q, _ = tree_b.query(np.asarray(q_pts, dtype=np.float64), k=1)
        gt_in = np.asarray(q_sdf) <= 0.0
        pred_out = np.asarray(pred_q_sdf) > 0.0
        cm_mid = gt_in & (min_b_q >= 0.08) & (min_b_q < 0.20)
        cm_deep = gt_in & (min_b_q >= 0.20)
        if np.sum(cm_mid) > 10:
            mid_fn = float(np.mean(pred_out[cm_mid]))
            fn_source = "gt_sdf"
        if np.sum(cm_deep) > 10:
            deep_fn = float(np.mean(pred_out[cm_deep]))
            fn_source = "gt_sdf"

    status = _gate(
        fill_ratio,
        pass_ok=(fill_ratio >= 0.70 and mid_fn <= 0.45 and deep_fn <= 0.55),
        warn_ok=(fill_ratio >= 0.50 and mid_fn <= 0.65 and deep_fn <= 0.75),
    )
    return {
        "torso_hull_fill_ratio": round(fill_ratio, 4),
        "mid_flesh_fn": round(mid_fn, 4),
        "deep_cavity_fn": round(deep_fn, 4),
        "fn_source": fn_source,
        "status": status,
    }


def check_z_banding(skin: trimesh.Trimesh) -> dict[str, Any]:
    """(7) OST-063: Directional Z-vs-XY normal variation ratio & horizontal slice terracing detector."""
    if len(skin.faces) < 8 or len(skin.face_adjacency) == 0:
        return {"z_vs_xy_ratio": 1.0, "z_step_frac": 0.0, "status": "FAIL"}

    comps = skin.split(only_watertight=False)
    mesh = max(comps, key=lambda m: len(m.faces)) if len(comps) > 1 else skin
    adj = np.asarray(mesh.face_adjacency, dtype=np.int64)
    nrms = np.asarray(mesh.face_normals, dtype=np.float64)
    if len(adj) == 0:
        return {"z_vs_xy_ratio": 1.0, "z_step_frac": 0.0, "status": "FAIL"}

    dn = nrms[adj[:, 0]] - nrms[adj[:, 1]]
    dz_rms = float(np.sqrt(np.mean(dn[:, 2] ** 2)))
    dxy_rms = float(np.sqrt(np.mean(0.5 * (dn[:, 0] ** 2 + dn[:, 1] ** 2))))
    ratio = float(dz_rms / max(dxy_rms, 1e-8))

    nz_abs = np.abs(nrms[:, 2])
    z_step_frac = float(np.mean((nz_abs < 0.08) | (nz_abs > 0.96)))

    status = _gate(
        ratio,
        pass_ok=(0.65 <= ratio <= 1.35 and z_step_frac <= 0.30),
        warn_ok=(0.50 <= ratio <= 1.60 and z_step_frac <= 0.45),
    )
    return {
        "z_vs_xy_ratio": round(ratio, 4),
        "z_step_frac": round(z_step_frac, 4),
        "status": status,
    }


def check_boundary_clip(
    skin: trimesh.Trimesh,
    grid_min: np.ndarray | float | None = None,
    grid_max: np.ndarray | float | None = None,
    tol: float = 0.015,
) -> dict[str, Any]:
    """(8) OST-063: Volume-boundary contact (tail-tip clipping) & watertightness check."""
    if len(skin.vertices) == 0 or len(skin.faces) == 0:
        return {"is_watertight": False, "clipped_vert_pct": 100.0, "min_clearance": 0.0, "status": "FAIL"}

    wt = bool(skin.is_watertight)
    verts = np.asarray(skin.vertices, dtype=np.float64)
    clipped_pct = 0.0
    min_clear = None
    if grid_min is not None and grid_max is not None:
        gmin = np.broadcast_to(np.asarray(grid_min, dtype=np.float64), (1, 3))
        gmax = np.broadcast_to(np.asarray(grid_max, dtype=np.float64), (1, 3))
        d_lo = verts - gmin
        d_hi = gmax - verts
        min_clear = float(min(d_lo.min(), d_hi.min()))
        clipped = np.any((d_lo <= tol) | (d_hi <= tol), axis=1)
        clipped_pct = float(np.mean(clipped) * 100.0)

    status = _gate(
        clipped_pct,
        pass_ok=(wt and clipped_pct == 0.0),
        warn_ok=(wt and clipped_pct <= 0.5),
    )
    out: dict[str, Any] = {
        "is_watertight": wt,
        "clipped_vert_pct": round(clipped_pct, 4),
        "status": status,
    }
    if min_clear is not None:
        out["min_clearance"] = round(min_clear, 4)
    return out


def check_cross_section_limb_separation(
    bone: trimesh.Trimesh,
    skin: trimesh.Trimesh,
    b_pts: np.ndarray | None = None,
    n_slices: int = 6,
    grid_res: int = 80,
) -> dict[str, Any]:
    """(9) OST-096: Cross-section limb separation (bone vs pred-skin connected-component counts in limb Z-slices)."""
    from scipy.ndimage import label
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    if b_pts is None:
        if len(bone.faces) > 0:
            b_pts, _ = trimesh.sample.sample_surface(bone, 4096)
        else:
            b_pts = np.asarray(bone.vertices, dtype=np.float64)
    b_pts = np.asarray(b_pts, dtype=np.float64)

    if len(b_pts) < 16 or len(skin.faces) < 4:
        return {
            "limb_slices_evaluated": 0,
            "limb_separation_ratio": 1.0,
            "merged_slice_frac": 0.0,
            "status": "WARN",
        }

    if len(skin.faces) > 10000:
        import fast_simplification
        v_s, f_s = fast_simplification.simplify(skin.vertices, skin.faces, target_reduction=1.0 - 10000.0 / len(skin.faces))
        skin = trimesh.Trimesh(vertices=v_s, faces=f_s, process=True)

    z_min, z_max = float(b_pts[:, 2].min()), float(b_pts[:, 2].max())
    z_ext = z_max - z_min
    if z_ext < 1e-5:
        return {
            "limb_slices_evaluated": 0,
            "limb_separation_ratio": 1.0,
            "merged_slice_frac": 0.0,
            "status": "PASS",
        }

    xy_min = np.minimum(b_pts[:, :2].min(axis=0), skin.bounds[0, :2]) - 0.02
    xy_max = np.maximum(b_pts[:, :2].max(axis=0), skin.bounds[1, :2]) + 0.02
    max_xy_ext = float((b_pts[:, :2].max(axis=0) - b_pts[:, :2].min(axis=0)).max())
    cluster_r = max(0.055 * max_xy_ext, 0.03)
    slab_half = max(0.03 * z_ext, 0.015)

    gx = np.linspace(xy_min[0], xy_max[0], grid_res, dtype=np.float64)
    gy = np.linspace(xy_min[1], xy_max[1], grid_res, dtype=np.float64)
    xx, yy = np.meshgrid(gx, gy, indexing="ij")
    xy_grid = np.column_stack([xx.ravel(), yy.ravel()])

    z_levels = np.linspace(z_min + 0.08 * z_ext, z_min + 0.42 * z_ext, n_slices)
    sep_ratios: list[float] = []
    merged_flags: list[float] = []

    for zk in z_levels:
        slab = b_pts[np.abs(b_pts[:, 2] - zk) <= slab_half, :2]
        if len(slab) < 12:
            continue
        tree = cKDTree(slab)
        adj = tree.sparse_distance_matrix(tree, max_distance=cluster_r, output_type="coo_matrix")
        n_comp, labels = connected_components(adj, directed=False)
        centroids = []
        for cid in range(n_comp):
            pts_c = slab[labels == cid]
            if len(pts_c) >= 5:
                centroids.append(pts_c.mean(axis=0))
        n_bone = len(centroids)
        if n_bone < 2:
            continue
        c_arr = np.asarray(centroids)
        c_dists = np.linalg.norm(c_arr[:, None, :] - c_arr[None, :, :], axis=-1)
        np.fill_diagonal(c_dists, np.inf)
        if float(c_dists.min()) < 0.10:
            continue

        pts_3d = np.column_stack([xy_grid, np.full(len(xy_grid), zk, dtype=np.float64)])
        if skin.is_watertight:
            occ = skin.contains(pts_3d).reshape(grid_res, grid_res)
        else:
            occ = (trimesh.proximity.signed_distance(skin, pts_3d) >= 0.0).reshape(grid_res, grid_res)
        lbl, n_raw = label(occ, structure=np.ones((3, 3), dtype=int))
        n_skin = 0
        for sid in range(1, n_raw + 1):
            if int(np.sum(lbl == sid)) >= 3:
                n_skin += 1

        sep_ratios.append(min(n_skin, n_bone) / float(n_bone))
        merged_flags.append(1.0 if n_skin < n_bone else 0.0)

    if not sep_ratios:
        return {
            "limb_slices_evaluated": 0,
            "limb_separation_ratio": 1.0,
            "merged_slice_frac": 0.0,
            "status": "PASS",
        }

    sep_mean = float(np.mean(sep_ratios))
    merged_frac = float(np.mean(merged_flags))
    status = _gate(
        sep_mean,
        pass_ok=(sep_mean >= 0.85 and merged_frac <= 0.25),
        warn_ok=(sep_mean >= 0.60),
    )
    return {
        "limb_slices_evaluated": len(sep_ratios),
        "limb_separation_ratio": round(sep_mean, 4),
        "merged_slice_frac": round(merged_frac, 4),
        "status": status,
    }


def check_air_gap_webbing(
    bone: trimesh.Trimesh,
    skin: trimesh.Trimesh,
    b_pts: np.ndarray | None = None,
    n_pairs: int = 200,
    seed: int = 42,
) -> dict[str, Any]:
    """(10) OST-096: Inter-part air-gap webbing (geodesically distant bone pairs bridged through exterior air)."""
    from scipy.sparse.csgraph import shortest_path
    from scipy.spatial import cKDTree

    if b_pts is None:
        if len(bone.faces) > 0:
            b_pts, _ = trimesh.sample.sample_surface(bone, 1536)
        else:
            b_pts = np.asarray(bone.vertices, dtype=np.float64)
    pts = np.asarray(b_pts, dtype=np.float64)
    if len(pts) > 1536:
        idx = np.random.default_rng(seed).choice(len(pts), 1536, replace=False)
        pts = pts[idx]

    if len(pts) < 32 or len(skin.faces) < 4:
        return {"air_gap_pairs_evaluated": 0, "air_gap_webbing_rate": 0.0, "status": "WARN"}

    if len(skin.faces) > 10000:
        import fast_simplification
        v_s, f_s = fast_simplification.simplify(skin.vertices, skin.faces, target_reduction=1.0 - 10000.0 / len(skin.faces))
        skin = trimesh.Trimesh(vertices=v_s, faces=f_s, process=True)

    ext = pts.max(axis=0) - pts.min(axis=0)
    max_ext = float(ext.max())
    h_ax = 0 if ext[0] >= ext[1] else 1
    t_h = (pts[:, h_ax] - pts[:, h_ax].min()) / max(float(ext[h_ax]), 1e-6)
    z_t = (pts[:, 2] - pts[:, 2].min()) / max(float(ext[2]), 1e-6)
    is_torso_core = (t_h >= 0.25) & (t_h <= 0.75) & (z_t >= 0.42)

    tree = cKDTree(pts)
    max_edge = max(0.08 * max_ext, 0.04)
    graph = tree.sparse_distance_matrix(tree, max_distance=max_edge, output_type="coo_matrix").tocsr()

    rng = np.random.default_rng(seed)
    src_idx = rng.choice(len(pts), min(192, len(pts)), replace=False)
    geo_dists = shortest_path(graph, directed=False, indices=src_idx)

    cand_i: list[int] = []
    cand_j: list[int] = []
    max_eucl = max(0.65 * max_ext, 0.65)
    for k, si in enumerate(src_idx):
        eucl = np.linalg.norm(pts - pts[si], axis=1)
        g_row = geo_dists[k]
        valid = (
            (eucl >= 0.08)
            & (eucl <= max_eucl)
            & ((g_row >= 3.0 * eucl) | np.isinf(g_row))
        )
        if is_torso_core[si]:
            valid &= ~is_torso_core
        js = np.where(valid)[0]
        if len(js) > 0:
            pick = rng.choice(js, min(4, len(js)), replace=False)
            for pj in pick:
                cand_i.append(int(si))
                cand_j.append(int(pj))

    if not cand_i:
        return {"air_gap_pairs_evaluated": 0, "air_gap_webbing_rate": 0.0, "status": "PASS"}

    if len(cand_i) > n_pairs:
        sel = rng.choice(len(cand_i), n_pairs, replace=False)
        cand_i = [cand_i[s] for s in sel]
        cand_j = [cand_j[s] for s in sel]

    p_a = pts[cand_i]
    p_b = pts[cand_j]
    ts = np.array([0.30, 0.50, 0.70], dtype=np.float64)[None, :, None]
    chords = p_a[:, None, :] * (1.0 - ts) + p_b[:, None, :] * ts
    flat = chords.reshape(-1, 3)

    if skin.is_watertight:
        inside = skin.contains(flat).reshape(len(cand_i), 3)
    else:
        inside = (trimesh.proximity.signed_distance(skin, flat) >= 0.0).reshape(len(cand_i), 3)

    webbed = np.mean(inside, axis=1) >= 0.66
    rate = float(np.mean(webbed))
    status = _gate(rate, pass_ok=(rate <= 0.08), warn_ok=(rate <= 0.20))
    return {
        "air_gap_pairs_evaluated": len(cand_i),
        "air_gap_webbing_rate": round(rate, 4),
        "status": status,
    }


def check_endoskeleton_containment(
    skin: trimesh.Trimesh,
    b_pts: np.ndarray,
    p_exposed: np.ndarray | None = None,
    thresh: float = 0.50,
) -> dict[str, Any]:
    """OST-124: Score bone containment strictly on endoskeletal bone and verify protrusion on exposed structures."""
    if len(skin.faces) < 4 or len(b_pts) == 0:
        return {"endo_containment_rate": 0.0, "exposed_protrusion_rate": 0.0, "n_exposed": 0, "status": "FAIL"}
    exp_mask = (np.asarray(p_exposed, dtype=np.float32) >= thresh) if p_exposed is not None else np.zeros(len(b_pts), dtype=bool)
    endo_pts = b_pts[~exp_mask]
    if len(endo_pts) == 0:
        endo_pts = b_pts
    if len(endo_pts) > 2048:
        idx = np.linspace(0, len(endo_pts) - 1, 2048, dtype=int)
        endo_pts = endo_pts[idx]
    if skin.is_watertight:
        contains = np.asarray(skin.contains(endo_pts), dtype=bool)
    else:
        contains = trimesh.proximity.signed_distance(skin, endo_pts) >= 0.0
    endo_rate = float(np.mean(contains))

    n_exp = int(np.sum(exp_mask))
    prot_rate = 1.0
    if n_exp > 0:
        exp_pts = b_pts[exp_mask]
        if len(exp_pts) > 1024:
            idx_e = np.linspace(0, len(exp_pts) - 1, 1024, dtype=int)
            exp_pts = exp_pts[idx_e]
        if skin.is_watertight:
            exp_in = np.asarray(skin.contains(exp_pts), dtype=bool)
        else:
            exp_in = trimesh.proximity.signed_distance(skin, exp_pts) >= 0.0
        prot_rate = float(1.0 - np.mean(exp_in))

    too_many_exposed = n_exp > int(0.25 * len(b_pts))
    status = _gate(
        endo_rate,
        pass_ok=(endo_rate >= 0.97 and (n_exp == 0 or prot_rate >= 0.50) and not too_many_exposed),
        warn_ok=(endo_rate >= 0.90),
    )
    return {
        "endo_containment_rate": round(endo_rate, 4),
        "exposed_protrusion_rate": round(prot_rate, 4),
        "n_exposed": n_exp,
        "status": status,
    }


def run_qa_for_specimen(
    bone: trimesh.Trimesh,
    skin: trimesh.Trimesh,
    model: Any | None = None,
    ctx: dict[str, torch.Tensor] | None = None,
    device: torch.device | None = None,
    b_pts: np.ndarray | None = None,
    p_exposed: np.ndarray | None = None,
    anterior_mask: np.ndarray | None = None,
    before_vol: float | None = None,
    after_vol: float | None = None,
    q_pts: np.ndarray | None = None,
    q_sdf: np.ndarray | None = None,
    pred_q_sdf: np.ndarray | None = None,
    grid_min: np.ndarray | float | None = None,
    grid_max: np.ndarray | float | None = None,
    tight_before_vol: float | None = None,
    tight_after_vol: float | None = None,
    slug: str = "",
    exposure_thresh: float = 0.50,
) -> dict[str, Any]:
    """Run all OST-052 + OST-055 + OST-063 + OST-086 + OST-096 QA checks and compute an overall PASS/WARN/FAIL verdict."""
    c1 = check_connected_components(skin)
    c2 = check_surface_roughness(skin)
    c5 = check_orientation_and_aspect(bone, skin)
    c6 = check_cavity_bridging(
        bone,
        skin,
        b_pts=b_pts,
        q_pts=q_pts,
        q_sdf=q_sdf,
        pred_q_sdf=pred_q_sdf,
    )
    c7 = check_z_banding(skin)
    c8 = check_boundary_clip(skin, grid_min=grid_min, grid_max=grid_max)
    c9 = check_cross_section_limb_separation(bone, skin, b_pts=b_pts)
    c10 = check_air_gap_webbing(bone, skin, b_pts=b_pts)

    checks: dict[str, Any] = {
        "connected_components": c1,
        "surface_roughness": c2,
        "orientation_aspect": c5,
        "cavity_bridging": c6,
        "z_banding": c7,
        "boundary_clip": c8,
        "limb_separation": c9,
        "air_gap_webbing": c10,
    }

    if model is not None and ctx is not None and device is not None and not getattr(model, "zero_alpha", False):
        s_pts = skin.sample(min(1024, max(256, len(skin.vertices))))
        checks["alpha_smoothness"] = check_alpha_smoothness(model, ctx, device, s_pts)

    if p_exposed is not None and anterior_mask is not None:
        checks["exposure_contrast"] = check_exposure_contrast(
            p_exposed, anterior_mask, before_vol=before_vol, after_vol=after_vol
        )

    if b_pts is not None and p_exposed is not None:
        checks["endoskeleton_containment"] = check_endoskeleton_containment(
            skin, b_pts, p_exposed=p_exposed, thresh=exposure_thresh
        )
        roi_m, ctrl_m = select_fossil_exposure_roi(b_pts, slug=slug)
        checks["roi_exposure"] = compute_roi_exposure_metrics(
            b_pts,
            skin,
            p_exposed,
            roi_m,
            ctrl_m,
            tight_before_vol=tight_before_vol,
            tight_after_vol=tight_after_vol,
            slug=slug,
        )

    statuses = [v["status"] for v in checks.values()]
    if "FAIL" in statuses:
        overall = "FAIL"
    elif "WARN" in statuses:
        overall = "WARN"
    else:
        overall = "PASS"

    return {"overall_status": overall, "checks": checks}


def format_qa_markdown(report: dict[str, dict[str, Any]]) -> str:
    """Format multi-specimen OST-052/055/063/086/096 QA report as a concise Markdown table."""
    lines = [
        "# OST-052 / OST-055 / OST-063 / OST-086 / OST-096 Automated Mesh & Field QA Report",
        "",
        "| Target | Overall | Components | Laplacian Energy | Z/XY Banding | Boundary Clip | Limb Sep | Air-Gap Web | alpha Grad | ROI vs Ctrl p_exp (Sheath p50) | Axis Cos | Torso Fill / Deep-Cav FN |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for name, res in report.items():
        ch = res["checks"]
        cc = ch["connected_components"]
        sr = ch["surface_roughness"]
        zb = ch.get("z_banding", {})
        bc = ch.get("boundary_clip", {})
        ls = ch.get("limb_separation", {})
        aw = ch.get("air_gap_webbing", {})
        oa = ch["orientation_aspect"]
        cb = ch.get("cavity_bridging", {})
        al = ch.get("alpha_smoothness", {})
        rexp = ch.get("roi_exposure", {})
        ex = ch.get("exposure_contrast", {})
        al_str = f"{al.get('alpha_grad_rms', '-')} ({al.get('status', '-')})" if al else "-"
        if rexp:
            ex_str = (
                f"{rexp.get('roi_p_exposed_mean', '-')} / {rexp.get('ctrl_p_exposed_mean', '-')} "
                f"(sheath={rexp.get('roi_sheath_p50', '-')}, {rexp.get('status', '-')})"
            )
        elif ex:
            ex_str = f"{ex.get('p_exposed_anterior_mean', '-')} / {ex.get('p_exposed_global_mean', '-')} ({ex.get('status', '-')})"
        else:
            ex_str = "-"
        cb_str = (
            f"{cb.get('torso_hull_fill_ratio', '-')} / {cb.get('deep_cavity_fn', '-')} [{cb.get('status', '-')}]"
            if cb
            else "-"
        )
        zb_str = f"{zb.get('z_vs_xy_ratio', '-')} [{zb.get('status', '-')}]" if zb else "-"
        bc_str = f"wt={bc.get('is_watertight', '-')} ({bc.get('clipped_vert_pct', '-')}%) [{bc.get('status', '-')}]" if bc else "-"
        ls_str = f"{ls.get('limb_separation_ratio', '-')} (m={ls.get('merged_slice_frac', '-')}) [{ls.get('status', '-')}]" if ls else "-"
        aw_str = f"{aw.get('air_gap_webbing_rate', '-')} [{aw.get('status', '-')}]" if aw else "-"
        lines.append(
            f"| {name} | **{res['overall_status']}** | "
            f"{cc['num_components']} [{cc['status']}] | "
            f"{sr['laplacian_energy_mean']} [{sr['status']}] | "
            f"{zb_str} | {bc_str} | {ls_str} | {aw_str} | "
            f"{al_str} | {ex_str} | "
            f"{oa['axis_cos_sim']} [{oa['status']}] | "
            f"{cb_str} |"
        )
    return "\n".join(lines) + "\n"

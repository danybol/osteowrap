# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "torch>=2.1",
#   "numpy>=1.24",
#   "scipy>=1.11",
#   "scikit-image>=0.22",
#   "trimesh>=4.0",
#   "fast-simplification>=0.1.7",
#   "matplotlib>=3.8",
#   "pillow>=10.0",
#   "huggingface-hub>=0.24",
#   "osteowrap @ git+https://github.com/danybol/osteowrap.git@main",
# ]
# ///
"""OST-064: Held-out val-set diagnostic (GT-vs-pred OST-052 threshold calibration, per-region error/FN, is_exposed PR)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, hf_hub_download, snapshot_download
import matplotlib
matplotlib.use("Agg")
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
from scipy.ndimage import binary_fill_holes, gaussian_filter
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes
import torch
import trimesh

from src.data.traits import REGION_TO_ID
from src.eval.qa_suite import (
    check_cavity_bridging,
    check_connected_components,
    check_surface_roughness,
    check_z_banding,
)
from src.model.hybrid_sdf import HybridHullEikonalSDF
from src.model.losses import chamfer_distance
from src.model.shell_sdf import CoarseToFineShellNet


def _classify_anatomical_regions(b_pts: np.ndarray, q_pts: np.ndarray) -> dict[str, np.ndarray]:
    """PCA-align bone/queries along longest horizontal axis and split into 5 anatomical regions."""
    c = b_pts.mean(axis=0)
    bc = b_pts - c
    qc = q_pts - c
    ext = bc.max(axis=0) - bc.min(axis=0)
    h_ax = 0 if ext[0] >= ext[1] else 1
    h_min, h_max = float(bc[:, h_ax].min()), float(bc[:, h_ax].max())
    span = max(h_max - h_min, 1e-6)
    t = (qc[:, h_ax] - h_min) / span

    z_min, z_max = float(bc[:, 2].min()), float(bc[:, 2].max())
    z_span = max(z_max - z_min, 1e-6)
    z_t = (qc[:, 2] - z_min) / z_span

    return {
        "skull_ant": t <= 0.20,
        "ribcage_mid": (t > 0.20) & (t <= 0.55) & (z_t >= 0.30),
        "pelvis": (t > 0.55) & (t <= 0.78) & (z_t >= 0.30),
        "tail_post": t > 0.78,
        "distal_limbs": (t > 0.18) & (t <= 0.78) & (z_t < 0.30),
    }


def _reconstruct_gt_mesh_from_sdf(q_pts: np.ndarray, q_sdf: np.ndarray, grid_res: int = 80) -> trimesh.Trimesh | None:
    """Reconstruct approximate GT mesh via k-NN IDW interpolation of q_sdf onto a regular grid."""
    tree = cKDTree(q_pts)
    bmin = q_pts.min(axis=0) - 0.1
    bmax = q_pts.max(axis=0) + 0.1
    gx = np.linspace(bmin[0], bmax[0], grid_res, dtype=np.float32)
    gy = np.linspace(bmin[1], bmax[1], grid_res, dtype=np.float32)
    gz = np.linspace(bmin[2], bmax[2], grid_res, dtype=np.float32)
    xx, yy, zz = np.meshgrid(gx, gy, gz, indexing="ij")
    gpts = np.stack([xx, yy, zz], axis=-1).reshape(-1, 3)

    dists, idxs = tree.query(gpts, k=4)
    w = 1.0 / np.maximum(dists, 1e-5) ** 2
    w /= w.sum(axis=1, keepdims=True)
    sdf_grid = (q_sdf[idxs] * w).sum(axis=1).reshape(grid_res, grid_res, grid_res)
    if not (sdf_grid.min() < 0.0 < sdf_grid.max()):
        return None
    pad_val = float(max(sdf_grid.max(), 0.05))
    sdf_padded = np.pad(sdf_grid, 1, mode="constant", constant_values=pad_val)
    verts, faces, _, _ = marching_cubes(sdf_padded, level=0.0)
    steps = (bmax - bmin) / (grid_res - 1)
    verts = (verts - 1.0) * steps + bmin
    return trimesh.Trimesh(vertices=verts, faces=faces, process=True)


def run_val_diagnostic(
    ckpt_path: Path,
    val_dir: Path,
    out_dir: Path,
    grid_res: int = 96,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(ckpt_path, map_location=device)
    model_kwargs = state.get("model_kwargs", {})
    arch = state.get("arch", "hybrid_sdf")
    if arch == "shell_sdf":
        model: torch.nn.Module = CoarseToFineShellNet(**model_kwargs).to(device)
    else:
        model = HybridHullEikonalSDF(**model_kwargs).to(device)
    model.load_state_dict(state["model_state_dict"], strict=False)
    model.eval()

    npz_files = sorted(val_dir.glob("*.npz"))
    gt_metrics: list[dict[str, float]] = []
    pred_raw_metrics: list[dict[str, float]] = []
    pred_taubin_metrics: list[dict[str, float]] = []
    visual_samples: list[dict[str, Any]] = []

    region_signed_err: dict[str, list[float]] = {k: [] for k in ("skull_ant", "ribcage_mid", "pelvis", "tail_post", "distal_limbs")}
    region_mid_fn: dict[str, list[float]] = {k: [] for k in region_signed_err}
    region_deep_fn: dict[str, list[float]] = {k: [] for k in region_signed_err}

    all_exp_probs: list[np.ndarray] = []
    all_exp_tgts: list[np.ndarray] = []

    per_specimen: dict[str, Any] = {}

    for fpath in npz_files:
        with np.load(fpath) as d:
            b_pts = d["bone_points"].astype(np.float32)
            b_nrm = d["bone_normals"].astype(np.float32)
            q_pts = d["query_points"].astype(np.float32)
            q_sdf = d["query_sdf"].astype(np.float32)
            clade_id = int(d["clade_id"]) if "clade_id" in d else 0
            trait_ids = d["trait_ids"].astype(np.int64) if "trait_ids" in d else np.zeros(5, dtype=np.int64)
            region_id = int(d["body_region_id"]) if "body_region_id" in d else REGION_TO_ID["full_body"]
            scale_prior = float(d["scan_scale_prior"]) if "scan_scale_prior" in d else 1.0
            pres_id = int(d["preservation_state_id"]) if "preservation_state_id" in d else 0
            log_phys_scale = float(d["log_physical_scale"]) if "log_physical_scale" in d else 0.0
            has_phys_scale = bool(d["has_physical_scale"]) if "has_physical_scale" in d else False
            q_exposed = d["query_is_exposed"].astype(np.float32) if "query_is_exposed" in d else None

        bone_in = torch.from_numpy(np.concatenate([b_pts, b_nrm], axis=-1)).unsqueeze(0).to(device)
        with torch.no_grad():
            enc_kwargs: dict[str, Any] = dict(
                clade_ids=torch.tensor([clade_id], dtype=torch.long, device=device),
                trait_ids=torch.tensor([trait_ids], dtype=torch.long, device=device),
                body_region_ids=torch.tensor([region_id], dtype=torch.long, device=device),
                scan_scale_prior=torch.tensor([scale_prior], dtype=torch.float32, device=device),
                preservation_state_ids=torch.tensor([pres_id], dtype=torch.long, device=device),
                log_physical_scale=torch.tensor([log_phys_scale], dtype=torch.float32, device=device),
                has_physical_scale=torch.tensor([has_phys_scale], dtype=torch.bool, device=device),
            )
            if arch == "hybrid_sdf":
                enc_kwargs["sample_z"] = False
            ctx = model.encode_context(bone_in, **enc_kwargs)
            pred_q_sdf_chunks = []
            pred_exp_chunks = []
            for i in range(0, len(q_pts), 16384):
                qc = torch.from_numpy(q_pts[i : i + 16384]).unsqueeze(0).to(device)
                ps, aux = model.decode_queries(ctx, qc, use_exposure_floor=True, return_aux=True)
                pred_q_sdf_chunks.append(ps.squeeze(0).cpu().numpy())
                pred_exp_chunks.append(torch.sigmoid(aux["pred_exposed_logits"]).squeeze(0).cpu().numpy())
            pred_q_sdf = np.concatenate(pred_q_sdf_chunks, axis=0)
            pred_exp = np.concatenate(pred_exp_chunks, axis=0)

        if q_exposed is not None:
            all_exp_probs.append(pred_exp)
            all_exp_tgts.append(q_exposed)

        # Per-region signed surface error & cavity FN
        min_b = cKDTree(b_pts).query(q_pts, k=1)[0]
        regs = _classify_anatomical_regions(b_pts, q_pts)
        gt_in = q_sdf <= 0.0
        surf_band = np.abs(q_sdf) < 0.05
        for rname, rmask in regs.items():
            sm = rmask & surf_band
            if np.sum(sm) >= 10:
                region_signed_err[rname].append(float(np.mean(pred_q_sdf[sm] - q_sdf[sm])))
            mm = rmask & gt_in & (min_b >= 0.08) & (min_b < 0.20)
            if np.sum(mm) >= 10:
                region_mid_fn[rname].append(float(np.mean(pred_q_sdf[mm] > 0.0)))
            dm = rmask & gt_in & (min_b >= 0.20)
            if np.sum(dm) >= 10:
                region_deep_fn[rname].append(float(np.mean(pred_q_sdf[dm] > 0.0)))

        # Reconstruct GT & Pred meshes for OST-052 threshold calibration
        bone_proxy = trimesh.Trimesh(vertices=b_pts, faces=[], process=False)
        gt_mesh = _reconstruct_gt_mesh_from_sdf(q_pts, q_sdf, grid_res=72)

        b_center = 0.5 * (b_pts.min(axis=0) + b_pts.max(axis=0))
        half_span = float((b_pts.max(axis=0) - b_pts.min(axis=0)).max()) * 0.5 + 0.45
        gx = np.linspace(b_center[0] - half_span, b_center[0] + half_span, grid_res, dtype=np.float32)
        gy = np.linspace(b_center[1] - half_span, b_center[1] + half_span, grid_res, dtype=np.float32)
        gz = np.linspace(b_center[2] - half_span, b_center[2] + half_span, grid_res, dtype=np.float32)
        xx, yy, zz = np.meshgrid(gx, gy, gz, indexing="ij")
        gpts = np.stack([xx, yy, zz], axis=-1).reshape(-1, 3)
        preds = []
        with torch.no_grad():
            for i in range(0, len(gpts), 32768):
                chunk = torch.from_numpy(gpts[i : i + 32768]).unsqueeze(0).to(device)
                preds.append(model.decode_queries(ctx, chunk, use_exposure_floor=True).squeeze(0).cpu().numpy())
        sdf_grid = gaussian_filter(np.concatenate(preds, axis=0).reshape(grid_res, grid_res, grid_res), sigma=0.85)
        inside = sdf_grid <= 0.0
        hollow_air = binary_fill_holes(inside) & (~inside)
        if np.any(hollow_air):
            sdf_grid = np.where(hollow_air, -np.maximum(np.abs(sdf_grid), 0.01), sdf_grid)
        if sdf_grid.min() < 0.0 < sdf_grid.max():
            pad_val = float(max(sdf_grid.max(), 0.05))
            verts, faces, _, _ = marching_cubes(np.pad(sdf_grid, 1, mode="constant", constant_values=pad_val), level=0.0)
            step = (2.0 * half_span) / (grid_res - 1)
            verts = (verts - 1.0) * step + np.array([gx[0], gy[0], gz[0]], dtype=np.float32)
            pred_raw = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
            pred_taub = pred_raw.copy()
            trimesh.smoothing.filter_taubin(pred_taub, lamb=0.5, nu=-0.53, iterations=12)

            def _extract_m(m: trimesh.Trimesh) -> dict[str, float]:
                sr = check_surface_roughness(m)
                zb = check_z_banding(m)
                cb = check_cavity_bridging(bone_proxy, m, b_pts=b_pts, q_pts=q_pts, q_sdf=q_sdf, pred_q_sdf=pred_q_sdf)
                cc = check_connected_components(m)
                return {
                    "laplacian_energy": sr["laplacian_energy_mean"],
                    "normal_var_rad": sr["normal_var_mean_rad"],
                    "z_vs_xy_ratio": zb["z_vs_xy_ratio"],
                    "torso_hull_fill": cb["torso_hull_fill_ratio"],
                    "mid_flesh_fn": cb["mid_flesh_fn"],
                    "deep_cavity_fn": cb["deep_cavity_fn"],
                    "num_components": float(cc["num_components"]),
                }

            pr_m = _extract_m(pred_raw)
            pt_m = _extract_m(pred_taub)
            cd_val = None
            gt_mask = np.abs(q_sdf) < 0.045
            if np.sum(gt_mask) >= 50 and len(pred_taub.vertices) >= 10:
                gt_surf = torch.from_numpy(q_pts[gt_mask]).to(device)
                pred_surf = torch.from_numpy(pred_taub.sample(min(2048, len(pred_taub.vertices))).astype(np.float32)).to(device)
                if len(gt_surf) > 2048:
                    gt_surf = gt_surf[torch.randperm(len(gt_surf), device=device)[:2048]]
                cd_val = round(float(chamfer_distance(pred_surf.unsqueeze(0), gt_surf.unsqueeze(0)).item()), 5)
            pt_m["chamfer"] = cd_val if cd_val is not None else float("nan")
            pred_raw_metrics.append(pr_m)
            pred_taubin_metrics.append(pt_m)
            gt_m = _extract_m(gt_mesh) if gt_mesh is not None else None
            if gt_m is not None:
                gt_metrics.append(gt_m)
            per_specimen[fpath.stem] = {"gt": gt_m, "pred_raw": pr_m, "pred_taubin12": pt_m}
            if len(visual_samples) < 6 and gt_mesh is not None:
                visual_samples.append(
                    {
                        "name": fpath.stem,
                        "b_pts": b_pts,
                        "gt_mesh": gt_mesh,
                        "pred_mesh": pred_taub,
                        "chamfer": cd_val,
                        "torso_fill": pt_m["torso_hull_fill"],
                        "watertight": bool(pred_taub.is_watertight),
                    }
                )

    def _agg(lst: list[dict[str, float]]) -> dict[str, float]:
        if not lst:
            return {}
        keys = lst[0].keys()
        return {k: round(float(np.mean([d[k] for d in lst])), 4) for k in keys}

    # is_exposed PR & distribution
    exp_summary: dict[str, Any] = {}
    if all_exp_probs:
        probs = np.concatenate(all_exp_probs)
        tgts = np.concatenate(all_exp_tgts) > 0.5
        pos_p = probs[tgts]
        neg_p = probs[~tgts]
        pr_curve = {}
        for thr in (0.02, 0.05, 0.10, 0.25, 0.50):
            pred_pos = probs >= thr
            tp = float(np.sum(pred_pos & tgts))
            fp = float(np.sum(pred_pos & (~tgts)))
            fn = float(np.sum((~pred_pos) & tgts))
            prec = tp / max(tp + fp, 1.0)
            rec = tp / max(tp + fn, 1.0)
            f1 = 2 * prec * rec / max(prec + rec, 1e-8)
            pr_curve[f"thr_{thr:.2f}"] = {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4)}
        exp_summary = {
            "pos_frac": round(float(np.mean(tgts)), 5),
            "pos_mean": round(float(np.mean(pos_p)), 4) if len(pos_p) else 0.0,
            "pos_p95": round(float(np.quantile(pos_p, 0.95)), 4) if len(pos_p) else 0.0,
            "neg_mean": round(float(np.mean(neg_p)), 4) if len(neg_p) else 0.0,
            "neg_p95": round(float(np.quantile(neg_p, 0.95)), 4) if len(neg_p) else 0.0,
            "pr_thresholds": pr_curve,
        }

    region_summary = {
        r: {
            "signed_surface_err": round(float(np.mean(region_signed_err[r])), 4) if region_signed_err[r] else None,
            "mid_flesh_fn": round(float(np.mean(region_mid_fn[r])), 4) if region_mid_fn[r] else None,
            "deep_cavity_fn": round(float(np.mean(region_deep_fn[r])), 4) if region_deep_fn[r] else None,
        }
        for r in region_signed_err
    }

    summary = {
        "checkpoint": ckpt_path.name,
        "num_val_specimens": len(npz_files),
        "calibration_means": {
            "gt_mesh": _agg(gt_metrics),
            "pred_raw": _agg(pred_raw_metrics),
            "pred_taubin12": _agg(pred_taubin_metrics),
        },
        "region_breakdown": region_summary,
        "is_exposed_pr": exp_summary,
        "per_specimen": per_specimen,
    }
    (out_dir / "val_diagnostic.json").write_text(json.dumps(summary, indent=2))

    # Markdown report
    md = [
        "# OST-064 Held-Out Validation Diagnostic Report",
        f"Checkpoint: `{ckpt_path.name}` | Val specimens: `{len(npz_files)}`",
        "",
        "## 1. GT vs Predicted OST-052 Calibration Means",
        "| Source | Laplacian Energy | Normal Var (rad) | Z/XY Banding | Torso Hull Fill | Mid-Flesh FN | Deep-Cavity FN |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for label, d in summary["calibration_means"].items():
        if not d:
            continue
        md.append(
            f"| {label} | {d.get('laplacian_energy', '-')} | {d.get('normal_var_rad', '-')} | "
            f"{d.get('z_vs_xy_ratio', '-')} | {d.get('torso_hull_fill', '-')} | "
            f"{d.get('mid_flesh_fn', '-')} | {d.get('deep_cavity_fn', '-')} |"
        )
    md += [
        "",
        "## 2. Per-Region Error & Cavity FN Breakdown",
        "| Region | Signed Surf Err | Mid-Flesh FN | Deep-Cavity FN |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for r, vals in region_summary.items():
        md.append(f"| {r} | {vals['signed_surface_err']} | {vals['mid_flesh_fn']} | {vals['deep_cavity_fn']} |")
    if exp_summary:
        md += [
            "",
            "## 3. `is_exposed` Precision/Recall & Distribution",
            f"- Positive frac: `{exp_summary['pos_frac']}` | Pos mean/p95: `{exp_summary['pos_mean']}` / `{exp_summary['pos_p95']}` | Neg mean/p95: `{exp_summary['neg_mean']}` / `{exp_summary['neg_p95']}`",
            "| Threshold | Precision | Recall | F1 |",
            "| :---: | :---: | :---: | :---: |",
        ]
        for k, v in exp_summary["pr_thresholds"].items():
            md.append(f"| {k} | {v['precision']} | {v['recall']} | {v['f1']} |")
    (out_dir / "val_diagnostic.md").write_text("\n".join(md) + "\n")

    # PDF Diagnostic Report
    pdf_path = out_dir / "Osteowrap_Val_Diagnostic_Report.pdf"
    with PdfPages(pdf_path) as pdf:
        fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), facecolor="#0f172a")
        r_names = list(region_summary.keys())
        m_fns = [region_summary[r]["mid_flesh_fn"] or 0.0 for r in r_names]
        d_fns = [region_summary[r]["deep_cavity_fn"] or 0.0 for r in r_names]
        x = np.arange(len(r_names))
        axes[0].bar(x - 0.18, m_fns, width=0.35, label="Mid-Flesh FN", color="#38bdf8")
        axes[0].bar(x + 0.18, d_fns, width=0.35, label="Deep-Cavity FN", color="#f472b6")
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(r_names, rotation=20, color="#e2e8f0")
        axes[0].set_title("Per-Region Cavity FN (Held-Out Val)", color="#f8fafc")
        axes[0].legend()
        axes[0].set_facecolor("#1e293b")
        axes[0].tick_params(colors="#cbd5e1")

        s_errs = [region_summary[r]["signed_surface_err"] or 0.0 for r in r_names]
        axes[1].bar(r_names, s_errs, color="#34d399")
        axes[1].axhline(0.0, color="#94a3b8", linestyle="--")
        axes[1].set_xticklabels(r_names, rotation=20, color="#e2e8f0")
        axes[1].set_title("Per-Region Signed Surface Error (pred - GT)", color="#f8fafc")
        axes[1].set_facecolor("#1e293b")
        axes[1].tick_params(colors="#cbd5e1")

        fig.suptitle(f"OST-064 Held-Out Val Diagnostic ({ckpt_path.name})", color="#f8fafc", fontsize=14, fontweight="bold")
        plt.tight_layout()
        pdf.savefig(fig, facecolor="#0f172a")
        plt.close(fig)

        if visual_samples:
            n_vis = len(visual_samples)
            fig_v = plt.figure(figsize=(14, 3.6 * n_vis), facecolor="#0f172a")
            light = np.array([0.4, 0.5, 0.77], dtype=np.float32)
            light /= np.linalg.norm(light)
            for row_i, vs in enumerate(visual_samples):
                b_p = vs["b_pts"]
                center = b_p.mean(axis=0)
                span = max(float((b_p.max(axis=0) - b_p.min(axis=0)).max()) * 0.65, 0.5)
                for col_i, (mesh, col_title, skin_rgb) in enumerate(
                    [
                        (vs["gt_mesh"], f"{vs['name']} — GT Skin", (0.35, 0.82, 0.55)),
                        (
                            vs["pred_mesh"],
                            f"{vs['name']} — Pred (CD={vs['chamfer']}, Fill={vs['torso_fill']:.2f}, WT={vs['watertight']})",
                            (0.35, 0.68, 0.95),
                        ),
                    ]
                ):
                    ax = fig_v.add_subplot(n_vis, 2, row_i * 2 + col_i + 1, projection="3d", facecolor="#0f172a")
                    ax.scatter(b_p[::4, 0], b_p[::4, 1], b_p[::4, 2], s=1.0, c="#e2d6b5", alpha=0.55)
                    m_dec = mesh
                    if len(m_dec.faces) > 8000:
                        idx = np.random.default_rng(0).choice(len(m_dec.faces), 8000, replace=False)
                        m_dec = m_dec.submesh([idx], append=True, repair=False)
                    if len(m_dec.faces) > 0:
                        shade = np.clip(0.35 + 0.65 * np.abs(m_dec.face_normals @ light), 0.2, 1.0)
                        cols = np.stack(
                            [skin_rgb[0] * shade, skin_rgb[1] * shade, skin_rgb[2] * shade, np.full(len(shade), 0.42)],
                            axis=1,
                        )
                        ax.add_collection3d(Poly3DCollection(m_dec.vertices[m_dec.faces], facecolors=cols, linewidths=0.0, edgecolor="none"))
                    ax.set_xlim(center[0] - span, center[0] + span)
                    ax.set_ylim(center[1] - span, center[1] + span)
                    ax.set_zlim(center[2] - span, center[2] + span)
                    ax.view_init(elev=18, azim=-45)
                    ax.set_box_aspect([1, 1, 1])
                    ax.set_axis_off()
                    ax.set_title(col_title, color="#f8fafc", fontsize=9.5, pad=3)
            fig_v.suptitle(f"Held-Out Extant Validation: GT vs Predicted ({ckpt_path.name})", color="#f8fafc", fontsize=14, fontweight="bold")
            plt.tight_layout(rect=[0, 0, 1, 0.97])
            val_png = out_dir / "val_pred_vs_real.png"
            fig_v.savefig(val_png, dpi=150, facecolor="#0f172a")
            pdf.savefig(fig_v, facecolor="#0f172a")
            plt.close(fig_v)

    print("\n".join(md))
    return summary


def compute_3d_scorecard(
    gt_mesh: trimesh.Trimesh | None,
    pred_mesh: trimesh.Trimesh | None,
    b_pts: np.ndarray,
    q_pts: np.ndarray,
    q_sdf: np.ndarray,
    b_exp_mask: np.ndarray,
    grid_axes: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    pred_grid: np.ndarray | None = None,
    bridged_grid: np.ndarray | None = None,
) -> dict[str, float]:
    """OST-094/096: Compute 3D IoU/Dice, Vol Ratio, F-Score@0.01/0.02, HD95, Normal Consistency, Thickness Ratio, Containment, Ext-Concavity FP."""
    from scipy.interpolate import RegularGridInterpolator

    if gt_mesh is None or pred_mesh is None or len(pred_mesh.faces) < 4 or len(gt_mesh.faces) < 4:
        return {k: 0.0 for k in ("iou_3d", "dice_3d", "vol_ratio", "f1_01", "prec_01", "rec_01", "f1_02", "prec_02", "rec_02", "hd95", "normal_consistency", "thick_ratio_non_exp", "thick_ratio_exp", "bone_containment", "ext_concavity_fp")}

    # 1. 3D IoU / Dice on query points (fast SDF grid interpolation avoids BVH OOM)
    gt_occ = q_sdf <= 0.0
    interp = None
    if grid_axes is not None and pred_grid is not None:
        interp = RegularGridInterpolator(grid_axes, pred_grid, bounds_error=False, fill_value=1.0)
        pred_occ = interp(q_pts) <= 0.0
    else:
        p_surf_tmp, _ = trimesh.sample.sample_surface(pred_mesh, 8000)
        pred_occ = cKDTree(p_surf_tmp).query(q_pts, k=1)[0] <= 0.02
    inter = float(np.sum(gt_occ & pred_occ))
    union = float(np.sum(gt_occ | pred_occ))
    iou_3d = inter / max(union, 1.0)
    dice_3d = (2.0 * inter) / max(float(np.sum(gt_occ) + np.sum(pred_occ)), 1.0)

    # 1b. OST-096: Exterior-Concavity False-Positive Rate (inside bridged_sdf but outside GT skin, predicted inside)
    ext_concavity_fp = 0.0
    if grid_axes is not None and bridged_grid is not None:
        b_interp = RegularGridInterpolator(grid_axes, bridged_grid, bounds_error=False, fill_value=1.0)
        bridged_in = b_interp(q_pts) <= 0.0
        concav_mask = bridged_in & (~gt_occ)
        if np.sum(concav_mask) >= 10:
            ext_concavity_fp = float(np.mean(pred_occ[concav_mask]))

    # 2. Signed Volume Ratio
    gt_vol = float(abs(gt_mesh.volume))
    pred_vol = float(abs(pred_mesh.volume))
    vol_ratio = pred_vol / max(gt_vol, 1e-8)

    # 3. Surface F-Score @ 0.01, 0.02 + 4. HD95 + 5. Normal Consistency
    g_pts, g_fidx = trimesh.sample.sample_surface(gt_mesh, 8000)
    p_pts, p_fidx = trimesh.sample.sample_surface(pred_mesh, 8000)
    g_nrm = np.nan_to_num(gt_mesh.face_normals[g_fidx], nan=0.0)
    p_nrm = np.nan_to_num(pred_mesh.face_normals[p_fidx], nan=0.0)

    d_p2g, idx_p2g = cKDTree(g_pts).query(p_pts, k=1)
    d_g2p, _ = cKDTree(p_pts).query(g_pts, k=1)

    def _fscore(tau: float) -> tuple[float, float, float]:
        prec = float(np.mean(d_p2g <= tau))
        rec = float(np.mean(d_g2p <= tau))
        f1 = (2.0 * prec * rec) / max(prec + rec, 1e-8)
        return prec, rec, f1

    p01, r01, f01 = _fscore(0.01)
    p02, r02, f02 = _fscore(0.02)
    hd95 = float(max(np.quantile(d_p2g, 0.95), np.quantile(d_g2p, 0.95)))
    nc = float(np.mean(np.abs(np.sum(p_nrm * g_nrm[idx_p2g], axis=-1))))

    # 6. Thickness Calibration Ratio (non-exposed vs exposed)
    gd_b = cKDTree(g_pts).query(b_pts, k=1)[0]
    pd_b = cKDTree(p_pts).query(b_pts, k=1)[0]
    non_m = ~b_exp_mask if np.any(~b_exp_mask) else np.ones(len(b_pts), dtype=bool)
    exp_m = b_exp_mask if np.any(b_exp_mask) else np.ones(len(b_pts), dtype=bool)
    tr_non = float(np.median(pd_b[non_m])) / max(float(np.median(gd_b[non_m])), 1e-5)
    tr_exp = float(np.median(pd_b[exp_m])) / max(float(np.median(gd_b[exp_m])), 1e-5)

    # 7. Non-exposed Bone Containment Rate
    b_non = b_pts[non_m]
    if interp is not None and len(b_non) > 0:
        cont = float(np.mean(interp(b_non) <= 0.0))
    else:
        cont = 0.0

    return {
        "iou_3d": round(iou_3d, 4),
        "dice_3d": round(dice_3d, 4),
        "vol_ratio": round(vol_ratio, 3),
        "f1_01": round(f01, 4),
        "prec_01": round(p01, 4),
        "rec_01": round(r01, 4),
        "f1_02": round(f02, 4),
        "prec_02": round(p02, 4),
        "rec_02": round(r02, 4),
        "hd95": round(hd95, 4),
        "normal_consistency": round(nc, 4),
        "thick_ratio_non_exp": round(tr_non, 3),
        "thick_ratio_exp": round(tr_exp, 3),
        "bone_containment": round(cont, 4),
        "ext_concavity_fp": round(ext_concavity_fp, 4),
    }


def run_scorecard_vs_baselines(
    ckpt_path: Path,
    val_dir: Path,
    train_dir: Path,
    out_dir: Path,
    grid_res: int = 96,
    smin_fallback: bool = False,
    smin_k: float = 0.08,
) -> dict[str, Any]:
    """OST-094: Head-to-head 3D scorecard comparing Neural SDF vs Constant Dilation vs Raw bridged_sdf+Taubin12."""
    from src.model.geometry import compute_bridged_sdf_rms, normalize_by_rms, precompute_bridged_volume_rms

    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(ckpt_path, map_location=device)
    model = HybridHullEikonalSDF(**state.get("model_kwargs", {})).to(device)
    model.load_state_dict(state["model_state_dict"], strict=False)
    if smin_fallback:
        model.smin_fallback = True
        model.smin_k = float(smin_k)
    model.eval()

    # Tune constant dilation radius to training median thickness
    train_meds = []
    for tf in sorted(train_dir.glob("*.npz"))[:20]:
        with np.load(tf) as d:
            bp = d["bone_points"].astype(np.float32)
            qp = d["query_points"].astype(np.float32)
            qs = d["query_sdf"].astype(np.float32)
        surf = qp[np.abs(qs) <= 0.03]
        if len(surf) >= 50:
            train_meds.append(float(np.median(cKDTree(surf).query(bp, k=1)[0])))
    const_d = float(np.median(train_meds)) if train_meds else 0.025
    print(f"[OST-094] Tuned constant dilation radius from train split: d_med = {const_d:.4f}")

    methods = ("const_dilate", "bridged_taub12", "neural_taub12")
    agg: dict[str, list[dict[str, float]]] = {m: [] for m in methods}
    per_spec: dict[str, dict[str, Any]] = {}
    vis_ids = {"000881955", "000882119", "000883695", "000536247", "000529382", "zenodo_4968134_NNC5"}
    vis_rows: list[dict[str, Any]] = []

    def _grid_mc(g: np.ndarray, gmin: np.ndarray, step: float, sigma: float = 0.0, taub: int = 0) -> trimesh.Trimesh | None:
        if sigma > 0.0:
            g = gaussian_filter(g, sigma=sigma)
        ins = g <= 0.0
        hol = binary_fill_holes(ins) & (~ins)
        if np.any(hol):
            g = np.where(hol, -np.maximum(np.abs(g), 0.01), g)
        if not (g.min() < 0.0 < g.max()):
            return None
        pv = float(max(g.max(), 0.05))
        v, f, _, _ = marching_cubes(np.pad(g, 1, mode="constant", constant_values=pv), level=0.0)
        v = (v - 1.0) * step + gmin.astype(np.float32)
        m = trimesh.Trimesh(vertices=v, faces=f, process=True)
        if taub > 0 and len(m.faces) > 4:
            trimesh.smoothing.filter_taubin(m, lamb=0.5, nu=-0.53, iterations=taub)
        return m

    for fpath in sorted(val_dir.glob("*.npz")):
        sid = fpath.stem
        with np.load(fpath) as d:
            b_pts = d["bone_points"].astype(np.float32)
            b_nrm = d["bone_normals"].astype(np.float32)
            q_pts = d["query_points"].astype(np.float32)
            q_sdf = d["query_sdf"].astype(np.float32)
            clade_id = int(d["clade_id"]) if "clade_id" in d else 0
            trait_ids = d["trait_ids"].astype(np.int64) if "trait_ids" in d else np.zeros(5, dtype=np.int64)
            region_id = int(d["body_region_id"]) if "body_region_id" in d else REGION_TO_ID["full_body"]
            scale_prior = float(d["scan_scale_prior"]) if "scan_scale_prior" in d else 1.0
            pres_id = int(d["preservation_state_id"]) if "preservation_state_id" in d else 0
            log_phys_scale = float(d["log_physical_scale"]) if "log_physical_scale" in d else 0.0
            has_phys_scale = bool(d["has_physical_scale"]) if "has_physical_scale" in d else False
            q_exp = d["query_is_exposed"].astype(bool) if "query_is_exposed" in d else np.zeros(len(q_pts), dtype=bool)

        exp_q = q_pts[q_exp]
        b_exp_mask = (cKDTree(exp_q).query(b_pts, k=1)[0] <= 0.025) if len(exp_q) > 0 else np.zeros(len(b_pts), dtype=bool)
        gt_mesh = _reconstruct_gt_mesh_from_sdf(q_pts, q_sdf, grid_res=72)

        b_center = 0.5 * (b_pts.min(axis=0) + b_pts.max(axis=0))
        half_span = float((b_pts.max(axis=0) - b_pts.min(axis=0)).max()) * 0.5 + 0.45
        gx = np.linspace(b_center[0] - half_span, b_center[0] + half_span, grid_res, dtype=np.float32)
        gy = np.linspace(b_center[1] - half_span, b_center[1] + half_span, grid_res, dtype=np.float32)
        gz = np.linspace(b_center[2] - half_span, b_center[2] + half_span, grid_res, dtype=np.float32)
        xx, yy, zz = np.meshgrid(gx, gy, gz, indexing="ij")
        gpts = np.stack([xx, yy, zz], axis=-1).reshape(-1, 3)
        step = (2.0 * half_span) / (grid_res - 1)
        gmin = np.array([gx[0], gy[0], gz[0]], dtype=np.float32)

        # (a) Constant bone dilation
        g_const = (cKDTree(b_pts).query(gpts, k=1)[0] - const_d).reshape(grid_res, grid_res, grid_res)
        m_const = _grid_mc(g_const, gmin, step, sigma=0.0, taub=0)

        # (b) & (c) bridged_sdf and neural
        bone_in = torch.from_numpy(np.concatenate([b_pts, b_nrm], axis=-1)).unsqueeze(0).to(device)
        b_exp_t = (
            torch.from_numpy(b_exp_mask.astype(np.float32)).unsqueeze(0).to(device)
            if getattr(model, "use_semantic_exposure", False)
            else None
        )
        with torch.no_grad():
            ctx = model.encode_context(
                bone_in,
                clade_ids=torch.tensor([clade_id], dtype=torch.long, device=device),
                trait_ids=torch.tensor([trait_ids], dtype=torch.long, device=device),
                body_region_ids=torch.tensor([region_id], dtype=torch.long, device=device),
                scan_scale_prior=torch.tensor([scale_prior], dtype=torch.float32, device=device),
                preservation_state_ids=torch.tensor([pres_id], dtype=torch.long, device=device),
                log_physical_scale=torch.tensor([log_phys_scale], dtype=torch.float32, device=device),
                has_physical_scale=torch.tensor([has_phys_scale], dtype=torch.bool, device=device),
                sample_z=False,
                bone_p_exposed=b_exp_t,
            )
            bsdf_chunks, neur_chunks = [], []
            rms = ctx["rms"].squeeze(-1)
            b_vol = ctx.get("bridged_vol")
            if b_vol is None:
                b_vol = precompute_bridged_volume_rms(ctx["b_xyz_rms"], grid_res=model.bridged_grid_res, close_radius=0.33, flood_fill=True, torso_only=model.torso_only_bridged, region_ids=torch.tensor([region_id], dtype=torch.long, device=device))
            for i in range(0, len(gpts), 32768):
                ch = torch.from_numpy(gpts[i : i + 32768]).unsqueeze(0).to(device)
                pn, aux = model.decode_queries(ctx, ch, use_exposure_floor=True, return_aux=True)
                if "bridged_sdf" in aux:
                    bsdf_chunks.append((aux["bridged_sdf"] * rms).squeeze(0).cpu().numpy())
                else:
                    ch_rms = normalize_by_rms(ch, ctx["centroid"], ctx["rms"])
                    bs = compute_bridged_sdf_rms(ctx["b_xyz_rms"], ch_rms, grid_res=model.bridged_grid_res, close_radius=0.33, flood_fill=True, precomputed=b_vol).squeeze(-1)
                    bsdf_chunks.append((bs * rms).squeeze(0).cpu().numpy())
                neur_chunks.append(pn.squeeze(0).cpu().numpy())

        g_bridged = np.concatenate(bsdf_chunks, axis=0).reshape(grid_res, grid_res, grid_res)
        g_neural = np.concatenate(neur_chunks, axis=0).reshape(grid_res, grid_res, grid_res)
        m_bridged = _grid_mc(g_bridged, gmin, step, sigma=0.0, taub=12)
        m_neural = _grid_mc(g_neural, gmin, step, sigma=0.35, taub=4)

        sc_c = compute_3d_scorecard(gt_mesh, m_const, b_pts, q_pts, q_sdf, b_exp_mask, grid_axes=(gx, gy, gz), pred_grid=g_const, bridged_grid=g_bridged)
        sc_b = compute_3d_scorecard(gt_mesh, m_bridged, b_pts, q_pts, q_sdf, b_exp_mask, grid_axes=(gx, gy, gz), pred_grid=g_bridged, bridged_grid=g_bridged)
        sc_n = compute_3d_scorecard(gt_mesh, m_neural, b_pts, q_pts, q_sdf, b_exp_mask, grid_axes=(gx, gy, gz), pred_grid=g_neural, bridged_grid=g_bridged)
        agg["const_dilate"].append(sc_c)
        agg["bridged_taub12"].append(sc_b)
        agg["neural_taub12"].append(sc_n)
        per_spec[sid] = {"const_dilate": sc_c, "bridged_taub12": sc_b, "neural_taub12": sc_n}
        print(f"[{sid}] IoU: const={sc_c['iou_3d']:.3f} bridged={sc_b['iou_3d']:.3f} neural={sc_n['iou_3d']:.3f} | ExtFP: neural={sc_n['ext_concavity_fp']:.3f}")

        if sid in vis_ids and gt_mesh is not None:
            vis_rows.append({"sid": sid, "b_pts": b_pts, "gt": gt_mesh, "bridged": m_bridged, "neural": m_neural, "sc_b": sc_b, "sc_n": sc_n})

    summary = {"const_d": round(const_d, 4)}
    for m in methods:
        summary[m] = {k: round(float(np.mean([r[k] for r in agg[m]])), 4) for k in agg[m][0]}

    (out_dir / "ost094_scorecard_report.json").write_text(json.dumps({"summary": summary, "per_specimen": per_spec}, indent=2))
    md_lines = [
        "# OST-094 / OST-096 Validation Scorecard vs Zero-Learning Baselines (n=19)",
        f"Constant dilation radius tuned to train median: `{const_d:.4f}`",
        "",
        "| Method | 3D IoU | 3D Dice | Vol Ratio | F1@0.01 | F1@0.02 (P / R) | HD95 | Norm Cons | Thick Ratio (Non-Exp / Exp) | Bone Contain | Ext-Concav FP |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for m in methods:
        s = summary[m]
        md_lines.append(
            f"| `{m}` | {s['iou_3d']:.4f} | {s['dice_3d']:.4f} | {s['vol_ratio']:.3f}x | {s['f1_01']:.4f} | "
            f"{s['f1_02']:.4f} ({s['prec_02']:.3f}/{s['rec_02']:.3f}) | {s['hd95']:.4f} | {s['normal_consistency']:.4f} | "
            f"{s['thick_ratio_non_exp']:.2f}x / {s['thick_ratio_exp']:.2f}x | {s['bone_containment']:.3f} | {s['ext_concavity_fp']:.4f} |"
        )
    md_txt = "\n".join(md_lines) + "\n"
    (out_dir / "ost094_scorecard_report.md").write_text(md_txt)
    print("\n" + md_txt)

    if vis_rows:
        fig = plt.figure(figsize=(15, 3.8 * len(vis_rows)), facecolor="#0f172a")
        light = np.array([0.4, 0.5, 0.77], dtype=np.float32)
        light /= np.linalg.norm(light)
        for r_i, vr in enumerate(vis_rows):
            bp = vr["b_pts"]
            all_pts = [bp]
            for m_tmp in (vr["gt"], vr["bridged"], vr["neural"]):
                if m_tmp is not None and len(m_tmp.vertices) > 0:
                    all_pts.append(m_tmp.vertices)
            stacked = np.vstack(all_pts)
            cent = 0.5 * (stacked.min(axis=0) + stacked.max(axis=0))
            span = max(float((stacked.max(axis=0) - stacked.min(axis=0)).max()) * 0.44, 0.15)
            for c_i, (mesh, title, rgb) in enumerate([
                (vr["gt"], f"{vr['sid']} · GT Skin", (0.25, 0.82, 0.65)),
                (vr["bridged"], f"bridged+Taub12 (IoU={vr['sc_b']['iou_3d']:.2f}, Vol={vr['sc_b']['vol_ratio']:.2f}x)", (0.95, 0.75, 0.25)),
                (vr["neural"], f"Neural SDF (IoU={vr['sc_n']['iou_3d']:.2f}, Vol={vr['sc_n']['vol_ratio']:.2f}x)", (0.38, 0.68, 0.96)),
            ]):
                ax = fig.add_subplot(len(vis_rows), 3, r_i * 3 + c_i + 1, projection="3d", facecolor="#0f172a")
                ax.scatter(bp[::4, 0], bp[::4, 1], bp[::4, 2], s=1.5, c="#e2d4b7", alpha=0.6)
                if mesh is not None and len(mesh.faces) > 0:
                    m_d = mesh
                    if len(m_d.faces) > 9000:
                        idx = np.random.default_rng(0).choice(len(m_d.faces), 9000, replace=False)
                        m_d = m_d.submesh([idx], append=True, repair=False)
                    sh = np.clip(0.35 + 0.65 * np.abs(m_d.face_normals @ light), 0.2, 1.0)
                    cols = np.stack([rgb[0] * sh, rgb[1] * sh, rgb[2] * sh, np.full(len(sh), 0.38)], axis=1)
                    ax.add_collection3d(Poly3DCollection(m_d.vertices[m_d.faces], facecolors=cols, linewidths=0.0))
                ax.set_xlim(cent[0] - span, cent[0] + span)
                ax.set_ylim(cent[1] - span, cent[1] + span)
                ax.set_zlim(cent[2] - span, cent[2] + span)
                ax.view_init(elev=15, azim=20)
                ax.set_box_aspect([1, 1, 1], zoom=1.22)
                ax.set_axis_off()
                ax.set_title(title, color="#f8fafc", fontsize=9, pad=2)
        fig.suptitle("OST-094 / OST-096: Held-Out GT vs bridged_sdf+Taubin12 vs Neural SDF", color="#f8fafc", fontsize=13, fontweight="bold", y=0.995)
        plt.subplots_adjust(left=0.01, right=0.99, top=0.95, bottom=0.01, wspace=0.02, hspace=0.08)
        plt.savefig(out_dir / "ost094_scorecard_comparison.png", dpi=135, facecolor="#0f172a")
        plt.close(fig)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="OST-064 / OST-094 Held-Out Validation Diagnostic & Scorecard")
    parser.add_argument("--ckpt-name", default="osteowrap-hybrid-sdf-final.pt")
    parser.add_argument("--hf-repo", default="Danybol2/osteowrap-mvp")
    parser.add_argument("--hf-dataset", default="Danybol2/osteowrap-dataset-full")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/val_diagnostic"))
    parser.add_argument("--hf-subpath", default="eval_outputs/val_diagnostic")
    parser.add_argument("--grid-res", type=int, default=96)
    parser.add_argument("--scorecard", action="store_true", help="Run OST-094 3D scorecard vs zero-learning baselines")
    parser.add_argument("--smin-fallback", action="store_true", help="Override model.smin_fallback=True at eval time")
    parser.add_argument("--smin-k", type=float, default=0.08, help="Smooth-min blending scale k")
    args = parser.parse_args()

    token = os.environ.get("HF_TOKEN")
    ckpt_path = Path(hf_hub_download(args.hf_repo, args.ckpt_name, token=token))
    patterns = ["val/*", "train/*"] if args.scorecard else ["val/*"]
    ds_dir = Path(snapshot_download(args.hf_dataset, repo_type="dataset", allow_patterns=patterns, token=token))
    if args.scorecard:
        run_scorecard_vs_baselines(
            ckpt_path,
            ds_dir / "val",
            ds_dir / "train",
            args.out_dir,
            grid_res=args.grid_res,
            smin_fallback=args.smin_fallback,
            smin_k=args.smin_k,
        )
    else:
        run_val_diagnostic(ckpt_path, ds_dir / "val", args.out_dir, grid_res=args.grid_res)

    if token:
        api = HfApi(token=token)
        api.upload_folder(folder_path=str(args.out_dir), path_in_repo=args.hf_subpath, repo_id=args.hf_repo)
        print(f"Uploaded {args.hf_subpath} to hf://{args.hf_repo}")


if __name__ == "__main__":
    main()

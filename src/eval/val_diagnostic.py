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
    model.load_state_dict(state["model_state_dict"])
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


def main() -> None:
    parser = argparse.ArgumentParser(description="OST-064 Held-Out Validation Diagnostic")
    parser.add_argument("--ckpt-name", default="osteowrap-hybrid-sdf-mvp.pt")
    parser.add_argument("--hf-repo", default="Danybol2/osteowrap-mvp")
    parser.add_argument("--hf-dataset", default="Danybol2/osteowrap-dataset-full")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/val_diagnostic"))
    parser.add_argument("--hf-subpath", default="eval_outputs/val_diagnostic")
    parser.add_argument("--grid-res", type=int, default=96)
    args = parser.parse_args()

    token = os.environ.get("HF_TOKEN")
    ckpt_path = Path(hf_hub_download(args.hf_repo, args.ckpt_name, token=token))
    ds_dir = Path(snapshot_download(args.hf_dataset, repo_type="dataset", allow_patterns=["val/*"], token=token))
    run_val_diagnostic(ckpt_path, ds_dir / "val", args.out_dir, grid_res=args.grid_res)

    if token:
        api = HfApi(token=token)
        api.upload_folder(folder_path=str(args.out_dir), path_in_repo=args.hf_subpath, repo_id=args.hf_repo)
        print(f"Uploaded {args.hf_subpath} to hf://{args.hf_repo}")


if __name__ == "__main__":
    main()

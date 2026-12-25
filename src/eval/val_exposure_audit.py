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
"""OST-089: Audit exposure model failure modes on held-out val specimens with beaks, claws & teeth."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, hf_hub_download, snapshot_download
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
from scipy.ndimage import binary_fill_holes, gaussian_filter
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes
import torch
import trimesh

from src.data.traits import PRESERVATION_STATES, REGION_TO_ID
from src.eval.eval_png_suite import _predict_external_exposure, _prepare_exposure_ctx
from src.model.exposure_baselines import StandaloneBoneExposureNet
from src.model.hybrid_sdf import HybridHullEikonalSDF

TARGET_VAL_IDS = [
    "000881955",
    "000882119",
    "000883695",
    "000883745",
    "000883793",
    "000536247",
    "000529382",
    "zenodo_4968134_NNC5",
    "zenodo_4968134_NNC6",
    "zenodo_4968134_NNC9",
]


def _reconstruct_roi_mesh(
    model: HybridHullEikonalSDF,
    ctx: dict[str, torch.Tensor],
    device: torch.device,
    center: np.ndarray,
    half_span: float,
    grid_res: int = 96,
    use_exposure_floor: bool = True,
    exposure_model: StandaloneBoneExposureNet | None = None,
    exp_ctx: dict[str, Any] | None = None,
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
                model.decode_queries(ctx, chunk, use_exposure_floor=use_exposure_floor, external_p_exposed=ext_p)
                .squeeze(0)
                .float()
                .cpu()
                .numpy()
            )
            preds.append(p)
    grid = gaussian_filter(np.concatenate(preds, axis=0).reshape(grid_res, grid_res, grid_res), sigma=0.65)
    inside = grid <= 0.0
    hollow = binary_fill_holes(inside) & (~inside)
    if np.any(hollow):
        grid = np.where(hollow, -np.maximum(np.abs(grid), 0.01), grid)
    if not (grid.min() < 0.0 < grid.max()):
        return None
    verts, faces, _, _ = marching_cubes(np.pad(grid, 1, mode="constant", constant_values=max(float(grid.max()), 0.05)), level=0.0)
    step = (2.0 * half_span) / (grid_res - 1)
    verts = (verts - 1.0) * step + np.array([gx[0], gy[0], gz[0]], dtype=np.float32)
    return trimesh.Trimesh(vertices=verts, faces=faces, process=True)


def _plot_pts_and_mesh(
    ax: Any,
    bone_pts: np.ndarray,
    skin: trimesh.Trimesh | None,
    gt_skin_pts: np.ndarray | None,
    center: np.ndarray,
    span: float,
    title: str,
    bone_colors: np.ndarray | None = None,
) -> None:
    mask_b = np.all(np.abs(bone_pts - center[None, :]) <= span * 1.15, axis=1)
    bp = bone_pts[mask_b]
    if len(bp) > 0:
        if bone_colors is not None:
            ax.scatter(bp[:, 0], bp[:, 1], bp[:, 2], c=bone_colors[mask_b], cmap="inferno", vmin=0.0, vmax=1.0, s=5)
        else:
            ax.scatter(bp[:, 0], bp[:, 1], bp[:, 2], c="#e2d4b7", s=3, alpha=0.85)
    if gt_skin_pts is not None and len(gt_skin_pts) > 0:
        mask_g = np.all(np.abs(gt_skin_pts - center[None, :]) <= span * 1.15, axis=1)
        gp = gt_skin_pts[mask_g]
        if len(gp) > 0:
            ax.scatter(gp[:, 0], gp[:, 1], gp[:, 2], c="#38bdf8", s=2, alpha=0.22)
    if skin is not None and len(skin.faces) > 0:
        tri_c = skin.vertices[skin.faces].mean(axis=1)
        idx = np.where(np.all(np.abs(tri_c - center[None, :]) <= span * 1.2, axis=1))[0]
        if len(idx) > 0:
            sub = skin.submesh([idx], append=True, repair=False)
            light = np.array([0.4, 0.5, 0.77], dtype=np.float32)
            light /= np.linalg.norm(light)
            shade = np.clip(0.35 + 0.65 * np.abs(sub.face_normals @ light), 0.2, 1.0)
            cols = np.stack([0.45 * shade, 0.72 * shade, 0.95 * shade, np.full(len(shade), 0.35)], axis=1)
            ax.add_collection3d(Poly3DCollection(sub.vertices[sub.faces], facecolors=cols, linewidths=0.0))
    ax.set_xlim(center[0] - span, center[0] + span)
    ax.set_ylim(center[1] - span, center[1] + span)
    ax.set_zlim(center[2] - span, center[2] + span)
    ax.view_init(elev=15, azim=20)
    ax.set_box_aspect([1, 1, 1])
    ax.set_axis_off()
    ax.set_title(title, color="#f8fafc", fontsize=9, pad=3)


def main() -> None:
    parser = argparse.ArgumentParser(description="OST-089 Val Exposure Failure-Mode Audit")
    parser.add_argument("--ckpt-name", default="osteowrap-hybrid-sdf-final.pt")
    parser.add_argument("--exposure-ckpt-name", default="osteowrap-exposure-standalone.pt")
    parser.add_argument("--hf-repo", default="Danybol2/osteowrap-mvp")
    parser.add_argument("--hf-dataset", default="Danybol2/osteowrap-dataset-full")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/val_exposure_audit"))
    parser.add_argument("--hf-subpath", default="eval_outputs/val_exposure_audit")
    args = parser.parse_args()

    token = os.environ.get("HF_TOKEN")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = Path(hf_hub_download(args.hf_repo, args.ckpt_name, token=token))
    exp_ckpt_path = Path(hf_hub_download(args.hf_repo, args.exposure_ckpt_name, token=token))
    ds_dir = Path(snapshot_download(args.hf_dataset, repo_type="dataset", allow_patterns=["val/*.npz"], token=token))

    state = torch.load(ckpt_path, map_location=device)
    model = HybridHullEikonalSDF(**state.get("model_kwargs", {})).to(device)
    model.load_state_dict(state["model_state_dict"])
    model.eval()

    exp_state = torch.load(exp_ckpt_path, map_location=device)
    exp_model = StandaloneBoneExposureNet(**exp_state.get("model_kwargs", {"d_model": 128})).to(device)
    exp_model.load_state_dict(exp_state["model_state_dict"])
    exp_model.eval()

    val_dir = ds_dir / "val"
    selected: list[Path] = []
    for tid in TARGET_VAL_IDS:
        p = val_dir / f"{tid}.npz"
        if p.exists():
            selected.append(p)
    if not selected:
        selected = sorted(val_dir.glob("*.npz"))[:8]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {}
    pres_id = torch.tensor([PRESERVATION_STATES.index("fresh_live")], dtype=torch.long, device=device)

    n_rows = len(selected)
    fig = plt.figure(figsize=(15, 4.2 * n_rows), facecolor="#0f172a")

    for row, npz_path in enumerate(selected):
        sid = npz_path.stem
        with np.load(npz_path) as d:
            b_pts = d["bone_points"].astype(np.float32)
            b_nrm = d["bone_normals"].astype(np.float32)
            q_pts = d["query_points"].astype(np.float32)
            q_sdf = d["query_sdf"].astype(np.float32)
            q_exp = d["query_is_exposed"].astype(bool)
            s_pts_gt = d["skin_points"].astype(np.float32) if "skin_points" in d else q_pts[np.abs(q_sdf) <= 0.025]
            clade_id = torch.tensor([int(d["clade_id"]) if "clade_id" in d else 0], dtype=torch.long, device=device)
            reg_id = torch.tensor([int(d["body_region_id"]) if "body_region_id" in d else REGION_TO_ID["full_body"]], dtype=torch.long, device=device)

        # Tag bone points near GT exposed queries vs buried bone points
        exp_q = q_pts[q_exp]
        if len(exp_q) > 0:
            d_to_exp = cKDTree(exp_q).query(b_pts, k=1)[0]
            b_gt_exp = d_to_exp <= 0.025
        else:
            b_gt_exp = np.zeros(len(b_pts), dtype=bool)

        if np.sum(b_gt_exp) >= 16:
            zoom_center = b_pts[b_gt_exp].mean(axis=0)
        else:
            zoom_center = b_pts[b_pts[:, 1] <= np.quantile(b_pts[:, 1], 0.15)].mean(axis=0)
        zoom_span = 0.35

        b_pts_t = torch.from_numpy(b_pts).unsqueeze(0).to(device)
        b_nrm_t = torch.from_numpy(b_nrm).unsqueeze(0).to(device)
        bone_in = torch.cat([b_pts_t, b_nrm_t], dim=-1)

        with torch.no_grad():
            exp_ctx = _prepare_exposure_ctx(b_pts_t, b_nrm_t, clade_id, reg_id, exposure_model=exp_model)
            bone_p_exp_t = _predict_external_exposure(exp_model, exp_ctx, b_pts_t)
            p_exp_b = bone_p_exp_t.squeeze(0).cpu().numpy()
            ctx = model.encode_context(
                bone_in,
                clade_ids=clade_id,
                body_region_ids=reg_id,
                preservation_state_ids=pres_id,
                sample_z=False,
                bone_p_exposed=bone_p_exp_t,
            )

        m_pred = _reconstruct_roi_mesh(
            model, ctx, device, zoom_center, zoom_span, grid_res=96,
            use_exposure_floor=True, exposure_model=exp_model, exp_ctx=exp_ctx,
        )

        # Sheath thickness on GT-exposed vs non-exposed bone points
        gt_tree = cKDTree(s_pts_gt) if len(s_pts_gt) > 0 else None
        pred_pts = trimesh.sample.sample_surface(m_pred, 16000)[0] if (m_pred and len(m_pred.faces) > 0) else None
        pred_tree = cKDTree(pred_pts) if pred_pts is not None else None

        exp_pts_b = b_pts[b_gt_exp] if np.any(b_gt_exp) else b_pts
        non_pts_b = b_pts[~b_gt_exp] if np.any(~b_gt_exp) else b_pts

        gt_exp_sheath = float(np.median(gt_tree.query(exp_pts_b, k=1)[0])) if gt_tree else 0.0
        pred_exp_sheath = float(np.median(pred_tree.query(exp_pts_b, k=1)[0])) if pred_tree else 0.0
        gt_non_sheath = float(np.median(gt_tree.query(non_pts_b, k=1)[0])) if gt_tree else 0.0
        pred_non_sheath = float(np.median(pred_tree.query(non_pts_b, k=1)[0])) if pred_tree else 0.0

        roi_p = float(p_exp_b[b_gt_exp].mean()) if np.any(b_gt_exp) else float(p_exp_b.mean())
        ctrl_p = float(p_exp_b[~b_gt_exp].mean()) if np.any(~b_gt_exp) else float(p_exp_b.mean())

        report[sid] = {
            "gt_exposed_bone_frac": round(float(b_gt_exp.mean()), 4),
            "roi_p_exposed_mean": round(roi_p, 4),
            "ctrl_p_exposed_mean": round(ctrl_p, 4),
            "p_exposed_gap": round(roi_p - ctrl_p, 4),
            "gt_exposed_sheath_p50": round(gt_exp_sheath, 4),
            "pred_exposed_sheath_p50": round(pred_exp_sheath, 4),
            "gt_non_exposed_sheath_p50": round(gt_non_sheath, 4),
            "pred_non_exposed_sheath_p50": round(pred_non_sheath, 4),
        }
        print(f"[{sid}] gap={roi_p-ctrl_p:+.3f} | exp_sheath gt={gt_exp_sheath:.4f} pred={pred_exp_sheath:.4f} | non_sheath gt={gt_non_sheath:.4f} pred={pred_non_sheath:.4f}")

        ax1 = fig.add_subplot(n_rows, 3, row * 3 + 1, projection="3d", facecolor="#0f172a")
        _plot_pts_and_mesh(ax1, b_pts, None, s_pts_gt, zoom_center, zoom_span, f"{sid} · GT Skin\n(exp_sheath={gt_exp_sheath:.3f})")

        ax2 = fig.add_subplot(n_rows, 3, row * 3 + 2, projection="3d", facecolor="#0f172a")
        _plot_pts_and_mesh(ax2, b_pts, m_pred, None, zoom_center, zoom_span, f"{sid} · Pred Skin\n(exp_sheath={pred_exp_sheath:.3f})")

        ax3 = fig.add_subplot(n_rows, 3, row * 3 + 3, projection="3d", facecolor="#0f172a")
        _plot_pts_and_mesh(ax3, b_pts, None, None, zoom_center, zoom_span, f"{sid} · p_exposed\n(roi={roi_p:.2f} vs ctrl={ctrl_p:.2f})", bone_colors=p_exp_b)

    fig.suptitle("OST-089: Held-Out Val Exposure Failure-Mode Audit (Beaks, Claws & Teeth)", color="#f8fafc", fontsize=14, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_png = args.out_dir / "ost089_val_exposure_audit.png"
    plt.savefig(out_png, dpi=135, facecolor="#0f172a")
    plt.close(fig)
    (args.out_dir / "ost089_val_exposure_report.json").write_text(json.dumps(report, indent=2))

    if token:
        api = HfApi(token=token)
        api.upload_folder(
            folder_path=str(args.out_dir),
            path_in_repo=args.hf_subpath,
            repo_id=args.hf_repo,
        )
        print(f"Uploaded {args.hf_subpath} to hf://{args.hf_repo}")


if __name__ == "__main__":
    main()

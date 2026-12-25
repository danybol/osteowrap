# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "torch>=2.1",
#   "numpy>=1.24",
#   "scipy>=1.11",
#   "scikit-image>=0.22",
#   "trimesh>=4.0",
#   "matplotlib>=3.8",
#   "pillow>=10.0",
#   "huggingface-hub>=0.24",
#   "osteowrap @ git+https://github.com/danybol/osteowrap.git@main",
# ]
# ///
"""OST-097: Read-only visual & geometric audit of zenodo_4968134_NNC5/6/9 GT skin meshes."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from huggingface_hub import snapshot_download
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
from scipy.spatial import cKDTree
import trimesh

from src.eval.val_diagnostic import _reconstruct_gt_mesh_from_sdf

NNC_IDS = ["zenodo_4968134_NNC5", "zenodo_4968134_NNC6", "zenodo_4968134_NNC9"]


def _plot_3d_overlay(
    ax: Any,
    b_pts: np.ndarray,
    gt_mesh: trimesh.Trimesh | None,
    elev: float,
    azim: float,
    title: str,
) -> None:
    ax.scatter(b_pts[::3, 0], b_pts[::3, 1], b_pts[::3, 2], c="#e2d4b7", s=2.2, alpha=0.8)
    all_pts = [b_pts]
    if gt_mesh is not None and len(gt_mesh.faces) > 0:
        all_pts.append(gt_mesh.vertices)
        light = np.array([0.4, 0.5, 0.77], dtype=np.float32)
        light /= np.linalg.norm(light)
        sh = np.clip(0.35 + 0.65 * np.abs(gt_mesh.face_normals @ light), 0.2, 1.0)
        cols = np.stack([0.25 * sh, 0.82 * sh, 0.65 * sh, np.full(len(sh), 0.35)], axis=1)
        ax.add_collection3d(Poly3DCollection(gt_mesh.vertices[gt_mesh.faces], facecolors=cols, linewidths=0.0))
    stacked = np.vstack(all_pts)
    c = 0.5 * (stacked.min(axis=0) + stacked.max(axis=0))
    sp = max(float((stacked.max(axis=0) - stacked.min(axis=0)).max()) * 0.44, 0.15)
    ax.set_xlim(c[0] - sp, c[0] + sp)
    ax.set_ylim(c[1] - sp, c[1] + sp)
    ax.set_zlim(c[2] - sp, c[2] + sp)
    ax.view_init(elev=elev, azim=azim)
    ax.set_box_aspect([1, 1, 1], zoom=1.22)
    ax.set_axis_off()
    ax.set_title(title, color="#f8fafc", fontsize=9, pad=2)


def _plot_slice(
    ax: Any,
    b_pts: np.ndarray,
    s_pts: np.ndarray,
    axis: int,
    title: str,
) -> None:
    mid = float(np.median(b_pts[:, axis]))
    slab = 0.04
    bm = np.abs(b_pts[:, axis] - mid) <= slab
    sm = np.abs(s_pts[:, axis] - mid) <= slab
    other = [i for i in range(3) if i != axis]
    if np.any(sm):
        ax.scatter(s_pts[sm, other[0]], s_pts[sm, other[1]], c="#38bdf8", s=4, alpha=0.55, label="GT Skin")
    if np.any(bm):
        ax.scatter(b_pts[bm, other[0]], b_pts[bm, other[1]], c="#e2d4b7", s=6, alpha=0.95, label="Bone")
    ax.set_aspect("equal", adjustable="box")
    ax.tick_params(colors="#94a3b8", labelsize=7)
    for sp in ax.spines.values():
        sp.set_color("#334155")
    ax.set_title(title, color="#f8fafc", fontsize=9, pad=3)


def main() -> None:
    ap = argparse.ArgumentParser(description="OST-097 NNC5/6/9 GT Skin Audit")
    ap.add_argument("--hf-dataset", default="Danybol2/osteowrap-dataset-full")
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/ost097_nnc_audit"))
    args = ap.parse_args()

    token = os.environ.get("HF_TOKEN")
    ds_dir = Path(
        snapshot_download(
            args.hf_dataset,
            repo_type="dataset",
            allow_patterns=["val/zenodo_4968134_NNC*.npz"],
            token=token,
        )
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)

    metrics: dict[str, Any] = {}
    rows_vis: list[dict[str, Any]] = []

    for sid in NNC_IDS:
        fpath = ds_dir / "val" / f"{sid}.npz"
        if not fpath.exists():
            continue
        with np.load(fpath) as d:
            b_pts = d["bone_points"].astype(np.float32)
            q_pts = d["query_points"].astype(np.float32)
            q_sdf = d["query_sdf"].astype(np.float32)
            s_pts = d["skin_points"].astype(np.float32) if "skin_points" in d else q_pts[np.abs(q_sdf) <= 0.02]

        gt_mesh = _reconstruct_gt_mesh_from_sdf(q_pts, q_sdf, grid_res=72)
        b_ext = b_pts.max(axis=0) - b_pts.min(axis=0)
        s_ext = s_pts.max(axis=0) - s_pts.min(axis=0)
        ext_ratio = (s_ext / np.maximum(b_ext, 1e-6)).round(3).tolist()

        # Planarity / slabness check: fraction of skin points hugging bounding box faces
        s_min, s_max = s_pts.min(axis=0), s_pts.max(axis=0)
        tol = 0.015
        face_fracs = {
            f"axis{ax}_min": round(float(np.mean((s_pts[:, ax] - s_min[ax]) <= tol)), 4)
            for ax in range(3)
        }
        face_fracs.update({
            f"axis{ax}_max": round(float(np.mean((s_max[ax] - s_pts[:, ax]) <= tol)), 4)
            for ax in range(3)
        })
        max_flat_face = max(face_fracs.values())

        dists = cKDTree(s_pts).query(b_pts, k=1)[0]
        gt_vol = float(abs(gt_mesh.volume)) if gt_mesh is not None else 0.0
        metrics[sid] = {
            "bone_ext_xyz": b_ext.round(4).tolist(),
            "skin_ext_xyz": s_ext.round(4).tolist(),
            "skin_to_bone_ext_xyz": ext_ratio,
            "gt_mesh_vol": round(gt_vol, 4),
            "thickness_p10": round(float(np.quantile(dists, 0.10)), 4),
            "thickness_p50": round(float(np.quantile(dists, 0.50)), 4),
            "thickness_p90": round(float(np.quantile(dists, 0.90)), 4),
            "thickness_max": round(float(np.max(dists)), 4),
            "max_flat_bbox_face_frac": round(max_flat_face, 4),
            "bbox_face_fracs": face_fracs,
        }
        print(f"[{sid}] ext_ratio={ext_ratio} | vol={gt_vol:.4f} | thick_p50={metrics[sid]['thickness_p50']:.4f} | max_flat_face={max_flat_face:.3f}")
        rows_vis.append({"sid": sid, "b_pts": b_pts, "s_pts": s_pts, "gt_mesh": gt_mesh, "m": metrics[sid]})

    (args.out_dir / "ost097_nnc_metrics.json").write_text(json.dumps(metrics, indent=2))

    if rows_vis:
        fig = plt.figure(figsize=(20, 4.4 * len(rows_vis)), facecolor="#0f172a")
        for r_i, rv in enumerate(rows_vis):
            sid = rv["sid"]
            m = rv["m"]
            ax1 = fig.add_subplot(len(rows_vis), 5, r_i * 5 + 1, projection="3d", facecolor="#0f172a")
            _plot_3d_overlay(ax1, rv["b_pts"], rv["gt_mesh"], 15, 0, f"{sid}\nLateral (ext={m['skin_to_bone_ext_xyz']})")
            ax2 = fig.add_subplot(len(rows_vis), 5, r_i * 5 + 2, projection="3d", facecolor="#0f172a")
            _plot_3d_overlay(ax2, rv["b_pts"], rv["gt_mesh"], 86, -90, f"Dorsal (vol={m['gt_mesh_vol']:.3f})")
            ax3 = fig.add_subplot(len(rows_vis), 5, r_i * 5 + 3, projection="3d", facecolor="#0f172a")
            _plot_3d_overlay(ax3, rv["b_pts"], rv["gt_mesh"], 12, -90, f"Front (flat={m['max_flat_bbox_face_frac']:.2f})")
            ax4 = fig.add_subplot(len(rows_vis), 5, r_i * 5 + 4, facecolor="#0f172a")
            _plot_slice(ax4, rv["b_pts"], rv["s_pts"], axis=1, title=f"Y-mid Slice (p50={m['thickness_p50']:.3f})")
            ax5 = fig.add_subplot(len(rows_vis), 5, r_i * 5 + 5, facecolor="#0f172a")
            _plot_slice(ax5, rv["b_pts"], rv["s_pts"], axis=2, title="Z-mid Slice (Dorsal)")
        fig.suptitle("OST-097: zenodo_4968134_NNC5 / NNC6 / NNC9 GT Skin vs Bone Audit", color="#f8fafc", fontsize=14, fontweight="bold", y=0.99)
        plt.subplots_adjust(left=0.02, right=0.98, top=0.93, bottom=0.03, wspace=0.12, hspace=0.18)
        plt.savefig(args.out_dir / "ost097_nnc_overlay.png", dpi=140, facecolor="#0f172a")
        plt.close(fig)
        print(f"Saved {args.out_dir / 'ost097_nnc_overlay.png'}")


if __name__ == "__main__":
    main()

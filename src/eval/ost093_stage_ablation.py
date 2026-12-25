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
"""OST-093: Stage-by-stage failure-mode decomposition on held-out birds & small reptiles."""

from __future__ import annotations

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

from src.data.traits import REGION_TO_ID
from src.eval.val_diagnostic import _reconstruct_gt_mesh_from_sdf
from src.model.geometry import compute_bridged_sdf_rms, normalize_by_rms, precompute_bridged_volume_rms
from src.model.hybrid_sdf import HybridHullEikonalSDF
from src.model.losses import chamfer_distance

TARGET_VAL_IDS = [
    "000881955",
    "000882119",
    "000883695",
    "000883745",
    "000883793",
    "000536247",
    "000529382",
    "000120637",
    "zenodo_4968134_NNC5",
    "zenodo_4968134_NNC6",
    "zenodo_4968134_NNC9",
]
VISUAL_IDS = ["000881955", "000882119", "000883695", "000536247", "000529382", "zenodo_4968134_NNC5"]


def _grid_to_mesh(
    sdf_grid: np.ndarray,
    g_min: np.ndarray,
    step: float,
    sigma: float = 0.0,
    taubin_iters: int = 0,
) -> trimesh.Trimesh | None:
    g = gaussian_filter(sdf_grid, sigma=sigma) if sigma > 0.0 else sdf_grid.copy()
    inside = g <= 0.0
    hollow = binary_fill_holes(inside) & (~inside)
    if np.any(hollow):
        g = np.where(hollow, -np.maximum(np.abs(g), 0.01), g)
    if not (g.min() < 0.0 < g.max()):
        return None
    pad_val = float(max(g.max(), 0.05))
    verts, faces, _, _ = marching_cubes(np.pad(g, 1, mode="constant", constant_values=pad_val), level=0.0)
    verts = (verts - 1.0) * step + g_min.astype(np.float32)
    m = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
    if taubin_iters > 0 and len(m.faces) > 4:
        trimesh.smoothing.filter_taubin(m, lamb=0.5, nu=-0.53, iterations=taubin_iters)
    return m


def _mesh_stats(
    mesh: trimesh.Trimesh | None,
    b_pts: np.ndarray,
    gt_surf: np.ndarray,
    gt_vol: float,
    b_exp_mask: np.ndarray,
    device: torch.device,
) -> dict[str, float]:
    if mesh is None or len(mesh.faces) < 4:
        return {"p10": 0.0, "p50": 0.0, "p90": 0.0, "exp_p50": 0.0, "non_p50": 0.0, "rel_vol_err": 1.0, "cd": 1.0}
    s_pts = trimesh.sample.sample_surface(mesh, 16000)[0]
    dists = cKDTree(s_pts).query(b_pts, k=1)[0]
    non_d = dists[~b_exp_mask] if np.any(~b_exp_mask) else dists
    exp_d = dists[b_exp_mask] if np.any(b_exp_mask) else dists
    vol = float(abs(mesh.volume))
    rel_vol = abs(vol - gt_vol) / max(gt_vol, 1e-6) if gt_vol > 1e-6 else 0.0
    ps = torch.from_numpy(s_pts[:2048].astype(np.float32)).to(device)
    gs = torch.from_numpy(gt_surf[:2048].astype(np.float32)).to(device)
    cd = float(chamfer_distance(ps.unsqueeze(0), gs.unsqueeze(0)).item())
    return {
        "p10": round(float(np.quantile(non_d, 0.10)), 4),
        "p50": round(float(np.quantile(non_d, 0.50)), 4),
        "p90": round(float(np.quantile(non_d, 0.90)), 4),
        "exp_p50": round(float(np.quantile(exp_d, 0.50)), 4),
        "vol_ratio": round(vol / max(gt_vol, 1e-6), 3),
        "rel_vol_err": round(rel_vol, 4),
        "cd": round(cd, 5),
    }


def _plot_3d(ax: Any, b_pts: np.ndarray, mesh: trimesh.Trimesh | None, title: str, color: tuple[float, float, float]) -> None:
    ax.scatter(b_pts[::4, 0], b_pts[::4, 1], b_pts[::4, 2], c="#e2d4b7", s=2, alpha=0.7)
    if mesh is not None and len(mesh.faces) > 0:
        m = mesh
        if len(m.faces) > 10000:
            import fast_simplification
            v, f = fast_simplification.simplify(m.vertices, m.faces, target_reduction=1.0 - 10000.0 / len(m.faces))
            m = trimesh.Trimesh(vertices=v, faces=f, process=True)
        light = np.array([0.4, 0.5, 0.77], dtype=np.float32)
        light /= np.linalg.norm(light)
        sh = np.clip(0.35 + 0.65 * np.abs(m.face_normals @ light), 0.2, 1.0)
        cols = np.stack([color[0] * sh, color[1] * sh, color[2] * sh, np.full(len(sh), 0.35)], axis=1)
        ax.add_collection3d(Poly3DCollection(m.vertices[m.faces], facecolors=cols, linewidths=0.0))
    all_pts = [b_pts]
    if mesh is not None and len(mesh.vertices) > 0:
        all_pts.append(mesh.vertices)
    stacked = np.vstack(all_pts)
    c = 0.5 * (stacked.min(axis=0) + stacked.max(axis=0))
    sp = max(float((stacked.max(axis=0) - stacked.min(axis=0)).max()) * 0.44, 0.15)
    ax.set_xlim(c[0] - sp, c[0] + sp)
    ax.set_ylim(c[1] - sp, c[1] + sp)
    ax.set_zlim(c[2] - sp, c[2] + sp)
    ax.view_init(elev=15, azim=20)
    ax.set_box_aspect([1, 1, 1], zoom=1.22)
    ax.set_axis_off()
    ax.set_title(title, color="#f8fafc", fontsize=8.5, pad=2)


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-name", default="osteowrap-hybrid-sdf-final.pt")
    ap.add_argument("--hf-subpath", default="eval_outputs/ost093_ablation")
    args = ap.parse_args()

    token = os.environ.get("HF_TOKEN")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = Path(hf_hub_download("Danybol2/osteowrap-mvp", args.ckpt_name, token=token))
    ds_dir = Path(snapshot_download("Danybol2/osteowrap-dataset-full", repo_type="dataset", allow_patterns=["val/*.npz", "train/*.npz"], token=token))

    st = torch.load(ckpt, map_location=device)
    model = HybridHullEikonalSDF(**st.get("model_kwargs", {})).to(device)
    model.load_state_dict(st["model_state_dict"], strict=False)
    model.eval()

    grid_res = 96
    out_dir = Path("outputs") / Path(args.hf_subpath).name
    out_dir.mkdir(parents=True, exist_ok=True)

    stage_agg: dict[str, list[dict[str, float]]] = {
        "gt": [], "s1_bridged": [], "s2_alpha0": [], "s3_neural_raw": [], "s4_neural_post": []
    }
    per_spec: dict[str, Any] = {}
    vis_rows: list[dict[str, Any]] = []

    for sid in TARGET_VAL_IDS:
        fpath = ds_dir / "val" / f"{sid}.npz"
        if not fpath.exists():
            continue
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
        gt_surf = q_pts[np.abs(q_sdf) < 0.045]
        gt_mesh = _reconstruct_gt_mesh_from_sdf(q_pts, q_sdf, grid_res=72)
        gt_vol = float(abs(gt_mesh.volume)) if gt_mesh else 0.0

        b_center = 0.5 * (b_pts.min(axis=0) + b_pts.max(axis=0))
        half_span = float((b_pts.max(axis=0) - b_pts.min(axis=0)).max()) * 0.5 + 0.45
        gx = np.linspace(b_center[0] - half_span, b_center[0] + half_span, grid_res, dtype=np.float32)
        gy = np.linspace(b_center[1] - half_span, b_center[1] + half_span, grid_res, dtype=np.float32)
        gz = np.linspace(b_center[2] - half_span, b_center[2] + half_span, grid_res, dtype=np.float32)
        xx, yy, zz = np.meshgrid(gx, gy, gz, indexing="ij")
        gpts = np.stack([xx, yy, zz], axis=-1).reshape(-1, 3)
        step = (2.0 * half_span) / (grid_res - 1)
        g_min = np.array([gx[0], gy[0], gz[0]], dtype=np.float32)

        bone_in = torch.from_numpy(np.concatenate([b_pts, b_nrm], axis=-1)).unsqueeze(0).to(device)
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
            )
            bsdf_list, a0_list, full_list = [], [], []
            for i in range(0, len(gpts), 32768):
                ch = torch.from_numpy(gpts[i : i + 32768]).unsqueeze(0).to(device)
                pred_full, aux = model.decode_queries(ctx, ch, use_exposure_floor=True, return_aux=True)
                rms = ctx["rms"].squeeze(-1)
                orig_base = (1.0 - aux["alpha"]) * aux["min_bone_dist"] + aux["alpha"] * aux["bridged_sdf"]
                thick_rms = orig_base - pred_full / rms
                pred_a0 = (aux["min_bone_dist"] - thick_rms) * rms
                bsdf_list.append((aux["bridged_sdf"] * rms).squeeze(0).cpu().numpy())
                a0_list.append(pred_a0.squeeze(0).cpu().numpy())
                full_list.append(pred_full.squeeze(0).cpu().numpy())

        g_bsdf = np.concatenate(bsdf_list, axis=0).reshape(grid_res, grid_res, grid_res)
        g_a0 = np.concatenate(a0_list, axis=0).reshape(grid_res, grid_res, grid_res)
        g_full = np.concatenate(full_list, axis=0).reshape(grid_res, grid_res, grid_res)

        m_s1 = _grid_to_mesh(g_bsdf, g_min, step, sigma=0.0, taubin_iters=0)
        m_s2 = _grid_to_mesh(g_a0, g_min, step, sigma=0.0, taubin_iters=0)
        m_s3 = _grid_to_mesh(g_full, g_min, step, sigma=0.0, taubin_iters=0)
        m_s4 = _grid_to_mesh(g_full, g_min, step, sigma=0.85, taubin_iters=12)

        st_gt = _mesh_stats(gt_mesh, b_pts, gt_surf, gt_vol, b_exp_mask, device)
        st_s1 = _mesh_stats(m_s1, b_pts, gt_surf, gt_vol, b_exp_mask, device)
        st_s2 = _mesh_stats(m_s2, b_pts, gt_surf, gt_vol, b_exp_mask, device)
        st_s3 = _mesh_stats(m_s3, b_pts, gt_surf, gt_vol, b_exp_mask, device)
        st_s4 = _mesh_stats(m_s4, b_pts, gt_surf, gt_vol, b_exp_mask, device)

        for k, v in [("gt", st_gt), ("s1_bridged", st_s1), ("s2_alpha0", st_s2), ("s3_neural_raw", st_s3), ("s4_neural_post", st_s4)]:
            stage_agg[k].append(v)
        per_spec[sid] = {"gt": st_gt, "s1_bridged": st_s1, "s2_alpha0": st_s2, "s3_neural_raw": st_s3, "s4_neural_post": st_s4}
        print(f"[{sid}] non_p50: gt={st_gt['p50']:.4f} | s1_bridged={st_s1['p50']:.4f} | s2_a0={st_s2['p50']:.4f} | s3_raw={st_s3['p50']:.4f} | s4_post={st_s4['p50']:.4f} (vol_ratio={st_s4['vol_ratio']:.2f}x)")

        if sid in VISUAL_IDS:
            z_mid = float(b_center[2])
            vis_rows.append({"sid": sid, "b_pts": b_pts, "gt": gt_mesh, "s1": m_s1, "s2": m_s2, "s4": m_s4, "g_bsdf": g_bsdf, "g_full": g_full, "gx": gx, "gy": gy, "gz": gz, "z_mid": z_mid, "st_gt": st_gt, "st_s1": st_s1, "st_s2": st_s2, "st_s4": st_s4})

    # Train vs Val thickness check (10 train specimens)
    train_files = sorted((ds_dir / "train").glob("*.npz"))[:10]
    train_p50s, train_gt_p50s = [], []
    for tf in train_files:
        with np.load(tf) as d:
            bp = d["bone_points"].astype(np.float32)
            bn = d["bone_normals"].astype(np.float32)
            qp = d["query_points"].astype(np.float32)
            qs = d["query_sdf"].astype(np.float32)
            cid = int(d["clade_id"]) if "clade_id" in d else 0
            rid = int(d["body_region_id"]) if "body_region_id" in d else REGION_TO_ID["full_body"]
        gm = _reconstruct_gt_mesh_from_sdf(qp, qs, grid_res=64)
        if gm is None:
            continue
        train_gt_p50s.append(float(np.median(cKDTree(gm.sample(8000)).query(bp, k=1)[0])))
        bc = 0.5 * (bp.min(axis=0) + bp.max(axis=0))
        hs = float((bp.max(axis=0) - bp.min(axis=0)).max()) * 0.5 + 0.45
        gx = np.linspace(bc[0] - hs, bc[0] + hs, 80, dtype=np.float32)
        gy = np.linspace(bc[1] - hs, bc[1] + hs, 80, dtype=np.float32)
        gz = np.linspace(bc[2] - hs, bc[2] + hs, 80, dtype=np.float32)
        xx, yy, zz = np.meshgrid(gx, gy, gz, indexing="ij")
        gp = np.stack([xx, yy, zz], axis=-1).reshape(-1, 3)
        with torch.no_grad():
            ctx = model.encode_context(torch.from_numpy(np.concatenate([bp, bn], axis=-1)).unsqueeze(0).to(device), clade_ids=torch.tensor([cid], device=device), body_region_ids=torch.tensor([rid], device=device), sample_z=False)
            pr = np.concatenate([model.decode_queries(ctx, torch.from_numpy(gp[i:i+32768]).unsqueeze(0).to(device)).squeeze(0).cpu().numpy() for i in range(0, len(gp), 32768)]).reshape(80, 80, 80)
        pm = _grid_to_mesh(pr, np.array([gx[0], gy[0], gz[0]], dtype=np.float32), (2.0 * hs) / 79.0, sigma=0.85, taubin_iters=12)
        if pm is not None:
            train_p50s.append(float(np.median(cKDTree(pm.sample(8000)).query(bp, k=1)[0])))

    summary = {k: {m: round(float(np.mean([r[m] for r in rows])), 5) for m in rows[0]} for k, rows in stage_agg.items() if rows}
    summary["train_vs_val_thickness"] = {
        "train_gt_p50_mean": round(float(np.mean(train_gt_p50s)), 4) if train_gt_p50s else 0.0,
        "train_pred_p50_mean": round(float(np.mean(train_p50s)), 4) if train_p50s else 0.0,
        "val_gt_p50_mean": summary["gt"]["p50"],
        "val_pred_p50_mean": summary["s4_neural_post"]["p50"],
    }
    (out_dir / "ost093_ablation_report.json").write_text(json.dumps({"summary": summary, "per_specimen": per_spec}, indent=2))
    print("\n=== OST-093 Stage Summary ===")
    print(json.dumps(summary, indent=2))

    # Visual 5-column figure
    fig = plt.figure(figsize=(20, 3.6 * len(vis_rows)), facecolor="#0f172a")
    for row, vr in enumerate(vis_rows):
        _plot_3d(fig.add_subplot(len(vis_rows), 5, row * 5 + 1, projection="3d", facecolor="#0f172a"), vr["b_pts"], vr["gt"], f"{vr['sid']} · GT (p50={vr['st_gt']['p50']:.3f})", (0.2, 0.8, 0.9))
        _plot_3d(fig.add_subplot(len(vis_rows), 5, row * 5 + 2, projection="3d", facecolor="#0f172a"), vr["b_pts"], vr["s1"], f"S1: bridged_sdf (p50={vr['st_s1']['p50']:.3f})", (0.95, 0.75, 0.2))
        _plot_3d(fig.add_subplot(len(vis_rows), 5, row * 5 + 3, projection="3d", facecolor="#0f172a"), vr["b_pts"], vr["s2"], f"S2: Neural alpha=0 (p50={vr['st_s2']['p50']:.3f})", (0.4, 0.85, 0.5))
        _plot_3d(fig.add_subplot(len(vis_rows), 5, row * 5 + 4, projection="3d", facecolor="#0f172a"), vr["b_pts"], vr["s4"], f"S4: Full+Taub12 (p50={vr['st_s4']['p50']:.3f})", (0.95, 0.4, 0.4))

        ax_sl = fig.add_subplot(len(vis_rows), 5, row * 5 + 5, facecolor="#0f172a")
        zi = int(len(vr["gz"]) // 2)
        ax_sl.contour(vr["gx"], vr["gy"], vr["g_bsdf"][:, :, zi].T, levels=[0.0], colors=["#facc15"], linewidths=1.5)
        ax_sl.contour(vr["gx"], vr["gy"], vr["g_full"][:, :, zi].T, levels=[0.0], colors=["#f87171"], linewidths=1.5)
        z_sl = vr["gz"][zi]
        bm = np.abs(vr["b_pts"][:, 2] - z_sl) <= 0.06
        ax_sl.scatter(vr["b_pts"][bm, 0], vr["b_pts"][bm, 1], c="#e2d4b7", s=4)
        ax_sl.set_aspect("equal")
        ax_sl.set_axis_off()
        ax_sl.set_title("Z-Mid Slice (Yel=bridged, Red=Full)", color="#f8fafc", fontsize=8.5)

    fig.suptitle("OST-093: Stage-by-Stage Failure-Mode Decomposition on Held-Out Birds & Reptiles", color="#f8fafc", fontsize=13, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(out_dir / "ost093_stage_ablation.png", dpi=130, facecolor="#0f172a")
    plt.close(fig)

    if token:
        HfApi(token=token).upload_folder(folder_path=str(out_dir), path_in_repo=args.hf_subpath, repo_id="Danybol2/osteowrap-mvp")


if __name__ == "__main__":
    main()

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
"""OST-098: Zero-retrain inference sweep of Gaussian sigma x Taubin iters x bridged_sdf mode (full vs alpha=0)."""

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

from src.data.traits import GENUS_TRAIT_PRIORS, PRESERVATION_STATES, REGION_TO_ID, encode_traits
from src.eval.eval_png_suite import _decimate, sample_bone_points
from src.eval.qa_suite import (
    check_air_gap_webbing,
    check_cavity_bridging,
    check_cross_section_limb_separation,
    check_surface_roughness,
)
from src.eval.val_diagnostic import _reconstruct_gt_mesh_from_sdf, compute_3d_scorecard
from src.model.hybrid_sdf import HybridHullEikonalSDF
from src.model.transformer import CLADE_TO_ID

FOSSIL_SPECS = [
    {"slug": "triceratops", "file": "smithsonian_triceratops.ply", "clade": "crocodylia", "traits": GENUS_TRAIT_PRIORS["triceratops"]},
    {"slug": "trex", "file": "smithsonian_trex.glb", "clade": "crocodylia", "traits": GENUS_TRAIT_PRIORS["tyrannosaurus"]},
    {"slug": "mammuthus", "file": "smithsonian_mammuthus.glb", "clade": "mammalia", "traits": {"habitat": "terrestrial", "climate": "temperate", "diet": "herbivore", "posture": "quadruped", "size_tier": "giant"}},
]
BIRD_IDS = ["000881955", "000882119", "000883695"]
SIGMAS = (0.0, 0.35, 0.85)
TAUBINS = (0, 4, 12)
MODES = ("full", "alpha0")


def _extract_mesh(sdf_grid: np.ndarray, g_min: np.ndarray, step: float, sigma: float, taubin: int) -> trimesh.Trimesh | None:
    g = gaussian_filter(sdf_grid, sigma=sigma) if sigma > 0.0 else sdf_grid.copy()
    ins = g <= 0.0
    hol = binary_fill_holes(ins) & (~ins)
    if np.any(hol):
        g = np.where(hol, -np.maximum(np.abs(g), 0.01), g)
    if not (g.min() < 0.0 < g.max()):
        return None
    pv = float(max(g.max(), 0.05))
    v, f, _, _ = marching_cubes(np.pad(g, 1, mode="constant", constant_values=pv), level=0.0)
    v = (v - 1.0) * step + g_min.astype(np.float32)
    m = trimesh.Trimesh(vertices=v, faces=f, process=True)
    if taubin > 0 and len(m.faces) > 4:
        trimesh.smoothing.filter_taubin(m, lamb=0.5, nu=-0.53, iterations=taubin)
    return m


def _plot_3d(ax: Any, b_pts: np.ndarray, skin: trimesh.Trimesh | None, title: str, elev: float = 15, azim: float = 20, solid: bool = False) -> None:
    if not solid:
        ax.scatter(b_pts[::4, 0], b_pts[::4, 1], b_pts[::4, 2], c="#e2d4b7", s=1.5, alpha=0.65)
    all_pts = [b_pts]
    if skin is not None and len(skin.faces) > 0:
        m = _decimate(skin, 10000)
        all_pts.append(m.vertices)
        light = np.array([0.4, 0.5, 0.77], dtype=np.float32)
        light /= np.linalg.norm(light)
        sh = np.clip(0.35 + 0.65 * np.abs(m.face_normals @ light), 0.2, 1.0)
        alpha = 1.0 if solid else 0.38
        cols = np.stack([0.38 * sh, 0.68 * sh, 0.96 * sh, np.full(len(sh), alpha)], axis=1)
        ax.add_collection3d(Poly3DCollection(m.vertices[m.faces], facecolors=cols, linewidths=0.0))
    st = np.vstack(all_pts)
    c = 0.5 * (st.min(axis=0) + st.max(axis=0))
    sp = max(float((st.max(axis=0) - st.min(axis=0)).max()) * 0.44, 0.15)
    ax.set_xlim(c[0] - sp, c[0] + sp)
    ax.set_ylim(c[1] - sp, c[1] + sp)
    ax.set_zlim(c[2] - sp, c[2] + sp)
    ax.view_init(elev=elev, azim=azim)
    ax.set_box_aspect([1, 1, 1], zoom=1.22)
    ax.set_axis_off()
    ax.set_title(title, color="#f8fafc", fontsize=8.5, pad=2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-name", default="osteowrap-hybrid-sdf-final-p36.pt")
    ap.add_argument("--hf-repo", default="Danybol2/osteowrap-mvp")
    ap.add_argument("--hf-dataset", default="Danybol2/osteowrap-dataset-full")
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/ost098_smoothing_sweep"))
    ap.add_argument("--hf-subpath", default="eval_outputs/ost098_smoothing_sweep")
    ap.add_argument("--fossil-res", type=int, default=112)
    ap.add_argument("--bird-res", type=int, default=96)
    args = ap.parse_args()

    token = os.environ.get("HF_TOKEN")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = Path(hf_hub_download(args.hf_repo, args.ckpt_name, token=token))
    ds_dir = Path(snapshot_download(args.hf_dataset, repo_type="dataset", allow_patterns=["fossils/*", "val/*.npz"], token=token))

    st = torch.load(ckpt, map_location=device)
    model = HybridHullEikonalSDF(**st.get("model_kwargs", {})).to(device)
    model.load_state_dict(st["model_state_dict"], strict=False)
    model.eval()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pres_id = torch.tensor([PRESERVATION_STATES.index("fresh_live")], dtype=torch.long, device=device)
    reg_id = torch.tensor([REGION_TO_ID["full_body"]], dtype=torch.long, device=device)

    results: dict[str, dict[str, Any]] = {}
    vis_key_configs = [("full", 0.0, 0), ("full", 0.35, 4), ("full", 0.85, 12), ("alpha0", 0.35, 4)]
    vis_fossils: list[dict[str, Any]] = []
    vis_birds: list[dict[str, Any]] = []

    # 1. Fossils
    for spec in FOSSIL_SPECS:
        mpath = ds_dir / "fossils" / spec["file"]
        if not mpath.exists():
            continue
        raw = trimesh.load(mpath, force="mesh")
        cent = raw.vertices.mean(axis=0)
        rad = float(np.linalg.norm(raw.vertices - cent, axis=1).max())
        b_norm = raw.copy()
        b_norm.vertices = (raw.vertices - cent) / rad

        b_c = 0.5 * (b_norm.bounds[0] + b_norm.bounds[1])
        hs = float((b_norm.bounds[1] - b_norm.bounds[0]).max()) * 0.5 + 0.45
        res = args.fossil_res
        gx = np.linspace(b_c[0] - hs, b_c[0] + hs, res, dtype=np.float32)
        gy = np.linspace(b_c[1] - hs, b_c[1] + hs, res, dtype=np.float32)
        gz = np.linspace(b_c[2] - hs, b_c[2] + hs, res, dtype=np.float32)
        xx, yy, zz = np.meshgrid(gx, gy, gz, indexing="ij")
        gpts = np.stack([xx, yy, zz], axis=-1).reshape(-1, 3)
        step = (2.0 * hs) / (res - 1)
        gmin = np.array([gx[0], gy[0], gz[0]], dtype=np.float32)

        b_pts, b_nrm = sample_bone_points(b_norm, 8192, mode="curvature")
        bone_in = torch.from_numpy(np.concatenate([b_pts, b_nrm], axis=-1).astype(np.float32)).unsqueeze(0).to(device)
        cid = torch.tensor([CLADE_TO_ID[spec["clade"]]], dtype=torch.long, device=device)
        tid = torch.tensor([encode_traits(spec["traits"])], dtype=torch.long, device=device)

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            ctx = model.encode_context(bone_in, clade_ids=cid, trait_ids=tid, body_region_ids=reg_id, preservation_state_ids=pres_id, sample_z=False)
            rms = ctx["rms"].squeeze(-1)
            full_chunks, a0_chunks = [], []
            for i in range(0, len(gpts), 32768):
                ch = torch.from_numpy(gpts[i : i + 32768]).unsqueeze(0).to(device)
                pf, aux = model.decode_queries(ctx, ch, use_exposure_floor=True, return_aux=True)
                pa0 = (aux["min_bone_dist"] - aux["thickness"]) * rms
                full_chunks.append(pf.squeeze(0).float().cpu().numpy())
                a0_chunks.append(pa0.squeeze(0).float().cpu().numpy())

        grids = {
            "full": np.concatenate(full_chunks, axis=0).reshape(res, res, res),
            "alpha0": np.concatenate(a0_chunks, axis=0).reshape(res, res, res),
        }
        row_vis: dict[str, Any] = {"slug": spec["slug"], "b_pts": b_pts, "meshes": {}}
        for mode in MODES:
            for sig in SIGMAS:
                for taub in TAUBINS:
                    cfg = f"{mode}_s{sig}_t{taub}"
                    m = _extract_mesh(grids[mode], gmin, step, sig, taub)
                    if m is None:
                        continue
                    sr = check_surface_roughness(m)
                    m_qa = _decimate(m, 6000)
                    ls = check_cross_section_limb_separation(b_norm, m_qa, b_pts=b_pts)
                    aw = check_air_gap_webbing(b_norm, m_qa, b_pts=b_pts)
                    cb = check_cavity_bridging(b_norm, m_qa, b_pts=b_pts)
                    results.setdefault(cfg, {})[spec["slug"]] = {
                        "laplacian_energy": sr["laplacian_energy_mean"],
                        "limb_sep": ls["limb_separation_ratio"],
                        "merged_frac": ls["merged_slice_frac"],
                        "air_gap_web": aw["air_gap_webbing_rate"],
                        "torso_fill": cb["torso_hull_fill_ratio"],
                    }
                    if (mode, sig, taub) in vis_key_configs:
                        row_vis["meshes"][(mode, sig, taub)] = (m, results[cfg][spec["slug"]])
        print(f"[OST-098] Finished fossil {spec['slug']}", flush=True)
        vis_fossils.append(row_vis)
        import gc
        del grids, full_chunks, a0_chunks
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # 2. Birds
    for bid in BIRD_IDS:
        fpath = ds_dir / "val" / f"{bid}.npz"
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
            q_exp = d["query_is_exposed"].astype(bool) if "query_is_exposed" in d else np.zeros(len(q_pts), dtype=bool)

        exp_q = q_pts[q_exp]
        b_exp = (cKDTree(exp_q).query(b_pts, k=1)[0] <= 0.025) if len(exp_q) > 0 else np.zeros(len(b_pts), dtype=bool)
        gt_mesh = _reconstruct_gt_mesh_from_sdf(q_pts, q_sdf, grid_res=72)
        bone_proxy = trimesh.Trimesh(vertices=b_pts, faces=[], process=False)

        b_c = 0.5 * (b_pts.min(axis=0) + b_pts.max(axis=0))
        hs = float((b_pts.max(axis=0) - b_pts.min(axis=0)).max()) * 0.5 + 0.45
        res = args.bird_res
        gx = np.linspace(b_c[0] - hs, b_c[0] + hs, res, dtype=np.float32)
        gy = np.linspace(b_c[1] - hs, b_c[1] + hs, res, dtype=np.float32)
        gz = np.linspace(b_c[2] - hs, b_c[2] + hs, res, dtype=np.float32)
        xx, yy, zz = np.meshgrid(gx, gy, gz, indexing="ij")
        gpts = np.stack([xx, yy, zz], axis=-1).reshape(-1, 3)
        step = (2.0 * hs) / (res - 1)
        gmin = np.array([gx[0], gy[0], gz[0]], dtype=np.float32)

        bone_in = torch.from_numpy(np.concatenate([b_pts, b_nrm], axis=-1)).unsqueeze(0).to(device)
        with torch.no_grad():
            ctx = model.encode_context(bone_in, clade_ids=torch.tensor([clade_id], device=device), trait_ids=torch.tensor([trait_ids], device=device), body_region_ids=torch.tensor([region_id], device=device), sample_z=False)
            rms = ctx["rms"].squeeze(-1)
            full_c, a0_c, bs_c = [], [], []
            for i in range(0, len(gpts), 32768):
                ch = torch.from_numpy(gpts[i : i + 32768]).unsqueeze(0).to(device)
                pf, aux = model.decode_queries(ctx, ch, use_exposure_floor=True, return_aux=True)
                pa0 = (aux["min_bone_dist"] - aux["thickness"]) * rms
                full_c.append(pf.squeeze(0).cpu().numpy())
                a0_c.append(pa0.squeeze(0).cpu().numpy())
                bs_c.append((aux["bridged_sdf"] * rms).squeeze(0).cpu().numpy())

        g_bs = np.concatenate(bs_c, axis=0).reshape(res, res, res)
        grids = {
            "full": np.concatenate(full_c, axis=0).reshape(res, res, res),
            "alpha0": np.concatenate(a0_c, axis=0).reshape(res, res, res),
        }
        row_vis = {"slug": bid, "b_pts": b_pts, "gt": gt_mesh, "meshes": {}}
        for mode in MODES:
            for sig in SIGMAS:
                for taub in TAUBINS:
                    cfg = f"{mode}_s{sig}_t{taub}"
                    m = _extract_mesh(grids[mode], gmin, step, sig, taub)
                    sc = compute_3d_scorecard(gt_mesh, m, b_pts, q_pts, q_sdf, b_exp, grid_axes=(gx, gy, gz), pred_grid=grids[mode], bridged_grid=g_bs)
                    aw = check_air_gap_webbing(bone_proxy, m, b_pts=b_pts) if m is not None else {"air_gap_webbing_rate": 0.0}
                    results.setdefault(cfg, {})[bid] = {
                        "iou_3d": sc["iou_3d"],
                        "vol_ratio": sc["vol_ratio"],
                        "f1_02": sc["f1_02"],
                        "ext_concavity_fp": sc["ext_concavity_fp"],
                        "air_gap_web": aw["air_gap_webbing_rate"],
                    }
                    if (mode, sig, taub) in vis_key_configs:
                        row_vis["meshes"][(mode, sig, taub)] = (m, results[cfg][bid])
        vis_birds.append(row_vis)

    (args.out_dir / "ost098_sweep_report.json").write_text(json.dumps(results, indent=2))
    md = ["# OST-098 Smoothing & Bridged-Mode Sweep (OST-095 Checkpoint)", "", "| Config | Tri Lap / LimbSep / TorsoFill | Trex LimbSep / AirWeb / TorsoFill | Mam LimbSep / AirWeb / TorsoFill | Birds IoU / Vol / F1@0.02 / ExtFP |", "| :--- | :---: | :---: | :---: | :---: |"]
    for mode in MODES:
        for sig in SIGMAS:
            for taub in TAUBINS:
                cfg = f"{mode}_s{sig}_t{taub}"
                r = results.get(cfg, {})
                tri = r.get("triceratops", {})
                trx = r.get("trex", {})
                mam = r.get("mammuthus", {})
                bs = [r[b] for b in BIRD_IDS if b in r]
                b_str = f"{np.mean([x['iou_3d'] for x in bs]):.3f} / {np.mean([x['vol_ratio'] for x in bs]):.2f}x / {np.mean([x['f1_02'] for x in bs]):.3f} / {np.mean([x['ext_concavity_fp'] for x in bs]):.3f}" if bs else "-"
                md.append(
                    f"| `{cfg}` | {tri.get('laplacian_energy', '-')}/{tri.get('limb_sep', '-')}/{tri.get('torso_fill', '-')} | "
                    f"{trx.get('limb_sep', '-')}/{trx.get('air_gap_web', '-')}/{trx.get('torso_fill', '-')} | "
                    f"{mam.get('limb_sep', '-')}/{mam.get('air_gap_web', '-')}/{mam.get('torso_fill', '-')} | {b_str} |"
                )
    md_txt = "\n".join(md) + "\n"
    (args.out_dir / "ost098_sweep_report.md").write_text(md_txt)
    print("\n" + md_txt)

    if vis_fossils:
        fig = plt.figure(figsize=(18, 4.0 * len(vis_fossils)), facecolor="#0f172a")
        for r_i, rv in enumerate(vis_fossils):
            for c_i, cfg_t in enumerate(vis_key_configs):
                m, st_m = rv["meshes"].get(cfg_t, (None, {}))
                ax = fig.add_subplot(len(vis_fossils), 4, r_i * 4 + c_i + 1, projection="3d", facecolor="#0f172a")
                lbl = f"{rv['slug']} · {cfg_t[0]} s={cfg_t[1]} t={cfg_t[2]}\nSep={st_m.get('limb_sep', 0):.2f} Web={st_m.get('air_gap_web', 0):.2f} Fill={st_m.get('torso_fill', 0):.2f}"
                _plot_3d(ax, rv["b_pts"], m, lbl, elev=15, azim=20, solid=False)
        fig.suptitle("OST-098: Fossil Smoothing & Bridged-Mode Sweep", color="#f8fafc", fontsize=13, fontweight="bold", y=0.99)
        plt.subplots_adjust(left=0.01, right=0.99, top=0.93, bottom=0.02, wspace=0.03, hspace=0.10)
        plt.savefig(args.out_dir / "ost098_sweep_fossils.png", dpi=135, facecolor="#0f172a")
        plt.close(fig)

    if vis_birds:
        fig = plt.figure(figsize=(20, 4.0 * len(vis_birds)), facecolor="#0f172a")
        for r_i, rv in enumerate(vis_birds):
            ax0 = fig.add_subplot(len(vis_birds), 5, r_i * 5 + 1, projection="3d", facecolor="#0f172a")
            _plot_3d(ax0, rv["b_pts"], rv["gt"], f"{rv['slug']} · GT Skin", elev=15, azim=20, solid=False)
            for c_i, cfg_t in enumerate(vis_key_configs):
                m, st_m = rv["meshes"].get(cfg_t, (None, {}))
                ax = fig.add_subplot(len(vis_birds), 5, r_i * 5 + c_i + 2, projection="3d", facecolor="#0f172a")
                lbl = f"{cfg_t[0]} s={cfg_t[1]} t={cfg_t[2]}\nIoU={st_m.get('iou_3d', 0):.2f} Vol={st_m.get('vol_ratio', 0):.2f}x FP={st_m.get('ext_concavity_fp', 0):.2f}"
                _plot_3d(ax, rv["b_pts"], m, lbl, elev=15, azim=20, solid=False)
        fig.suptitle("OST-098: Held-Out Birds Smoothing & Bridged-Mode Sweep", color="#f8fafc", fontsize=13, fontweight="bold", y=0.99)
        plt.subplots_adjust(left=0.01, right=0.99, top=0.93, bottom=0.02, wspace=0.03, hspace=0.10)
        plt.savefig(args.out_dir / "ost098_sweep_birds.png", dpi=135, facecolor="#0f172a")
        plt.close(fig)

    if token:
        api = HfApi(token=token)
        api.upload_folder(folder_path=str(args.out_dir), path_in_repo=args.hf_subpath, repo_id=args.hf_repo)
        print(f"Uploaded {args.hf_subpath} to hf://{args.hf_repo}")


if __name__ == "__main__":
    main()

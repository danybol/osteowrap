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
"""OST-067: Head-to-head benchmark of Track D (shell_sdf) vs Track C (hybrid_sdf) vs Track B (hull_flow)."""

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
import numpy as np
from scipy.ndimage import binary_fill_holes, gaussian_filter
from skimage.measure import marching_cubes
import torch
import trimesh

from src.data.traits import GENUS_TRAIT_PRIORS, PRESERVATION_STATES, REGION_TO_ID, encode_traits
from src.eval.eval_png_suite import prune_floating_islands, sample_bone_points
from src.eval.qa_suite import (
    check_boundary_clip,
    check_cavity_bridging,
    check_connected_components,
    check_surface_roughness,
    check_z_banding,
)
from src.model.hull_flow import HullToSkinFlowNet
from src.model.hybrid_sdf import HybridHullEikonalSDF
from src.model.losses import chamfer_distance
from src.model.shell_sdf import CoarseToFineShellNet
from src.model.transformer import CLADE_TO_ID


def _load_track_model(arch: str, ckpt_path: Path, device: torch.device) -> torch.nn.Module:
    state = torch.load(ckpt_path, map_location=device)
    kwargs = state.get("model_kwargs", {})
    if arch == "hull_flow":
        model: torch.nn.Module = HullToSkinFlowNet().to(device)
    elif arch == "hybrid_sdf":
        model = HybridHullEikonalSDF(**kwargs).to(device)
    elif arch == "shell_sdf":
        model = CoarseToFineShellNet(**kwargs).to(device)
    else:
        raise ValueError(f"Unknown arch: {arch}")
    model.load_state_dict(state["model_state_dict"])
    model.eval()
    return model


def _extract_mesh_sdf(
    model: torch.nn.Module,
    ctx: dict[str, torch.Tensor],
    b_norm: trimesh.Trimesh,
    device: torch.device,
    grid_res: int = 96,
    taubin_iters: int = 12,
) -> tuple[trimesh.Trimesh | None, np.ndarray, np.ndarray]:
    pts_v = np.asarray(b_norm.vertices, dtype=np.float64)
    b_min_v, b_max_v = pts_v.min(axis=0), pts_v.max(axis=0)
    b_center = 0.5 * (b_min_v + b_max_v)
    half_span = float((b_max_v - b_min_v).max()) * 0.5 + 0.45
    gx = np.linspace(b_center[0] - half_span, b_center[0] + half_span, grid_res, dtype=np.float32)
    gy = np.linspace(b_center[1] - half_span, b_center[1] + half_span, grid_res, dtype=np.float32)
    gz = np.linspace(b_center[2] - half_span, b_center[2] + half_span, grid_res, dtype=np.float32)
    xx, yy, zz = np.meshgrid(gx, gy, gz, indexing="ij")
    gpts = np.stack([xx, yy, zz], axis=-1).reshape(-1, 3)
    g_min = np.array([gx[0], gy[0], gz[0]], dtype=np.float64)
    g_max = np.array([gx[-1], gy[-1], gz[-1]], dtype=np.float64)

    preds = []
    with torch.no_grad():
        for i in range(0, len(gpts), 32768):
            chunk = torch.from_numpy(gpts[i : i + 32768]).unsqueeze(0).to(device)
            preds.append(model.decode_queries(ctx, chunk).squeeze(0).cpu().numpy())
    sdf_grid = gaussian_filter(np.concatenate(preds, axis=0).reshape(grid_res, grid_res, grid_res), sigma=0.85)
    inside = sdf_grid <= 0.0
    hollow = binary_fill_holes(inside) & (~inside)
    if np.any(hollow):
        sdf_grid = np.where(hollow, -np.maximum(np.abs(sdf_grid), 0.01), sdf_grid)
    if not (sdf_grid.min() < 0.0 < sdf_grid.max()):
        return None, g_min, g_max
    pad_val = float(max(sdf_grid.max(), 0.05))
    verts, faces, _, _ = marching_cubes(np.pad(sdf_grid, 1, mode="constant", constant_values=pad_val), level=0.0)
    step = (2.0 * half_span) / (grid_res - 1)
    verts = (verts - 1.0) * step + g_min.astype(np.float32)
    skin = prune_floating_islands(trimesh.Trimesh(vertices=verts, faces=faces, process=True))
    if taubin_iters > 0:
        trimesh.smoothing.filter_taubin(skin, lamb=0.5, nu=-0.53, iterations=taubin_iters)
    return skin, g_min, g_max


def run_benchmark(
    ckpts: dict[str, Path],
    val_dir: Path,
    fossils_dir: Path,
    out_dir: Path,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    val_files = sorted(val_dir.glob("*.npz"))
    fossil_specs = [
        ("trex", "smithsonian_trex.glb", "crocodylia", GENUS_TRAIT_PRIORS["tyrannosaurus"]),
        ("triceratops", "smithsonian_triceratops.ply", "crocodylia", GENUS_TRAIT_PRIORS["triceratops"]),
        ("brachyceratops", "smithsonian_brachyceratops.glb", "crocodylia", GENUS_TRAIT_PRIORS["triceratops"]),
        ("mammuthus", "smithsonian_mammuthus.glb", "mammalia", {"habitat": "terrestrial", "climate": "temperate", "diet": "herbivore", "posture": "quadruped", "size_tier": "giant"}),
    ]

    results: dict[str, Any] = {"val": {}, "fossils": {}}

    for arch, ckpt_path in ckpts.items():
        model = _load_track_model(arch, ckpt_path, device)
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        # 1. Val split
        cds, wt_flags, laps, nrms, zbs, fills, mid_fns, deep_fns = [], [], [], [], [], [], [], []
        for fpath in val_files:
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

            bone_in = torch.from_numpy(np.concatenate([b_pts, b_nrm], axis=-1)).unsqueeze(0).to(device)
            bone_proxy = trimesh.Trimesh(vertices=b_pts, faces=[], process=False)

            if arch == "hull_flow":
                skin = model.deform_hull(bone_in, subdivisions=5, steps=16)[0]
                pred_q_sdf = None
            else:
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
                    )
                    pq = []
                    for i in range(0, len(q_pts), 16384):
                        qc = torch.from_numpy(q_pts[i : i + 16384]).unsqueeze(0).to(device)
                        pq.append(model.decode_queries(ctx, qc).squeeze(0).cpu().numpy())
                    pred_q_sdf = np.concatenate(pq, axis=0)
                skin, _, _ = _extract_mesh_sdf(model, ctx, bone_proxy, device, grid_res=80, taubin_iters=12)

            if skin is None or len(skin.faces) < 10:
                continue
            gt_mask = np.abs(q_sdf) < 0.045
            if np.sum(gt_mask) >= 50:
                gt_surf = torch.from_numpy(q_pts[gt_mask]).to(device)
                pred_surf = torch.from_numpy(skin.sample(min(2048, len(skin.vertices))).astype(np.float32)).to(device)
                if len(gt_surf) > 2048:
                    gt_surf = gt_surf[torch.randperm(len(gt_surf), device=device)[:2048]]
                cds.append(float(chamfer_distance(pred_surf.unsqueeze(0), gt_surf.unsqueeze(0)).item()))

            wt_flags.append(float(skin.is_watertight))
            sr = check_surface_roughness(skin)
            zb = check_z_banding(skin)
            cb = check_cavity_bridging(bone_proxy, skin, b_pts=b_pts, q_pts=q_pts, q_sdf=q_sdf, pred_q_sdf=pred_q_sdf)
            laps.append(sr["laplacian_energy_mean"])
            nrms.append(sr["normal_var_mean_rad"])
            zbs.append(zb["z_vs_xy_ratio"])
            fills.append(cb["torso_hull_fill_ratio"])
            mid_fns.append(cb["mid_flesh_fn"])
            deep_fns.append(cb["deep_cavity_fn"])

        results["val"][arch] = {
            "params": n_params,
            "val_chamfer": round(float(np.mean(cds)), 5) if cds else None,
            "watertight_pct": round(float(np.mean(wt_flags) * 100.0), 1) if wt_flags else 0.0,
            "laplacian_energy": round(float(np.mean(laps)), 4) if laps else None,
            "normal_var_rad": round(float(np.mean(nrms)), 4) if nrms else None,
            "z_vs_xy_ratio": round(float(np.mean(zbs)), 4) if zbs else None,
            "torso_hull_fill": round(float(np.mean(fills)), 4) if fills else None,
            "mid_flesh_fn": round(float(np.mean(mid_fns)), 4) if mid_fns else None,
            "deep_cavity_fn": round(float(np.mean(deep_fns)), 4) if deep_fns else None,
        }

        # 2. Smithsonian Fossils
        results["fossils"][arch] = {}
        pres_id = torch.tensor([PRESERVATION_STATES.index("fresh_live")], dtype=torch.long, device=device)
        reg_id = torch.tensor([REGION_TO_ID["full_body"]], dtype=torch.long, device=device)
        for slug, fname, clade, traits in fossil_specs:
            fpath = fossils_dir / fname
            if not fpath.exists():
                continue
            raw = trimesh.load(fpath, force="mesh")
            centroid = raw.vertices.mean(axis=0)
            radius = float(np.linalg.norm(raw.vertices - centroid, axis=1).max())
            b_norm = raw.copy()
            b_norm.vertices = (raw.vertices - centroid) / radius
            b_pts, b_nrm = sample_bone_points(b_norm, 8192, mode="curvature")
            bone_in = torch.from_numpy(np.concatenate([b_pts, b_nrm], axis=-1).astype(np.float32)).unsqueeze(0).to(device)
            if arch == "hull_flow":
                skin = model.deform_hull(bone_in, subdivisions=5, steps=16)[0]
                g_min, g_max = None, None
            else:
                with torch.no_grad():
                    ctx = model.encode_context(
                        bone_in,
                        clade_ids=torch.tensor([CLADE_TO_ID[clade]], dtype=torch.long, device=device),
                        trait_ids=torch.tensor([encode_traits(traits)], dtype=torch.long, device=device),
                        body_region_ids=reg_id,
                        preservation_state_ids=pres_id,
                    )
                skin, g_min, g_max = _extract_mesh_sdf(model, ctx, b_norm, device, grid_res=128, taubin_iters=12)

            if skin is None:
                continue
            cc = check_connected_components(skin)
            sr = check_surface_roughness(skin)
            zb = check_z_banding(skin)
            bc = check_boundary_clip(skin, grid_min=g_min, grid_max=g_max)
            cb = check_cavity_bridging(b_norm, skin, b_pts=b_pts)
            results["fossils"][arch][slug] = {
                "watertight": bc["is_watertight"],
                "components": cc["num_components"],
                "laplacian": sr["laplacian_energy_mean"],
                "z_banding": zb["z_vs_xy_ratio"],
                "torso_fill": cb["torso_hull_fill_ratio"],
                "deep_cav_fn": cb["deep_cavity_fn"],
            }

    (out_dir / "track_d_benchmark.json").write_text(json.dumps(results, indent=2))
    md = [
        "# OST-067 Head-to-Head Benchmark: Track B vs Track C vs Track D",
        "",
        "## 1. Held-Out Validation Split (67/14 Clade Holdout)",
        "| Architecture | Params | Val Chamfer ↓ | Watertight % ↑ | Laplacian ↓ | Normal Var | Z/XY Banding | Torso Fill ↑ | Mid-Flesh FN ↓ | Deep-Cav FN ↓ |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for arch, v in results["val"].items():
        md.append(
            f"| {arch} | {v['params']:,} | {v['val_chamfer']} | {v['watertight_pct']}% | "
            f"{v['laplacian_energy']} | {v['normal_var_rad']} | {v['z_vs_xy_ratio']} | "
            f"{v['torso_hull_fill']} | {v['mid_flesh_fn']} | {v['deep_cavity_fn']} |"
        )
    md += [
        "",
        "## 2. Smithsonian Fossils QA Summary",
        "| Arch | Target | Watertight | Components | Laplacian | Z/XY Banding | Torso Fill | Deep-Cav FN |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for arch, fdict in results["fossils"].items():
        for slug, f in fdict.items():
            md.append(
                f"| {arch} | {slug} | {f['watertight']} | {f['components']} | {f['laplacian']} | "
                f"{f['z_banding']} | {f['torso_fill']} | {f['deep_cav_fn']} |"
            )
    md_text = "\n".join(md) + "\n"
    (out_dir / "track_d_benchmark.md").write_text(md_text)

    # PDF visual summary
    pdf_path = out_dir / "TrackD_vs_C_vs_B_Benchmark.pdf"
    with PdfPages(pdf_path) as pdf:
        fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), facecolor="#0f172a")
        arches = list(results["val"].keys())
        cds = [results["val"][a]["val_chamfer"] or 0.0 for a in arches]
        fills = [results["val"][a]["torso_hull_fill"] or 0.0 for a in arches]
        axes[0].bar(arches, cds, color=["#f59e0b", "#38bdf8", "#34d399"])
        axes[0].set_title("Val Chamfer Distance (Lower is Better)", color="#f8fafc")
        axes[0].set_facecolor("#1e293b")
        axes[0].tick_params(colors="#cbd5e1")
        axes[1].bar(arches, fills, color=["#f59e0b", "#38bdf8", "#34d399"])
        axes[1].set_title("Val Torso Hull Fill Ratio (Higher is Better)", color="#f8fafc")
        axes[1].set_facecolor("#1e293b")
        axes[1].tick_params(colors="#cbd5e1")
        fig.suptitle("OST-067 Head-to-Head Benchmark: Track B vs C vs D", color="#f8fafc", fontsize=14, fontweight="bold")
        plt.tight_layout()
        pdf.savefig(fig, facecolor="#0f172a")
        plt.close(fig)

    print(md_text)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="OST-067 Track D vs C vs B Benchmark")
    parser.add_argument("--hf-repo", default="Danybol2/osteowrap-mvp")
    parser.add_argument("--hf-dataset", default="Danybol2/osteowrap-dataset-full")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/track_d_benchmark"))
    args = parser.parse_args()

    token = os.environ.get("HF_TOKEN")
    ckpts = {
        "hull_flow": Path(hf_hub_download(args.hf_repo, "osteowrap-hull-flow-mvp.pt", token=token)),
        "hybrid_sdf": Path(hf_hub_download(args.hf_repo, "osteowrap-hybrid-sdf-mvp.pt", token=token)),
        "shell_sdf": Path(hf_hub_download(args.hf_repo, "osteowrap-shell-sdf-mvp.pt", token=token)),
    }
    ds_dir = Path(snapshot_download(args.hf_dataset, repo_type="dataset", allow_patterns=["val/*", "fossils/*"], token=token))
    run_benchmark(ckpts, ds_dir / "val", ds_dir / "fossils", args.out_dir)

    if token:
        api = HfApi(token=token)
        api.upload_folder(folder_path=str(args.out_dir), path_in_repo="eval_outputs/track_d_benchmark", repo_id=args.hf_repo)
        print(f"Uploaded eval_outputs/track_d_benchmark to hf://{args.hf_repo}")


if __name__ == "__main__":
    main()

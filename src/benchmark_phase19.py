"""OST-026: Head-to-head benchmark comparing CrossAttentionSDFTransformer, Track A (CVAEEikonalSDF), and Track B (HullToSkinFlowNet)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

from huggingface_hub import hf_hub_download, snapshot_download
import numpy as np
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes
import torch
import trimesh

from src.model.cvae_sdf import CVAEEikonalSDF
from src.model.hull_flow import HullToSkinFlowNet
from src.model.hybrid_sdf import HybridHullEikonalSDF
from src.model.losses import chamfer_distance
from src.model.transformer import CrossAttentionSDFTransformer


def _pca_align(pts: np.ndarray, extra_pts: np.ndarray | None = None):
    center = pts.mean(axis=0)
    centered = pts - center
    cov = np.cov(centered.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    eigvecs = eigvecs[:, order]
    aligned = centered @ eigvecs
    extra = (extra_pts - center) @ eigvecs if extra_pts is not None else None
    return aligned, extra


def _classify_regions(pts_pca: np.ndarray, bone_pca: np.ndarray) -> dict[str, np.ndarray]:
    pc1_span = max(float(bone_pca[:, 0].max() - bone_pca[:, 0].min()), 1e-4)
    pc1_norm = np.abs(pts_pca[:, 0]) / (0.5 * pc1_span)
    radial = np.linalg.norm(pts_pca[:, 1:], axis=1)
    bone_radial_max = max(float(np.percentile(np.linalg.norm(bone_pca[:, 1:], axis=1), 98)), 1e-4)
    r_norm = radial / bone_radial_max
    return {
        "head_or_end": (r_norm < 0.35) & (pc1_norm >= 0.50),
        "torso_ribs": (r_norm < 0.35) & (pc1_norm < 0.50),
        "upper_limbs": (r_norm >= 0.35) & (r_norm < 0.65),
        "distal_limbs": r_norm >= 0.65,
    }


def _mesh_sdf(mesh: trimesh.Trimesh, pts: np.ndarray) -> np.ndarray:
    surf_pts, _ = trimesh.sample.sample_surface(mesh, 20000)
    dists, _ = cKDTree(surf_pts).query(pts, k=1)
    inside = np.concatenate(
        [mesh.contains(pts[i : i + 2048]) for i in range(0, len(pts), 2048)],
        axis=0,
    )
    return np.where(inside, -dists, dists).astype(np.float32)


def _extract_mc_mesh(sdf_fn, grid_res: int = 44) -> trimesh.Trimesh | None:
    g = np.linspace(-1.55, 1.55, grid_res, dtype=np.float32)
    xx, yy, zz = np.meshgrid(g, g, g, indexing="ij")
    grid_pts = np.stack([xx, yy, zz], axis=-1).reshape(-1, 3)
    step_sz = (g[-1] - g[0]) / (grid_res - 1)
    preds = []
    for i in range(0, len(grid_pts), 4096):
        preds.append(sdf_fn(grid_pts[i : i + 4096]))
    sdf_grid = np.concatenate(preds, axis=0).reshape(grid_res, grid_res, grid_res)
    if not (sdf_grid.min() < 0.0 < sdf_grid.max()):
        return None
    verts, faces, _, _ = marching_cubes(sdf_grid, level=0.0)
    verts = verts * step_sz + g[0]
    return trimesh.Trimesh(vertices=verts, faces=faces, process=True)


def evaluate_model(
    arch_name: str,
    model: torch.nn.Module,
    val_files: list[Path],
    device: torch.device,
    grid_res: int = 44,
) -> dict:
    model.eval()
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    chamfers = []
    watertight_flags = []
    vol_errs = []
    com_shifts = []
    times_ms = []
    uncertainties = []

    reg_gt = {r: [] for r in ("head_or_end", "torso_ribs", "upper_limbs", "distal_limbs")}
    reg_pred = {r: [] for r in ("head_or_end", "torso_ribs", "upper_limbs", "distal_limbs")}
    cav_fn = {"near_bone": [], "mid_flesh": [], "deep_cavity": []}

    for f in val_files:
        with np.load(f) as data:
            b_pts = data["bone_points"].astype(np.float32)
            b_nrm = data["bone_normals"].astype(np.float32)
            q_pts = data["query_points"].astype(np.float32)
            q_sdf = data["query_sdf"].astype(np.float32)
            q_occ = data["query_occ"].astype(np.float32)
            clade_id = int(data["clade_id"]) if "clade_id" in data else 0
            trait_ids = data["trait_ids"].astype(np.int64) if "trait_ids" in data else np.zeros(5, dtype=np.int64)

        b_in = torch.from_numpy(np.concatenate([b_pts, b_nrm], axis=-1)).unsqueeze(0).to(device)
        c_t = torch.tensor([clade_id], dtype=torch.long, device=device)
        t_t = torch.from_numpy(trait_ids).unsqueeze(0).to(device)
        q_t = torch.from_numpy(q_pts).unsqueeze(0).to(device)

        t0 = time.perf_counter()
        with torch.no_grad():
            if arch_name == "transformer":
                pred_mesh = _extract_mc_mesh(
                    lambda pts_np: model(b_in, torch.from_numpy(pts_np).unsqueeze(0).to(device), clade_ids=c_t, trait_ids=t_t)
                    .squeeze(0)
                    .cpu()
                    .numpy(),
                    grid_res=grid_res,
                )
                pred_q_sdf = np.concatenate(
                    [
                        model(b_in, q_t[:, i : i + 4096], clade_ids=c_t, trait_ids=t_t).squeeze(0).cpu().numpy()
                        for i in range(0, q_t.shape[1], 4096)
                    ]
                )
            elif arch_name in ("cvae_sdf", "hybrid_sdf"):
                ctx = model.encode_context(b_in, clade_ids=c_t, trait_ids=t_t, sample_z=False)
                pred_mesh = _extract_mc_mesh(
                    lambda pts_np: model.decode_queries(ctx, torch.from_numpy(pts_np).unsqueeze(0).to(device))
                    .squeeze(0)
                    .cpu()
                    .numpy(),
                    grid_res=grid_res,
                )
                pred_q_sdf = np.concatenate(
                    [
                        model.decode_queries(ctx, q_t[:, i : i + 4096]).squeeze(0).cpu().numpy()
                        for i in range(0, q_t.shape[1], 4096)
                    ]
                )
                # Multi-sample uncertainty (K=5)
                samples = []
                for _ in range(5):
                    ctx_s = model.encode_context(b_in, clade_ids=c_t, trait_ids=t_t, sample_z=True)
                    samples.append(model.decode_queries(ctx_s, q_t[:, :2048]).squeeze(0).cpu().numpy())
                uncertainties.append(float(np.std(samples, axis=0).mean()))
            else:  # hull_flow
                meshes = model.deform_hull(b_in, clade_ids=c_t, trait_ids=t_t, subdivisions=4, steps=16)
                pred_mesh = meshes[0]
                pred_q_sdf = _mesh_sdf(pred_mesh, q_pts)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        times_ms.append(elapsed_ms)

        # Chamfer & Watertightness & Volume/CoM
        gt_mask = np.abs(q_sdf) < 0.045
        if pred_mesh is not None and len(pred_mesh.vertices) > 10 and gt_mask.sum() >= 50:
            pred_surf, _ = trimesh.sample.sample_surface(pred_mesh, 4096)
            cd = chamfer_distance(
                torch.from_numpy(pred_surf.astype(np.float32)).unsqueeze(0).to(device),
                torch.from_numpy(q_pts[gt_mask]).unsqueeze(0).to(device),
            )
            chamfers.append(float(cd.item()))
            watertight_flags.append(bool(pred_mesh.is_watertight))

            # Monte Carlo GT CoM from inside points
            inside_pts = q_pts[q_occ > 0.5]
            if len(inside_pts) > 20 and pred_mesh.is_watertight:
                gt_com = inside_pts.mean(axis=0)
                com_shifts.append(float(np.linalg.norm(pred_mesh.center_mass - gt_com)))
                # Estimate GT volume from uniform bounding box or convex/MC if available
                # Note: compare relative to convex/uniform sample density in [-1.2, 1.2]^3
                in_box = np.all(np.abs(q_pts) <= 1.2, axis=1)
                if in_box.sum() > 100:
                    gt_vol = float((q_occ[in_box] > 0.5).mean()) * (2.4**3)
                    if gt_vol > 1e-4:
                        vol_errs.append(abs(float(pred_mesh.volume) - gt_vol) / gt_vol)

        # Regional thickness & cavity FN
        min_bone = cKDTree(b_pts).query(q_pts, k=1)[0]
        gt_inside = q_occ > 0.5
        pred_inside = pred_q_sdf <= 0.0

        b_pca, q_pca = _pca_align(b_pts, q_pts)
        regs = _classify_regions(q_pca, b_pca)
        for rname, rmask in regs.items():
            m = rmask & gt_inside
            if m.sum() > 10:
                reg_gt[rname].append(float(min_bone[m].mean()))
                m_pred = rmask & pred_inside
                reg_pred[rname].append(float(min_bone[m_pred].mean()) if m_pred.sum() > 0 else 0.0)

        for cname, lo, hi in (("near_bone", 0.0, 0.08), ("mid_flesh", 0.08, 0.20), ("deep_cavity", 0.20, 9.9)):
            cm = gt_inside & (min_bone >= lo) & (min_bone < hi)
            if cm.sum() > 10:
                cav_fn[cname].append(float((pred_q_sdf[cm] > 0.0).mean()))

    reg_ratios = {
        r: (float(np.mean(reg_pred[r])) / max(float(np.mean(reg_gt[r])), 1e-5)) if reg_gt[r] else None
        for r in reg_gt
    }
    return {
        "arch": arch_name,
        "params": n_params,
        "val_chamfer": float(np.mean(chamfers)) if chamfers else None,
        "watertight_rate": float(np.mean(watertight_flags)) if watertight_flags else 0.0,
        "rel_volume_err": float(np.mean(vol_errs)) if vol_errs else None,
        "com_shift": float(np.mean(com_shifts)) if com_shifts else None,
        "inference_ms": float(np.mean(times_ms)) if times_ms else None,
        "latent_uncertainty_std": float(np.mean(uncertainties)) if uncertainties else None,
        "regional_thickness_ratio": reg_ratios,
        "cavity_fn_rate": {k: (float(np.mean(v)) if v else None) for k, v in cav_fn.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", default="data/dataset")
    parser.add_argument("--hf-dataset", default="Danybol2/osteowrap-dataset-full")
    parser.add_argument("--hf-repo", default="Danybol2/osteowrap-mvp")
    parser.add_argument("--out-json", default="outputs/phase19_benchmark.json")
    parser.add_argument("--out-md", default="outputs/phase19_benchmark.md")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds_dir = Path(args.dataset_dir)
    if args.hf_dataset and not ds_dir.exists():
        ds_dir = Path(snapshot_download(repo_id=args.hf_dataset, repo_type="dataset", token=os.environ.get("HF_TOKEN")))
    val_files = sorted((ds_dir / "val").glob("*.npz"))
    if not val_files:
        raise RuntimeError(f"No val .npz files in {ds_dir / 'val'}")

    configs = [
        ("transformer", CrossAttentionSDFTransformer(), "osteowrap-transformer-mvp.pt"),
        ("cvae_sdf", CVAEEikonalSDF(), "osteowrap-cvae-sdf-mvp.pt"),
        ("hull_flow", HullToSkinFlowNet(), "osteowrap-hull-flow-mvp.pt"),
        ("hybrid_sdf", HybridHullEikonalSDF(), "osteowrap-hybrid-sdf-mvp.pt"),
    ]

    results = []
    for name, model, ckpt_file in configs:
        try:
            ckpt_p = hf_hub_download(repo_id=args.hf_repo, filename=ckpt_file, token=os.environ.get("HF_TOKEN"))
            state = torch.load(ckpt_p, map_location=device)
            model.load_state_dict(state["model_state_dict"])
            model.to(device)
            res = evaluate_model(name, model, val_files, device)
            results.append(res)
            print(f"[{name}] Chamfer={res['val_chamfer']:.5f} | Watertight={res['watertight_rate']:.0%} | {res['inference_ms']:.1f}ms")
        except Exception as exc:
            print(f"[{name}] Skipped ({exc})")

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(results, indent=2))

    lines = [
        "# Phase 19: Head-to-Head Architecture Benchmark",
        "",
        "| Architecture | Params | Val Chamfer ↓ | Watertight ↑ | Rel Vol Err ↓ | CoM Shift ↓ | Distal Limbs Ratio | Mid-Flesh FN ↓ | Time (ms) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in results:
        cd = f"{r['val_chamfer']:.5f}" if r["val_chamfer"] is not None else "N/A"
        ve = f"{r['rel_volume_err']:.3f}" if r["rel_volume_err"] is not None else "N/A"
        cs = f"{r['com_shift']:.4f}" if r["com_shift"] is not None else "N/A"
        dl = f"{r['regional_thickness_ratio']['distal_limbs']:.3f}x" if r["regional_thickness_ratio"]["distal_limbs"] else "N/A"
        mf = f"{r['cavity_fn_rate']['mid_flesh']:.3f}" if r["cavity_fn_rate"]["mid_flesh"] is not None else "N/A"
        ms = f"{r['inference_ms']:.1f}" if r["inference_ms"] is not None else "N/A"
        lines.append(f"| `{r['arch']}` | {r['params']:,} | {cd} | {r['watertight_rate']:.0%} | {ve} | {cs} | {dl} | {mf} | {ms} |")

    Path(args.out_md).write_text("\n".join(lines) + "\n")
    print(f"Saved benchmark report to {args.out_json} and {args.out_md}")


if __name__ == "__main__":
    main()

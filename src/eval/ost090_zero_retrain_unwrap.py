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
"""OST-090: Zero-retrain inference test modulating both alpha(q) and thickness by (1 - p_eff)."""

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

from src.data.traits import GENUS_TRAIT_PRIORS, PRESERVATION_STATES, REGION_TO_ID, encode_traits
from src.eval.eval_png_suite import _crop_mesh, _decimate, _predict_external_exposure, _prepare_exposure_ctx, sample_bone_points
from src.eval.qa_suite import check_cavity_bridging, select_fossil_exposure_roi
from src.model.exposure_baselines import StandaloneBoneExposureNet
from src.model.hybrid_sdf import HybridHullEikonalSDF
from src.model.transformer import CLADE_TO_ID


def _reconstruct_grid(
    model: HybridHullEikonalSDF,
    ctx: dict[str, torch.Tensor],
    device: torch.device,
    center: np.ndarray,
    half_span: float,
    grid_res: int,
    exposure_model: StandaloneBoneExposureNet | None = None,
    exp_ctx: dict[str, Any] | None = None,
    use_strong_unwrap: bool = False,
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
            if use_strong_unwrap and exposure_model is not None and exp_ctx is not None:
                p_raw = _predict_external_exposure(exposure_model, exp_ctx, chunk)
                # Contrast-stretch [0.22, 0.65] -> [0, 1] so exposed structures reach ~1.0 while torso stays ~0.0
                p_eff = torch.clamp((p_raw - 0.22) / 0.43, 0.0, 1.0)
                sdf_base, aux = model.decode_queries(ctx, chunk, use_exposure_floor=False, return_aux=True)
                # Recompute with alpha and thickness both strongly modulated by (1 - p_eff)
                alpha_mod = aux["alpha"] * (1.0 - p_eff)
                base_sdf = (1.0 - alpha_mod) * aux["min_bone_dist"] + alpha_mod * aux["bridged_sdf"]
                # Recover thickness_rms = (base_sdf_orig - sdf_base / rms)
                orig_base = (1.0 - aux["alpha"]) * aux["min_bone_dist"] + aux["alpha"] * aux["bridged_sdf"]
                thick_rms = (orig_base - sdf_base / ctx["rms"].squeeze(-1)).clamp(min=0.0)
                thick_mod = thick_rms * (1.0 - 0.96 * p_eff)
                p = ((base_sdf - thick_mod) * ctx["rms"].squeeze(-1)).squeeze(0).float().cpu().numpy()
            else:
                p = model.decode_queries(ctx, chunk, use_exposure_floor=False).squeeze(0).float().cpu().numpy()
            preds.append(p)
    grid = gaussian_filter(np.concatenate(preds, axis=0).reshape(grid_res, grid_res, grid_res), sigma=0.7)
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


def _plot(ax: Any, bone_pts: np.ndarray, skin: trimesh.Trimesh | None, center: np.ndarray, span: float, title: str, bone_mesh: trimesh.Trimesh | None = None) -> None:
    if bone_mesh is not None:
        bc = _crop_mesh(_decimate(bone_mesh, 18000), center, span)
        if len(bc.faces) > 0:
            light = np.array([0.4, 0.5, 0.77], dtype=np.float32)
            light /= np.linalg.norm(light)
            sh = np.clip(0.35 + 0.65 * np.abs(bc.face_normals @ light), 0.2, 1.0)
            cols = np.stack([0.9 * sh, 0.84 * sh, 0.72 * sh, np.full(len(sh), 0.95)], axis=1)
            ax.add_collection3d(Poly3DCollection(bc.vertices[bc.faces], facecolors=cols, linewidths=0.0))
    else:
        m = np.all(np.abs(bone_pts - center[None, :]) <= span * 1.15, axis=1)
        bp = bone_pts[m]
        if len(bp) > 0:
            ax.scatter(bp[:, 0], bp[:, 1], bp[:, 2], c="#e2d4b7", s=3, alpha=0.85)
    if skin is not None and len(skin.faces) > 0:
        sc = _crop_mesh(_decimate(skin, 18000), center, span)
        if len(sc.faces) > 0:
            light = np.array([0.4, 0.5, 0.77], dtype=np.float32)
            light /= np.linalg.norm(light)
            sh = np.clip(0.35 + 0.65 * np.abs(sc.face_normals @ light), 0.2, 1.0)
            cols = np.stack([0.45 * sh, 0.72 * sh, 0.95 * sh, np.full(len(sh), 0.36)], axis=1)
            ax.add_collection3d(Poly3DCollection(sc.vertices[sc.faces], facecolors=cols, linewidths=0.0))
    ax.set_xlim(center[0] - span, center[0] + span)
    ax.set_ylim(center[1] - span, center[1] + span)
    ax.set_zlim(center[2] - span, center[2] + span)
    ax.view_init(elev=15, azim=18)
    ax.set_box_aspect([1, 1, 1])
    ax.set_axis_off()
    ax.set_title(title, color="#f8fafc", fontsize=9, pad=3)


def main() -> None:
    token = os.environ.get("HF_TOKEN")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = Path(hf_hub_download("Danybol2/osteowrap-mvp", "osteowrap-hybrid-sdf-final.pt", token=token))
    exp_ckpt = Path(hf_hub_download("Danybol2/osteowrap-mvp", "osteowrap-exposure-standalone.pt", token=token))
    ds_dir = Path(snapshot_download("Danybol2/osteowrap-dataset-full", repo_type="dataset", allow_patterns=["fossils/*", "val/000881955.npz", "val/000536247.npz", "val/000529382.npz"], token=token))

    st = torch.load(ckpt, map_location=device)
    model = HybridHullEikonalSDF(**st.get("model_kwargs", {})).to(device)
    model.load_state_dict(st["model_state_dict"])
    model.eval()
    est = torch.load(exp_ckpt, map_location=device)
    exp_model = StandaloneBoneExposureNet(**est.get("model_kwargs", {"d_model": 128})).to(device)
    exp_model.load_state_dict(est["model_state_dict"])
    exp_model.prox_sigma = 0.09
    exp_model.eval()

    pres_id = torch.tensor([PRESERVATION_STATES.index("fresh_live")], dtype=torch.long, device=device)
    reg_id = torch.tensor([REGION_TO_ID["full_body"]], dtype=torch.long, device=device)

    out_dir = Path("outputs/ost090_unwrap")
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics: dict[str, Any] = {}

    cases = [
        {"slug": "mammuthus", "type": "fossil", "file": "fossils/smithsonian_mammuthus.glb", "clade": "mammalia", "traits": {"habitat": "terrestrial", "climate": "temperate", "diet": "herbivore", "posture": "quadruped", "size_tier": "giant"}},
        {"slug": "trex", "type": "fossil", "file": "fossils/smithsonian_trex.glb", "clade": "crocodylia", "traits": GENUS_TRAIT_PRIORS["tyrannosaurus"]},
        {"slug": "000881955_duck", "type": "val", "file": "val/000881955.npz"},
        {"slug": "000536247_ostrich", "type": "val", "file": "val/000536247.npz"},
        {"slug": "000529382_alligator", "type": "val", "file": "val/000529382.npz"},
    ]

    fig = plt.figure(figsize=(12, 4.0 * len(cases)), facecolor="#0f172a")
    for row, c in enumerate(cases):
        b_mesh = None
        if c["type"] == "fossil":
            raw = trimesh.load(ds_dir / c["file"], force="mesh")
            cent = raw.vertices.mean(axis=0)
            rad = float(np.linalg.norm(raw.vertices - cent, axis=1).max())
            b_mesh = raw.copy()
            b_mesh.vertices = (raw.vertices - cent) / rad
            b_pts, b_nrm = sample_bone_points(b_mesh, 8192, mode="curvature")
            clade_id = torch.tensor([CLADE_TO_ID[c["clade"]]], dtype=torch.long, device=device)
            trait_ids = torch.tensor([encode_traits(c["traits"])], dtype=torch.long, device=device)
            r_id = reg_id
            roi_m, _ = select_fossil_exposure_roi(b_pts, slug=c["slug"])
            z_center = b_pts[roi_m].mean(axis=0)
        else:
            with np.load(ds_dir / c["file"]) as d:
                b_pts = d["bone_points"].astype(np.float32)
                b_nrm = d["bone_normals"].astype(np.float32)
                q_pts = d["query_points"].astype(np.float32)
                q_exp = d["query_is_exposed"].astype(bool)
                clade_id = torch.tensor([int(d["clade_id"]) if "clade_id" in d else 0], dtype=torch.long, device=device)
                r_id = torch.tensor([int(d["body_region_id"]) if "body_region_id" in d else REGION_TO_ID["full_body"]], dtype=torch.long, device=device)
                trait_ids = None
            exp_q = q_pts[q_exp]
            roi_m = cKDTree(exp_q).query(b_pts, k=1)[0] <= 0.025 if len(exp_q) > 0 else np.ones(len(b_pts), dtype=bool)
            z_center = b_pts[roi_m].mean(axis=0)

        b_pts_t = torch.from_numpy(b_pts.astype(np.float32)).unsqueeze(0).to(device)
        b_nrm_t = torch.from_numpy(b_nrm.astype(np.float32)).unsqueeze(0).to(device)
        bone_in = torch.cat([b_pts_t, b_nrm_t], dim=-1)
        with torch.no_grad():
            ctx = model.encode_context(bone_in, clade_ids=clade_id, trait_ids=trait_ids, body_region_ids=r_id, preservation_state_ids=pres_id, sample_z=False)
            exp_ctx = _prepare_exposure_ctx(b_pts_t, b_nrm_t, clade_id, r_id, exposure_model=exp_model)

        m_before = _reconstruct_grid(model, ctx, device, z_center, 0.32, 112, use_strong_unwrap=False)
        m_after = _reconstruct_grid(model, ctx, device, z_center, 0.32, 112, exposure_model=exp_model, exp_ctx=exp_ctx, use_strong_unwrap=True)

        def _sheath(m: trimesh.Trimesh | None) -> float:
            if m is None or len(m.faces) == 0:
                return 0.0
            sp = trimesh.sample.sample_surface(m, 16000)[0]
            return float(np.median(cKDTree(sp).query(b_pts[roi_m], k=1)[0]))

        sh_b, sh_a = _sheath(m_before), _sheath(m_after)
        vb = float(abs(m_before.volume)) if m_before else 0.0
        va = float(abs(m_after.volume)) if m_after else 0.0
        v_delta = (vb - va) / max(vb, 1e-8) * 100.0

        metrics[c["slug"]] = {
            "before_sheath_p50": round(sh_b, 4),
            "after_sheath_p50": round(sh_a, 4),
            "roi_vol_delta_pct": round(v_delta, 2),
            "after_watertight": bool(m_after.is_watertight) if m_after else False,
        }
        print(f"[{c['slug']}] sheath: {sh_b:.4f} -> {sh_a:.4f} | vol_delta={v_delta:+.2f}% | wt={metrics[c['slug']]['after_watertight']}")

        ax1 = fig.add_subplot(len(cases), 2, row * 2 + 1, projection="3d", facecolor="#0f172a")
        _plot(ax1, b_pts, m_before, z_center, 0.30, f"{c['slug']} · Before (sheath={sh_b:.3f})", bone_mesh=b_mesh)
        ax2 = fig.add_subplot(len(cases), 2, row * 2 + 2, projection="3d", facecolor="#0f172a")
        _plot(ax2, b_pts, m_after, z_center, 0.30, f"{c['slug']} · Strong (1-p_eff) (sheath={sh_a:.3f}, dV={v_delta:+.1f}%)", bone_mesh=b_mesh)

    fig.suptitle("OST-090: Zero-Retrain Strong (1 - p_eff) Modulation of alpha(q) & Thickness", color="#f8fafc", fontsize=13, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(out_dir / "ost090_zero_retrain_unwrap.png", dpi=135, facecolor="#0f172a")
    plt.close(fig)
    (out_dir / "ost090_metrics.json").write_text(json.dumps(metrics, indent=2))
    if token:
        HfApi(token=token).upload_folder(folder_path=str(out_dir), path_in_repo="eval_outputs/ost090_unwrap", repo_id="Danybol2/osteowrap-mvp")


if __name__ == "__main__":
    main()

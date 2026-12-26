# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "torch>=2.1",
#   "numpy>=1.24",
#   "scipy>=1.11",
#   "scikit-image>=0.22",
#   "trimesh>=4.0",
#   "fast-simplification>=0.1.7",
#   "pillow>=10.0",
#   "imageio>=2.34",
#   "imageio-ffmpeg>=0.5",
#   "huggingface-hub>=0.24",
#   "osteowrap @ git+https://github.com/danybol/osteowrap.git@main",
# ]
# ///
"""Phase 50 Fossil QA & Studio Hero Renders for DirectMacroSDFNet (OST-157)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download, snapshot_download
import numpy as np
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes
import torch
import trimesh

from src.data.traits import encode_traits, resolve_traits
from src.eval.eval_png_suite import (
    _predict_external_exposure,
    _prepare_exposure_ctx,
    compute_anterior_cutoff,
)
from src.eval.highres_export import TARGET_SPECS
from src.eval.qa_suite import run_qa_for_specimen
from src.eval.showcase_render import render_specimen_showcase
from src.model.direct_sdf import DirectMacroSDFNet
from src.model.exposure_baselines import StandaloneBoneExposureNet
from src.model.transformer import CLADE_TO_ID


def _prune_small_components(mesh: trimesh.Trimesh, min_frac: float = 0.02) -> trimesh.Trimesh:
    parts = mesh.split(only_watertight=False)
    if len(parts) <= 1:
        return mesh
    total = max(sum(len(p.faces) for p in parts), 1)
    kept = [p for p in parts if len(p.faces) / total >= min_frac]
    if not kept:
        kept = [max(parts, key=lambda p: len(p.faces))]
    return trimesh.util.concatenate(kept)


@torch.no_grad()
def infer_fossil_direct_sdf(
    model: DirectMacroSDFNet,
    bone_mesh: trimesh.Trimesh,
    taxon: str,
    clade: str,
    device: torch.device,
    grid_res: int = 160,
    smooth_sigma: float = 0.35,
    taubin_iters: int = 4,
    exposure_model: StandaloneBoneExposureNet | None = None,
    hard_exclude_tau: float = 0.65,
) -> tuple[trimesh.Trimesh, trimesh.Trimesh]:
    centroid = bone_mesh.vertices.mean(axis=0)
    b_centered = bone_mesh.vertices - centroid
    radius = max(float(np.linalg.norm(b_centered, axis=1).max()), 1e-6)
    b_norm = bone_mesh.copy()
    b_norm.vertices = b_centered / radius

    b_pts_np, b_fidx = trimesh.sample.sample_surface(b_norm, 4096)
    b_nrm_np = b_norm.face_normals[b_fidx]
    b_pts = torch.from_numpy(b_pts_np.astype(np.float32)).unsqueeze(0).to(device)
    b_nrm = torch.from_numpy(b_nrm_np.astype(np.float32)).unsqueeze(0).to(device)

    trait_res = resolve_traits(taxon, clade)
    trait_ids = torch.tensor([encode_traits(trait_res["traits"])], dtype=torch.long, device=device)
    clade_id = torch.tensor([CLADE_TO_ID.get(clade.lower(), 0)], dtype=torch.long, device=device)
    reg_id = torch.tensor([1], dtype=torch.long, device=device)  # full_body
    is_syn = torch.zeros(1, dtype=torch.long, device=device)

    macro_grid, feat_grid, cond = model.encode_grid(
        b_pts, clade_ids=clade_id, trait_ids=trait_ids, body_region_ids=reg_id, is_synthetic=is_syn
    )

    bound = 1.2
    coords = torch.linspace(-bound, bound, grid_res, device=device)
    gx, gy, gz = torch.meshgrid(coords, coords, coords, indexing="ij")
    grid_pts = torch.stack([gx, gy, gz], dim=-1).reshape(1, -1, 3)

    sdfs = []
    for i in range(0, grid_pts.shape[1], 32768):
        ps, _, _ = model.decode_queries(grid_pts[:, i : i + 32768, :], macro_grid, feat_grid, cond)
        sdfs.append(ps)
    vol = torch.cat(sdfs, dim=1).reshape(grid_res, grid_res, grid_res).cpu().numpy()

    # Optional OST-138 + OST-143 anterior-cranial exposure hard-unwrapping
    if exposure_model is not None and hard_exclude_tau < 1.0:
        exp_ctx = _prepare_exposure_ctx(
            b_pts, b_nrm, clade_id, reg_id, exposure_model=exposure_model, anterior_exposure_guard=True
        )
        b_all_np, _ = trimesh.sample.sample_surface(b_norm, 8192)
        b_all_t = torch.from_numpy(b_all_np.astype(np.float32)).unsqueeze(0).to(device)
        p_exp_all = _predict_external_exposure(exposure_model, exp_ctx, b_all_t).squeeze(0).cpu().numpy()
        ant_mask = compute_anterior_cutoff(b_all_np, quantile=0.35)
        p_exp_all = np.where(ant_mask, p_exp_all, 0.0)
        exp_pts = b_all_np[p_exp_all >= hard_exclude_tau]
        if len(exp_pts) > 0:
            from scipy.spatial import cKDTree
            tree = cKDTree(exp_pts)
            q_np = grid_pts.squeeze(0).cpu().numpy()
            d_exp, _ = tree.query(q_np, k=1)
            d_exp = d_exp.reshape(grid_res, grid_res, grid_res)
            vol = np.where(d_exp < 0.035, np.maximum(vol, 0.002), vol)

    if smooth_sigma > 0:
        vol = gaussian_filter(vol, sigma=smooth_sigma)

    spacing = (2.0 * bound) / (grid_res - 1)
    verts, faces, _, _ = marching_cubes(vol, level=0.0, spacing=(spacing,) * 3)
    verts = verts - bound
    skin = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
    if taubin_iters > 0:
        trimesh.smoothing.filter_taubin(skin, iterations=taubin_iters)
    skin = _prune_small_components(skin, min_frac=0.02)
    return b_norm, skin


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate DirectMacroSDFNet on 4 Smithsonian fossils.")
    parser.add_argument("--ckpt-name", default="osteowrap-direct-sdf-p50.pt")
    parser.add_argument("--exposure-ckpt-name", default="osteowrap-exposure-standalone.pt")
    parser.add_argument("--hf-repo", default="Danybol2/osteowrap-mvp")
    parser.add_argument("--hf-dataset", default="Danybol2/osteowrap-dataset-full")
    parser.add_argument("--run-tag", default="phase50_synthetic_anatomy")
    parser.add_argument("--grid-res", type=int, default=160)
    args = parser.parse_args()

    token = os.environ.get("HF_TOKEN")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = Path(hf_hub_download(args.hf_repo, args.ckpt_name, token=token))
    exp_path = Path(hf_hub_download(args.hf_repo, args.exposure_ckpt_name, token=token))
    ds_dir = Path(snapshot_download(args.hf_dataset, repo_type="dataset", allow_patterns=["fossils/*"], token=token))

    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = DirectMacroSDFNet(**state["model_kwargs"]).to(device)
    model.load_state_dict(state["model_state"])
    model.eval()

    exp_state = torch.load(exp_path, map_location=device, weights_only=False)
    exposure_model = StandaloneBoneExposureNet(**exp_state.get("model_kwargs", {"d_model": 128})).to(device)
    exposure_model.load_state_dict(exp_state["model_state_dict"])
    exposure_model.eval()

    out_dir = Path("outputs") / args.run_tag
    out_dir.mkdir(parents=True, exist_ok=True)

    qa_results = []
    for spec in TARGET_SPECS:
        slug = spec["slug"]
        mesh_p = ds_dir / "fossils" / spec["file"]
        if not mesh_p.exists():
            print(f"[skip] missing {mesh_p}")
            continue
        bone_raw = trimesh.load(mesh_p, force="mesh")
        b_norm, skin = infer_fossil_direct_sdf(
            model,
            bone_raw,
            taxon=spec["taxon"],
            clade=spec["clade"],
            device=device,
            grid_res=args.grid_res,
            exposure_model=exposure_model,
            hard_exclude_tau=0.65,
        )
        b_norm.export(out_dir / f"{slug}_bone.ply")
        skin.export(out_dir / f"{slug}_skin_{args.grid_res}.ply")

        qa = run_qa_for_specimen(bone=b_norm, skin=skin)
        rec = {
            "slug": slug,
            "taxon": spec["taxon"],
            "overall_status": qa.get("overall_status"),
            "watertight": bool(skin.is_watertight),
            "checks": qa.get("checks", {}),
        }
        qa_results.append(rec)
        print(f"[QA {slug}] status={rec['overall_status']} wt={rec['watertight']}")

        render_specimen_showcase(
            b_norm,
            skin,
            out_dir=out_dir,
            slug=slug,
            label=f"{spec['label']} (Phase 50 Direct-SDF)",
            palette=spec["palette"],
            n_frames=1,
            device=device,
        )

    (out_dir / "qa_phase50_fossils.json").write_text(json.dumps(qa_results, indent=2))
    if token:
        api = HfApi(token=token)
        api.upload_folder(
            folder_path=str(out_dir),
            path_in_repo=f"eval_outputs/{args.run_tag}",
            repo_id=args.hf_repo,
        )
        print(f"Uploaded eval_outputs/{args.run_tag} to hf://{args.hf_repo}")


if __name__ == "__main__":
    main()

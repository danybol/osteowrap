# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "torch>=2.1",
#   "numpy>=1.24",
#   "scipy>=1.11",
#   "scikit-image>=0.22",
#   "trimesh>=4.0",
#   "fast-simplification>=0.1.7",
#   "huggingface-hub>=0.24",
#   "osteowrap @ git+https://github.com/danybol/osteowrap.git@main",
# ]
# ///
"""OST-145: High-resolution (224^3 / narrow-band 256^3) watertight mesh export with OST-138/143 unwrapping."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, hf_hub_download, snapshot_download
import numpy as np
from scipy.ndimage import binary_dilation
from scipy.ndimage import zoom as ndimage_zoom
import torch
import trimesh

from src.data.traits import GENUS_TRAIT_PRIORS, PRESERVATION_STATES, REGION_TO_ID, encode_traits
from src.eval.eval_png_suite import (
    _predict_external_exposure,
    _prepare_exposure_ctx,
    sample_bone_points,
)
from src.eval.qa_suite import format_qa_markdown, run_qa_for_specimen
from src.model.checkpoint import build_bbox_padded_grid, extract_mesh_from_sdf_grid, load_model_from_checkpoint
from src.model.exposure_baselines import StandaloneBoneExposureNet
from src.model.transformer import CLADE_TO_ID
from src.visualize import export_glb, export_html_viewer


TARGET_SPECS: list[dict[str, Any]] = [
    {
        "slug": "mammuthus",
        "label": "Mammuthus (Smithsonian)",
        "file": "smithsonian_mammuthus.glb",
        "clade": "mammalia",
        "traits": {"habitat": "terrestrial", "climate": "temperate", "diet": "herbivore", "posture": "quadruped", "size_tier": "giant"},
        "palette": "mammuthus",
    },
    {
        "slug": "triceratops",
        "label": "Triceratops (Smithsonian)",
        "file": "smithsonian_triceratops.ply",
        "clade": "crocodylia",
        "traits": GENUS_TRAIT_PRIORS["triceratops"],
        "palette": "ceratopsian",
    },
    {
        "slug": "trex",
        "label": "T. rex (Smithsonian)",
        "file": "smithsonian_trex.glb",
        "clade": "crocodylia",
        "traits": GENUS_TRAIT_PRIORS["tyrannosaurus"],
        "palette": "trex",
    },
    {
        "slug": "brachyceratops",
        "label": "Brachyceratops (Smithsonian)",
        "file": "smithsonian_brachyceratops.glb",
        "clade": "crocodylia",
        "traits": GENUS_TRAIT_PRIORS["triceratops"],
        "palette": "ceratopsian",
    },
]


def evaluate_narrowband_sdf_grid(
    model: torch.nn.Module,
    ctx: dict[str, torch.Tensor],
    vertices: np.ndarray,
    device: torch.device,
    fine_res: int = 256,
    coarse_res: int = 64,
    pad: float = 0.45,
    band_thresh: float = 0.14,
    exposure_model: StandaloneBoneExposureNet | None = None,
    exp_ctx: dict[str, Any] | None = None,
    hard_exclude_tau: float | None = 0.65,
    chunk_size: int = 32768,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Coarse-to-fine narrow-band SDF grid evaluation for 256^3 Marching Cubes (~8x faster than dense)."""
    c_pts, _, _ = build_bbox_padded_grid(vertices, grid_res=coarse_res, pad=pad)
    c_preds: list[np.ndarray] = []
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
        for i in range(0, len(c_pts), chunk_size):
            chunk = torch.from_numpy(c_pts[i : i + chunk_size]).unsqueeze(0).to(device)
            ext_p = (
                _predict_external_exposure(exposure_model, exp_ctx, chunk)
                if (exposure_model is not None and exp_ctx is not None)
                else None
            )
            p = (
                model.decode_queries(
                    ctx,
                    chunk,
                    use_exposure_floor=True,
                    external_p_exposed=ext_p,
                    hard_exclude_tau=hard_exclude_tau,
                )
                .squeeze(0)
                .float()
                .cpu()
                .numpy()
            )
            c_preds.append(p)
    coarse_grid = np.concatenate(c_preds, axis=0).reshape(coarse_res, coarse_res, coarse_res)

    # Identify narrow-band coarse voxels near the zero-crossing and dilate by 1 coarse cell
    near_c = np.abs(coarse_grid) <= float(band_thresh)
    near_c = binary_dilation(near_c, iterations=1)

    zoom_factor = float(fine_res) / float(coarse_res)
    fine_grid = ndimage_zoom(coarse_grid, zoom=zoom_factor, order=1).astype(np.float32)
    fine_mask = ndimage_zoom(near_c.astype(np.float32), zoom=zoom_factor, order=0) > 0.5

    f_pts, grid_min, step = build_bbox_padded_grid(vertices, grid_res=fine_res, pad=pad)
    flat_mask = fine_mask.reshape(-1)
    active_pts = f_pts[flat_mask]

    if len(active_pts) > 0:
        f_preds: list[np.ndarray] = []
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            for i in range(0, len(active_pts), chunk_size):
                chunk = torch.from_numpy(active_pts[i : i + chunk_size]).unsqueeze(0).to(device)
                ext_p = (
                    _predict_external_exposure(exposure_model, exp_ctx, chunk)
                    if (exposure_model is not None and exp_ctx is not None)
                    else None
                )
                p = (
                    model.decode_queries(
                        ctx,
                        chunk,
                        use_exposure_floor=True,
                        external_p_exposed=ext_p,
                        hard_exclude_tau=hard_exclude_tau,
                    )
                    .squeeze(0)
                    .float()
                    .cpu()
                    .numpy()
                )
                f_preds.append(p)
        fine_flat = fine_grid.reshape(-1)
        fine_flat[flat_mask] = np.concatenate(f_preds, axis=0)
        fine_grid = fine_flat.reshape(fine_res, fine_res, fine_res)

    return fine_grid, grid_min, step


def run_highres_export(
    ckpt_path: Path,
    targets_dir: Path,
    out_dir: Path,
    exposure_ckpt_path: Path | None = None,
    fine_res: int = 256,
    coarse_res: int = 64,
    smooth_sdf_sigma: float = 0.35,
    taubin_iters: int = 4,
    hard_exclude_tau: float | None = 0.65,
    n_bone_pts: int = 4096,
) -> dict[str, Any]:
    """Export 256^3 narrow-band watertight meshes + dual-material GLBs + QA report for all 4 fossils."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _, _ = load_model_from_checkpoint(ckpt_path, device)

    exposure_model: StandaloneBoneExposureNet | None = None
    if exposure_ckpt_path is not None:
        exp_state = torch.load(exposure_ckpt_path, map_location=device)
        exposure_model = StandaloneBoneExposureNet(**exp_state.get("model_kwargs", {"d_model": 128})).to(device)
        exposure_model.load_state_dict(exp_state["model_state_dict"])
        exposure_model.eval()

    pres_id = torch.tensor([PRESERVATION_STATES.index("fresh_live")], dtype=torch.long, device=device)
    reg_id = torch.tensor([REGION_TO_ID["full_body"]], dtype=torch.long, device=device)

    out_dir.mkdir(parents=True, exist_ok=True)
    qa_report: dict[str, Any] = {}

    for spec in TARGET_SPECS:
        mesh_path = targets_dir / spec["file"]
        if not mesh_path.exists():
            continue
        raw = trimesh.load(mesh_path, force="mesh")
        centroid = raw.vertices.mean(axis=0)
        radius = float(np.linalg.norm(raw.vertices - centroid, axis=1).max())
        b_norm = raw.copy()
        b_norm.vertices = (raw.vertices - centroid) / radius

        b_pts, b_nrm = sample_bone_points(b_norm, n_bone_pts, mode="uniform")
        b_pts_t = torch.from_numpy(b_pts.astype(np.float32)).unsqueeze(0).to(device)
        b_nrm_t = torch.from_numpy(b_nrm.astype(np.float32)).unsqueeze(0).to(device)
        bone_in = torch.cat([b_pts_t, b_nrm_t], dim=-1)
        clade_id = torch.tensor([CLADE_TO_ID[spec["clade"]]], dtype=torch.long, device=device)
        trait_ids = torch.tensor([encode_traits(spec["traits"])], dtype=torch.long, device=device)

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            exp_ctx = (
                _prepare_exposure_ctx(
                    b_pts_t,
                    b_nrm_t,
                    clade_id,
                    reg_id,
                    exposure_model=exposure_model,
                    anterior_exposure_guard=(hard_exclude_tau is not None),
                )
                if exposure_model is not None
                else None
            )
            bone_p_exp = (
                _predict_external_exposure(exposure_model, exp_ctx, b_pts_t)
                if (exposure_model is not None and exp_ctx is not None)
                else None
            )
            ctx = model.encode_context(
                bone_in,
                clade_ids=clade_id,
                trait_ids=trait_ids,
                body_region_ids=reg_id,
                preservation_state_ids=pres_id,
                sample_z=False,
                bone_p_exposed=bone_p_exp,
            )
            if bone_p_exp is not None:
                p_exp = bone_p_exp.squeeze(0).float().cpu().numpy()
            else:
                _, aux_b = model.decode_queries(ctx, b_pts_t, return_aux=True)
                p_exp = torch.sigmoid(aux_b["pred_exposed_logits"]).squeeze(0).float().cpu().numpy()

        sdf_grid, grid_min, step = evaluate_narrowband_sdf_grid(
            model,
            ctx,
            b_norm.vertices,
            device=device,
            fine_res=fine_res,
            coarse_res=coarse_res,
            exposure_model=exposure_model,
            exp_ctx=exp_ctx,
            hard_exclude_tau=hard_exclude_tau,
        )
        skin = extract_mesh_from_sdf_grid(
            sdf_grid,
            grid_min=grid_min,
            step=step,
            smooth_sdf_sigma=smooth_sdf_sigma,
            taubin_iters=taubin_iters,
            prune_islands=True,
        )
        if skin is None or len(skin.faces) == 0:
            print(f"[{spec['slug']}] WARNING: empty mesh extracted")
            continue

        # Save normalized bone & skin PLY + dual-material GLB + HTML viewer
        b_norm.export(out_dir / f"{spec['slug']}_bone.ply")
        skin.export(out_dir / f"{spec['slug']}_skin_{fine_res}.ply")
        export_glb(b_norm, skin, out_dir / f"{spec['slug']}_cutaway.glb")
        export_html_viewer(
            out_dir / f"{spec['slug']}_cutaway.glb",
            out_dir / f"{spec['slug']}_viewer.html",
            title=f"OsteoWrap {fine_res}³ — {spec['label']}",
        )

        # Also export opaque solid+ivory dual-material GLB
        bone_solid = b_norm.copy()
        skin_solid = skin.copy()
        bone_solid.visual = trimesh.visual.ColorVisuals(
            mesh=bone_solid, face_colors=np.tile(np.array([235, 224, 198, 255], dtype=np.uint8), (len(bone_solid.faces), 1))
        )
        skin_col = {"mammuthus": [110, 74, 52, 255], "trex": [112, 102, 74, 255], "ceratopsian": [96, 104, 72, 255]}.get(
            spec["palette"], [105, 110, 92, 255]
        )
        skin_solid.visual = trimesh.visual.ColorVisuals(
            mesh=skin_solid, face_colors=np.tile(np.array(skin_col, dtype=np.uint8), (len(skin_solid.faces), 1))
        )
        trimesh.Scene({"skeleton": bone_solid, "soft_tissue_envelope": skin_solid}).export(
            out_dir / f"{spec['slug']}_solid.glb"
        )

        ext = b_pts.max(axis=0) - b_pts.min(axis=0)
        h_ax = 0 if ext[0] >= ext[1] else 1
        ant_mask = b_pts[:, h_ax] <= np.quantile(b_pts[:, h_ax], 0.12)
        g_max = grid_min + (fine_res - 1) * step
        qa_report[spec["slug"]] = run_qa_for_specimen(
            b_norm,
            skin,
            model=model,
            ctx=ctx,
            device=device,
            b_pts=b_pts,
            p_exposed=p_exp,
            anterior_mask=ant_mask,
            grid_min=grid_min,
            grid_max=g_max,
            slug=spec["slug"],
            exposure_thresh=hard_exclude_tau if hard_exclude_tau is not None else 0.50,
        )
        print(
            f"[{spec['slug']}] {fine_res}³ | faces={len(skin.faces)} | wt={skin.is_watertight} | "
            f"QA={qa_report[spec['slug']]['overall_status']}"
        )

    (out_dir / "ost145_highres_qa.json").write_text(json.dumps(qa_report, indent=2))
    md_text = format_qa_markdown(qa_report)
    (out_dir / "ost145_highres_qa.md").write_text(md_text)
    print("\n" + md_text)
    return qa_report


def main() -> None:
    parser = argparse.ArgumentParser(description="OST-145 High-Res Narrow-Band 256^3 Fossil Export")
    parser.add_argument("--ckpt-name", default="osteowrap-hybrid-sdf-final-p47-final.pt")
    parser.add_argument("--exposure-ckpt-name", default="osteowrap-exposure-standalone.pt")
    parser.add_argument("--hf-repo", default="Danybol2/osteowrap-mvp")
    parser.add_argument("--hf-dataset", default="Danybol2/osteowrap-dataset-full")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/phase48_highres"))
    parser.add_argument("--fine-res", type=int, default=256)
    parser.add_argument("--coarse-res", type=int, default=64)
    parser.add_argument("--smooth-sdf-sigma", type=float, default=0.35)
    parser.add_argument("--taubin-iters", type=int, default=4)
    parser.add_argument("--hard-exclude-tau", type=float, default=0.65)
    parser.add_argument("--upload-hf-tag", default="")
    args = parser.parse_args()

    token = os.environ.get("HF_TOKEN")
    ckpt_path = Path(hf_hub_download(args.hf_repo, args.ckpt_name, token=token))
    exp_path = Path(hf_hub_download(args.hf_repo, args.exposure_ckpt_name, token=token)) if args.exposure_ckpt_name else None
    ds_dir = Path(snapshot_download(args.hf_dataset, repo_type="dataset", allow_patterns=["fossils/*"], token=token))

    run_highres_export(
        ckpt_path=ckpt_path,
        targets_dir=ds_dir / "fossils",
        out_dir=args.out_dir,
        exposure_ckpt_path=exp_path,
        fine_res=args.fine_res,
        coarse_res=args.coarse_res,
        smooth_sdf_sigma=args.smooth_sdf_sigma,
        taubin_iters=args.taubin_iters,
        hard_exclude_tau=args.hard_exclude_tau,
    )

    if token and args.upload_hf_tag:
        api = HfApi(token=token)
        api.upload_folder(
            folder_path=str(args.out_dir),
            path_in_repo=f"eval_outputs/{args.upload_hf_tag}",
            repo_id=args.hf_repo,
        )
        print(f"Uploaded eval_outputs/{args.upload_hf_tag} to hf://{args.hf_repo}")


if __name__ == "__main__":
    main()

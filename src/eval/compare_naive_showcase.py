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
#   "huggingface-hub>=0.24",
#   "osteowrap @ git+https://github.com/danybol/osteowrap.git@main",
# ]
# ///
"""Side-by-side visual and quantitative comparison: OsteoWrap (-p47-final + OST-138) vs Naive Baselines."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial import cKDTree
import torch
import trimesh

from src.eval.qa_suite import (
    check_air_gap_webbing,
    check_cavity_bridging,
    check_cross_section_limb_separation,
    check_surface_roughness,
)
from src.eval.showcase_render import (
    _annotate_image,
    _decimate,
    _make_pedestal_mesh,
    align_mesh_pair_pca,
    render_studio_frame,
)
from src.model.checkpoint import build_bbox_padded_grid, extract_mesh_from_sdf_grid
from src.model.geometry import compute_bridged_sdf_rms, precompute_bridged_volume_rms


def build_const_dilate_mesh(bone: trimesh.Trimesh, radius: float = 0.035, grid_res: int = 128) -> trimesh.Trimesh:
    b_pts, _ = trimesh.sample.sample_surface(bone, 12000)
    tree = cKDTree(b_pts)
    pts, g_min, step = build_bbox_padded_grid(bone.vertices, grid_res=grid_res, pad=0.45)
    dists, _ = tree.query(pts, k=1, workers=-1)
    sdf = (dists.astype(np.float32) - float(radius)).reshape(grid_res, grid_res, grid_res)
    mesh = extract_mesh_from_sdf_grid(sdf, g_min, step, smooth_sdf_sigma=0.35, taubin_iters=4, prune_islands=True)
    return mesh if mesh is not None else trimesh.Trimesh()


def build_bridged_hull_mesh(bone: trimesh.Trimesh, offset: float = 0.02, grid_res: int = 128) -> trimesh.Trimesh:
    b_pts, _ = trimesh.sample.sample_surface(bone, 8192)
    b_t = torch.from_numpy(b_pts.astype(np.float32)).unsqueeze(0)
    pre = precompute_bridged_volume_rms(b_t, grid_res=80, close_radius=0.33, flood_fill=True)
    pts, g_min, step = build_bbox_padded_grid(bone.vertices, grid_res=grid_res, pad=0.45)
    preds = []
    for i in range(0, len(pts), 65536):
        q_t = torch.from_numpy(pts[i : i + 65536]).unsqueeze(0)
        bsdf = compute_bridged_sdf_rms(b_t, q_t, grid_res=80, close_radius=0.33, flood_fill=True, precomputed=pre)
        preds.append((bsdf.squeeze(0).squeeze(-1) - float(offset)).numpy())
    sdf = np.concatenate(preds, axis=0).reshape(grid_res, grid_res, grid_res)
    mesh = extract_mesh_from_sdf_grid(sdf, g_min, step, smooth_sdf_sigma=0.35, taubin_iters=4, prune_islands=True)
    return mesh if mesh is not None else trimesh.Trimesh()


def score_method(bone: trimesh.Trimesh, skin: trimesh.Trimesh, b_pts: np.ndarray) -> dict[str, Any]:
    r_rough = check_surface_roughness(skin)
    r_cav = check_cavity_bridging(bone, skin, b_pts=b_pts)
    r_limb = check_cross_section_limb_separation(bone, skin, b_pts=b_pts)
    r_web = check_air_gap_webbing(bone, skin, b_pts=b_pts)
    return {
        "laplacian": r_rough["laplacian_energy_mean"],
        "torso_fill": r_cav["torso_hull_fill_ratio"],
        "limb_sep": r_limb["limb_separation_ratio"],
        "air_gap_web": r_web["air_gap_webbing_rate"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare OsteoWrap -p47-final vs Naive Baselines")
    parser.add_argument("--meshes-dir", type=Path, default=Path("outputs/phase48_p47_showcase"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/phase48_naive_comparison"))
    parser.add_argument("--fine-res", type=int, default=256)
    parser.add_argument("--hf-repo", default="Danybol2/osteowrap-mvp")
    parser.add_argument("--meshes-hf-tag", default="")
    parser.add_argument("--upload-hf-tag", default="")
    args = parser.parse_args()

    token = os.environ.get("HF_TOKEN")
    if args.meshes_hf_tag:
        from huggingface_hub import snapshot_download

        dl = Path(
            snapshot_download(
                args.hf_repo,
                allow_patterns=[
                    f"eval_outputs/{args.meshes_hf_tag}/*_bone.ply",
                    f"eval_outputs/{args.meshes_hf_tag}/*_skin_{args.fine_res}.ply",
                ],
                token=token,
            )
        )
        args.meshes_dir = dl / "eval_outputs" / args.meshes_hf_tag

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    specs = [
        ("mammuthus", "Mammuthus (Smithsonian)", "mammuthus"),
        ("triceratops", "Triceratops (Smithsonian)", "ceratopsian"),
        ("trex", "T. rex (Smithsonian)", "trex"),
        ("brachyceratops", "Brachyceratops (Smithsonian)", "ceratopsian"),
    ]

    all_metrics: dict[str, Any] = {}
    summary_rows: list[Image.Image] = []

    for slug, label, palette in specs:
        b_p = args.meshes_dir / f"{slug}_bone.ply"
        s_p = args.meshes_dir / f"{slug}_skin_{args.fine_res}.ply"
        if not (b_p.exists() and s_p.exists()):
            continue

        bone = trimesh.load(b_p, force="mesh")
        skin_ours = trimesh.load(s_p, force="mesh")
        skin_const = build_const_dilate_mesh(bone, radius=0.035, grid_res=128)
        skin_bridged = build_bridged_hull_mesh(bone, offset=0.02, grid_res=128)

        b_pts, _ = trimesh.sample.sample_surface(bone, 4096)
        m_const = score_method(bone, skin_const, b_pts)
        m_bridged = score_method(bone, skin_bridged, b_pts)
        m_ours = score_method(bone, skin_ours, b_pts)
        all_metrics[slug] = {"const_dilate": m_const, "bridged_hull": m_bridged, "osteowrap_p47": m_ours}
        print(f"[{slug}] const={m_const} | bridged={m_bridged} | ours={m_ours}")

        methods = [
            ("Naive 1: Constant Dilation (r=0.035)", skin_const, m_const),
            ("Naive 2: Bridged Morphological Hull", skin_bridged, m_bridged),
            ("OsteoWrap (-p47-final + OST-138)", skin_ours, m_ours),
        ]

        pw, ph = 640, 420
        sheet = Image.new("RGB", (pw * 3, ph * 2), (10, 14, 23))
        for col, (m_title, s_mesh, met) in enumerate(methods):
            b_r, s_r = align_mesh_pair_pca(
                _decimate(bone, 24000),
                _decimate(s_mesh, 24000),
                level_standing=True,
                is_biped=(slug == "trex"),
            )
            all_v = np.vstack([b_r.vertices, s_r.vertices])
            b_min, b_max = all_v.min(axis=0), all_v.max(axis=0)
            center = 0.5 * (b_min + b_max)
            span = float(np.linalg.norm(b_max - b_min))
            dist = span * 1.45
            ped = _make_pedestal_mesh(center[:2], float(b_min[2]) - 0.01 * span, radius=span * 0.42, thickness=0.025 * span)

            fr_solid = render_studio_frame(b_r, s_r, ped, center, dist, 14.0, -42.0, h=ph, w=pw, palette=palette, mode="solid_ivory", device=device)
            fr_cut = render_studio_frame(b_r, s_r, ped, center, dist, 14.0, -42.0, h=ph, w=pw, palette=palette, mode="cutaway", device=device)

            hdr = f"{m_title} | Fill={met['torso_fill']:.2f} Limb={met['limb_sep']:.2f} Web={met['air_gap_web']:.2f}"
            sheet.paste(_annotate_image(Image.fromarray(fr_solid), hdr), (col * pw, 0))
            sheet.paste(_annotate_image(Image.fromarray(fr_cut), f"{label} — Translucent Cutaway"), (col * pw, ph))

        out_png = args.out_dir / f"comparison_{slug}.png"
        sheet.save(out_png)

        # Also keep top solid+ivory row for a compact 4-species master comparison
        row_img = sheet.crop((0, 0, pw * 3, ph))
        summary_rows.append(row_img)

    if summary_rows:
        rw, rh = summary_rows[0].size
        master = Image.new("RGB", (rw, rh * len(summary_rows)), (10, 14, 23))
        for i, rimg in enumerate(summary_rows):
            master.paste(rimg, (0, i * rh))
        master.save(args.out_dir / "comparison_all_species.png")

    (args.out_dir / "comparison_metrics.json").write_text(json.dumps(all_metrics, indent=2))
    md_lines = [
        "# OsteoWrap (`-p47-final` + `OST-138`) vs Naive Baselines",
        "",
        "| Target | Method | Torso Fill ↑ | Limb Sep ↑ | Air-Gap Web ↓ | Laplacian ↓ |",
        "| :--- | :--- | :---: | :---: | :---: | :---: |",
    ]
    for slug, _, _ in specs:
        if slug not in all_metrics:
            continue
        for mkey, mname in [("const_dilate", "`const_dilate`"), ("bridged_hull", "`bridged_hull`"), ("osteowrap_p47", "**`osteowrap_p47`**")]:
            m = all_metrics[slug][mkey]
            md_lines.append(f"| {slug} | {mname} | {m['torso_fill']:.3f} | {m['limb_sep']:.3f} | {m['air_gap_web']:.3f} | {m['laplacian']:.4f} |")
    (args.out_dir / "comparison_metrics.md").write_text("\n".join(md_lines) + "\n")
    print("\n" + "\n".join(md_lines))

    if token and args.upload_hf_tag:
        from huggingface_hub import HfApi

        api = HfApi(token=token)
        api.upload_folder(
            folder_path=str(args.out_dir),
            path_in_repo=f"eval_outputs/{args.upload_hf_tag}",
            repo_id=args.hf_repo,
        )
        print(f"Uploaded eval_outputs/{args.upload_hf_tag} to hf://{args.hf_repo}")


if __name__ == "__main__":
    main()

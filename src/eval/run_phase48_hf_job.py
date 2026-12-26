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
#   "osteowrap @ git+https://github.com/danybol/osteowrap.git@feat/unet-macro-sdf",
# ]
# ///
"""HF Jobs GPU runner for Phase 48: 256^3 narrow-band export (OST-145) + 360° studio showcase (OST-146/147)."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download, snapshot_download
import torch
import trimesh

from src.eval.highres_export import TARGET_SPECS, run_highres_export
from src.eval.showcase_render import render_specimen_showcase


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 48 HF Jobs Runner: 256^3 Export + 360° Studio Showcase")
    parser.add_argument("--ckpt-name", default="osteowrap-hybrid-sdf-final-p47-final.pt")
    parser.add_argument("--exposure-ckpt-name", default="osteowrap-exposure-standalone.pt")
    parser.add_argument("--hf-repo", default="Danybol2/osteowrap-mvp")
    parser.add_argument("--hf-dataset", default="Danybol2/osteowrap-dataset-full")
    parser.add_argument("--run-tag", default="phase48_p47_showcase")
    parser.add_argument("--fine-res", type=int, default=256)
    parser.add_argument("--coarse-res", type=int, default=64)
    parser.add_argument("--n-frames", type=int, default=72)
    parser.add_argument("--hard-exclude-tau", type=float, default=0.65)
    args = parser.parse_args()

    token = os.environ.get("HF_TOKEN")
    ckpt_path = Path(hf_hub_download(args.hf_repo, args.ckpt_name, token=token))
    exp_path = Path(hf_hub_download(args.hf_repo, args.exposure_ckpt_name, token=token)) if args.exposure_ckpt_name else None
    ds_dir = Path(snapshot_download(args.hf_dataset, repo_type="dataset", allow_patterns=["fossils/*"], token=token))

    out_dir = Path("outputs") / args.run_tag
    run_highres_export(
        ckpt_path=ckpt_path,
        targets_dir=ds_dir / "fossils",
        out_dir=out_dir,
        exposure_ckpt_path=exp_path,
        fine_res=args.fine_res,
        coarse_res=args.coarse_res,
        smooth_sdf_sigma=0.35,
        taubin_iters=4,
        hard_exclude_tau=args.hard_exclude_tau,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for spec in TARGET_SPECS:
        slug = spec["slug"]
        b_p = out_dir / f"{slug}_bone.ply"
        s_p = out_dir / f"{slug}_skin_{args.fine_res}.ply"
        if not (b_p.exists() and s_p.exists()):
            continue
        bone = trimesh.load(b_p, force="mesh")
        skin = trimesh.load(s_p, force="mesh")
        render_specimen_showcase(
            bone,
            skin,
            out_dir=out_dir,
            slug=slug,
            label=spec["label"],
            palette=spec["palette"],
            n_frames=args.n_frames,
            device=device,
        )
        print(f"[{slug}] Studio showcase complete")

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

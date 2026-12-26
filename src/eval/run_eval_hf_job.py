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
#   "transformers>=4.44",
#   "osteowrap @ git+https://github.com/danybol/osteowrap.git@feat/unet-macro-sdf",
# ]
# ///
"""HF Jobs GPU runner for OST-046, OST-047 & OST-052 PNG + automated QA evaluation suite."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download, snapshot_download

from src.eval.eval_png_suite import run_full_eval_suite


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt-name", default="osteowrap-hybrid-sdf-final.pt")
    parser.add_argument("--exposure-ckpt-name", default=None)
    parser.add_argument("--hf-repo", default="Danybol2/osteowrap-mvp")
    parser.add_argument("--hf-dataset", default="Danybol2/osteowrap-dataset-full")
    parser.add_argument("--run-tag", default="baseline")
    parser.add_argument("--grid-res", type=int, default=144)
    parser.add_argument("--n-bone-pts", type=int, default=4096)
    parser.add_argument("--prune-islands", action="store_true")
    parser.add_argument("--smooth-sdf-sigma", type=float, default=0.0)
    parser.add_argument("--taubin-iters", type=int, default=0)
    parser.add_argument("--bone-sampling", choices=["uniform", "curvature"], default="uniform")
    parser.add_argument("--smin-fallback", action="store_true")
    parser.add_argument("--smin-k", type=float, default=0.08)
    parser.add_argument("--hard-exclude-tau", type=float, default=None)
    parser.add_argument("--semantic-exposure-targets", default="")
    args = parser.parse_args()

    token = os.environ.get("HF_TOKEN")
    ckpt_path = Path(hf_hub_download(args.hf_repo, args.ckpt_name, token=token))
    exp_ckpt_path = (
        Path(hf_hub_download(args.hf_repo, args.exposure_ckpt_name, token=token))
        if args.exposure_ckpt_name
        else None
    )
    ds_dir = Path(
        snapshot_download(
            repo_id=args.hf_dataset,
            repo_type="dataset",
            allow_patterns=["fossils/*"],
            token=token,
        )
    )
    targets_dir = ds_dir / "fossils"
    out_dir = Path("outputs") / args.run_tag
    sem_targets = tuple(s.strip() for s in args.semantic_exposure_targets.split(",") if s.strip())

    run_full_eval_suite(
        ckpt_path=ckpt_path,
        targets_dir=targets_dir,
        out_dir=out_dir,
        grid_res=args.grid_res,
        n_bone_pts=args.n_bone_pts,
        prune_islands=args.prune_islands,
        smooth_sdf_sigma=args.smooth_sdf_sigma,
        taubin_iters=args.taubin_iters,
        bone_sampling=args.bone_sampling,
        exposure_ckpt_path=exp_ckpt_path,
        smin_fallback=args.smin_fallback,
        smin_k=args.smin_k,
        hard_exclude_tau=args.hard_exclude_tau,
        semantic_exposure_targets=sem_targets,
    )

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

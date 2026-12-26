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
#   "osteowrap @ git+https://github.com/danybol/osteowrap.git@main",
# ]
# ///
"""OST-138: Hard d_bone exclusion threshold sweep on Mammuthus (tau in {0.50, 0.60, 0.65, 0.70}) + CLIPSeg on T. rex."""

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
import numpy as np
import torch
import trimesh

from src.data.traits import GENUS_TRAIT_PRIORS, PRESERVATION_STATES, REGION_TO_ID, encode_traits
from src.eval.eval_png_suite import (
    _crop_mesh,
    _decimate,
    _local_mc,
    _plot_panel,
    _predict_external_exposure,
    _prepare_exposure_ctx,
    run_ost046_exposure_check,
    sample_bone_points,
)
from src.eval.qa_suite import check_endoskeleton_containment, compute_roi_exposure_metrics, select_fossil_exposure_roi
from src.model.checkpoint import load_model_from_checkpoint
from src.model.exposure_baselines import StandaloneBoneExposureNet
from src.model.semantic_exposure import MultiViewSemanticExposureTagger
from src.model.transformer import CLADE_TO_ID


def main() -> None:
    parser = argparse.ArgumentParser(description="OST-138 Hard d_bone Exclusion Threshold Sweep")
    parser.add_argument("--ckpt-name", default="osteowrap-hybrid-sdf-mvp-p44-ost131.pt")
    parser.add_argument("--exposure-ckpt-name", default="osteowrap-exposure-standalone.pt")
    parser.add_argument("--hf-repo", default="Danybol2/osteowrap-mvp")
    parser.add_argument("--hf-dataset", default="Danybol2/osteowrap-dataset-full")
    parser.add_argument("--run-tag", default="phase46_ost138_sweep")
    parser.add_argument("--taus", default="0.50,0.60,0.65,0.70")
    args = parser.parse_args()

    token = os.environ.get("HF_TOKEN")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = Path(hf_hub_download(args.hf_repo, args.ckpt_name, token=token))
    exposure_model: StandaloneBoneExposureNet | None = None
    if args.exposure_ckpt_name:
        exp_path = Path(hf_hub_download(args.hf_repo, args.exposure_ckpt_name, token=token))
        exp_state = torch.load(exp_path, map_location=device)
        exposure_model = StandaloneBoneExposureNet(**exp_state.get("model_kwargs", {"d_model": 128})).to(device)
        exposure_model.load_state_dict(exp_state["model_state_dict"])
        exposure_model.eval()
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
    out_dir.mkdir(parents=True, exist_ok=True)

    model, _, _ = load_model_from_checkpoint(ckpt_path, device)
    taus = [float(t.strip()) for t in args.taus.split(",") if t.strip()]

    mammoth_p = targets_dir / "smithsonian_mammuthus.glb"
    raw = trimesh.load(mammoth_p, force="mesh")
    centroid = raw.vertices.mean(axis=0)
    radius = float(np.linalg.norm(raw.vertices - centroid, axis=1).max())
    b_norm = raw.copy()
    b_norm.vertices = (raw.vertices - centroid) / radius
    b_pts, b_nrm = sample_bone_points(b_norm, 4096, mode="uniform")
    b_pts_t = torch.from_numpy(b_pts.astype(np.float32)).unsqueeze(0).to(device)
    b_nrm_t = torch.from_numpy(b_nrm.astype(np.float32)).unsqueeze(0).to(device)
    bone_in = torch.cat([b_pts_t, b_nrm_t], dim=-1)
    clade_id = torch.tensor([CLADE_TO_ID["mammalia"]], dtype=torch.long, device=device)
    traits = {"habitat": "terrestrial", "climate": "temperate", "diet": "herbivore", "posture": "quadruped", "size_tier": "giant"}
    trait_ids = torch.tensor([encode_traits(traits)], dtype=torch.long, device=device)
    reg_id = torch.tensor([REGION_TO_ID["full_body"]], dtype=torch.long, device=device)
    pres_id = torch.tensor([PRESERVATION_STATES.index("fresh_live")], dtype=torch.long, device=device)

    with torch.no_grad():
        exp_ctx = (
            _prepare_exposure_ctx(b_pts_t, b_nrm_t, clade_id, reg_id, exposure_model=exposure_model)
            if exposure_model is not None
            else None
        )
        if exposure_model is not None and exp_ctx is not None:
            p_exp_t = _predict_external_exposure(exposure_model, exp_ctx, b_pts_t)
        else:
            ctx_base = model.encode_context(
                bone_in, clade_ids=clade_id, trait_ids=trait_ids, body_region_ids=reg_id, preservation_state_ids=pres_id, sample_z=False
            )
            _, aux = model.decode_queries(ctx_base, b_pts_t, return_aux=True)
            p_exp_t = torch.sigmoid(aux["pred_exposed_logits"])
        p_exp = p_exp_t.squeeze(0).cpu().numpy()
        ctx_excl = model.encode_context(
            bone_in, clade_ids=clade_id, trait_ids=trait_ids, body_region_ids=reg_id, preservation_state_ids=pres_id, sample_z=False, bone_p_exposed=p_exp_t
        )

    ext = b_pts.max(axis=0) - b_pts.min(axis=0)
    h_ax = 0 if ext[0] >= ext[1] else 1
    ant_mask = b_pts[:, h_ax] <= np.quantile(b_pts[:, h_ax], 0.12)
    zoom_center = b_pts[ant_mask].mean(axis=0)
    zoom_span = 0.35
    b_crop = _crop_mesh(_decimate(b_norm, 20000), zoom_center, zoom_span)

    roi_mask, ctrl_mask = select_fossil_exposure_roi(b_pts, slug="mammuthus")
    sweep_results: dict[str, Any] = {}

    fig = plt.figure(figsize=(4 * len(taus), 5), facecolor="#0f172a")
    for idx, tau in enumerate(taus):
        m_after = _local_mc(
            model,
            ctx_excl,
            device,
            zoom_center,
            zoom_span,
            grid_res=128,
            use_exposure_floor=True,
            exposure_model=exposure_model,
            exp_ctx=exp_ctx,
            hard_exclude_tau=tau,
        )
        # Filter b_pts inside zoom box for containment/protrusion check on local mesh
        in_box = np.all(np.abs(b_pts - zoom_center[None, :]) <= zoom_span * 0.9, axis=1)
        if m_after is not None and np.any(in_box):
            ec = check_endoskeleton_containment(m_after, b_pts[in_box], p_exposed=p_exp[in_box], thresh=tau)
            roi_m = compute_roi_exposure_metrics(b_pts[in_box], m_after, p_exp[in_box], roi_mask[in_box], ctrl_mask[in_box], slug="mammuthus")
        else:
            ec = {"endo_containment_rate": 0.0, "exposed_protrusion_rate": 0.0, "n_exposed": 0, "status": "FAIL"}
            roi_m = {}
        sweep_results[f"tau_{tau:.2f}"] = {
            "tau": tau,
            "local_vol": float(abs(m_after.volume)) if m_after is not None else 0.0,
            "endoskeleton_containment": ec,
            "roi_exposure": roi_m,
        }
        ax = fig.add_subplot(1, len(taus), idx + 1, projection="3d", facecolor="#0f172a")
        title = (
            f"tau={tau:.2f} (n_exp={ec['n_exposed']})\n"
            f"endo={ec['endo_containment_rate']:.3f} | prot={ec['exposed_protrusion_rate']:.3f}"
        )
        _plot_panel(ax, b_crop, _decimate(m_after, 15000) if m_after else None, 16, 20, zoom_center, zoom_span, title)

    fig.suptitle("OST-138: Mammuthus Hard d_bone Exclusion Threshold Sweep", color="#f8fafc", fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    plt.savefig(out_dir / "ost138_tau_sweep.png", dpi=140, facecolor="#0f172a")
    plt.close(fig)

    # Pick best tau clearing endo >= 0.97 & highest exposed_protrusion_rate
    best_tau = max(
        taus,
        key=lambda t: (
            1 if sweep_results[f"tau_{t:.2f}"]["endoskeleton_containment"]["endo_containment_rate"] >= 0.97 else 0,
            sweep_results[f"tau_{t:.2f}"]["endoskeleton_containment"]["exposed_protrusion_rate"],
        ),
    )
    print(f"Best tau={best_tau:.2f}: {json.dumps(sweep_results[f'tau_{best_tau:.2f}'], indent=2)}")

    # Generate ost046_exposure_closeups.png pairing best_tau on Mammuthus with CLIPSeg on T. rex
    trex_p = targets_dir / "smithsonian_trex.glb"
    sem_tagger = MultiViewSemanticExposureTagger(device=str(device))
    ost046_res = run_ost046_exposure_check(
        model,
        device,
        trex_p,
        mammoth_p,
        out_dir,
        exposure_model=exposure_model,
        hard_exclude_tau=best_tau,
        sem_tagger=sem_tagger,
        semantic_exposure_targets=("trex",),
    )
    sweep_results["best_tau"] = best_tau
    sweep_results["ost046_best"] = ost046_res
    (out_dir / "ost138_sweep_metrics.json").write_text(json.dumps(sweep_results, indent=2))
    print(json.dumps(sweep_results, indent=2))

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

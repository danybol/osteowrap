# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "torch>=2.1",
#   "numpy>=1.24",
#   "scipy>=1.11",
#   "trimesh>=4.0",
#   "matplotlib>=3.8",
#   "pillow>=10.0",
#   "huggingface-hub>=0.24",
#   "osteowrap @ git+https://github.com/danybol/osteowrap.git@main",
# ]
# ///
"""OST-091: Diagnose 3 inverted avian val specimens (000882119, 000883695, 000883793) in Approach B."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, hf_hub_download, snapshot_download
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree
import torch

from src.data.traits import BODY_REGIONS, REGION_TO_ID
from src.eval.eval_png_suite import _predict_external_exposure, _prepare_exposure_ctx
from src.model.exposure_baselines import StandaloneBoneExposureNet

AVIAN_IDS = [
    ("000882119", "Ramphastos sulfuratus (Toucan)"),
    ("000883695", "Buteo jamaicensis (Hawk)"),
    ("000883793", "Bubo virginianus (Owl)"),
]
FEAT_NAMES = ["rad", "rad_dot", "bsdf_bone", "knn_r8_rel", "knn_r24_rel", "nrm_var", "conv", "hull_prot"]


def main() -> None:
    token = os.environ.get("HF_TOKEN")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    exp_ckpt = Path(hf_hub_download("Danybol2/osteowrap-mvp", "osteowrap-exposure-standalone.pt", token=token))
    ds_dir = Path(snapshot_download("Danybol2/osteowrap-dataset-full", repo_type="dataset", allow_patterns=[f"val/{sid}.npz" for sid, _ in AVIAN_IDS], token=token))

    est = torch.load(exp_ckpt, map_location=device)
    exp_model = StandaloneBoneExposureNet(**est.get("model_kwargs", {"d_model": 128})).to(device).eval()

    out_dir = Path("outputs/ost091_avian")
    out_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {}

    fig = plt.figure(figsize=(15, 4.5 * len(AVIAN_IDS)), facecolor="#0f172a")
    for row, (sid, label) in enumerate(AVIAN_IDS):
        with np.load(ds_dir / "val" / f"{sid}.npz") as d:
            b_pts = d["bone_points"].astype(np.float32)
            b_nrm = d["bone_normals"].astype(np.float32)
            q_pts = d["query_points"].astype(np.float32)
            q_sdf = d["query_sdf"].astype(np.float32)
            q_exp = d["query_is_exposed"].astype(bool)
            clade_id = torch.tensor([int(d["clade_id"]) if "clade_id" in d else 0], dtype=torch.long, device=device)
            reg_id_int = int(d["body_region_id"]) if "body_region_id" in d else REGION_TO_ID["full_body"]
            reg_id = torch.tensor([reg_id_int], dtype=torch.long, device=device)

        exp_q = q_pts[q_exp]
        b_gt_exp = (cKDTree(exp_q).query(b_pts, k=1)[0] <= 0.025) if len(exp_q) > 0 else np.zeros(len(b_pts), dtype=bool)

        bp_t = torch.from_numpy(b_pts).unsqueeze(0).to(device)
        bn_t = torch.from_numpy(b_nrm).unsqueeze(0).to(device)
        with torch.no_grad():
            ectx = _prepare_exposure_ctx(bp_t, bn_t, clade_id, reg_id, exposure_model=exp_model)
            feats = exp_model.compute_bone_features(bp_t, bn_t, bridged_vol=ectx["bvol"]).squeeze(0).cpu().numpy()
            p_raw = exp_model.predict_probs(
                bp_t, bn_t, bp_t, clade_ids=clade_id, region_ids=reg_id,
                bridged_vol=ectx["bvol"], bone_logits=ectx["bone_logits"], core_suppress=False,
            ).squeeze(0).cpu().numpy()
            p_gated = _predict_external_exposure(exp_model, ectx, bp_t).squeeze(0).cpu().numpy()

        feat_cmp = {}
        for fi, fname in enumerate(FEAT_NAMES):
            feat_cmp[fname] = {
                "gt_exp": round(float(feats[b_gt_exp, fi].mean()), 4),
                "gt_ctrl": round(float(feats[~b_gt_exp, fi].mean()), 4),
            }

        report[sid] = {
            "label": label,
            "body_region": BODY_REGIONS[reg_id_int] if reg_id_int < len(BODY_REGIONS) else str(reg_id_int),
            "gt_exposed_bone_frac": round(float(b_gt_exp.mean()), 4),
            "p_raw_exp_mean": round(float(p_raw[b_gt_exp].mean()), 4),
            "p_raw_ctrl_mean": round(float(p_raw[~b_gt_exp].mean()), 4),
            "p_gated_exp_mean": round(float(p_gated[b_gt_exp].mean()), 4),
            "p_gated_ctrl_mean": round(float(p_gated[~b_gt_exp].mean()), 4),
            "features": feat_cmp,
        }
        print(f"[{sid} {label}] region={report[sid]['body_region']} | gt_exp_frac={report[sid]['gt_exposed_bone_frac']} | raw={report[sid]['p_raw_exp_mean']:.3f}/{report[sid]['p_raw_ctrl_mean']:.3f} | gated={report[sid]['p_gated_exp_mean']:.3f}/{report[sid]['p_gated_ctrl_mean']:.3f}")

        cent = b_pts.mean(axis=0)
        span = 0.75
        for col, (vals, title, cmap) in enumerate([
            (b_gt_exp.astype(float), f"{sid} · GT is_exposed\n(frac={b_gt_exp.mean():.2f}, {report[sid]['body_region']})", "viridis"),
            (p_raw, f"{sid} · p_raw (no core_suppress)\n(exp={p_raw[b_gt_exp].mean():.2f} vs ctrl={p_raw[~b_gt_exp].mean():.2f})", "inferno"),
            (p_gated, f"{sid} · p_gated (core_suppress)\n(exp={p_gated[b_gt_exp].mean():.2f} vs ctrl={p_gated[~b_gt_exp].mean():.2f})", "inferno"),
        ]):
            ax = fig.add_subplot(len(AVIAN_IDS), 3, row * 3 + col + 1, projection="3d", facecolor="#0f172a")
            ax.scatter(b_pts[:, 0], b_pts[:, 1], b_pts[:, 2], c=vals, cmap=cmap, vmin=0.0, vmax=1.0, s=4)
            ax.set_xlim(cent[0] - span, cent[0] + span)
            ax.set_ylim(cent[1] - span, cent[1] + span)
            ax.set_zlim(cent[2] - span, cent[2] + span)
            ax.view_init(elev=15, azim=20)
            ax.set_box_aspect([1, 1, 1])
            ax.set_axis_off()
            ax.set_title(title, color="#f8fafc", fontsize=9)

    fig.suptitle("OST-091: Diagnosis of 3 Inverted Avian Val Specimens (GT vs p_raw vs p_gated)", color="#f8fafc", fontsize=13, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(out_dir / "ost091_avian_diagnosis.png", dpi=135, facecolor="#0f172a")
    plt.close(fig)
    (out_dir / "ost091_avian_report.json").write_text(json.dumps(report, indent=2))
    if token:
        HfApi(token=token).upload_folder(folder_path=str(out_dir), path_in_repo="eval_outputs/ost091_avian", repo_id="Danybol2/osteowrap-mvp")


if __name__ == "__main__":
    main()

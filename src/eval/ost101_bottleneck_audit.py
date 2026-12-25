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
"""OST-101: Read-only audit & visual export of end-to-end resolution & token bottlenecks."""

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
from scipy.spatial import cKDTree
import torch
import trimesh

from src.eval.eval_png_suite import sample_bone_points
from src.eval.val_diagnostic import _classify_anatomical_regions
from src.model.geometry import compute_rms_params, normalize_by_rms
from src.model.hybrid_sdf import HybridHullEikonalSDF

FOSSIL_FILES = {
    "trex": "smithsonian_trex.glb",
    "triceratops": "smithsonian_triceratops.ply",
    "mammuthus": "smithsonian_mammuthus.glb",
}
EXTANT_IDS = ["000882119", "000883695", "000529382"]


def _audit_specimen(
    name: str,
    b_pts: np.ndarray,
    q_pts: np.ndarray | None,
    q_sdf: np.ndarray | None,
    num_tokens: int,
    num_freqs: int,
    bridged_res: int = 96,
    mc_res: int = 160,
    sigma: float = 0.85,
) -> dict[str, Any]:
    b_t = torch.from_numpy(b_pts.astype(np.float32)).unsqueeze(0)
    cent, rms = compute_rms_params(b_t)
    rms_val = float(rms.item())
    b_rms = normalize_by_rms(b_t, cent, rms).squeeze(0).numpy()

    m = min(num_tokens, len(b_pts))
    idx = np.linspace(0, len(b_pts) - 1, m, dtype=int)
    tok_pts = b_pts[idx]
    tok_rms = b_rms[idx]

    # Token spacing & kNN receptive fields (k_fine=8, k_coarse=32)
    tree_tok = cKDTree(tok_rms)
    tok_nn_d, _ = tree_tok.query(tok_rms, k=2)
    tok_spacing_rms = float(np.median(tok_nn_d[:, 1]))

    tree_b = cKDTree(b_rms)
    d_fine, _ = tree_b.query(tok_rms, k=min(8, len(b_rms)))
    d_coarse, _ = tree_b.query(tok_rms, k=min(32, len(b_rms)))
    r_fine_rms = float(np.median(d_fine[:, -1]))
    r_coarse_rms = float(np.median(d_coarse[:, -1]))

    # PE minimum resolvable half-wavelength: sin(2^(L-1) * pi * x) has half-period = 1 / 2^(L-1)
    pe_half_wave_rms = 1.0 / (2.0 ** max(num_freqs - 1, 0))

    # bridged_sdf 96^3 pitch in RMS and norm space
    req_ext = float(np.abs(b_rms).max()) + 0.45
    bridged_ext = max(2.6, req_ext)
    bridged_pitch_rms = (2.0 * bridged_ext) / (bridged_res - 1)
    bridged_pitch_norm = bridged_pitch_rms * rms_val

    # MC 160^3 pitch + Gaussian FWHM in norm space
    hs = float((b_pts.max(axis=0) - b_pts.min(axis=0)).max()) * 0.5 + 0.45
    mc_pitch_norm = (2.0 * hs) / (mc_res - 1)
    fwhm_norm = 2.355 * sigma * mc_pitch_norm

    # ROI breakdown
    b_regs = _classify_anatomical_regions(b_pts, b_pts)
    t_regs = _classify_anatomical_regions(b_pts, tok_pts)
    q_regs = _classify_anatomical_regions(b_pts, q_pts) if q_pts is not None else None
    roi_stats: dict[str, Any] = {}
    for rname in b_regs:
        bp_cnt = int(np.sum(b_regs[rname]))
        tk_cnt = int(np.sum(t_regs[rname]))
        r_tok = tok_pts[t_regs[rname]]
        if len(r_tok) >= 2:
            r_sp = float(np.median(cKDTree(r_tok).query(r_tok, k=2)[0][:, 1]))
        else:
            r_sp = 0.0
        q_cnt = int(np.sum(q_regs[rname])) if q_regs is not None else 0
        q_surf_cnt = int(np.sum(q_regs[rname] & (np.abs(q_sdf) <= 0.03))) if (q_regs is not None and q_sdf is not None) else 0
        roi_stats[rname] = {
            "bone_pts": bp_cnt,
            "tokens": tk_cnt,
            "token_pct": round(100.0 * tk_cnt / max(m, 1), 1),
            "token_spacing_norm": round(r_sp, 4),
            "queries_total": q_cnt,
            "queries_near_surf": q_surf_cnt,
        }

    return {
        "name": name,
        "rms_radius": round(rms_val, 4),
        "n_bone_pts": int(len(b_pts)),
        "num_tokens": int(m),
        "num_freqs": int(num_freqs),
        "tok_spacing_rms": round(tok_spacing_rms, 4),
        "tok_spacing_norm": round(tok_spacing_rms * rms_val, 4),
        "knn_fine_r_rms": round(r_fine_rms, 4),
        "knn_coarse_r_rms": round(r_coarse_rms, 4),
        "pe_half_wave_rms": round(pe_half_wave_rms, 4),
        "pe_half_wave_norm": round(pe_half_wave_rms * rms_val, 4),
        "bridged_pitch_rms": round(bridged_pitch_rms, 4),
        "bridged_pitch_norm": round(bridged_pitch_norm, 4),
        "mc_pitch_norm": round(mc_pitch_norm, 4),
        "gauss_fwhm_norm": round(fwhm_norm, 4),
        "roi_stats": roi_stats,
        "_b_pts": b_pts,
        "_tok_pts": tok_pts,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="OST-101 End-to-End Resolution & Token Bottleneck Audit")
    ap.add_argument("--ckpt-name", default="osteowrap-hybrid-sdf-final-p36.pt")
    ap.add_argument("--hf-repo", default="Danybol2/osteowrap-mvp")
    ap.add_argument("--hf-dataset", default="Danybol2/osteowrap-dataset-full")
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/ost101_bottleneck_audit"))
    ap.add_argument("--hf-subpath", default="eval_outputs/ost101_bottleneck_audit")
    args = ap.parse_args()

    token = os.environ.get("HF_TOKEN")
    ckpt = Path(hf_hub_download(args.hf_repo, args.ckpt_name, token=token))
    st = torch.load(ckpt, map_location="cpu")
    mk = st.get("model_kwargs", {})
    num_tokens = int(mk.get("num_tokens", 512))
    num_freqs = int(mk.get("num_freqs", 3))
    bridged_res = int(mk.get("bridged_grid_res", 96))

    ds_dir = Path(snapshot_download(args.hf_dataset, repo_type="dataset", allow_patterns=["fossils/*", "val/*.npz"], token=token))
    args.out_dir.mkdir(parents=True, exist_ok=True)

    audits: list[dict[str, Any]] = []
    for slug, fname in FOSSIL_FILES.items():
        p = ds_dir / "fossils" / fname
        if not p.exists():
            continue
        raw = trimesh.load(p, force="mesh")
        cent = raw.vertices.mean(axis=0)
        rad = float(np.linalg.norm(raw.vertices - cent, axis=1).max())
        b_norm = raw.copy()
        b_norm.vertices = (raw.vertices - cent) / rad
        b_pts, _ = sample_bone_points(b_norm, 8192, mode="curvature")
        audits.append(_audit_specimen(slug, b_pts, None, None, num_tokens, num_freqs, bridged_res=bridged_res))

    for eid in EXTANT_IDS:
        p = ds_dir / "val" / f"{eid}.npz"
        if not p.exists():
            continue
        with np.load(p) as d:
            b_pts = d["bone_points"].astype(np.float32)
            q_pts = d["query_points"].astype(np.float32)
            q_sdf = d["query_sdf"].astype(np.float32)
        audits.append(_audit_specimen(eid, b_pts, q_pts, q_sdf, num_tokens, num_freqs, bridged_res=bridged_res))

    clean_json = {a["name"]: {k: v for k, v in a.items() if not k.startswith("_")} for a in audits}
    (args.out_dir / "ost101_bottleneck_report.json").write_text(json.dumps(clean_json, indent=2))

    md = [
        "# OST-101: End-to-End Resolution & Token Bottleneck Audit",
        f"Model config: `num_tokens={num_tokens}`, `num_freqs={num_freqs}`, `bridged_grid_res={bridged_res}`, `mc_res=160`, `sigma=0.85`",
        "",
        "| Specimen | RMS | Tok Spacing (norm) | PE half-wave (norm) | Bridged Pitch (norm) | MC Pitch (norm) | Gauss FWHM (norm) | Skull / Limbs / Tail Tokens |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for a in audits:
        r = a["roi_stats"]
        sk = r["skull_ant"]["tokens"]
        lb = r["distal_limbs"]["tokens"]
        tl = r["tail_post"]["tokens"]
        md.append(
            f"| `{a['name']}` | {a['rms_radius']:.3f} | {a['tok_spacing_norm']:.4f} | "
            f"{a['pe_half_wave_norm']:.4f} | {a['bridged_pitch_norm']:.4f} | "
            f"{a['mc_pitch_norm']:.4f} | {a['gauss_fwhm_norm']:.4f} | {sk} / {lb} / {tl} |"
        )
    md_txt = "\n".join(md) + "\n"
    (args.out_dir / "ost101_bottleneck_report.md").write_text(md_txt)
    print("\n" + md_txt)

    if audits:
        fig = plt.figure(figsize=(16, 4.2 * ((len(audits) + 1) // 2)), facecolor="#0f172a")
        for i, a in enumerate(audits):
            ax = fig.add_subplot((len(audits) + 1) // 2, 2, i + 1, projection="3d", facecolor="#0f172a")
            bp = a["_b_pts"]
            tp = a["_tok_pts"]
            ax.scatter(bp[::4, 0], bp[::4, 1], bp[::4, 2], c="#64748b", s=1.0, alpha=0.35, label="Bone pts")
            ax.scatter(tp[:, 0], tp[:, 1], tp[:, 2], c="#f59e0b", s=8.0, alpha=0.9, label="512 Tokens")
            c = 0.5 * (bp.min(axis=0) + bp.max(axis=0))
            sp = max(float((bp.max(axis=0) - bp.min(axis=0)).max()) * 0.44, 0.15)
            ax.set_xlim(c[0] - sp, c[0] + sp)
            ax.set_ylim(c[1] - sp, c[1] + sp)
            ax.set_zlim(c[2] - sp, c[2] + sp)
            ax.view_init(elev=15, azim=20)
            ax.set_box_aspect([1, 1, 1], zoom=1.22)
            ax.set_axis_off()
            r = a["roi_stats"]
            ax.set_title(
                f"{a['name']} · tok_sp={a['tok_spacing_norm']:.3f} PE/2={a['pe_half_wave_norm']:.3f} FWHM={a['gauss_fwhm_norm']:.3f}\n"
                f"Tokens: skull={r['skull_ant']['tokens']} rib={r['ribcage_mid']['tokens']} limbs={r['distal_limbs']['tokens']} tail={r['tail_post']['tokens']}",
                color="#f8fafc",
                fontsize=8.5,
                pad=2,
            )
        fig.suptitle("OST-101: Bone Token Allocation & Resolution Scale Audit", color="#f8fafc", fontsize=13, fontweight="bold", y=0.99)
        plt.subplots_adjust(left=0.01, right=0.99, top=0.92, bottom=0.02, wspace=0.03, hspace=0.14)
        plt.savefig(args.out_dir / "ost101_token_density_overlays.png", dpi=140, facecolor="#0f172a")
        plt.close(fig)

    if token:
        api = HfApi(token=token)
        api.upload_folder(folder_path=str(args.out_dir), path_in_repo=args.hf_subpath, repo_id=args.hf_repo)
        print(f"Uploaded {args.hf_subpath} to hf://{args.hf_repo}")


if __name__ == "__main__":
    main()

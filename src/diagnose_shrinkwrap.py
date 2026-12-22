"""Regional thickness & cavity-collapse diagnostic for OST-019 and dataset balance audit for OST-022."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.model.transformer import CLADE_TO_ID, CrossAttentionSDFTransformer

ID_TO_CLADE = {v: k for k, v in CLADE_TO_ID.items()}


def pca_align(pts: np.ndarray, extra_pts: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """Center and align points to PCA axes (PC1 = longest axis)."""
    center = pts.mean(axis=0)
    centered = pts - center
    cov = np.cov(centered.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]
    aligned = centered @ eigvecs
    extra_aligned = (extra_pts - center) @ eigvecs if extra_pts is not None else None
    return aligned, extra_aligned, eigvals


def classify_regions(pts_pca: np.ndarray, bone_pca: np.ndarray) -> dict[str, np.ndarray]:
    """Heuristic regional masks in PCA space: head_or_end, torso_ribs, upper_limbs, distal_limbs."""
    pc1_span = max(float(bone_pca[:, 0].max() - bone_pca[:, 0].min()), 1e-4)
    pc1_norm = np.abs(pts_pca[:, 0]) / (0.5 * pc1_span)
    radial = np.linalg.norm(pts_pca[:, 1:], axis=1)
    bone_radial_max = max(float(np.percentile(np.linalg.norm(bone_pca[:, 1:], axis=1), 98)), 1e-4)
    r_norm = radial / bone_radial_max

    distal_limbs = r_norm >= 0.65
    upper_limbs = (r_norm >= 0.35) & (r_norm < 0.65)
    head_or_end = (r_norm < 0.35) & (pc1_norm >= 0.50)
    torso_ribs = (r_norm < 0.35) & (pc1_norm < 0.50)
    return {
        "head_or_end": head_or_end,
        "torso_ribs": torso_ribs,
        "upper_limbs": upper_limbs,
        "distal_limbs": distal_limbs,
    }


def is_likely_full_body(bone_pts: np.ndarray, eigvals: np.ndarray) -> tuple[bool, dict[str, float]]:
    """Heuristic to distinguish splayed multi-limbed full-body skeletons from skulls/partials."""
    bone_pca, _, _ = pca_align(bone_pts)
    radial = np.linalg.norm(bone_pca[:, 1:], axis=1)
    r_p95 = float(np.percentile(radial, 95))
    r_p50 = float(np.percentile(radial, 50))
    # Full-body splayed tetrapods have limbs sticking out (high r_p95/r_p50 or high aspect ratio)
    # and significant variance in at least 2 axes, whereas skulls are compact ellipsoids.
    aspect_12 = float(np.sqrt(eigvals[0] / max(eigvals[1], 1e-8)))
    limb_spread = float(r_p95 / max(r_p50, 1e-4))
    # Also check how sparse/skeleton-like the interior is (convex hull vs point spread)
    is_full = (limb_spread > 1.85) or (aspect_12 > 2.2)
    return is_full, {"aspect_12": aspect_12, "limb_spread": limb_spread, "r_p95": r_p95}


def run_diagnostic(dataset_dir: Path, ckpt_path: Path | None, out_json: Path | None = None) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = None
    if ckpt_path and ckpt_path.exists():
        model = CrossAttentionSDFTransformer().to(device)
        state = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(state["model_state_dict"])
        model.eval()

    report: dict[str, object] = {"splits": {}}
    for split in ("train", "val"):
        split_dir = dataset_dir / split
        if not split_dir.exists():
            continue
        files = sorted(split_dir.glob("*.npz"))
        split_rows = []
        region_agg: dict[str, dict[str, list[float]]] = {
            r: {"gt_thick": [], "pred_thick": [], "under_err": [], "fn_rate": []}
            for r in ("head_or_end", "torso_ribs", "upper_limbs", "distal_limbs")
        }
        cavity_agg: dict[str, list[float]] = {"near_bone": [], "mid_flesh": [], "deep_cavity": []}

        for f in files:
            with np.load(f) as data:
                b_pts = data["bone_points"].astype(np.float32)
                b_nrm = data["bone_normals"].astype(np.float32)
                q_pts = data["query_points"].astype(np.float32)
                q_sdf = data["query_sdf"].astype(np.float32)
                q_occ = data["query_occ"].astype(np.float32)
                clade_id = int(data["clade_id"]) if "clade_id" in data else 0
                trait_ids = data["trait_ids"].astype(np.int64) if "trait_ids" in data else np.zeros(5, dtype=np.int64)

            b_pca, q_pca, eigvals = pca_align(b_pts, q_pts)
            full_body, geom_stats = is_likely_full_body(b_pts, eigvals)

            row: dict[str, object] = {
                "id": f.stem,
                "clade": ID_TO_CLADE.get(clade_id, "unknown"),
                "full_body_heuristic": full_body,
                **{k: round(v, 3) for k, v in geom_stats.items()},
                "gt_inside_frac": round(float((q_occ > 0.5).mean()), 3),
            }

            if model is not None:
                b_in = torch.from_numpy(np.concatenate([b_pts, b_nrm], axis=-1)).unsqueeze(0).to(device)
                c_t = torch.tensor([clade_id], dtype=torch.long, device=device)
                t_t = torch.from_numpy(trait_ids).unsqueeze(0).to(device)
                q_t = torch.from_numpy(q_pts).unsqueeze(0).to(device)
                with torch.no_grad():
                    preds = []
                    for i in range(0, q_t.shape[1], 4096):
                        preds.append(model(b_in, q_t[:, i : i + 4096], clade_ids=c_t, trait_ids=t_t).squeeze(0).cpu().numpy())
                    pred_sdf = np.concatenate(preds, axis=0)
                    min_bone_dist = torch.cdist(q_t, b_in[..., :3], p=2).min(dim=-1).values.squeeze(0).cpu().numpy()

                pred_thick = min_bone_dist - pred_sdf
                gt_surf_mask = np.abs(q_sdf) < 0.04
                inside_mask = q_occ > 0.5

                # False negative rate inside GT flesh (predicted outside when actually inside)
                fn_global = float((pred_sdf[inside_mask] > 0.0).mean()) if inside_mask.any() else 0.0
                row["fn_inside_global"] = round(fn_global, 3)
                row["gt_mean_thick"] = round(float(min_bone_dist[gt_surf_mask].mean()), 4) if gt_surf_mask.any() else 0.0
                row["pred_mean_thick"] = round(float(pred_thick[gt_surf_mask].mean()), 4) if gt_surf_mask.any() else 0.0

                # Cavity depth breakdown for inside-GT points
                for b_name, lo, hi in [("near_bone", 0.0, 0.08), ("mid_flesh", 0.08, 0.20), ("deep_cavity", 0.20, 9.9)]:
                    m = inside_mask & (min_bone_dist >= lo) & (min_bone_dist < hi)
                    if m.sum() >= 10:
                        fn_b = float((pred_sdf[m] > 0.0).mean())
                        cavity_agg[b_name].append(fn_b)
                        row[f"fn_{b_name}"] = round(fn_b, 3)

                # Regional breakdown on val (or full-body specimens)
                assert q_pca is not None
                regions = classify_regions(q_pca, b_pca)
                reg_summary = {}
                for r_name, r_mask in regions.items():
                    surf_r = gt_surf_mask & r_mask
                    in_r = inside_mask & r_mask
                    if surf_r.sum() >= 10:
                        gt_t = float(min_bone_dist[surf_r].mean())
                        pr_t = float(pred_thick[surf_r].mean())
                        fn_r = float((pred_sdf[in_r] > 0.0).mean()) if in_r.sum() >= 10 else float("nan")
                        reg_summary[r_name] = {
                            "gt_thick": round(gt_t, 4),
                            "pred_thick": round(pr_t, 4),
                            "ratio": round(pr_t / max(gt_t, 1e-4), 3),
                            "fn_rate": round(fn_r, 3) if not np.isnan(fn_r) else None,
                        }
                        if split == "val" or full_body:
                            region_agg[r_name]["gt_thick"].append(gt_t)
                            region_agg[r_name]["pred_thick"].append(pr_t)
                            region_agg[r_name]["under_err"].append(gt_t - pr_t)
                            if not np.isnan(fn_r):
                                region_agg[r_name]["fn_rate"].append(fn_r)
                row["regions"] = reg_summary

            split_rows.append(row)

        n_full = sum(1 for r in split_rows if r["full_body_heuristic"])
        report["splits"][split] = {
            "total": len(split_rows),
            "full_body_count": n_full,
            "head_or_partial_count": len(split_rows) - n_full,
            "full_body_pct": round(100.0 * n_full / max(1, len(split_rows)), 1),
            "cavity_fn_mean": {k: round(float(np.mean(v)), 3) for k, v in cavity_agg.items() if v},
            "region_mean": {
                r: {
                    "gt_thick": round(float(np.mean(vals["gt_thick"])), 4),
                    "pred_thick": round(float(np.mean(vals["pred_thick"])), 4),
                    "pred_over_gt": round(float(np.mean(vals["pred_thick"]) / max(np.mean(vals["gt_thick"]), 1e-4)), 3),
                    "fn_rate": round(float(np.mean(vals["fn_rate"])), 3) if vals["fn_rate"] else None,
                }
                for r, vals in region_agg.items()
                if vals["gt_thick"]
            },
            "specimens": split_rows,
        }

    if out_json:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", default="data/dataset_full")
    parser.add_argument("--ckpt", default="outputs/checkpoints/osteowrap-transformer-mvp.pt")
    parser.add_argument("--out-json", default="outputs/shrinkwrap_diagnostic.json")
    args = parser.parse_args()

    report = run_diagnostic(Path(args.dataset_dir), Path(args.ckpt), Path(args.out_json))
    for split, sdata in report["splits"].items():
        print(f"\n=== {split.upper()} (n={sdata['total']}, full_body={sdata['full_body_count']} [{sdata['full_body_pct']}%]) ===")
        print("Cavity FN rate (pred > 0 inside GT flesh):", sdata["cavity_fn_mean"])
        print("Regional thickness (GT vs Pred):")
        for r, rv in sdata["region_mean"].items():
            print(f"  {r:14s}: gt={rv['gt_thick']:.4f} | pred={rv['pred_thick']:.4f} | ratio={rv['pred_over_gt']:.3f} | fn={rv['fn_rate']}")
        if split == "val":
            print("Val specimens:")
            for sp in sdata["specimens"]:
                print(
                    f"  {sp['id']} ({sp['clade']:10s}) full={str(sp['full_body_heuristic']):5s} "
                    f"gt_t={sp.get('gt_mean_thick')} pred_t={sp.get('pred_mean_thick')} "
                    f"fn_global={sp.get('fn_inside_global')} fn_mid={sp.get('fn_mid_flesh')} fn_deep={sp.get('fn_deep_cavity')}"
                )


if __name__ == "__main__":
    main()

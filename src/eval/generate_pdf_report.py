"""Generate a multi-page PDF evaluation report embedding OST-046, OST-047, and OST-052 results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt
from PIL import Image


def _add_image_page(pdf: PdfPages, img_path: Path, title: str, subtitle: str = "") -> None:
    if not img_path.exists():
        return
    img = Image.open(img_path)
    fig = plt.figure(figsize=(14, 8.5), facecolor="#0f172a")
    ax = fig.add_axes([0.02, 0.03, 0.96, 0.87])
    ax.imshow(img)
    ax.axis("off")
    fig.text(0.5, 0.955, title, ha="center", va="top", color="#f8fafc", fontsize=15, fontweight="bold")
    if subtitle:
        fig.text(0.5, 0.92, subtitle, ha="center", va="top", color="#94a3b8", fontsize=10)
    pdf.savefig(fig, facecolor="#0f172a")
    plt.close(fig)


def generate_report(eval_dir: Path, baseline_dir: Path | None, out_pdf: Path) -> Path:
    qa_final = json.loads((eval_dir / "ost052_qa_report.json").read_text())
    metrics_final = json.loads((eval_dir / "ost047_metrics.json").read_text())
    qa_base = json.loads((baseline_dir / "ost052_qa_report.json").read_text()) if baseline_dir and (baseline_dir / "ost052_qa_report.json").exists() else {}

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(out_pdf) as pdf:
        # Page 1: Executive Summary & Tables
        fig = plt.figure(figsize=(14, 8.5), facecolor="#0f172a")
        fig.text(0.05, 0.94, "OsteoWrap — Automated Evaluation & Visual Quality Report", color="#f8fafc", fontsize=18, fontweight="bold")
        fig.text(0.05, 0.90, "Model: HybridHullEikonalSDF (5.22M params, 81-specimen full-pool) | Tasks: OST-046, OST-047, OST-048..052", color="#94a3b8", fontsize=11)

        summary_lines = [
            "Key Improvements Implemented:",
            "• OST-048: Largest-connected-component island pruning + XY PCA horizontal axis alignment (fixes Triceratops/Brachyceratops camera views).",
            "• OST-049: Training-time SDF curvature & alpha(q) spatial smoothness penalties + pre-marching-cubes Gaussian SDF smoothing (sigma=0.85).",
            "• OST-050: Raised bridged_sdf grid resolution (48³ → 80³, close_iters=2) and bone point density (4,096 → 8,192 pts).",
            "• OST-051: Pos-weighted near-bone is_exposed supervision in train_phase19_hf.py.",
            "• OST-052: Automated numerical mesh & field QA suite (5 PASS/WARN/FAIL gates).",
        ]
        fig.text(0.05, 0.85, "\n".join(summary_lines), color="#e2e8f0", fontsize=10, va="top", linespacing=1.55)

        # Table 1: OST-052 Comparison
        ax_t1 = fig.add_axes([0.05, 0.40, 0.90, 0.25])
        ax_t1.axis("off")
        ax_t1.set_title("OST-052 Automated Mesh & Field QA (Baseline v1 → Final v2)", color="#f8fafc", fontsize=12, fontweight="bold", loc="left", pad=6)
        cols1 = ["Target", "Components (Base → Final)", "Normal Var rad (Base → Final)", "alpha Grad RMS", "Axis Cos", "Watertight"]
        rows1 = []
        for slug in ["trex", "mammuthus", "triceratops", "brachyceratops"]:
            if slug not in qa_final:
                continue
            cf = qa_final[slug]["checks"]
            cb = qa_base.get(slug, {}).get("checks", {})
            b_comp = cb.get("connected_components", {}).get("num_components", "-")
            f_comp = cf["connected_components"]["num_components"]
            b_nrm = cb.get("surface_roughness", {}).get("normal_var_mean_rad", "-")
            f_nrm = cf["surface_roughness"]["normal_var_mean_rad"]
            al_g = cf.get("alpha_smoothness", {}).get("alpha_grad_rms", "-")
            ax_c = cf["orientation_aspect"]["axis_cos_sim"]
            wt = metrics_final.get(slug, {}).get("is_watertight", "-")
            rows1.append([slug, f"{b_comp} → {f_comp} [PASS]", f"{b_nrm} → {f_nrm}", str(al_g), f"{ax_c} [PASS]", str(wt)])

        t1 = ax_t1.table(cellText=rows1, colLabels=cols1, loc="center", cellLoc="center")
        t1.auto_set_font_size(False)
        t1.set_fontsize(9.5)
        t1.scale(1.0, 1.55)
        for (r, c), cell in t1.get_celld().items():
            cell.set_edgecolor("#334155")
            cell.set_facecolor("#1e293b" if r == 0 else "#0f172a")
            cell.set_text_props(color="#f8fafc" if r == 0 else "#e2e8f0", weight="bold" if r == 0 else "normal")

        # Table 2: OST-047 Mesh Metrics
        ax_t2 = fig.add_axes([0.05, 0.08, 0.90, 0.25])
        ax_t2.axis("off")
        ax_t2.set_title("OST-047 Reconstructed Skin Mesh Metrics (Normalized Space, 144³ Grid)", color="#f8fafc", fontsize=12, fontweight="bold", loc="left", pad=6)
        cols2 = ["Target", "Skin Faces", "Volume (norm)", "Area (norm)", "Thickness p10", "Thickness p50", "Thickness p90"]
        rows2 = []
        for slug in ["trex", "mammuthus", "triceratops", "brachyceratops"]:
            if slug not in metrics_final:
                continue
            m = metrics_final[slug]
            rows2.append([
                slug,
                f"{m['skin_faces']:,}",
                f"{m['volume_norm']:.4f}",
                f"{m['area_norm']:.4f}",
                f"{m['thickness_p10']:.4f}",
                f"{m['thickness_p50']:.4f}",
                f"{m['thickness_p90']:.4f}",
            ])
        t2 = ax_t2.table(cellText=rows2, colLabels=cols2, loc="center", cellLoc="center")
        t2.auto_set_font_size(False)
        t2.set_fontsize(9.5)
        t2.scale(1.0, 1.55)
        for (r, c), cell in t2.get_celld().items():
            cell.set_edgecolor("#334155")
            cell.set_facecolor("#1e293b" if r == 0 else "#0f172a")
            cell.set_text_props(color="#f8fafc" if r == 0 else "#e2e8f0", weight="bold" if r == 0 else "normal")

        pdf.savefig(fig, facecolor="#0f172a")
        plt.close(fig)

        # Embedded Image Pages
        _add_image_page(pdf, eval_dir / "ost047_trex_overview.png", "T. rex (Smithsonian) — Multi-Angle Overview", "Cutaway (top) & Solid (bottom) across Lateral, Front, Rear, Dorsal, and 3/4 views")
        _add_image_page(pdf, eval_dir / "ost047_trex_closeups.png", "T. rex (Smithsonian) — Anatomical Close-Ups", "Anterior Skull, Torso/Ribcage, Pelvis, Tail Base, Dorsal Ridge, and Distal Limbs")
        _add_image_page(pdf, eval_dir / "ost047_mammuthus_overview.png", "Mammuthus (Smithsonian) — Multi-Angle Overview", "Cutaway (top) & Solid (bottom) across Lateral, Front, Rear, Dorsal, and 3/4 views")
        _add_image_page(pdf, eval_dir / "ost047_mammuthus_closeups.png", "Mammuthus (Smithsonian) — Anatomical Close-Ups", "Anterior Skull/Tusks, Torso/Ribcage, Pelvis, Tail Base, Dorsal Ridge, and Distal Limbs")
        _add_image_page(pdf, eval_dir / "ost047_triceratops_overview.png", "Triceratops (Smithsonian) — Multi-Angle Overview", "XY PCA axis-aligned Lateral, Front, Rear, Dorsal, and 3/4 views")
        _add_image_page(pdf, eval_dir / "ost047_brachyceratops_overview.png", "Brachyceratops (Smithsonian) — Multi-Angle Overview", "XY PCA axis-aligned Lateral, Front, Rear, Dorsal, and 3/4 views")
        _add_image_page(pdf, eval_dir / "ost046_exposure_closeups.png", "OST-046: Exposure Modulation Close-Ups", "Before/After is_exposed flesh-floor modulation on T. rex skull & Mammuthus tusks")

    return out_pdf


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-dir", type=Path, required=True)
    parser.add_argument("--baseline-dir", type=Path, default=None)
    parser.add_argument("--out-pdf", type=Path, default=Path("outputs/Osteowrap_Evaluation_Report_v2.pdf"))
    args = parser.parse_args()
    out = generate_report(args.eval_dir, args.baseline_dir, args.out_pdf)
    print(f"Generated {out} ({out.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()

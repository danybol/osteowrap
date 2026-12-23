"""OST-043: Peer-reviewed volumetric & Minimum Convex Hull (MCH) benchmark (Bates et al. 2009 & Sellers et al. 2012)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import trimesh


# Published reference mass/CoM benchmarks (Bates et al. 2009 PLoS ONE; Sellers et al. 2012)
PUBLISHED_BENCHMARKS: dict[str, dict[str, Any]] = {
    "trex_mor555": {
        "source": "Bates et al. (2009) PLoS ONE — T. rex MOR 555 / BHI 3033",
        "best_estimate_mass_kg": 7655.0,
        "mass_range_kg": [6072.0, 10200.0],
        "mch_sellers2012_ratio": 0.79,
        "segment_mass_fractions": {
            "head_neck": 0.16,
            "torso": 0.45,
            "tail": 0.14,
            "hindlimbs": 0.23,
            "forelimbs": 0.02,
        },
    },
    "acrocanthosaurus": {
        "source": "Bates et al. (2009) — Acrocanthosaurus atokensis",
        "best_estimate_mass_kg": 6177.0,
        "mass_range_kg": [5020.0, 7610.0],
        "mch_sellers2012_ratio": 0.79,
    },
    "struthiomimus": {
        "source": "Bates et al. (2009) — Struthiomimus sedens",
        "best_estimate_mass_kg": 423.0,
        "mass_range_kg": [328.0, 540.0],
        "mch_sellers2012_ratio": 0.79,
    },
    "edmontosaurus": {
        "source": "Bates et al. (2009) — Edmontosaurus annectens",
        "best_estimate_mass_kg": 3992.0,
        "mass_range_kg": [3100.0, 5100.0],
        "mch_sellers2012_ratio": 0.79,
    },
    "ostrich": {
        "source": "Bates et al. (2009) — Struthio camelus",
        "best_estimate_mass_kg": 65.5,
        "mass_range_kg": [55.0, 80.0],
        "mch_sellers2012_ratio": 0.79,
    },
}


def compute_segment_volumetrics(
    bone_mesh: trimesh.Trimesh,
    skin_mesh: trimesh.Trimesh,
    density_kg_m3: float = 1000.0,
    torso_air_sac_discount: float = 0.85,
    physical_length_m: float | None = None,
) -> dict[str, Any]:
    """Slice predicted skin mesh along PCA primary axis into anatomical segments and compute mass/CoM/MCH ratio."""
    b_scale = max(float(bone_mesh.extents.max()), 1e-6)
    scale_factor = (physical_length_m / b_scale) if physical_length_m else 1.0

    s_scaled = skin_mesh.copy()
    b_scaled = bone_mesh.copy()
    s_scaled.vertices = skin_mesh.vertices * scale_factor
    b_scaled.vertices = bone_mesh.vertices * scale_factor

    # PCA primary axis (anterior-posterior)
    centered = b_scaled.vertices - b_scaled.vertices.mean(axis=0)
    eigvals, eigvecs = np.linalg.eigh(np.cov(centered.T))
    pc1 = eigvecs[:, int(np.argmax(eigvals))]

    proj = (s_scaled.vertices - b_scaled.vertices.mean(axis=0)) @ pc1
    p_min, p_max = float(proj.min()), float(proj.max())
    span = max(p_max - p_min, 1e-5)

    # Monte Carlo interior sampling for robust segment volume/CoM even on complex geometry
    lo_b, hi_b = s_scaled.bounds
    rng = np.random.default_rng(42)
    pts = rng.uniform(lo_b, hi_b, size=(40000, 3))
    inside = np.concatenate([s_scaled.contains(pts[i : i + 4096]) for i in range(0, len(pts), 4096)])
    box_vol = float(np.prod(hi_b - lo_b))
    total_vol = float(s_scaled.volume) if s_scaled.is_watertight else float(inside.mean()) * box_vol
    mch_vol = float(b_scaled.convex_hull.volume)

    in_pts = pts[inside]
    in_proj = (in_pts - b_scaled.vertices.mean(axis=0)) @ pc1 if len(in_pts) > 0 else np.array([])
    rel_pos = (in_proj - p_min) / span if len(in_proj) > 0 else np.array([])

    seg_defs = {
        "anterior_head_neck": (0.00, 0.30, torso_air_sac_discount),
        "mid_torso_limbs": (0.30, 0.68, torso_air_sac_discount),
        "posterior_tail": (0.68, 1.00, 1.0),
    }
    segments: dict[str, dict[str, Any]] = {}
    total_mass = 0.0
    com_accum = np.zeros(3, dtype=np.float64)

    for sname, (a, b, sac_mult) in seg_defs.items():
        if len(rel_pos) == 0:
            segments[sname] = {"volume_m3": 0.0, "mass_kg": 0.0, "com": [0.0, 0.0, 0.0]}
            continue
        m = (rel_pos >= a) & (rel_pos <= b)
        frac = float(m.sum()) / max(float(len(rel_pos)), 1.0)
        seg_vol = total_vol * frac
        seg_mass = seg_vol * density_kg_m3 * sac_mult
        seg_com = in_pts[m].mean(axis=0) if m.any() else np.zeros(3)
        segments[sname] = {
            "volume_m3": round(seg_vol, 4),
            "mass_kg": round(seg_mass, 2),
            "com": [round(float(x), 4) for x in seg_com],
        }
        total_mass += seg_mass
        com_accum += seg_mass * seg_com

    overall_com = (com_accum / max(total_mass, 1e-6)).tolist()
    return {
        "total_volume_m3": round(total_vol, 4),
        "mch_volume_m3": round(mch_vol, 4),
        "osteowrap_to_mch_ratio": round(total_vol / max(mch_vol, 1e-6), 4),
        "total_mass_kg": round(total_mass, 2),
        "com_m": [round(float(x), 4) for x in overall_com],
        "segments": segments,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="OST-043: Bates (2009) & Sellers (2012) MCH volumetric benchmark")
    parser.add_argument("--bone", required=True)
    parser.add_argument("--skin", required=True)
    parser.add_argument("--species-key", default="trex_mor555", choices=list(PUBLISHED_BENCHMARKS.keys()))
    parser.add_argument("--physical-length-m", type=float, default=12.0)
    parser.add_argument("--out-json", default="outputs/manual_comparison/bates_mch_benchmark.json")
    parser.add_argument("--out-md", default="outputs/manual_comparison/bates_mch_benchmark.md")
    args = parser.parse_args()

    bone = trimesh.load(args.bone, force="mesh")
    skin = trimesh.load(args.skin, force="mesh")
    vol_stats = compute_segment_volumetrics(bone, skin, physical_length_m=args.physical_length_m)
    ref = PUBLISHED_BENCHMARKS[args.species_key]

    report = {
        "species_key": args.species_key,
        "reference": ref,
        "osteowrap": vol_stats,
        "mass_ratio_vs_bates": round(vol_stats["total_mass_kg"] / ref["best_estimate_mass_kg"], 3),
        "within_bates_range": ref["mass_range_kg"][0] <= vol_stats["total_mass_kg"] <= ref["mass_range_kg"][1],
    }

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(report, indent=2))

    md_lines = [
        f"# Phase 25 Volumetric & MCH Benchmark (`{args.species_key}`)",
        "",
        f"- **Reference:** {ref['source']}",
        f"- **Published Mass Range:** {ref['mass_range_kg'][0]:,.0f}–{ref['mass_range_kg'][1]:,.0f} kg (best: {ref['best_estimate_mass_kg']:,.1f} kg)",
        f"- **OsteoWrap Predicted Mass:** {vol_stats['total_mass_kg']:,.1f} kg (ratio `{report['mass_ratio_vs_bates']}x`, in_range=`{report['within_bates_range']}`)",
        f"- **OsteoWrap Volume / Bone MCH Ratio:** `{vol_stats['osteowrap_to_mch_ratio']}x` (Sellers 2012 MCH calibration target `~0.79–1.25x`)",
        "",
        "| Segment | Volume (m³) | Mass (kg) | CoM (m) |",
        "| :--- | ---: | ---: | :--- |",
    ]
    for sname, sdata in vol_stats["segments"].items():
        md_lines.append(f"| `{sname}` | {sdata['volume_m3']:.4f} | {sdata['mass_kg']:,.1f} | {sdata['com']} |")

    Path(args.out_md).write_text("\n".join(md_lines) + "\n")
    print(f"Saved OST-043 benchmark to {args.out_json} and {args.out_md}")


if __name__ == "__main__":
    main()

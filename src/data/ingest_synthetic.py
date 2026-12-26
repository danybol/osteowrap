"""Synthetic large-quadruped anatomical ingestion, watertight QC, and augmentation (OST-154, OST-155)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import binary_fill_holes, gaussian_filter
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes
import trimesh

from src.data.build_dataset import normalize_pair, sample_specimen_npz
from src.data.traits import encode_traits
from src.model.transformer import CLADE_TO_ID

# Curated Objaverse 1.0 paired/same-species quadruped anatomical models (OST-154)
SYNTHETIC_CATALOG: list[dict[str, Any]] = [
    {
        "id": "syn_feline_westerly",
        "species": "Panthera / Felis (Large Felid)",
        "common_name": "Feline Ecorche",
        "clade": "mammalia",
        "skel_uid": "a5d0bb8f55dc4f49b103cd20d65e0b17",
        "skin_uid": "4c08824eb4914ff4b6e71b4dc2ba080e",
        "skel_nodes": None,
        "skin_nodes": None,
        "license": "CC-BY-4.0",
        "author": "westerly (Objaverse)",
        "alignment_mode": "native",
        "anatomical_notes": "Native paired feline skeleton + full-body ecorche by same author in identical coordinate frame.",
        "traits": {"habitat": "terrestrial", "climate": "temperate", "diet": "carnivore", "posture": "quadruped", "size_tier": "large"},
    },
    {
        "id": "syn_fox_npbehunin",
        "species": "Vulpes vulpes",
        "common_name": "Red Fox Anatomy",
        "clade": "mammalia",
        "skel_uid": "bc5e3b0399784323a161005c74109578",
        "skin_uid": "bc5e3b0399784323a161005c74109578",
        "skel_nodes": ["defaultMaterial_2"],
        "skin_nodes": ["defaultMaterial_4"],
        "license": "CC-BY-4.0",
        "author": "npbehunin (Objaverse)",
        "alignment_mode": "centroid_native",
        "anatomical_notes": "Multi-layer fox anatomy GLB (skin, muscle, skeleton stacked along Z in identical pose); centroid-aligned.",
        "traits": {"habitat": "terrestrial", "climate": "temperate", "diet": "carnivore", "posture": "quadruped", "size_tier": "medium"},
    },
    {
        "id": "syn_horse_diegoluga",
        "species": "Equus caballus",
        "common_name": "Horse",
        "clade": "mammalia",
        "skel_uid": "eaca504567604e879b8ab2cf2763025e",
        "skin_uid": "2287485aa2e54f87854b0472444c5930",
        "skel_nodes": None,
        "skin_nodes": None,
        "license": "CC-BY-4.0",
        "author": "diegoluga / halimi13744 (Objaverse)",
        "alignment_mode": "pca_icp_wrap",
        "anatomical_notes": "Standing horse skeleton paired with standing horse body mesh via PCA + ICP + envelope wrap.",
        "traits": {"habitat": "terrestrial", "climate": "temperate", "diet": "herbivore", "posture": "quadruped", "size_tier": "large"},
    },
    {
        "id": "syn_deer_thost",
        "species": "Rangifer / Cervus",
        "common_name": "Deer / Reindeer",
        "clade": "mammalia",
        "skel_uid": "1c84a21515024c7f854aaac513a0b42b",
        "skin_uid": "560d07073fc14b2c8930392737c82d39",
        "skel_nodes": None,
        "skin_nodes": None,
        "license": "CC-BY-NC-4.0",
        "author": "Thost / Objaverse",
        "alignment_mode": "pca_icp_wrap",
        "anatomical_notes": "Standing deer skeleton paired with standing reindeer body mesh.",
        "traits": {"habitat": "terrestrial", "climate": "temperate", "diet": "herbivore", "posture": "quadruped", "size_tier": "large"},
    },
    {
        "id": "syn_dog_grecov",
        "species": "Canis lupus familiaris",
        "common_name": "Domestic Dog",
        "clade": "mammalia",
        "skel_uid": "84020a503651456e93efecdded3183e8",
        "skin_uid": "85229c525ded401ca3a1456e1f238758",
        "skel_nodes": None,
        "skin_nodes": None,
        "license": "CC-BY-4.0",
        "author": "Henrique.Grecov / Objaverse",
        "alignment_mode": "pca_icp_wrap",
        "anatomical_notes": "Standing dog skeleton paired with standing dog body mesh.",
        "traits": {"habitat": "terrestrial", "climate": "temperate", "diet": "carnivore", "posture": "quadruped", "size_tier": "medium"},
    },
]


def _load_mesh_subset(glb_path: str | Path, node_names: list[str] | None = None) -> trimesh.Trimesh:
    """Load a GLB and optionally extract specific scene nodes into a single Trimesh."""
    if node_names is None:
        return trimesh.load(str(glb_path), force="mesh")
    scene = trimesh.load(str(glb_path), force="scene")
    meshes = []
    for n in node_names:
        if n in scene.graph.nodes_geometry:
            tf, gn = scene.graph[n]
            g = scene.geometry[gn].copy()
            g.apply_transform(tf)
            meshes.append(g)
        elif n in scene.geometry:
            meshes.append(scene.geometry[n].copy())
    if not meshes:
        raise ValueError(f"Nodes {node_names} not found in {glb_path}; available={list(scene.graph.nodes_geometry)}")
    return trimesh.util.concatenate(meshes)


def ensure_watertight_skin(skin_mesh: trimesh.Trimesh, grid_res: int = 96, pad: float = 0.08) -> trimesh.Trimesh:
    """Guarantee a closed, outward-oriented watertight skin mesh via voxelization + marching cubes."""
    m = skin_mesh.copy()
    if m.is_watertight and abs(float(m.volume)) > 1e-7:
        if m.volume < 0:
            m.invert()
        return m

    bmin = m.bounds[0] - pad * m.extents.max()
    bmax = m.bounds[1] + pad * m.extents.max()
    span = np.maximum(bmax - bmin, 1e-4)
    pitch = float(span.max()) / (grid_res - 4)

    pts, _ = trimesh.sample.sample_surface(m, min(120000, max(30000, len(m.faces) * 2)))
    ijk = np.floor((pts - bmin) / pitch).astype(int)
    shape = tuple(np.ceil(span / pitch).astype(int) + 3)
    occ = np.zeros(shape, dtype=bool)
    ijk = np.clip(ijk + 1, 0, np.array(shape) - 1)
    occ[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = True

    from scipy.ndimage import binary_dilation
    occ_sealed = binary_dilation(occ, iterations=1)
    filled = binary_fill_holes(occ_sealed)
    vol = gaussian_filter(filled.astype(np.float32), sigma=0.8)
    if vol.max() <= 0.5:
        raise ValueError("Failed to voxelize skin mesh into a closed volume.")
    verts, faces, _, _ = marching_cubes(vol, level=0.45, spacing=(pitch, pitch, pitch))
    verts = verts + bmin - pitch
    out = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
    if out.volume < 0:
        out.invert()
    return out


def align_skeleton_to_skin(
    bone_mesh: trimesh.Trimesh,
    skin_mesh: trimesh.Trimesh,
    mode: str = "native",
) -> tuple[trimesh.Trimesh, trimesh.Trimesh]:
    """Align skeleton and skin meshes into a shared anatomical frame with bone inside skin."""
    b = bone_mesh.copy()
    s = skin_mesh.copy()

    if mode == "native":
        return b, s
    if mode == "centroid_native":
        s.vertices = s.vertices - s.centroid + b.centroid
        return b, s

    def _pca_frame(mesh: trimesh.Trimesh):
        c = mesh.vertices.mean(axis=0)
        v = mesh.vertices - c
        cov = np.cov(v.T)
        w, u = np.linalg.eigh(cov)
        idx = np.argsort(w)[::-1]
        u = u[:, idx]
        if np.linalg.det(u) < 0:
            u[:, -1] *= -1
        return v @ u

    vb = _pca_frame(b)
    vs = _pca_frame(s)

    best_score = 1e9
    best_vb = vb
    best_vs = vs
    rng = np.random.default_rng(42)
    b_idx = rng.choice(len(vb), size=min(1500, len(vb)), replace=False)
    s_idx = rng.choice(len(vs), size=min(1500, len(vs)), replace=False)

    for s0 in (1.0, -1.0):
        for s1 in (1.0, -1.0):
            s2 = s0 * s1
            vb_f = vb * np.array([s0, s1, s2])
            scale = (np.ptp(vb_f, axis=0) * 1.12) / np.maximum(np.ptp(vs, axis=0), 1e-6)
            vs_s = vs * scale
            d_b2s, _ = cKDTree(vs_s).query(vb_f[b_idx])
            d_s2b, _ = cKDTree(vb_f).query(vs_s[s_idx])
            score = float(d_b2s.mean() + d_s2b.mean())
            if score < best_score:
                best_score = score
                best_vb = vb_f
                best_vs = vs_s

    b.vertices = best_vb
    s.vertices = best_vs
    return b, s


def enforce_bone_containment(
    bone_mesh: trimesh.Trimesh,
    skin_mesh: trimesh.Trimesh,
    margin: float = 0.018,
    grid_res: int = 112,
) -> trimesh.Trimesh:
    """Guarantee bone-in-skin containment by unioning a minimal periosteum margin around any exposed bone."""
    s = ensure_watertight_skin(skin_mesh, grid_res=grid_res)
    b_pts, _ = trimesh.sample.sample_surface(bone_mesh, 6000)
    inside = np.concatenate([s.contains(b_pts[i : i + 1024]) for i in range(0, len(b_pts), 1024)], axis=0)
    if float(inside.mean()) >= 0.99:
        return s

    # Voxelize both skin interior and minimal bone periosteum on a shared grid
    all_pts = np.vstack([s.vertices, bone_mesh.vertices])
    max_ext = float(np.ptp(all_pts, axis=0).max())
    pad = 0.08 * max_ext
    bmin = all_pts.min(axis=0) - pad
    bmax = all_pts.max(axis=0) + pad
    span = np.maximum(bmax - bmin, 1e-4)
    pitch = float(span.max()) / (grid_res - 4)
    shape = tuple(np.ceil(span / pitch).astype(int) + 3)

    # Skin volume
    s_surf, _ = trimesh.sample.sample_surface(s, 80000)
    s_ijk = np.clip(np.floor((s_surf - bmin) / pitch).astype(int) + 1, 0, np.array(shape) - 1)
    occ_s = np.zeros(shape, dtype=bool)
    occ_s[s_ijk[:, 0], s_ijk[:, 1], s_ijk[:, 2]] = True
    from scipy.ndimage import binary_dilation, distance_transform_edt
    occ_s = binary_fill_holes(binary_dilation(occ_s, iterations=1))

    # Minimal periosteum around bone
    b_surf, _ = trimesh.sample.sample_surface(bone_mesh, 60000)
    b_ijk = np.clip(np.floor((b_surf - bmin) / pitch).astype(int) + 1, 0, np.array(shape) - 1)
    occ_b = np.zeros(shape, dtype=bool)
    occ_b[b_ijk[:, 0], b_ijk[:, 1], b_ijk[:, 2]] = True
    b_dist_vox = distance_transform_edt(~occ_b) * pitch
    occ_periosteum = b_dist_vox <= (margin * max_ext)

    combined = binary_fill_holes(occ_s | occ_periosteum)
    vol = gaussian_filter(combined.astype(np.float32), sigma=0.75)
    verts, faces, _, _ = marching_cubes(vol, level=0.45, spacing=(pitch, pitch, pitch))
    verts = verts + bmin - pitch
    out = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
    if out.volume < 0:
        out.invert()
    return out


def augment_synthetic_pair(
    bone_mesh: trimesh.Trimesh,
    skin_mesh: trimesh.Trimesh,
    rng: np.random.Generator,
    body_condition: float = 0.0,
    pose_bend: float = 0.0,
) -> tuple[trimesh.Trimesh, trimesh.Trimesh]:
    """Apply body-condition torso morphing (lean-to-heavy) and smooth pose perturbation (OST-155).

    `body_condition` in [-0.15, +0.35] inflates/deflates the torso/viscera region of the skin mesh.
    `pose_bend` applies a smooth shared spatial bend to both bone and skin so containment holds.
    """
    b = bone_mesh.copy()
    s = skin_mesh.copy()

    # 1. Shared smooth pose bend along primary axis (axis 0)
    if abs(pose_bend) > 1e-5:
        x_b = b.vertices[:, 0]
        x_s = s.vertices[:, 0]
        span = max(float(np.ptp(x_b)), 1e-4)
        # Parabolic arch/droop along spine + slight yaw
        yaw = pose_bend * 0.6
        b.vertices[:, 2] = b.vertices[:, 2] + pose_bend * ((x_b / span) ** 2) * span
        s.vertices[:, 2] = s.vertices[:, 2] + pose_bend * ((x_s / span) ** 2) * span
        b.vertices[:, 1] = b.vertices[:, 1] + yaw * np.sin(np.pi * x_b / span) * span * 0.25
        s.vertices[:, 1] = s.vertices[:, 1] + yaw * np.sin(np.pi * x_s / span) * span * 0.25

    # 2. Body-condition morphing on skin torso (radial expansion around bone torso centroid)
    if abs(body_condition) > 1e-5:
        v = s.vertices
        # Torso region: central 55% along primary axis (x)
        x_min, x_max = float(b.vertices[:, 0].min()), float(b.vertices[:, 0].max())
        x_mid = 0.5 * (x_min + x_max)
        x_half = max(0.28 * (x_max - x_min), 1e-4)
        torso_w = np.exp(-0.5 * ((v[:, 0] - x_mid) / x_half) ** 2)
        # Radial outward vector in YZ plane (cross-section) from torso centerline
        yz_center = b.vertices[:, 1:3].mean(axis=0)
        radial = v[:, 1:3] - yz_center[None, :]
        r_norm = np.linalg.norm(radial, axis=1, keepdims=True)
        r_dir = np.where(r_norm > 1e-5, radial / np.maximum(r_norm, 1e-5), 0.0)
        # Ventral bias (belly hangs down/outward more than spine)
        ventral_w = np.where(v[:, 2] < yz_center[1], 1.25, 0.75)
        scale_ref = float(b.extents[1:3].mean()) * 0.25
        s.vertices[:, 1:3] = v[:, 1:3] + r_dir * (body_condition * scale_ref * torso_w * ventral_w)[:, None]

    return b, s


def render_qc_overlay(
    bone_mesh: trimesh.Trimesh,
    skin_mesh: trimesh.Trimesh,
    out_path: Path,
    title: str,
) -> None:
    """Render 3-view (XY, XZ, YZ) bone-inside-skin QC overlay PNG."""
    b_pts, _ = trimesh.sample.sample_surface(bone_mesh, 4000)
    s_pts, _ = trimesh.sample.sample_surface(skin_mesh, 5000)

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.5), dpi=130)
    views = [("Top (XY)", 0, 1), ("Side (XZ)", 0, 2), ("Front (YZ)", 1, 2)]
    for ax, (vname, i, j) in zip(axes, views):
        ax.scatter(s_pts[:, i], s_pts[:, j], s=2.5, alpha=0.22, color="#1f77b4", label="skin")
        ax.scatter(b_pts[:, i], b_pts[:, j], s=2.5, alpha=0.65, color="#d62728", label="bone")
        ax.set_title(vname, fontsize=10)
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(True, alpha=0.2)
    axes[0].legend(loc="upper right", markerscale=3, fontsize=8)
    fig.suptitle(title, fontsize=11, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def ingest_synthetic_dataset(
    out_dir: Path,
    index_path: Path,
    qc_dir: Path,
    variants_per_species: int = 8,
    base_only: bool = False,
    seed: int = 50,
) -> dict[str, Any]:
    """Download, align, watertight-QC, and convert curated synthetic quadrupeds to .npz."""
    import objaverse

    all_uids = sorted({u for item in SYNTHETIC_CATALOG for u in (item["skel_uid"], item["skin_uid"])})
    paths = objaverse.load_objects(all_uids, download_processes=4)

    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    qc_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, Any]] = []
    n_npz = 0

    for item in SYNTHETIC_CATALOG:
        sid = item["id"]
        b_raw = _load_mesh_subset(paths[item["skel_uid"]], item["skel_nodes"])
        s_raw = _load_mesh_subset(paths[item["skin_uid"]], item["skin_nodes"])

        b_aligned, s_aligned = align_skeleton_to_skin(b_raw, s_raw, mode=item["alignment_mode"])
        s_wt = ensure_watertight_skin(s_aligned, grid_res=96)
        s_wt = enforce_bone_containment(b_aligned, s_wt, margin=0.02)

        b_norm, s_norm, _, _ = normalize_pair(b_aligned, s_wt)
        b_check, _ = trimesh.sample.sample_surface(b_norm, 2000)
        inside = np.concatenate([s_norm.contains(b_check[i : i + 1024]) for i in range(0, len(b_check), 1024)], axis=0)
        bone_in_skin = float(inside.mean())

        render_qc_overlay(
            b_norm,
            s_norm,
            qc_dir / f"{sid}_qc.png",
            f"{sid} ({item['common_name']}) | bone_in_skin={bone_in_skin:.3f} | wt={s_norm.is_watertight}",
        )

        clade_id = CLADE_TO_ID.get(item["clade"], 5)
        trait_ids = np.array(encode_traits(item["traits"]), dtype=np.int64)

        n_var = 1 if base_only else variants_per_species
        # Variant 0 is unaugmented canonical; variants 1..k apply body-condition & pose jitter
        for v_idx in range(n_var):
            if v_idx == 0:
                b_v, s_v = b_norm, s_norm
                bc, pb = 0.0, 0.0
            else:
                bc = float(rng.uniform(-0.10, 0.35))
                pb = float(rng.uniform(-0.08, 0.08))
                b_v, s_v = augment_synthetic_pair(b_norm, s_norm, rng, body_condition=bc, pose_bend=pb)
                b_v, s_v, _, _ = normalize_pair(b_v, s_v)

            npz_dict = sample_specimen_npz(
                b_v,
                s_v,
                n_bone=4096,
                n_query=16384,
                rng=rng,
                body_region="full_body",
                scan_scale_prior=1.0,
                preservation_state="fresh_live",
            )
            npz_dict["clade_id"] = np.array(clade_id, dtype=np.int64)
            npz_dict["trait_ids"] = trait_ids
            npz_dict["is_synthetic"] = np.array(True, dtype=bool)
            npz_dict["body_condition_delta"] = np.array(bc, dtype=np.float32)

            stem = f"{sid}_v{v_idx:02d}"
            np.savez_compressed(out_dir / f"{stem}.npz", **npz_dict)
            n_npz += 1

        rec = dict(item)
        rec.update(
            {
                "bone_in_skin_frac": round(bone_in_skin, 4),
                "skin_watertight": bool(s_norm.is_watertight),
                "bone_faces": int(len(b_norm.faces)),
                "skin_faces": int(len(s_norm.faces)),
                "variants_generated": n_var,
                "qc_png": str(qc_dir / f"{sid}_qc.png"),
            }
        )
        records.append(rec)
        print(f"[synthetic] {sid}: bone_in_skin={bone_in_skin:.3f}, wt={s_norm.is_watertight}, variants={n_var}")

    index_obj = {
        "version": "phase50_v1",
        "count_species": len(records),
        "count_npz": n_npz,
        "species": records,
    }
    index_path.parent.mkdir(parents=True, exist_ok=True)
    index_path.write_text(json.dumps(index_obj, indent=2))
    return index_obj


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest & augment synthetic quadruped anatomical models.")
    parser.add_argument("--out-dir", type=Path, default=Path("data/synthetic_npz"))
    parser.add_argument("--index-path", type=Path, default=Path("data/synthetic_index.json"))
    parser.add_argument("--qc-dir", type=Path, default=Path("qc/synthetic_phase50"))
    parser.add_argument("--variants-per-species", type=int, default=8)
    parser.add_argument("--base-only", action="store_true")
    parser.add_argument("--seed", type=int, default=50)
    args = parser.parse_args()
    ingest_synthetic_dataset(
        out_dir=args.out_dir,
        index_path=args.index_path,
        qc_dir=args.qc_dir,
        variants_per_species=args.variants_per_species,
        base_only=args.base_only,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()

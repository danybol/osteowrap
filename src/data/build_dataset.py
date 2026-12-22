"""Normalize paired bone.ply + skin.ply meshes and build .npz SDF/occupancy datasets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
import yaml


def normalize_pair(
    bone_mesh: trimesh.Trimesh,
    skin_mesh: trimesh.Trimesh,
    radius_percentile: float = 100.0,
) -> tuple[trimesh.Trimesh, trimesh.Trimesh, np.ndarray, float]:
    """Normalize both meshes identically using the bone mesh's centroid and percentile radius."""
    centroid = bone_mesh.vertices.mean(axis=0)
    b_centered = bone_mesh.vertices - centroid
    dists = np.linalg.norm(b_centered, axis=1)
    radius = float(dists.max()) if radius_percentile >= 100.0 else float(np.percentile(dists, radius_percentile))
    if radius < 1e-6:
        raise ValueError("Degenerate bone mesh with zero radius.")

    b_norm = bone_mesh.copy()
    s_norm = skin_mesh.copy()
    b_norm.vertices = b_centered / radius
    s_norm.vertices = (skin_mesh.vertices - centroid) / radius
    return b_norm, s_norm, centroid.astype(np.float32), radius


def sample_specimen_npz(
    bone_mesh: trimesh.Trimesh,
    skin_mesh: trimesh.Trimesh,
    n_bone: int = 4096,
    n_query: int = 16384,
    rng: np.random.Generator | None = None,
) -> dict[str, np.ndarray]:
    rng = rng or np.random.default_rng(42)

    b_pts, b_face_idx = trimesh.sample.sample_surface(bone_mesh, n_bone)
    b_norms = bone_mesh.face_normals[b_face_idx]

    n_skin = int(n_query * 0.40)
    n_uni = int(n_query * 0.20)
    n_bone_q = int(n_query * 0.20)
    n_cavity = n_query - n_skin - n_uni - n_bone_q

    s_surf, _ = trimesh.sample.sample_surface(skin_mesh, n_skin)
    q_skin = s_surf + rng.normal(0.0, 0.05, size=s_surf.shape)

    q_uni = rng.uniform(-1.2, 1.2, size=(n_uni, 3))

    b_surf_q, _ = trimesh.sample.sample_surface(bone_mesh, n_bone_q)
    q_bone = b_surf_q + rng.normal(0.0, 0.04, size=b_surf_q.shape)

    # Interior-cavity / inter-limb midpoint sampling across ribcage, pelvis, and limbs
    idx_a = rng.integers(0, len(b_pts), size=n_cavity)
    idx_b = rng.integers(0, len(b_pts), size=n_cavity)
    t = rng.uniform(0.15, 0.85, size=(n_cavity, 1))
    q_cavity = t * b_pts[idx_a] + (1.0 - t) * b_pts[idx_b] + rng.normal(0.0, 0.03, size=(n_cavity, 3))

    query_pts = np.concatenate([q_skin, q_uni, q_bone, q_cavity], axis=0).astype(np.float32)
    rng.shuffle(query_pts)

    # Fast, memory-safe SDF: cKDTree distance + contains() sign on the same mesh
    from scipy.spatial import cKDTree

    sdf_mesh = skin_mesh
    if len(skin_mesh.faces) > 4000:
        import fast_simplification
        ratio = 1.0 - (4000.0 / len(skin_mesh.faces))
        sv, sf = fast_simplification.simplify(
            skin_mesh.vertices,
            skin_mesh.faces,
            target_reduction=float(np.clip(ratio, 0.05, 0.98)),
        )
        cand_mesh = trimesh.Trimesh(vertices=sv, faces=sf, process=True)
        if cand_mesh.is_watertight:
            sdf_mesh = cand_mesh

    surf_pts, _ = trimesh.sample.sample_surface(sdf_mesh, 40000)
    tree = cKDTree(surf_pts)
    dists, _ = tree.query(query_pts, k=1)

    inside = np.concatenate(
        [sdf_mesh.contains(query_pts[i : i + 2048]) for i in range(0, len(query_pts), 2048)],
        axis=0,
    )
    # Spec: negative = inside flesh, positive = outside
    query_sdf = np.where(inside, -dists, dists).astype(np.float32)
    query_occ = inside.astype(np.float32)

    return {
        "bone_points": b_pts.astype(np.float32),
        "bone_normals": b_norms.astype(np.float32),
        "query_points": query_pts,
        "query_sdf": query_sdf,
        "query_occ": query_occ,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/mvp.yaml")
    parser.add_argument("--taxonomic-holdout", action="store_true", help="Hold out all Aves & Crocodylia strictly for val")
    parser.add_argument("--radius-percentile", type=float, default=95.0, help="Percentile of bone vertex radii for normalization (90-95 mitigates splayed-limb/tail scale compression)")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    dcfg = cfg["data"]
    meshes_dir = Path(dcfg["meshes_dir"])
    raw_dir = Path(dcfg["raw_dir"])
    dataset_dir = Path(dcfg["dataset_dir"])
    rng = np.random.default_rng(dcfg["seed"])

    specimens = sorted(
        [d for d in meshes_dir.iterdir() if d.is_dir() and (d / "bone.ply").exists() and (d / "skin.ply").exists()]
    )
    if not specimens:
        raise RuntimeError(f"No paired bone.ply/skin.ply found in {meshes_dir}")

    val_indices: set[int] = set()
    if args.taxonomic_holdout:
        for idx, spec_dir in enumerate(specimens):
            meta_p = raw_dir / spec_dir.name / "metadata.json"
            clade = json.loads(meta_p.read_text()).get("clade", "") if meta_p.exists() else ""
            if clade in {"Aves", "Crocodylia"}:
                val_indices.add(idx)

    if not val_indices:
        perm = rng.permutation(len(specimens))
        n_val = max(1, int(round(len(specimens) * dcfg["val_fraction"])))
        val_indices = set(perm[:n_val].tolist())

    (dataset_dir / "train").mkdir(parents=True, exist_ok=True)
    (dataset_dir / "val").mkdir(parents=True, exist_ok=True)

    manifest: dict[str, list[str]] = {"train": [], "val": []}
    for idx, spec_dir in enumerate(specimens):
        split = "val" if idx in val_indices else "train"
        out_npz = dataset_dir / split / f"{spec_dir.name}.npz"
        if out_npz.exists():
            manifest[split].append(spec_dir.name)
            print(f"[{split}] {spec_dir.name} (cached)")
            continue
        bone_mesh = trimesh.load(spec_dir / "bone.ply", force="mesh")
        skin_mesh = trimesh.load(spec_dir / "skin.ply", force="mesh")
        b_norm, s_norm, _, _ = normalize_pair(bone_mesh, skin_mesh, radius_percentile=args.radius_percentile)
        arrays = sample_specimen_npz(
            b_norm,
            s_norm,
            n_bone=dcfg["bone_points"],
            n_query=dcfg["query_points"],
            rng=rng,
        )
        np.savez_compressed(out_npz, **arrays)
        manifest[split].append(spec_dir.name)
        print(f"[{split}] {spec_dir.name} -> {out_npz}")

    for split in ("train", "val"):
        keep = {f"{x}.npz" for x in manifest[split]}
        for p in (dataset_dir / split).glob("*.npz"):
            if p.name not in keep:
                p.unlink()

    (dataset_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Dataset built: {len(manifest['train'])} train, {len(manifest['val'])} val")


if __name__ == "__main__":
    main()

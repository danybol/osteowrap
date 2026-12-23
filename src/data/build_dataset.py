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
) -> tuple[trimesh.Trimesh, trimesh.Trimesh, np.ndarray, float]:
    """Normalize both meshes identically using the bone mesh's centroid and max radius."""
    centroid = bone_mesh.vertices.mean(axis=0)
    b_centered = bone_mesh.vertices - centroid
    radius = float(np.linalg.norm(b_centered, axis=1).max())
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

    n_skin = n_query // 2
    n_uni = int(n_query * 0.3)
    n_bone_q = n_query - n_skin - n_uni

    s_surf, _ = trimesh.sample.sample_surface(skin_mesh, n_skin)
    q_skin = s_surf + rng.normal(0.0, 0.05, size=s_surf.shape)

    q_uni = rng.uniform(-1.2, 1.2, size=(n_uni, 3))

    b_surf_q, _ = trimesh.sample.sample_surface(bone_mesh, n_bone_q)
    q_bone = b_surf_q + rng.normal(0.0, 0.04, size=b_surf_q.shape)

    query_pts = np.concatenate([q_skin, q_uni, q_bone], axis=0).astype(np.float32)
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

    # OST-031: Dehydration diagnostic tag (fluid-preserved museum scans ~0.025-0.035)
    gt_inside = inside
    if gt_inside.any():
        bone_tree = cKDTree(b_pts)
        bone_dists, _ = bone_tree.query(query_pts[gt_inside], k=1)
        gt_mean_thick = float(bone_dists.mean())
    else:
        gt_mean_thick = 0.0
    is_dehydrated = bool(0.0 < gt_mean_thick <= 0.038)

    return {
        "bone_points": b_pts.astype(np.float32),
        "bone_normals": b_norms.astype(np.float32),
        "query_points": query_pts,
        "query_sdf": query_sdf,
        "query_occ": query_occ,
        "gt_mean_thick": np.array(gt_mean_thick, dtype=np.float32),
        "is_dehydrated": np.array(is_dehydrated, dtype=bool),
    }


DEFAULT_SPECIES_HOLDOUT = {
    "crocodylus niloticus",
    "cepphus columba",
    "anas platyrhynchos",
    "bubo virginianus",
}


def _read_specimen_meta(raw_dir: Path, spec_name: str) -> dict[str, Any]:
    meta_p = raw_dir / spec_name / "metadata.json"
    if not meta_p.exists():
        return {}
    try:
        return json.loads(meta_p.read_text())
    except Exception:
        return {}


def resolve_split_indices(
    specimens: list[Path],
    raw_dir: Path,
    split_mode: str,
    val_fraction: float,
    rng: np.random.Generator,
    val_species: set[str] | None = None,
) -> tuple[set[int], dict[str, float]]:
    """Resolve train/val split indices and per-specimen training weights (OST-044)."""
    holdout_species = {s.strip().lower() for s in (val_species or DEFAULT_SPECIES_HOLDOUT)}
    val_indices: set[int] = set()

    if split_mode == "clade_holdout":
        for idx, spec_dir in enumerate(specimens):
            clade = str(_read_specimen_meta(raw_dir, spec_dir.name).get("clade", "")).strip()
            if clade in {"Aves", "Crocodylia"}:
                val_indices.add(idx)
    elif split_mode == "species_holdout":
        for idx, spec_dir in enumerate(specimens):
            taxon = str(_read_specimen_meta(raw_dir, spec_dir.name).get("taxon", "")).strip().lower()
            if taxon and any(sp in taxon for sp in holdout_species):
                val_indices.add(idx)
        # Verify no species leakage between train and val
        val_taxa = {
            str(_read_specimen_meta(raw_dir, specimens[i].name).get("taxon", "")).strip().lower()
            for i in val_indices
        } - {""}
        for idx, spec_dir in enumerate(specimens):
            if idx not in val_indices:
                taxon = str(_read_specimen_meta(raw_dir, spec_dir.name).get("taxon", "")).strip().lower()
                if taxon and taxon in val_taxa:
                    val_indices.add(idx)

    if not val_indices:
        perm = rng.permutation(len(specimens))
        n_val = max(1, int(round(len(specimens) * val_fraction)))
        val_indices = set(perm[:n_val].tolist())

    # Compute inverse-sqrt species weights on train split to down-weight over-represented species
    from collections import Counter

    train_taxa: dict[int, str] = {}
    counts: Counter[str] = Counter()
    for idx, spec_dir in enumerate(specimens):
        if idx in val_indices:
            continue
        taxon = str(_read_specimen_meta(raw_dir, spec_dir.name).get("taxon", "")).strip().lower() or spec_dir.name
        train_taxa[idx] = taxon
        counts[taxon] += 1

    raw_weights = {
        specimens[idx].name: 1.0 / float(np.sqrt(max(1, counts[taxon])))
        for idx, taxon in train_taxa.items()
    }
    if raw_weights:
        mean_w = float(np.mean(list(raw_weights.values())))
        weights = {k: round(v / max(mean_w, 1e-6), 4) for k, v in raw_weights.items()}
    else:
        weights = {}
    return val_indices, weights


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/mvp.yaml")
    parser.add_argument("--taxonomic-holdout", action="store_true", help="Alias for --split-mode clade_holdout")
    parser.add_argument(
        "--split-mode",
        choices=["clade_holdout", "species_holdout", "random"],
        default="random",
        help="OST-044 dual-split mode: clade_holdout (Aves+Crocodylia val) or species_holdout (production)",
    )
    parser.add_argument("--exclude-dehydrated", action="store_true", help="Exclude dehydrated scans (gt_mean_thick <= 0.038)")
    args = parser.parse_args()

    split_mode = "clade_holdout" if args.taxonomic_holdout else args.split_mode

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

    val_indices, train_weights = resolve_split_indices(
        specimens, raw_dir, split_mode=split_mode, val_fraction=dcfg["val_fraction"], rng=rng
    )

    (dataset_dir / "train").mkdir(parents=True, exist_ok=True)
    (dataset_dir / "val").mkdir(parents=True, exist_ok=True)

    manifest: dict[str, Any] = {
        "split_mode": split_mode,
        "train": [],
        "val": [],
        "train_weights": train_weights,
        "dehydrated": [],
    }
    for idx, spec_dir in enumerate(specimens):
        split = "val" if idx in val_indices else "train"
        out_npz = dataset_dir / split / f"{spec_dir.name}.npz"
        if out_npz.exists():
            with np.load(out_npz) as existing:
                is_deh = bool(existing["is_dehydrated"]) if "is_dehydrated" in existing else False
            if args.exclude_dehydrated and is_deh and split == "train":
                manifest["dehydrated"].append(spec_dir.name)
                continue
            if is_deh:
                manifest["dehydrated"].append(spec_dir.name)
            manifest[split].append(spec_dir.name)
            print(f"[{split}] {spec_dir.name} (cached)")
            continue
        bone_mesh = trimesh.load(spec_dir / "bone.ply", force="mesh")
        skin_mesh = trimesh.load(spec_dir / "skin.ply", force="mesh")
        b_norm, s_norm, _, _ = normalize_pair(bone_mesh, skin_mesh)
        arrays = sample_specimen_npz(
            b_norm,
            s_norm,
            n_bone=dcfg["bone_points"],
            n_query=dcfg["query_points"],
            rng=rng,
        )
        is_deh = bool(arrays["is_dehydrated"])
        if is_deh:
            manifest["dehydrated"].append(spec_dir.name)
        if args.exclude_dehydrated and is_deh and split == "train":
            print(f"[skip-dehydrated] {spec_dir.name} (gt_mean_thick={float(arrays['gt_mean_thick']):.4f})")
            continue
        np.savez_compressed(out_npz, **arrays)
        manifest[split].append(spec_dir.name)
        print(f"[{split}] {spec_dir.name} -> {out_npz} (thick={float(arrays['gt_mean_thick']):.4f}, dehydrated={is_deh})")

    for split in ("train", "val"):
        keep = {f"{x}.npz" for x in manifest[split]}
        for p in (dataset_dir / split).glob("*.npz"):
            if p.name not in keep:
                p.unlink()

    (dataset_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Dataset built ({split_mode}): {len(manifest['train'])} train, {len(manifest['val'])} val, {len(manifest['dehydrated'])} dehydrated")


if __name__ == "__main__":
    main()

"""Normalize paired bone.ply + skin.ply meshes and build .npz SDF/occupancy datasets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
import yaml

from src.data.traits import PRESERVATION_TO_ID, REGION_TO_ID


def compute_crop_boundary_mask(
    query_pts: np.ndarray,
    bone_pts: np.ndarray,
    body_region: str = "full_body",
    margin: float = 0.05,
) -> np.ndarray:
    """Flag query points within `margin` of a partial scan's cut-plane bounding box (OST-034)."""
    if body_region in ("full_body", "unknown"):
        return np.zeros(len(query_pts), dtype=bool)
    b_min = bone_pts.min(axis=0)
    b_max = bone_pts.max(axis=0)
    near_lo = np.any(np.abs(query_pts - b_min[None, :]) <= margin, axis=1)
    near_hi = np.any(np.abs(query_pts - b_max[None, :]) <= margin, axis=1)
    return (near_lo | near_hi).astype(bool)


def synthetic_crop_specimen(
    bone_pts: np.ndarray,
    bone_nrm: np.ndarray,
    query_pts: np.ndarray,
    query_sdf: np.ndarray,
    rng: np.random.Generator | None = None,
    margin: float = 0.05,
    extra_query_arrays: dict[str, np.ndarray] | None = None,
):
    """Synthetically slice a full-body specimen along its PCA primary axis into a regional crop (OST-034)."""
    rng = rng or np.random.default_rng()
    centered = bone_pts - bone_pts.mean(axis=0)
    cov = np.cov(centered.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    pc1 = eigvecs[:, int(np.argmax(eigvals))]

    proj_b = bone_pts @ pc1
    proj_q = query_pts @ pc1
    p_min, p_max = float(proj_b.min()), float(proj_b.max())
    span = max(p_max - p_min, 1e-4)

    region_choice = str(rng.choice(["head_neck", "thorax_pelvis", "tail"]))
    if region_choice == "head_neck":
        lo, hi = p_min, p_min + 0.38 * span
    elif region_choice == "tail":
        lo, hi = p_max - 0.38 * span, p_max
    else:
        lo, hi = p_min + 0.25 * span, p_max - 0.25 * span

    b_mask = (proj_b >= lo) & (proj_b <= hi)
    q_mask = (proj_q >= lo) & (proj_q <= hi)
    if b_mask.sum() < 64 or q_mask.sum() < 64:
        base = (
            bone_pts,
            bone_nrm,
            query_pts,
            query_sdf,
            np.zeros(len(query_pts), dtype=bool),
            "full_body",
            1.0,
        )
        if extra_query_arrays is not None:
            return (*base, {k: v for k, v in extra_query_arrays.items()})
        return base

    b_sub_pts = bone_pts[b_mask]
    b_sub_nrm = bone_nrm[b_mask]
    sel_b = rng.choice(len(b_sub_pts), size=len(bone_pts), replace=len(b_sub_pts) < len(bone_pts))
    b_out_pts = b_sub_pts[sel_b]
    b_out_nrm = b_sub_nrm[sel_b]

    q_sub_pts = query_pts[q_mask]
    q_sub_sdf = query_sdf[q_mask]
    sel_q = rng.choice(len(q_sub_pts), size=len(query_pts), replace=len(q_sub_pts) < len(query_pts))
    q_out_pts = q_sub_pts[sel_q]
    q_out_sdf = q_sub_sdf[sel_q]

    # Local patch-scale normalization & cut-plane boundary mask
    full_rms = max(float(np.sqrt((centered**2).sum(axis=1).mean())), 1e-4)
    crop_c = b_out_pts.mean(axis=0)
    crop_rms = max(float(np.sqrt(((b_out_pts - crop_c) ** 2).sum(axis=1).mean())), 1e-4)
    scan_scale_prior = float(crop_rms / full_rms)

    proj_q_out = q_out_pts @ pc1
    is_crop_bnd = (np.abs(proj_q_out - lo) <= margin) | (np.abs(proj_q_out - hi) <= margin)
    out = (
        b_out_pts.astype(np.float32),
        b_out_nrm.astype(np.float32),
        q_out_pts.astype(np.float32),
        q_out_sdf.astype(np.float32),
        is_crop_bnd.astype(bool),
        region_choice,
        scan_scale_prior,
    )
    if extra_query_arrays is not None:
        sliced = {k: v[q_mask][sel_q] for k, v in extra_query_arrays.items()}
        return (*out, sliced)
    return out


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


def compute_is_exposed_labels(
    all_bone_dists: np.ndarray,
    query_sdf: np.ndarray,
    query_density: np.ndarray | None = None,
) -> np.ndarray:
    """Label exposed hard-tissue structures (teeth, tusks, beaks, claws) at the skin surface (OST-074).

    Requires query points to lie on/near the skin boundary (`-0.012 <= query_sdf <= 0.010` for
    geometric exposure) rather than unboundedly outside the skin in open air, and uses an adaptive
    high-density quantile threshold (`[0.50, 0.62]`) when CT density is available.
    """
    geom_exposed = (all_bone_dists <= 0.020) & (query_sdf >= -0.012) & (query_sdf <= 0.010)
    if query_density is None:
        return geom_exposed.astype(bool)

    q_dens = np.clip(query_density.astype(np.float32), 0.0, 1.0)
    nz = q_dens[q_dens > 0.05]
    if len(nz) > 50:
        d_thr = min(0.62, max(0.50, float(np.quantile(nz, 0.92))))
    else:
        d_thr = 0.58
    dens_exposed = (q_dens >= d_thr) & (query_sdf >= -0.020) & (query_sdf <= 0.012)
    return (geom_exposed | dens_exposed).astype(bool)


def sample_specimen_npz(
    bone_mesh: trimesh.Trimesh,
    skin_mesh: trimesh.Trimesh,
    n_bone: int = 4096,
    n_query: int = 16384,
    rng: np.random.Generator | None = None,
    body_region: str = "full_body",
    scan_scale_prior: float = 1.0,
    preservation_state: str = "unknown",
    physical_scale_m: float | None = None,
    query_density: np.ndarray | None = None,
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
    for cap in (4000, 12000, 25000):
        if len(skin_mesh.faces) <= cap:
            break
        import fast_simplification
        ratio = 1.0 - (float(cap) / len(skin_mesh.faces))
        sv, sf = fast_simplification.simplify(
            skin_mesh.vertices,
            skin_mesh.faces,
            target_reduction=float(np.clip(ratio, 0.05, 0.99)),
        )
        cand_mesh = trimesh.Trimesh(vertices=sv, faces=sf, process=True)
        if cand_mesh.is_watertight or cap == 25000:
            if not cand_mesh.is_watertight:
                trimesh.repair.fill_holes(cand_mesh)
            sdf_mesh = cand_mesh
            break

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

    # Bone distance for dehydration diagnostic & geometric exposure supervision (OST-031, OST-039)
    bone_tree = cKDTree(b_pts)
    all_bone_dists, _ = bone_tree.query(query_pts, k=1)
    if inside.any():
        gt_mean_thick = float(all_bone_dists[inside].mean())
    else:
        gt_mean_thick = 0.0
    is_dehydrated = bool(0.0 < gt_mean_thick <= 0.038)

    # Geometric + density-aware is_exposed supervision (OST-039, OST-074)
    has_density_gt = query_density is not None
    if has_density_gt:
        q_dens = np.clip(query_density.astype(np.float32), 0.0, 1.0)
        q_mat = np.zeros(len(query_pts), dtype=np.int64)
        q_mat[(q_dens >= 0.08) & (q_dens < 0.42)] = 1  # soft_tissue
        q_mat[(q_dens >= 0.42) & (q_dens < 0.80)] = 2  # bone
        q_mat[q_dens >= 0.80] = 3  # enamel_ivory
    else:
        q_dens = np.zeros(len(query_pts), dtype=np.float32)
        q_mat = np.zeros(len(query_pts), dtype=np.int64)

    q_exp = compute_is_exposed_labels(
        all_bone_dists,
        query_sdf,
        query_density=q_dens if has_density_gt else None,
    )

    is_crop_bnd = compute_crop_boundary_mask(query_pts, b_pts, body_region=body_region)
    region_id = REGION_TO_ID.get(body_region.lower(), 0)
    pres_id = PRESERVATION_TO_ID.get(preservation_state.lower(), 0)
    has_scale = physical_scale_m is not None and float(physical_scale_m) > 0.0
    log_scale = float(np.log(float(physical_scale_m))) if has_scale else 0.0

    return {
        "bone_points": b_pts.astype(np.float32),
        "bone_normals": b_norms.astype(np.float32),
        "query_points": query_pts,
        "query_sdf": query_sdf,
        "query_occ": query_occ,
        "gt_mean_thick": np.array(gt_mean_thick, dtype=np.float32),
        "is_dehydrated": np.array(is_dehydrated, dtype=bool),
        "body_region_id": np.array(region_id, dtype=np.int64),
        "scan_scale_prior": np.array(scan_scale_prior, dtype=np.float32),
        "is_crop_boundary": is_crop_bnd,
        "has_density_gt": np.array(has_density_gt, dtype=bool),
        "query_density": q_dens,
        "query_material": q_mat,
        "query_is_exposed": q_exp.astype(bool),
        "preservation_state_id": np.array(pres_id, dtype=np.int64),
        "log_physical_scale": np.array(log_scale, dtype=np.float32),
        "has_physical_scale": np.array(has_scale, dtype=bool),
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
            clade = str(_read_specimen_meta(raw_dir, spec_dir.name).get("clade", "")).strip().lower()
            if clade in {"aves", "crocodylia"}:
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
    parser.add_argument("--force", action="store_true", help="Regenerate cached .npz files even if they already exist")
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
        src_mtime = max((spec_dir / "bone.ply").stat().st_mtime, (spec_dir / "skin.ply").stat().st_mtime)
        cache_valid = out_npz.exists() and (not args.force) and (out_npz.stat().st_mtime >= src_mtime)
        if cache_valid:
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
        meta = _read_specimen_meta(raw_dir, spec_dir.name)
        body_region = str(meta.get("body_region", "full_body")).strip().lower()
        pres_state = str(meta.get("preservation_state", "unknown")).strip().lower()
        bone_mesh = trimesh.load(spec_dir / "bone.ply", force="mesh")
        skin_mesh = trimesh.load(spec_dir / "skin.ply", force="mesh")
        b_norm, s_norm, centroid, radius = normalize_pair(bone_mesh, skin_mesh)
        phys_scale = meta.get("physical_scale_m")
        if phys_scale is None and meta.get("spacing_mm"):
            phys_scale = float(2.0 * radius * 0.001)
        arrays = sample_specimen_npz(
            b_norm,
            s_norm,
            n_bone=dcfg["bone_points"],
            n_query=dcfg["query_points"],
            rng=rng,
            body_region=body_region,
            scan_scale_prior=float(meta.get("scan_scale_prior", 1.0)),
            preservation_state=pres_state,
            physical_scale_m=float(phys_scale) if phys_scale is not None else None,
        )
        raw_spec = raw_dir / spec_dir.name
        if raw_spec.exists():
            try:
                from src.data.extract_envelopes import (
                    downsample_volume,
                    load_ct_volume,
                    normalize_ct_intensity,
                    sample_density_at_world_pts,
                )

                vol, spacing = load_ct_volume(raw_spec)
                vol_ds, spacing_ds = downsample_volume(vol, spacing, max_dim=dcfg["max_volume_dim"])
                norm_dens, _ = normalize_ct_intensity(vol_ds)
                q_world = arrays["query_points"] * radius + centroid[None, :]
                q_dens = sample_density_at_world_pts(norm_dens, spacing_ds, q_world)
                arrays = sample_specimen_npz(
                    b_norm,
                    s_norm,
                    n_bone=dcfg["bone_points"],
                    n_query=dcfg["query_points"],
                    rng=rng,
                    body_region=body_region,
                    scan_scale_prior=float(meta.get("scan_scale_prior", 1.0)),
                    preservation_state=pres_state,
                    physical_scale_m=float(phys_scale) if phys_scale is not None else None,
                    query_density=q_dens,
                )
            except FileNotFoundError:
                pass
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

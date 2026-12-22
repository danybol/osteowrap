"""Filtered 3D mesh albedo dataset builder (Objaverse / Objaverse++ / Arb-Objaverse).

Normalizes each mesh to [-1, 1]^3, samples surface points with barycentric
(xyz, normal, uv), looks up raw base-colour/albedo RGB (never lit RGB), and
writes (surface_points, surface_normals, surface_albedo, clade_id, trait_ids) .npz files.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import trimesh

from src.data.traits import encode_traits, resolve_traits
from src.model.transformer import CLADE_TO_ID

# Keywords to filter out stylized/cartoon/low-quality assets from Objaverse/Objaverse++
STYLIZED_EXCLUDE_KEYWORDS = (
    "cartoon",
    "stylized",
    "lowpoly",
    "low-poly",
    "low_poly",
    "chibi",
    "anime",
    "voxel",
    "pixel",
    "minecraft",
    "toy",
    "plush",
    "statue",
    "robot",
    "mecha",
    "cyber",
    "skeleton",
    "fossil",
)

VERTEBRATE_CLADE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "aves": ("bird", "eagle", "hawk", "owl", "duck", "chicken", "ostrich", "penguin", "parrot", "crow", "aves"),
    "crocodylia": ("crocodile", "alligator", "caiman", "gharial", "crocodyl"),
    "squamata": ("lizard", "iguana", "gecko", "monitor", "varanus", "snake", "python", "chameleon", "skink"),
    "amphibia": ("frog", "toad", "salamander", "newt", "axolotl", "amphib"),
    "mammalia": ("mammal", "dog", "cat", "lion", "tiger", "bear", "elephant", "rhino", "horse", "deer", "wolf", "cow"),
    "testudines": ("turtle", "tortoise", "terrapin", "testudin"),
}


def is_clean_animal_asset(meta: dict[str, Any]) -> bool:
    """Filter Objaverse/Objaverse++ metadata for realistic, single-object vertebrate assets."""
    if meta.get("is_multi_object", False) or meta.get("num_objects", 1) > 1:
        return False
    if meta.get("is_stylized", False) or meta.get("style", "").lower() in {"cartoon", "stylized", "lowpoly"}:
        return False
    text = " ".join(
        str(meta.get(k, "")) for k in ("name", "title", "description", "tags", "categories")
    ).lower()
    if any(kw in text for kw in STYLIZED_EXCLUDE_KEYWORDS):
        return False
    if "objaverse_pp_quality" in meta and float(meta["objaverse_pp_quality"]) < 0.5:
        return False
    return True


def infer_clade_from_text(text: str) -> str:
    low = (text or "").lower()
    for clade, kws in VERTEBRATE_CLADE_KEYWORDS.items():
        if any(kw in low for kw in kws):
            return clade
    return "unknown"


def normalize_mesh(mesh: trimesh.Trimesh) -> tuple[trimesh.Trimesh, np.ndarray, float]:
    """Normalize mesh vertices into [-1, 1]^3 using centroid and max radius."""
    if len(mesh.vertices) == 0:
        raise ValueError("Empty mesh with zero vertices.")
    centroid = mesh.vertices.mean(axis=0)
    centered = mesh.vertices - centroid
    radius = float(np.linalg.norm(centered, axis=1).max())
    if radius < 1e-6:
        raise ValueError("Degenerate mesh with zero radius.")
    normed = mesh.copy()
    normed.vertices = centered / radius
    return normed, centroid.astype(np.float32), radius


def _load_albedo_image(mesh: trimesh.Trimesh, albedo_path: Path | None = None) -> Image.Image | None:
    """Load raw base-colour/albedo texture map (Arb-Objaverse albedo_.png or GLB baseColorTexture)."""
    if albedo_path is not None and albedo_path.exists():
        return Image.open(albedo_path).convert("RGB")

    visual = getattr(mesh, "visual", None)
    if visual is None:
        return None
    mat = getattr(visual, "material", None)
    if mat is None:
        return None

    # PBRMaterial uses baseColorTexture; SimpleMaterial uses image
    for attr in ("baseColorTexture", "image"):
        tex = getattr(mat, attr, None)
        if tex is not None:
            if isinstance(tex, Image.Image):
                return tex.convert("RGB")
            if isinstance(tex, np.ndarray):
                arr = tex if tex.dtype == np.uint8 else np.clip(tex * 255.0, 0, 255).astype(np.uint8)
                return Image.fromarray(arr).convert("RGB")
    return None


def _sample_texture_bilinear(img: Image.Image, uvs: np.ndarray) -> np.ndarray:
    """Sample RGB in [0, 1] from an albedo image at (N, 2) UVs using bilinear interpolation."""
    arr = np.asarray(img, dtype=np.float32) / 255.0
    h, w, _ = arr.shape
    u = np.mod(uvs[:, 0], 1.0)
    v = 1.0 - np.mod(uvs[:, 1], 1.0)  # flip V for top-down image coordinates

    x = np.clip(u * (w - 1), 0.0, w - 1.0)
    y = np.clip(v * (h - 1), 0.0, h - 1.0)

    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)

    wx = (x - x0)[:, None]
    wy = (y - y0)[:, None]

    c00 = arr[y0, x0]
    c10 = arr[y0, x1]
    c01 = arr[y1, x0]
    c11 = arr[y1, x1]

    rgb = (
        c00 * (1.0 - wx) * (1.0 - wy)
        + c10 * wx * (1.0 - wy)
        + c01 * (1.0 - wx) * wy
        + c11 * wx * wy
    )
    return np.clip(rgb, 0.0, 1.0).astype(np.float32)


def extract_surface_albedo(
    mesh: trimesh.Trimesh,
    n_points: int = 8192,
    albedo_path: Path | None = None,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Normalize mesh and sample (surface_points, surface_normals, surface_albedo) via barycentric UV lookup."""
    normed, _, _ = normalize_mesh(mesh)
    points, face_idx = trimesh.sample.sample_surface(normed, n_points, seed=seed)

    tris = normed.vertices[normed.faces[face_idx]]
    bary = trimesh.triangles.points_to_barycentric(tris, points)

    # Interpolate smooth vertex normals if available, otherwise fall back to face normals
    if hasattr(normed, "vertex_normals") and len(normed.vertex_normals) == len(normed.vertices):
        v_norms = normed.vertex_normals[normed.faces[face_idx]]
        normals = np.einsum("ij,ijk->ik", bary, v_norms)
        n_len = np.linalg.norm(normals, axis=1, keepdims=True)
        normals = np.where(n_len > 1e-8, normals / np.maximum(n_len, 1e-8), normed.face_normals[face_idx])
    else:
        normals = normed.face_normals[face_idx]
    normals = np.nan_to_num(normals, nan=0.0).astype(np.float32)

    albedo_img = _load_albedo_image(normed, albedo_path=albedo_path)
    uv_arr = getattr(getattr(normed, "visual", None), "uv", None)

    if albedo_img is not None and uv_arr is not None and len(uv_arr) == len(normed.vertices):
        tri_uvs = uv_arr[normed.faces[face_idx]]
        pts_uv = np.einsum("ij,ijk->ik", bary, tri_uvs)
        albedo = _sample_texture_bilinear(albedo_img, pts_uv)
    elif hasattr(normed.visual, "vertex_colors") and len(normed.visual.vertex_colors) == len(normed.vertices):
        vc = normed.visual.vertex_colors[:, :3].astype(np.float32) / 255.0
        tri_vc = vc[normed.faces[face_idx]]
        albedo = np.clip(np.einsum("ij,ijk->ik", bary, tri_vc), 0.0, 1.0).astype(np.float32)
    else:
        mat = getattr(getattr(normed, "visual", None), "material", None)
        factor = getattr(mat, "baseColorFactor", None) if mat is not None else None
        if factor is not None:
            rgb = np.asarray(factor[:3], dtype=np.float32)
            if rgb.max() > 1.0:
                rgb = rgb / 255.0
            albedo = np.tile(np.clip(rgb, 0.0, 1.0), (n_points, 1)).astype(np.float32)
        else:
            raise ValueError("Mesh has no raw albedo texture, vertex colors, or baseColorFactor.")

    return {
        "surface_points": points.astype(np.float32),
        "surface_normals": normals,
        "surface_albedo": albedo,
    }


def _find_albedo_sidecar(asset_dir: Path) -> Path | None:
    """Locate Arb-Objaverse PBR albedo pass (albedo_.png / *albedo*.png / *basecolor*.png)."""
    for pattern in ("albedo_*.png", "*albedo*.png", "*basecolor*.png", "*base_color*.png"):
        matches = sorted(asset_dir.glob(pattern))
        if matches:
            return matches[0]
    return None


def build_albedo_dataset(
    input_dir: Path,
    output_dir: Path,
    n_points: int = 8192,
    val_fraction: float = 0.15,
    seed: int = 42,
) -> dict[str, int]:
    """Process a directory of filtered 3D animal assets into train/val .npz files."""
    rng = np.random.default_rng(seed)
    train_dir = output_dir / "train"
    val_dir = output_dir / "val"
    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)

    counts = {"processed": 0, "skipped": 0, "train": 0, "val": 0}
    candidates = sorted(p for p in input_dir.iterdir() if p.is_dir() or p.suffix.lower() in {".glb", ".gltf", ".obj", ".ply"})

    for item in candidates:
        if item.is_dir():
            meta_p = item / "metadata.json"
            meta = json.loads(meta_p.read_text()) if meta_p.exists() else {"name": item.name}
            if not is_clean_animal_asset(meta):
                counts["skipped"] += 1
                continue
            mesh_files = [
                f for f in sorted(item.iterdir())
                if f.suffix.lower() in {".glb", ".gltf", ".obj", ".ply"}
            ]
            if not mesh_files:
                counts["skipped"] += 1
                continue
            mesh_path = mesh_files[0]
            albedo_path = _find_albedo_sidecar(item)
            spec_id = item.name
        else:
            meta = {"name": item.stem}
            mesh_path = item
            albedo_path = None
            spec_id = item.stem

        try:
            loaded = trimesh.load(mesh_path, force="mesh")
            if isinstance(loaded, trimesh.Scene):
                loaded = loaded.dump(concatenate=True)
            sample = extract_surface_albedo(loaded, n_points=n_points, albedo_path=albedo_path, seed=seed)
        except Exception:
            counts["skipped"] += 1
            continue

        clade = meta.get("clade") or infer_clade_from_text(
            " ".join(str(meta.get(k, "")) for k in ("name", "taxon", "tags", "description"))
        )
        clade_id = np.int64(CLADE_TO_ID.get(clade.lower(), 0))
        taxon = meta.get("taxon", meta.get("name", ""))
        traits_res = resolve_traits(taxon, clade)
        trait_ids = np.asarray(encode_traits(traits_res["traits"]), dtype=np.int64)

        is_val = rng.random() < val_fraction
        split_dir = val_dir if is_val else train_dir
        np.savez_compressed(
            split_dir / f"{spec_id}.npz",
            surface_points=sample["surface_points"],
            surface_normals=sample["surface_normals"],
            surface_albedo=sample["surface_albedo"],
            clade_id=clade_id,
            trait_ids=trait_ids,
        )
        counts["processed"] += 1
        counts["val" if is_val else "train"] += 1

    return counts


LVIS_ANIMAL_CATEGORIES: tuple[str, ...] = (
    "alligator", "crocodile", "bird", "eagle", "owl", "duck", "duckling",
    "goose", "swan", "penguin", "ostrich", "parrot", "pigeon", "crow", "hawk",
    "lizard", "iguana", "frog", "toad", "turtle", "tortoise", "snake",
    "bear", "deer", "elephant", "horse", "lion", "tiger", "rhinoceros",
    "hippopotamus", "giraffe", "zebra", "wolf", "fox", "cow", "pig", "sheep", "goat",
)


def fetch_objaverse_dataset(
    output_dir: Path,
    max_assets: int = 80,
    n_points: int = 8192,
    val_fraction: float = 0.15,
    taxonomic_holdout: bool = False,
    seed: int = 42,
) -> dict[str, int]:
    """Fetch LVIS animal meshes from Objaverse, filter stylized/flat assets, and export .npz splits."""
    import objaverse

    rng = np.random.default_rng(seed)
    lvis = objaverse.load_lvis_annotations()
    uid_to_cat: dict[str, str] = {}
    for cat in LVIS_ANIMAL_CATEGORIES:
        for uid in lvis.get(cat, []):
            uid_to_cat.setdefault(uid, cat)

    all_uids = sorted(uid_to_cat.keys())
    annots = objaverse.load_annotations(all_uids)

    clean_uids: list[str] = []
    for uid in all_uids:
        meta = dict(annots.get(uid, {}))
        meta.setdefault("name", uid_to_cat[uid])
        if is_clean_animal_asset(meta):
            clean_uids.append(uid)

    rng.shuffle(clean_uids)
    selected_uids = clean_uids[:max_assets]
    objects = objaverse.load_objects(uids=selected_uids, download_processes=4)

    train_dir = output_dir / "train"
    val_dir = output_dir / "val"
    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)

    import gc

    counts = {"candidates": len(clean_uids), "downloaded": len(objects), "processed": 0, "skipped": 0, "train": 0, "val": 0}
    for uid, glb_path in objects.items():
        meta = annots.get(uid, {})
        cat = uid_to_cat[uid]
        text = " ".join(
            [cat, str(meta.get("name", "")), str(meta.get("tags", "")), str(meta.get("categories", ""))]
        )
        clade = infer_clade_from_text(text)
        clade_id = np.int64(CLADE_TO_ID.get(clade.lower(), 0))
        traits_res = resolve_traits(cat, clade)
        trait_ids = np.asarray(encode_traits(traits_res["traits"]), dtype=np.int64)

        if taxonomic_holdout:
            is_val = clade in {"aves", "crocodylia"}
        else:
            is_val = rng.random() < val_fraction

        split_dir = val_dir if is_val else train_dir
        out_npz = split_dir / f"{cat}_{uid[:8]}.npz"
        if out_npz.exists():
            counts["processed"] += 1
            counts["val" if is_val else "train"] += 1
            continue

        try:
            if Path(glb_path).stat().st_size > 40 * 1024 * 1024:
                counts["skipped"] += 1
                continue
            loaded = trimesh.load(glb_path, force="mesh")
            if isinstance(loaded, trimesh.Scene):
                loaded = loaded.dump(concatenate=True)
            sample = extract_surface_albedo(loaded, n_points=n_points, seed=seed)
            # Skip untextured / flat single-colour meshes
            if float(sample["surface_albedo"].std(axis=0).max()) < 0.02:
                counts["skipped"] += 1
                continue
        except Exception:
            counts["skipped"] += 1
            continue
        finally:
            gc.collect()

        np.savez_compressed(
            out_npz,
            surface_points=sample["surface_points"],
            surface_normals=sample["surface_normals"],
            surface_albedo=sample["surface_albedo"],
            clade_id=clade_id,
            trait_ids=trait_ids,
        )
        counts["processed"] += 1
        counts["val" if is_val else "train"] += 1

    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Build filtered 3D mesh albedo .npz dataset.")
    parser.add_argument("--input-dir", type=Path, default=None)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--fetch-objaverse", action="store_true")
    parser.add_argument("--max-assets", type=int, default=80)
    parser.add_argument("--n-points", type=int, default=8192)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--taxonomic-holdout", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.fetch_objaverse:
        counts = fetch_objaverse_dataset(
            output_dir=args.output_dir,
            max_assets=args.max_assets,
            n_points=args.n_points,
            val_fraction=args.val_fraction,
            taxonomic_holdout=args.taxonomic_holdout,
            seed=args.seed,
        )
    elif args.input_dir is not None:
        counts = build_albedo_dataset(
            input_dir=args.input_dir,
            output_dir=args.output_dir,
            n_points=args.n_points,
            val_fraction=args.val_fraction,
            seed=args.seed,
        )
    else:
        raise ValueError("Provide --input-dir or --fetch-objaverse.")
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()

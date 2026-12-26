"""Extract paired bone.ply and skin.ply meshes + QC snapshots from raw CT volumes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import fast_simplification
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pydicom
from scipy import ndimage
from skimage.filters import threshold_otsu
from skimage.measure import label, marching_cubes
import tifffile
import trimesh
import yaml


import zipfile


def _unpack_nested_zips(specimen_dir: Path) -> None:
    nested_zips = sorted(specimen_dir.glob("**/*.zip"))
    if not nested_zips:
        return
    vol_dir = specimen_dir / "volume" / "unpacked"
    marker = vol_dir / ".unpacked_ok"
    if marker.exists():
        return
    vol_dir.mkdir(parents=True, exist_ok=True)
    for zp in nested_zips:
        try:
            with zipfile.ZipFile(zp, "r") as zf:
                zf.extractall(vol_dir)
        except Exception as exc:
            print(f"[warn] Failed to extract nested zip {zp}: {exc}")
    marker.write_text("ok")


def load_ct_volume(
    specimen_dir: Path,
    max_slices: int = 256,
) -> tuple[np.ndarray, tuple[float, float, float]]:
    """Load a 3D CT volume (.tif/.tiff stack, .dcm series, or .nii/.nii.gz) and voxel spacing."""
    _unpack_nested_zips(specimen_dir)

    nii_files = sorted(list(specimen_dir.glob("**/*.nii")) + list(specimen_dir.glob("**/*.nii.gz")))
    if nii_files:
        img = nib.load(str(nii_files[0]))
        vol = np.asarray(img.dataobj, dtype=np.float32)
        zooms = img.header.get_zooms()[:3]
        return vol, (float(zooms[0]), float(zooms[1]), float(zooms[2]))

    tif_files = sorted(
        [
            p
            for p in (
                list(specimen_dir.glob("**/*.tif"))
                + list(specimen_dir.glob("**/*.tiff"))
                + list(specimen_dir.glob("**/*.TIF"))
                + list(specimen_dir.glob("**/*.TIFF"))
            )
            if "__MACOSX" not in p.parts
        ]
    )
    if tif_files:
        if len(tif_files) == 1:
            vol = tifffile.imread(str(tif_files[0])).astype(np.float32)
            z_stride = 1
        else:
            z_stride = max(1, int(np.ceil(len(tif_files) / float(max_slices))))
            tif_files = tif_files[::z_stride]
            slices = [tifffile.imread(str(p)).astype(np.float32) for p in tif_files]
            vol = np.stack(slices, axis=0)
        if vol.ndim == 4:
            vol = vol[..., 0]
        meta_p = specimen_dir / "metadata.json"
        if meta_p.exists():
            try:
                sp_meta = json.loads(meta_p.read_text()).get("spacing_mm")
                if isinstance(sp_meta, (list, tuple)) and len(sp_meta) == 3:
                    return vol, (float(sp_meta[0]) * z_stride, float(sp_meta[1]), float(sp_meta[2]))
            except Exception:
                pass
        return vol, (float(z_stride), 1.0, 1.0)

    dcm_files = sorted(
        [
            p
            for p in list(specimen_dir.glob("**/*.dcm")) + list(specimen_dir.glob("**/*.DCM"))
            if "__MACOSX" not in p.parts
        ]
    )
    if not dcm_files and (specimen_dir / "volume").exists():
        # Check for extensionless DICOM files inside volume/
        candidates = [
            p
            for p in (specimen_dir / "volume").rglob("*")
            if p.is_file() and "__MACOSX" not in p.parts and not p.suffix
        ]
        if candidates:
            dcm_files = sorted(candidates)

    if dcm_files:
        from collections import defaultdict

        groups: dict[tuple[str, tuple[int, ...]], list[Any]] = defaultdict(list)
        for p in dcm_files:
            try:
                ds = pydicom.dcmread(str(p), force=True)
                if hasattr(ds, "pixel_array"):
                    uid = str(getattr(ds, "SeriesInstanceUID", ""))
                    groups[(uid, tuple(ds.pixel_array.shape))].append(ds)
            except Exception:
                continue
        if groups:
            datasets = groups[max(groups, key=lambda k: len(groups[k]))]

            def _slice_normal(d: Any) -> np.ndarray:
                iop = getattr(d, "ImageOrientationPatient", None)
                if iop is not None and len(iop) >= 6:
                    r_vec = np.array([float(iop[0]), float(iop[1]), float(iop[2])], dtype=np.float64)
                    c_vec = np.array([float(iop[3]), float(iop[4]), float(iop[5])], dtype=np.float64)
                    n_vec = np.cross(r_vec, c_vec)
                    norm = float(np.linalg.norm(n_vec))
                    if norm > 1e-6:
                        return n_vec / norm
                return np.array([0.0, 0.0, 1.0], dtype=np.float64)

            slice_norm = _slice_normal(datasets[0])

            def _z_pos(d: Any) -> float | None:
                ipp = getattr(d, "ImagePositionPatient", None)
                if ipp is not None and len(ipp) >= 3:
                    return float(np.dot(np.array([float(ipp[0]), float(ipp[1]), float(ipp[2])]), slice_norm))
                return None

            if all(_z_pos(d) is not None for d in datasets):
                datasets.sort(key=lambda d: _z_pos(d) or 0.0)
            else:
                datasets.sort(key=lambda d: float(getattr(d, "InstanceNumber", None) or 0))

            z_stride = max(1, int(np.ceil(len(datasets) / float(max_slices))))
            datasets = datasets[::z_stride]

            slices = []
            for d in datasets:
                arr = d.pixel_array.astype(np.float32)
                slope = float(getattr(d, "RescaleSlope", 1.0) or 1.0)
                intercept = float(getattr(d, "RescaleIntercept", 0.0) or 0.0)
                slices.append(arr * slope + intercept)
            vol = np.stack(slices, axis=0)

            px = getattr(datasets[0], "PixelSpacing", None) or [1.0, 1.0]
            z_vals = [_z_pos(d) for d in datasets]
            if all(z is not None for z in z_vals) and len(z_vals) >= 2:
                diffs = np.abs(np.diff([float(z) for z in z_vals if z is not None]))
                pos_diffs = diffs[diffs > 1e-4]
                st = float(np.median(pos_diffs)) if pos_diffs.size > 0 else float(getattr(datasets[0], "SliceThickness", None) or 1.0) * z_stride
            else:
                st = float(getattr(datasets[0], "SliceThickness", None) or 1.0) * z_stride
            return vol, (st, float(px[0]), float(px[1]))

    raise FileNotFoundError(f"No supported CT volume (.tif/.dcm/.nii) found in {specimen_dir}")


def downsample_volume(
    vol: np.ndarray,
    spacing: tuple[float, float, float],
    max_dim: int = 256,
) -> tuple[np.ndarray, tuple[float, float, float]]:
    cur_max = max(vol.shape)
    if cur_max <= max_dim:
        return vol, spacing
    stride = max(1, int(np.ceil(cur_max / float(max_dim))))
    if stride > 1:
        vol = ndimage.gaussian_filter(vol.astype(np.float32), sigma=0.5 * stride)
    vol_ds = vol[::stride, ::stride, ::stride]
    new_spacing = tuple(s * stride for s in spacing)
    return vol_ds, new_spacing  # type: ignore[return-value]


def _largest_components(mask: np.ndarray, min_rel_size: float = 0.01, max_keep: int = 5) -> np.ndarray:
    lbl, num = label(mask, return_num=True)
    if num == 0:
        return mask
    counts = np.bincount(lbl.ravel())
    counts[0] = 0
    max_c = counts.max()
    keep_ids = [
        idx
        for idx in np.argsort(counts)[::-1][:max_keep]
        if counts[idx] >= max_c * min_rel_size and counts[idx] > 0
    ]
    return np.isin(lbl, keep_ids)


def _anisotropic_closing_structure(spacing: tuple[float, float, float]) -> np.ndarray:
    """Build a conservative physical-spacing-aware ellipsoidal structuring element (OST-036)."""
    sp = np.maximum(np.asarray(spacing, dtype=np.float64), 1e-6)
    rel = sp / sp.min()
    # Keep closing conservative (max 2 voxels on finest axis, 1 on coarse axes) to avoid fusing extremities
    radii = np.clip(np.round(2.0 / rel).astype(int), 1, 2)
    grids = np.ogrid[-radii[0] : radii[0] + 1, -radii[1] : radii[1] + 1, -radii[2] : radii[2] + 1]
    dist_sq = sum((g / max(float(r), 1.0)) ** 2 for g, r in zip(grids, radii))
    return dist_sq <= 1.0


def _keep_largest_mesh_component(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    comps = mesh.split(only_watertight=False)
    if len(comps) <= 1:
        return mesh
    return max(comps, key=lambda c: len(c.faces))


def _repair_mesh(mesh: trimesh.Trimesh, single_component: bool = False) -> trimesh.Trimesh:
    if single_component:
        mesh = _keep_largest_mesh_component(mesh)
    if not mesh.is_watertight:
        trimesh.repair.fill_holes(mesh)
    trimesh.repair.fix_inversion(mesh)
    trimesh.repair.fix_normals(mesh)
    return mesh


def _decimate_mesh(
    verts: np.ndarray,
    faces: np.ndarray,
    target_faces: int,
    single_component: bool = False,
    smooth: bool = True,
) -> trimesh.Trimesh:
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
    if single_component:
        mesh = _keep_largest_mesh_component(mesh)
    if len(mesh.faces) <= 100_000:
        mesh = _repair_mesh(mesh, single_component=False)
    if len(mesh.faces) > target_faces:
        was_watertight = mesh.is_watertight
        # Try target_faces, then gentler cap if decimation breaks watertightness (OST-037)
        for cap in (target_faces, max(target_faces, 50000), max(target_faces, 100000)):
            if len(mesh.faces) <= cap:
                continue
            ratio = float(np.clip(1.0 - (cap / float(len(mesh.faces))), 0.05, 0.90))
            v_s, f_s = fast_simplification.simplify(mesh.vertices, mesh.faces, target_reduction=ratio)
            cand = _repair_mesh(trimesh.Trimesh(vertices=v_s, faces=f_s, process=True), single_component=single_component)
            _, edge_counts = np.unique(np.sort(cand.edges_sorted, axis=1), axis=0, return_counts=True)
            is_manifold = not (edge_counts > 2).any()
            if (not was_watertight or cand.is_watertight) and is_manifold:
                mesh = cand
                break
    else:
        mesh = _repair_mesh(mesh, single_component=False)
    if smooth and len(mesh.faces) > 100:
        trimesh.smoothing.filter_taubin(mesh, lamb=0.3, nu=-0.31, iterations=4)
        trimesh.repair.fix_normals(mesh)
    return mesh


def audit_skin_mesh(bone_mesh: trimesh.Trimesh, skin_mesh: trimesh.Trimesh) -> tuple[bool, str]:
    """Check watertightness, manifoldness, and extent sanity; return (ok, qc_reason) (OST-038)."""
    if skin_mesh.extents.max() < bone_mesh.extents.max() * 0.95:
        return False, "skin_smaller_than_bone"
    if len(skin_mesh.faces) == 0 or len(bone_mesh.faces) == 0:
        return False, "empty_mesh"
    edges_sorted = np.sort(skin_mesh.edges_sorted, axis=1)
    _, counts = np.unique(edges_sorted, axis=0, return_counts=True)
    if (counts == 1).any():
        return False, "open_boundary_holes"
    if (counts > 2).any():
        return False, "non_manifold_edges"
    if not skin_mesh.is_watertight:
        return False, "non_watertight_skin"
    return True, "ok"


def _is_jar_artifact(mask: np.ndarray, allow_z_crop: bool = False) -> bool:
    """Detect if the extracted skin mask is a CT container/jar/bore filling the volume."""
    vol_frac = float(mask.mean())
    if vol_frac > 0.60:
        return True
    # Check how much of the 6 outer bounding-box faces (or 4 lateral faces when Z-cropped) are touched
    faces = [
        mask[:, 0, :], mask[:, -1, :],
        mask[:, :, 0], mask[:, :, -1],
    ]
    if not allow_z_crop:
        faces.extend([mask[0, :, :], mask[-1, :, :]])
    border_frac = float(np.mean([f.mean() for f in faces]))
    if border_frac > 0.35:
        return True
    # Catch cylindrical CT-bore / jar artifacts that stay inside the square FOV
    if (not allow_z_crop) and mask.shape[0] >= 16:
        slice_fracs = mask.reshape(mask.shape[0], -1).mean(axis=1)
        mean_sf = float(slice_fracs.mean())
        if mean_sf > 0.20 and float(slice_fracs[0]) > 0.20 and float(slice_fracs[-1]) > 0.20:
            if float(slice_fracs.std()) / max(mean_sf, 1e-6) < 0.12:
                return True
    return False


def _drop_ct_bed(mask: np.ndarray, norm: np.ndarray, skin_thresh: float) -> np.ndarray:
    """Break thin bridges to a CT scanner bed/table and keep the bone-bearing body component."""
    if not mask.any():
        return mask
    # Suppress flat CT-table columns that span >85% of the Z-axis (tapered anatomy does not)
    cleaned = mask.copy()
    if cleaned.shape[0] >= 32:
        z_span = cleaned.mean(axis=0) > 0.85
        if z_span.any() and float(z_span.mean()) < 0.25:
            cleaned[:, z_span] = False

    bone_seed = (norm > max(skin_thresh + 0.15, float(np.percentile(norm[mask], 90)))) & cleaned
    if bone_seed.sum() < 50:
        return mask
    opened = ndimage.binary_opening(cleaned, iterations=2)
    lbl, num = label(opened, return_num=True)
    if num == 0:
        return cleaned
    bone_counts = np.bincount(lbl[bone_seed].ravel(), minlength=num + 1)
    bone_counts[0] = 0
    max_bc = int(bone_counts.max())
    if max_bc == 0:
        return cleaned
    keep_ids = np.where(bone_counts >= max(20, int(max_bc * 0.02)))[0]
    kept = np.isin(lbl, keep_ids)
    return ndimage.binary_dilation(kept, iterations=2) & cleaned


def extract_pair(
    vol: np.ndarray,
    spacing: tuple[float, float, float],
    target_faces: int = 30000,
    allow_z_crop: bool = False,
) -> tuple[trimesh.Trimesh, trimesh.Trimesh]:
    vmin, vmax = float(np.percentile(vol, 1.0)), float(np.percentile(vol, 99.9))
    if vmin < -1200.0 and vmax > -500.0:
        # Clinical DICOM circular-FOV padding (e.g. -3024 or -2048): clamp to air (-1000 HU)
        vmin = max(vmin, -1000.0)
    if vmax <= vmin:
        raise ValueError("Degenerate volume intensity range.")
    norm = np.clip((vol - vmin) / (vmax - vmin), 0.0, 1.0)

    # Low-density body / soft-tissue threshold (OST-035: lower floor for thin epidermis/fascia)
    fg = norm[norm > 0.015]
    if fg.size < 1000:
        raise ValueError("Insufficient foreground voxels for soft-tissue extraction.")
    otsu_low = float(threshold_otsu(fg)) if fg.size > 0 else 0.15
    p_low = float(np.percentile(fg, 5))
    close_struct = _anisotropic_closing_structure(spacing)

    skin_mask = None
    skin_thresh = 0.03
    for mult in (0.30, 0.45, 0.65, 0.85):
        skin_thresh = min(0.85, max(0.025, min(otsu_low * mult, max(p_low * 1.2, otsu_low * mult))))
        cand = norm > skin_thresh
        cand = _largest_components(cand, min_rel_size=0.1, max_keep=1)
        cand = _drop_ct_bed(cand, norm, skin_thresh)
        cand = ndimage.binary_closing(cand, structure=close_struct, iterations=1)
        cand = ndimage.binary_fill_holes(cand)
        cand = _largest_components(cand, min_rel_size=0.5, max_keep=1)
        if not _is_jar_artifact(cand, allow_z_crop=allow_z_crop):
            skin_mask = cand
            break

    if skin_mask is None:
        raise ValueError("CT container/jar artifact detected in skin mask (touches volume boundary or >60% fill).")

    # High-density bone threshold
    bone_thresh = max(skin_thresh + 0.15, float(np.percentile(norm[skin_mask], 88)))
    bone_mask = (norm > bone_thresh) & skin_mask
    bone_mask = _largest_components(bone_mask, min_rel_size=0.01, max_keep=8)

    if bone_mask.sum() < 500 or skin_mask.sum() < 2000:
        raise ValueError("Extracted bone or skin mask too small.")

    # Pad binary masks before marching_cubes so boundary-touching anatomy closes cleanly (OST-036)
    b_pad = np.pad(bone_mask.astype(np.float32), 1, mode="constant", constant_values=0.0)
    s_pad = ndimage.gaussian_filter(
        np.pad(skin_mask.astype(np.float32), 2, mode="constant", constant_values=0.0),
        sigma=0.6,
    )
    sp_arr = np.asarray(spacing, dtype=np.float32)

    b_verts, b_faces, _, _ = marching_cubes(b_pad, level=0.5, spacing=spacing)
    s_verts, s_faces, _, _ = marching_cubes(s_pad, level=0.5, spacing=spacing)
    b_verts = b_verts - sp_arr
    s_verts = s_verts - 2.0 * sp_arr

    bone_mesh = _decimate_mesh(b_verts, b_faces, target_faces, single_component=False, smooth=False)
    skin_mesh = _decimate_mesh(s_verts, s_faces, target_faces, single_component=False, smooth=True)

    qc_ok, qc_reason = audit_skin_mesh(bone_mesh, skin_mesh)
    if not qc_ok:
        raise ValueError(f"QC failed ({qc_reason}).")

    return bone_mesh, skin_mesh


def normalize_ct_intensity(
    vol: np.ndarray,
    skin_mask: np.ndarray | None = None,
    bone_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, str]:
    """Normalize raw CT intensity to [0, 1] using HU anchors or skin/bone quantiles (OST-039)."""
    v = vol.astype(np.float32)
    is_hu = float(np.percentile(v, 1.0)) < -300.0 and float(np.percentile(v, 99.9)) > 300.0
    if is_hu:
        # Piecewise linear HU anchors: air(-1000)->0.0, soft(50)->0.2, cortical_bone(1200)->0.6, enamel(3000)->1.0
        xp = np.array([-1000.0, -200.0, 50.0, 1200.0, 3000.0], dtype=np.float32)
        fp = np.array([0.0, 0.0, 0.2, 0.6, 1.0], dtype=np.float32)
        out = np.interp(v, xp, fp).astype(np.float32)
        return np.clip(out, 0.0, 1.0), "hu_calibrated"

    # Uncalibrated micro-CT: anchor to p50(skin) -> 0.2, p95(bone) -> 0.6
    bg = float(np.percentile(v, 5.0))
    soft_ref = float(np.median(v[skin_mask])) if (skin_mask is not None and skin_mask.any()) else float(np.percentile(v, 70.0))
    bone_ref = float(np.percentile(v[bone_mask], 95.0)) if (bone_mask is not None and bone_mask.any()) else float(np.percentile(v, 99.0))
    soft_ref = max(soft_ref, bg + 1e-4)
    bone_ref = max(bone_ref, soft_ref + 1e-4)
    enamel_ref = bone_ref + (bone_ref - soft_ref)
    xp = np.array([bg, soft_ref, bone_ref, enamel_ref], dtype=np.float32)
    fp = np.array([0.0, 0.2, 0.6, 1.0], dtype=np.float32)
    out = np.interp(v, xp, fp).astype(np.float32)
    return np.clip(out, 0.0, 1.0), "relative_intensity"


def sample_density_at_world_pts(
    norm_density: np.ndarray,
    spacing: tuple[float, float, float],
    pts_world: np.ndarray,
) -> np.ndarray:
    """Trilinearly sample normalized CT density [0, 1] at world-space 3D coordinates."""
    sp = np.maximum(np.asarray(spacing, dtype=np.float32), 1e-6)
    vox_coords = (pts_world / sp[None, :]).T  # (3, N)
    vals = ndimage.map_coordinates(norm_density, vox_coords, order=1, mode="constant", cval=0.0)
    return np.clip(vals, 0.0, 1.0).astype(np.float32)


def save_qc_snapshot(
    bone_mesh: trimesh.Trimesh,
    skin_mesh: trimesh.Trimesh,
    out_png: Path,
    title: str = "",
) -> None:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    b_pts = bone_mesh.sample(3000)
    s_pts = skin_mesh.sample(3000)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    pairs = [(0, 1, "XY"), (0, 2, "XZ"), (1, 2, "YZ")]
    for ax, (i, j, lbl) in zip(axes, pairs):
        ax.scatter(s_pts[:, i], s_pts[:, j], s=1.5, c="#3b82f6", alpha=0.25, label="skin")
        ax.scatter(b_pts[:, i], b_pts[:, j], s=1.5, c="#ef4444", alpha=0.65, label="bone")
        ax.set_title(lbl)
        ax.set_aspect("equal")
        ax.axis("off")
    axes[0].legend(loc="upper right", markerscale=4)
    fig.suptitle(title or out_png.stem, fontsize=12)
    plt.tight_layout()
    plt.savefig(out_png, dpi=140)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/mvp.yaml")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    dcfg = cfg["data"]
    raw_dir = Path(dcfg["raw_dir"])
    meshes_dir = Path(dcfg["meshes_dir"])
    qc_dir = Path(dcfg["qc_dir"])
    skipped_path = Path(dcfg["skipped_log"])

    skipped_by_id: dict[str, dict[str, Any]] = {}
    if skipped_path.exists():
        for entry in json.loads(skipped_path.read_text()):
            if "id" in entry:
                skipped_by_id[str(entry["id"])] = entry

    extracted = 0
    for spec_dir in sorted(raw_dir.iterdir()):
        if not spec_dir.is_dir() or spec_dir.name.startswith("_"):
            continue
        out_spec = meshes_dir / spec_dir.name
        bone_out = out_spec / "bone.ply"
        skin_out = out_spec / "skin.ply"
        qc_out = qc_dir / f"{spec_dir.name}_qc.png"
        if bone_out.exists() and skin_out.exists() and qc_out.exists():
            extracted += 1
            continue
        try:
            vol, spacing = load_ct_volume(spec_dir)
            vol_ds, spacing_ds = downsample_volume(vol, spacing, max_dim=dcfg["max_volume_dim"])
            bone_mesh, skin_mesh = extract_pair(vol_ds, spacing_ds, target_faces=dcfg["target_faces"])
            out_spec.mkdir(parents=True, exist_ok=True)
            bone_mesh.export(bone_out)
            skin_mesh.export(skin_out)
            save_qc_snapshot(bone_mesh, skin_mesh, qc_out, title=spec_dir.name)
            extracted += 1
            print(f"[ok] {spec_dir.name}: bone={len(bone_mesh.faces)}f skin={len(skin_mesh.faces)}f")
        except Exception as exc:
            print(f"[skip] {spec_dir.name}: {exc}")
            msg = str(exc)
            qc_reason = msg.split("(", 1)[1].rstrip(").") if msg.startswith("QC failed (") else type(exc).__name__
            skipped_by_id[spec_dir.name] = {
                "id": spec_dir.name,
                "reason": f"extract:{type(exc).__name__}",
                "qc_reason": qc_reason,
                "detail": msg,
            }

    skipped_path.parent.mkdir(parents=True, exist_ok=True)
    skipped_path.write_text(json.dumps(list(skipped_by_id.values()), indent=2))
    print(f"Total extracted pairs: {extracted}")


if __name__ == "__main__":
    main()

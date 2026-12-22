"""Run osteowrap on the reposed standing Triceratops skeleton and compute per-segment mass/inertia."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes
import torch
import trimesh
from trimesh import smoothing

from src.data.traits import GENUS_TRAIT_PRIORS, encode_traits
from src.model.transformer import CLADE_TO_ID, CrossAttentionSDFTransformer
from src.visualize import export_glb


DEFAULT_DENSITY_KG_M3 = 1000.0
AIR_SAC_DISCOUNT = {
    "torso": 0.85,
    "neck_head_frill": 0.90,
}


def _regularize_inertia_diag(I_mat: np.ndarray, mass: float, min_radius: float = 0.08) -> tuple[np.ndarray, np.ndarray]:
    """Ensure 3x3 inertia tensor is SPD and satisfies the triangle inequality."""
    eigvals, eigvecs = np.linalg.eigh(I_mat)
    min_I = mass * (min_radius ** 2)
    eigvals = np.maximum(eigvals, min_I)
    # Enforce triangle inequality: I_max <= I_a + I_b - eps
    order = np.argsort(eigvals)
    i0, i1, i2 = order[0], order[1], order[2]
    if eigvals[i2] >= eigvals[i0] + eigvals[i1]:
        eigvals[i2] = 0.95 * (eigvals[i0] + eigvals[i1])
    I_reg = eigvecs @ np.diag(eigvals) @ eigvecs.T
    I_reg = 0.5 * (I_reg + I_reg.T)
    return I_reg, eigvals


def compute_standing_envelope_and_inertia(
    rig_dir: Path,
    ckpt_path: Path,
    out_glb: Path,
    grid_res: int = 64,
    clade: str = "crocodylia",
    density: float = DEFAULT_DENSITY_KG_M3,
) -> dict[str, Any]:
    """Run osteowrap on standing skeleton, slice envelope per segment, and compute mass/inertia."""
    meta_path = rig_dir / "rig_metadata.json"
    meta = json.loads(meta_path.read_text())
    skel_path = Path(meta["standing_skeleton_ply"])
    bone_mesh = trimesh.load(skel_path, force="mesh")

    centroid = bone_mesh.vertices.mean(axis=0)
    radius = float(np.linalg.norm(bone_mesh.vertices - centroid, axis=1).max())
    if radius < 1e-6:
        raise ValueError("Degenerate standing skeleton mesh with zero radius")

    b_norm = bone_mesh.copy()
    b_norm.vertices = (bone_mesh.vertices - centroid) / radius
    b_pts, b_fidx = trimesh.sample.sample_surface(b_norm, 4096)
    b_nrm = np.nan_to_num(b_norm.face_normals[b_fidx], nan=0.0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bone_in = torch.from_numpy(np.concatenate([b_pts, b_nrm], axis=-1).astype(np.float32)).unsqueeze(0).to(device)
    clade_id = torch.tensor([CLADE_TO_ID.get(clade.lower(), 0)], dtype=torch.long, device=device)
    trait_ids = torch.tensor([encode_traits(GENUS_TRAIT_PRIORS["triceratops"])], dtype=torch.long, device=device)

    model = CrossAttentionSDFTransformer().to(device)
    state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state["model_state_dict"])
    model.eval()

    grid = np.linspace(-1.55, 1.55, grid_res, dtype=np.float32)
    xx, yy, zz = np.meshgrid(grid, grid, grid, indexing="ij")
    pts_norm = np.stack([xx, yy, zz], axis=-1).reshape(-1, 3)

    preds = []
    with torch.no_grad():
        for i in range(0, len(pts_norm), 8192):
            chunk = torch.from_numpy(pts_norm[i : i + 8192]).unsqueeze(0).to(device)
            preds.append(model(bone_in, chunk, clade_ids=clade_id, trait_ids=trait_ids).squeeze(0).cpu().numpy())
    sdf_grid = np.concatenate(preds, axis=0).reshape(grid_res, grid_res, grid_res)

    if not (sdf_grid.min() < 0.0 < sdf_grid.max()):
        raise RuntimeError(f"Predicted SDF did not cross 0.0 (range [{sdf_grid.min():.4f}, {sdf_grid.max():.4f}])")

    # Extract and smooth standing envelope mesh
    verts, faces, _, _ = marching_cubes(sdf_grid, level=0.0)
    step = float((grid[-1] - grid[0]) / (grid_res - 1))
    verts_world = (verts * step + float(grid[0])) * radius + centroid
    env_mesh = trimesh.Trimesh(vertices=verts_world, faces=faces, process=True)
    smoothing.filter_taubin(env_mesh, lamb=0.5, nu=-0.53, iterations=8)

    env_ply = rig_dir / "triceratops_standing_envelope.ply"
    env_mesh.export(env_ply)
    export_glb(bone_mesh, env_mesh, out_glb)
    print(f"Exported standing envelope -> {env_ply}")
    print(f"Exported standing GLB -> {out_glb}")

    # Slice interior voxels (sdf < 0) across the 18 rigid segments via nearest-segment surface KDTree
    inside_mask = sdf_grid.reshape(-1) < 0.0
    inside_pts_world = pts_norm[inside_mask] * radius + centroid
    voxel_size = step * radius
    voxel_vol = voxel_size ** 3

    seg_names = list(meta["segments"].keys())
    sample_pts_list = []
    sample_seg_idx = []
    for idx, name in enumerate(seg_names):
        info = meta["segments"][name]
        seg_m = trimesh.load(rig_dir / info["mesh_file"], force="mesh")
        seg_m_world = seg_m.copy()
        seg_m_world.vertices = seg_m.vertices + np.array(info["origin_world"], dtype=np.float64)
        n_samp = min(max(len(seg_m_world.faces) * 2, 200), 1000)
        s_pts, _ = trimesh.sample.sample_surface(seg_m_world, n_samp)
        sample_pts_list.append(s_pts)
        sample_seg_idx.append(np.full(len(s_pts), idx, dtype=np.int32))

    all_seg_pts = np.vstack(sample_pts_list)
    all_seg_ids = np.concatenate(sample_seg_idx)
    tree = cKDTree(all_seg_pts)
    _, nn_idx = tree.query(inside_pts_world, k=1)
    voxel_seg_ids = all_seg_ids[nn_idx]

    inertial_data: dict[str, Any] = {}
    total_mass = 0.0
    total_vol = 0.0

    for idx, name in enumerate(seg_names):
        info = meta["segments"][name]
        origin = np.array(info["origin_world"], dtype=np.float64)
        seg_voxels = inside_pts_world[voxel_seg_ids == idx]
        seg_density = density * AIR_SAC_DISCOUNT.get(name, 1.0)

        if len(seg_voxels) >= 4:
            vol_m3 = float(len(seg_voxels) * voxel_vol)
            mass_kg = max(vol_m3 * seg_density, 15.0)
            com_world = seg_voxels.mean(axis=0)
            com_local = com_world - origin
            rel = seg_voxels - com_world
            m_v = mass_kg / len(seg_voxels)
            # Point-mass + voxel-cube inertia around segment CoM
            voxel_box_I = m_v * (voxel_size ** 2) / 6.0
            Ixx = float(np.sum(m_v * (rel[:, 1] ** 2 + rel[:, 2] ** 2)) + len(seg_voxels) * voxel_box_I)
            Iyy = float(np.sum(m_v * (rel[:, 0] ** 2 + rel[:, 2] ** 2)) + len(seg_voxels) * voxel_box_I)
            Izz = float(np.sum(m_v * (rel[:, 0] ** 2 + rel[:, 1] ** 2)) + len(seg_voxels) * voxel_box_I)
            Ixy = float(-np.sum(m_v * rel[:, 0] * rel[:, 1]))
            Ixz = float(-np.sum(m_v * rel[:, 0] * rel[:, 2]))
            Iyz = float(-np.sum(m_v * rel[:, 1] * rel[:, 2]))
            I_mat = np.array([[Ixx, Ixy, Ixz], [Ixy, Iyy, Iyz], [Ixz, Iyz, Izz]], dtype=np.float64)
        else:
            # Fallback to bone bounding-box estimate if segment is very thin
            b_local = np.array(info["bounds_local"], dtype=np.float64)
            ext = np.maximum(b_local[1] - b_local[0], 0.15)
            vol_m3 = float(np.prod(ext) * 0.5)
            mass_kg = max(vol_m3 * seg_density, 15.0)
            com_local = 0.5 * (b_local[0] + b_local[1])
            I_mat = np.diag([
                mass_kg * (ext[1] ** 2 + ext[2] ** 2) / 12.0,
                mass_kg * (ext[0] ** 2 + ext[2] ** 2) / 12.0,
                mass_kg * (ext[0] ** 2 + ext[1] ** 2) / 12.0,
            ])

        I_reg, eigvals = _regularize_inertia_diag(I_mat, mass_kg)
        total_mass += mass_kg
        total_vol += vol_m3

        inertial_data[name] = {
            "num_voxels": int(len(seg_voxels)),
            "volume_m3": round(vol_m3, 4),
            "density_kg_m3": round(seg_density, 1),
            "mass_kg": round(mass_kg, 2),
            "com_local": com_local.round(5).tolist(),
            "fullinertia": [
                round(float(I_reg[0, 0]), 4),
                round(float(I_reg[1, 1]), 4),
                round(float(I_reg[2, 2]), 4),
                round(float(I_reg[0, 1]), 4),
                round(float(I_reg[0, 2]), 4),
                round(float(I_reg[1, 2]), 4),
            ],
            "principal_inertia": eigvals.round(4).tolist(),
        }

    out = {
        "clade": clade,
        "grid_res": grid_res,
        "total_volume_m3": round(total_vol, 3),
        "total_mass_kg": round(total_mass, 2),
        "segments": inertial_data,
    }
    out_json = rig_dir / "inertial_properties.json"
    out_json.write_text(json.dumps(out, indent=2))
    print(f"Computed inertial properties -> {out_json} (total_mass={total_mass:.1f} kg, total_vol={total_vol:.2f} m^3)")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run osteowrap on standing Triceratops and compute segment inertia.")
    parser.add_argument("--rig-dir", type=Path, default=Path("dino_rl/assets"))
    parser.add_argument("--ckpt", type=Path, default=Path("checkpoints/osteowrap-transformer-mvp.pt"))
    parser.add_argument("--out-glb", type=Path, default=Path("outputs/triceratops_standing.glb"))
    parser.add_argument("--grid-res", type=int, default=64)
    parser.add_argument("--clade", default="crocodylia")
    parser.add_argument("--density", type=float, default=DEFAULT_DENSITY_KG_M3)
    args = parser.parse_args()
    compute_standing_envelope_and_inertia(
        args.rig_dir,
        args.ckpt,
        args.out_glb,
        grid_res=args.grid_res,
        clade=args.clade,
        density=args.density,
    )


if __name__ == "__main__":
    main()

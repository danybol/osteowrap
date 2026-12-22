"""Run segmentation, osteowrap skinning + inertia injection, MJCF build, and MuJoCo verification for Mammoth and T-rex."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from skimage.measure import marching_cubes
import torch
import trimesh
from trimesh import smoothing

from dino_rl.build_mjcf import build_mjcf
from dino_rl.inject_mass import _regularize_inertia_diag
from dino_rl.verify_mujoco import verify_standing
from src.data.traits import GENUS_TRAIT_PRIORS, encode_traits
from src.model.transformer import CLADE_TO_ID, CrossAttentionSDFTransformer
from src.visualize import _decimate_for_render, export_glb


def _canonicalize_y_neg_forward(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Rotate (-Y forward, +X right, +Z up) into (+X forward, +Y left, +Z up) with z_min = 0."""
    out = mesh.copy()
    v = mesh.vertices
    v_can = np.column_stack([-v[:, 1], v[:, 0], v[:, 2]])
    v_can[:, 2] -= v_can[:, 2].min()
    out.vertices = v_can
    return out


def _extract_submesh(mesh: trimesh.Trimesh, face_mask: np.ndarray) -> trimesh.Trimesh:
    sub = mesh.submesh([np.where(face_mask)[0]], append=True, repair=False)
    if not isinstance(sub, trimesh.Trimesh) or len(sub.faces) == 0:
        raise ValueError("Empty submesh extracted")
    return sub


def prepare_mammoth(mesh_path: Path, out_dir: Path) -> dict[str, Any]:
    """Segment standing Smithsonian Mammuthus into 18 quadruped bodies (already standing at z=0)."""
    loaded = trimesh.load(mesh_path)
    raw = loaded.to_mesh() if isinstance(loaded, trimesh.Scene) else loaded.copy()
    can = _canonicalize_y_neg_forward(raw)
    can.vertices[:, 1] -= can.vertices[:, 1].mean()

    tri_c = can.vertices[can.faces].mean(axis=1)
    x, y, z = tri_c[:, 0], tri_c[:, 1], tri_c[:, 2]

    labels = np.full(len(tri_c), "torso", dtype=object)
    # Head & tusks (anterior X >= 0.72)
    labels[x >= 0.72] = "neck_head_frill"
    # Tail (posterior thin curve X < -2.32, or tail root X < -2.05 & Z > 1.85)
    m_tail = (x < -2.32) | ((x < -2.05) & (z > 1.85))
    if np.any(m_tail):
        zt1, zt2 = np.quantile(z[m_tail], [0.33, 0.66])
        labels[m_tail & (z < zt1)] = "tail_3"
        labels[m_tail & (z >= zt1) & (z < zt2)] = "tail_2"
        labels[m_tail & (z >= zt2)] = "tail_1"

    # Pelvis & Hindlimbs (-2.15 <= X < -0.95)
    m_hind_reg = (~m_tail) & (x < -0.95)
    labels[m_hind_reg & (z >= 1.65)] = "pelvis"
    for side, cond_y in [("hl", y >= 0.0), ("hr", y < 0.0)]:
        ms = m_hind_reg & (z < 1.65) & cond_y
        labels[ms & (z >= 1.05)] = f"{side}_upper"
        labels[ms & (z >= 0.40) & (z < 1.05)] = f"{side}_lower"
        labels[ms & (z < 0.40)] = f"{side}_foot"

    # Forelimbs (-0.30 <= X < 0.72, Z < 1.55)
    m_fore_reg = (x >= -0.30) & (x < 0.72) & (z < 1.55)
    for side, cond_y in [("fl", y >= 0.0), ("fr", y < 0.0)]:
        ms = m_fore_reg & cond_y
        labels[ms & (z >= 1.00)] = f"{side}_upper"
        labels[ms & (z >= 0.40) & (z < 1.00)] = f"{side}_lower"
        labels[ms & (z < 0.40)] = f"{side}_foot"

    seg_names = [
        "pelvis", "torso", "neck_head_frill", "tail_1", "tail_2", "tail_3",
        "fl_upper", "fl_lower", "fl_foot", "fr_upper", "fr_lower", "fr_foot",
        "hl_upper", "hl_lower", "hl_foot", "hr_upper", "hr_lower", "hr_foot",
    ]
    meshes_dir = out_dir / "meshes"
    meshes_dir.mkdir(parents=True, exist_ok=True)

    seg_meshes = {name: _extract_submesh(can, labels == name) for name in seg_names}
    # Ensure each foot bottom is cleanly at z=0
    for foot in ("fl_foot", "fr_foot", "hl_foot", "hr_foot"):
        dz = float(seg_meshes[foot].vertices[:, 2].min())
        seg_meshes[foot].vertices[:, 2] -= dz

    origins = {
        "pelvis": seg_meshes["pelvis"].vertices.mean(axis=0),
        "torso": np.array([-0.80, 0.0, 2.00]),
        "neck_head_frill": np.array([0.72, 0.0, 2.00]),
        "tail_1": np.array([-2.05, 0.0, 2.10]),
        "tail_2": np.array([-2.25, 0.0, 1.75]),
        "tail_3": np.array([-2.38, 0.0, 1.30]),
    }
    for prefix in ["hl", "hr", "fl", "fr"]:
        for part in ["upper", "lower", "foot"]:
            m = seg_meshes[f"{prefix}_{part}"]
            origins[f"{prefix}_{part}"] = np.array([
                float(m.vertices[:, 0].mean()),
                float(m.vertices[:, 1].mean()),
                float(m.vertices[:, 2].max()),
            ])

    combined = trimesh.util.concatenate(list(seg_meshes.values()))
    combined_path = out_dir / "standing_skeleton.ply"
    combined.export(combined_path)

    seg_info = {}
    for name, m_w in seg_meshes.items():
        m_l = m_w.copy()
        m_l.vertices = m_w.vertices - origins[name]
        m_l.export(meshes_dir / f"{name}.stl")
        seg_info[name] = {
            "mesh_file": f"meshes/{name}.stl",
            "origin_world": origins[name].round(5).tolist(),
            "num_faces": int(len(m_l.faces)),
            "bounds_local": m_l.bounds.round(5).tolist(),
            "bounds_world": m_w.bounds.round(5).tolist(),
        }

    hierarchy = {
        "pelvis": {"parent": None},
        "torso": {"parent": "pelvis", "joint_type": "ball", "range_deg": [-15, 15]},
        "neck_head_frill": {"parent": "torso", "joint_type": "ball", "range_deg": [-25, 25]},
        "tail_1": {"parent": "pelvis", "joint_type": "ball", "range_deg": [-25, 25]},
        "tail_2": {"parent": "tail_1", "joint_type": "ball", "range_deg": [-30, 30]},
        "tail_3": {"parent": "tail_2", "joint_type": "ball", "range_deg": [-35, 35]},
        "fl_upper": {"parent": "torso", "joint_type": "hinge", "axis": [0, 1, 0], "range_deg": [-35, 35]},
        "fl_lower": {"parent": "fl_upper", "joint_type": "hinge", "axis": [0, 1, 0], "range_deg": [-45, 25]},
        "fl_foot": {"parent": "fl_lower", "joint_type": "hinge", "axis": [0, 1, 0], "range_deg": [-25, 25]},
        "fr_upper": {"parent": "torso", "joint_type": "hinge", "axis": [0, 1, 0], "range_deg": [-35, 35]},
        "fr_lower": {"parent": "fr_upper", "joint_type": "hinge", "axis": [0, 1, 0], "range_deg": [-45, 25]},
        "fr_foot": {"parent": "fr_lower", "joint_type": "hinge", "axis": [0, 1, 0], "range_deg": [-25, 25]},
        "hl_upper": {"parent": "pelvis", "joint_type": "hinge", "axis": [0, 1, 0], "range_deg": [-40, 40]},
        "hl_lower": {"parent": "hl_upper", "joint_type": "hinge", "axis": [0, 1, 0], "range_deg": [-25, 45]},
        "hl_foot": {"parent": "hl_lower", "joint_type": "hinge", "axis": [0, 1, 0], "range_deg": [-25, 25]},
        "hr_upper": {"parent": "pelvis", "joint_type": "hinge", "axis": [0, 1, 0], "range_deg": [-40, 40]},
        "hr_lower": {"parent": "hr_upper", "joint_type": "hinge", "axis": [0, 1, 0], "range_deg": [-25, 45]},
        "hr_foot": {"parent": "hr_lower", "joint_type": "hinge", "axis": [0, 1, 0], "range_deg": [-25, 25]},
    }
    meta = {
        "standing_skeleton_ply": str(combined_path),
        "segments": seg_info,
        "hierarchy": hierarchy,
        "foot_segments": ["fl_foot", "fr_foot", "hl_foot", "hr_foot"],
    }
    (out_dir / "rig_metadata.json").write_text(json.dumps(meta, indent=2))
    return meta


def prepare_trex(mesh_path: Path, out_dir: Path) -> dict[str, Any]:
    """Segment standing Smithsonian T-rex into biped bodies (pelvis, torso, head, tail_1..3, hl/hr)."""
    loaded = trimesh.load(mesh_path)
    raw = loaded.to_mesh() if isinstance(loaded, trimesh.Scene) else loaded.copy()
    can = _canonicalize_y_neg_forward(raw)
    # Center pelvis X/Y near 0
    pelvis_mask_approx = (can.vertices[:, 0] > -1.8) & (can.vertices[:, 0] < -0.4) & (can.vertices[:, 2] > 1.8)
    y_center = float(can.vertices[pelvis_mask_approx, 1].mean())
    can.vertices[:, 1] -= y_center

    tri_c = can.vertices[can.faces].mean(axis=1)
    x, y, z = tri_c[:, 0], tri_c[:, 1], tri_c[:, 2]

    labels = np.full(len(tri_c), "torso", dtype=object)
    # Neck & skull (anterior X >= 1.25)
    labels[x >= 1.25] = "neck_head_frill"
    # Tail (posterior X < -1.85)
    labels[x < -4.90] = "tail_3"
    labels[(x >= -4.90) & (x < -3.30)] = "tail_2"
    labels[(x >= -3.30) & (x < -1.85)] = "tail_1"
    # Pelvis & Hindlimbs (-1.85 <= X < -0.25)
    m_pelvis_reg = (x >= -1.85) & (x < -0.25)
    labels[m_pelvis_reg & (z >= 1.80)] = "pelvis"

    y_mid_hind = float(np.median(y[m_pelvis_reg & (z < 1.80)]))
    for side, cond_y in [("hl", y >= y_mid_hind), ("hr", y < y_mid_hind)]:
        ms = m_pelvis_reg & (z < 1.80) & cond_y
        labels[ms & (z >= 1.20)] = f"{side}_upper"
        labels[ms & (z >= 0.55) & (z < 1.20)] = f"{side}_lower"
        labels[ms & (z < 0.55)] = f"{side}_foot"

    seg_names = [
        "pelvis", "torso", "neck_head_frill", "tail_1", "tail_2", "tail_3",
        "hl_upper", "hl_lower", "hl_foot", "hr_upper", "hr_lower", "hr_foot",
    ]
    meshes_dir = out_dir / "meshes"
    meshes_dir.mkdir(parents=True, exist_ok=True)
    seg_meshes = {name: _extract_submesh(can, labels == name) for name in seg_names}

    # Note: T-rex left leg (hl) is lifted in a walking stride (z_min ~ 0.95m); lower it gently onto z=0 for static standing
    for side in ("hl", "hr"):
        z_foot_min = float(seg_meshes[f"{side}_foot"].vertices[:, 2].min())
        if z_foot_min > 0.05:
            seg_meshes[f"{side}_foot"].vertices[:, 2] -= z_foot_min
            seg_meshes[f"{side}_lower"].vertices[:, 2] -= 0.70 * z_foot_min
            seg_meshes[f"{side}_upper"].vertices[:, 2] -= 0.30 * z_foot_min
        else:
            seg_meshes[f"{side}_foot"].vertices[:, 2] -= z_foot_min

    # Straighten curved tail slightly in Y so CoM stays centered on Y=0
    tail_pivot = np.array([-1.85, 0.0, 2.75])
    tail_yaw = Rotation.from_euler("z", 22.0, degrees=True)
    for tname in ("tail_1", "tail_2", "tail_3"):
        seg_meshes[tname].vertices = tail_yaw.apply(seg_meshes[tname].vertices - tail_pivot) + tail_pivot

    origins = {
        "pelvis": seg_meshes["pelvis"].vertices.mean(axis=0),
        "torso": np.array([-0.25, 0.0, 2.55]),
        "neck_head_frill": np.array([1.25, 0.0, 2.35]),
        "tail_1": tail_pivot,
        "tail_2": np.array([-3.30, float(seg_meshes["tail_1"].vertices[:, 1].mean()), float(seg_meshes["tail_1"].vertices[:, 2].mean())]),
        "tail_3": np.array([-4.90, float(seg_meshes["tail_2"].vertices[:, 1].mean()), float(seg_meshes["tail_2"].vertices[:, 2].mean())]),
    }
    for prefix in ["hl", "hr"]:
        for part in ["upper", "lower", "foot"]:
            m = seg_meshes[f"{prefix}_{part}"]
            origins[f"{prefix}_{part}"] = np.array([
                float(m.vertices[:, 0].mean()),
                float(m.vertices[:, 1].mean()),
                float(m.vertices[:, 2].max()),
            ])

    combined = trimesh.util.concatenate(list(seg_meshes.values()))
    combined_path = out_dir / "standing_skeleton.ply"
    combined.export(combined_path)

    seg_info = {}
    for name, m_w in seg_meshes.items():
        m_l = m_w.copy()
        m_l.vertices = m_w.vertices - origins[name]
        m_l.export(meshes_dir / f"{name}.stl")
        seg_info[name] = {
            "mesh_file": f"meshes/{name}.stl",
            "origin_world": origins[name].round(5).tolist(),
            "num_faces": int(len(m_l.faces)),
            "bounds_local": m_l.bounds.round(5).tolist(),
            "bounds_world": m_w.bounds.round(5).tolist(),
        }

    hierarchy = {
        "pelvis": {"parent": None},
        "torso": {"parent": "pelvis", "joint_type": "ball", "range_deg": [-15, 15]},
        "neck_head_frill": {"parent": "torso", "joint_type": "ball", "range_deg": [-25, 25]},
        "tail_1": {"parent": "pelvis", "joint_type": "ball", "range_deg": [-25, 25]},
        "tail_2": {"parent": "tail_1", "joint_type": "ball", "range_deg": [-30, 30]},
        "tail_3": {"parent": "tail_2", "joint_type": "ball", "range_deg": [-35, 35]},
        "hl_upper": {"parent": "pelvis", "joint_type": "hinge", "axis": [0, 1, 0], "range_deg": [-40, 40]},
        "hl_lower": {"parent": "hl_upper", "joint_type": "hinge", "axis": [0, 1, 0], "range_deg": [-25, 45]},
        "hl_foot": {"parent": "hl_lower", "joint_type": "hinge", "axis": [0, 1, 0], "range_deg": [-25, 25]},
        "hr_upper": {"parent": "pelvis", "joint_type": "hinge", "axis": [0, 1, 0], "range_deg": [-40, 40]},
        "hr_lower": {"parent": "hr_upper", "joint_type": "hinge", "axis": [0, 1, 0], "range_deg": [-25, 45]},
        "hr_foot": {"parent": "hr_lower", "joint_type": "hinge", "axis": [0, 1, 0], "range_deg": [-25, 25]},
    }
    meta = {
        "standing_skeleton_ply": str(combined_path),
        "segments": seg_info,
        "hierarchy": hierarchy,
        "foot_segments": ["hl_foot", "hr_foot"],
    }
    (out_dir / "rig_metadata.json").write_text(json.dumps(meta, indent=2))
    return meta


def skin_and_render(
    species: str,
    rig_dir: Path,
    ckpt_path: Path,
    clade: str,
    traits: dict[str, str],
    grid_res: int = 80,
) -> dict[str, Any]:
    """Run osteowrap, compute inertia, build MJCF, verify MuJoCo, and render tight 4-view PNG."""
    meta = json.loads((rig_dir / "rig_metadata.json").read_text())
    bone_mesh = trimesh.load(meta["standing_skeleton_ply"], force="mesh")
    centroid = bone_mesh.vertices.mean(axis=0)
    radius = float(np.linalg.norm(bone_mesh.vertices - centroid, axis=1).max())

    b_norm = bone_mesh.copy()
    b_norm.vertices = (bone_mesh.vertices - centroid) / radius
    b_pts, b_fidx = trimesh.sample.sample_surface(b_norm, 4096)
    b_nrm = np.nan_to_num(b_norm.face_normals[b_fidx], nan=0.0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bone_in = torch.from_numpy(np.concatenate([b_pts, b_nrm], axis=-1).astype(np.float32)).unsqueeze(0).to(device)
    clade_id = torch.tensor([CLADE_TO_ID.get(clade.lower(), 0)], dtype=torch.long, device=device)
    trait_ids = torch.tensor([encode_traits(traits)], dtype=torch.long, device=device)

    model = CrossAttentionSDFTransformer().to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device)["model_state_dict"])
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

    verts, faces, _, _ = marching_cubes(sdf_grid, level=0.0)
    step = float((grid[-1] - grid[0]) / (grid_res - 1))
    verts_world = (verts * step + float(grid[0])) * radius + centroid
    env_mesh = trimesh.Trimesh(vertices=verts_world, faces=faces, process=True)
    smoothing.filter_taubin(env_mesh, lamb=0.5, nu=-0.53, iterations=8)

    env_ply = rig_dir / "standing_envelope.ply"
    env_mesh.export(env_ply)
    out_glb = Path(f"outputs/{species}_standing.glb")
    export_glb(bone_mesh, env_mesh, out_glb)

    # Mass & inertia slicing
    inside_pts_world = pts_norm[sdf_grid.reshape(-1) < 0.0] * radius + centroid
    voxel_size = step * radius
    voxel_vol = voxel_size ** 3

    seg_names = list(meta["segments"].keys())
    s_pts_list, s_ids_list = [], []
    for idx, name in enumerate(seg_names):
        info = meta["segments"][name]
        sm = trimesh.load(rig_dir / info["mesh_file"], force="mesh")
        sm.vertices = sm.vertices + np.array(info["origin_world"], dtype=np.float64)
        sp, _ = trimesh.sample.sample_surface(sm, min(max(len(sm.faces) * 2, 200), 1000))
        s_pts_list.append(sp)
        s_ids_list.append(np.full(len(sp), idx, dtype=np.int32))
    _, nn_idx = cKDTree(np.vstack(s_pts_list)).query(inside_pts_world, k=1)
    voxel_seg_ids = np.concatenate(s_ids_list)[nn_idx]

    air_sac = {"torso": 0.85, "neck_head_frill": 0.90}
    inert_segs = {}
    total_mass, total_vol = 0.0, 0.0
    for idx, name in enumerate(seg_names):
        info = meta["segments"][name]
        origin = np.array(info["origin_world"], dtype=np.float64)
        sv = inside_pts_world[voxel_seg_ids == idx]
        dens = 1000.0 * air_sac.get(name, 1.0)
        if len(sv) >= 4:
            vol = float(len(sv) * voxel_vol)
            mass = max(vol * dens, 15.0)
            com_w = sv.mean(axis=0)
            com_l = com_w - origin
            rel = sv - com_w
            mv = mass / len(sv)
            box_i = mv * (voxel_size ** 2) / 6.0
            Ixx = float(np.sum(mv * (rel[:, 1] ** 2 + rel[:, 2] ** 2)) + len(sv) * box_i)
            Iyy = float(np.sum(mv * (rel[:, 0] ** 2 + rel[:, 2] ** 2)) + len(sv) * box_i)
            Izz = float(np.sum(mv * (rel[:, 0] ** 2 + rel[:, 1] ** 2)) + len(sv) * box_i)
            Ixy = float(-np.sum(mv * rel[:, 0] * rel[:, 1]))
            Ixz = float(-np.sum(mv * rel[:, 0] * rel[:, 2]))
            Iyz = float(-np.sum(mv * rel[:, 1] * rel[:, 2]))
            Imat = np.array([[Ixx, Ixy, Ixz], [Ixy, Iyy, Iyz], [Ixz, Iyz, Izz]])
        else:
            bl = np.array(info["bounds_local"])
            ext = np.maximum(bl[1] - bl[0], 0.15)
            vol = float(np.prod(ext) * 0.5)
            mass = max(vol * dens, 15.0)
            com_l = 0.5 * (bl[0] + bl[1])
            Imat = np.diag([mass * (ext[1]**2 + ext[2]**2)/12, mass * (ext[0]**2 + ext[2]**2)/12, mass * (ext[0]**2 + ext[1]**2)/12])
        Ireg, eig = _regularize_inertia_diag(Imat, mass)
        total_mass += mass
        total_vol += vol
        inert_segs[name] = {
            "num_voxels": int(len(sv)),
            "volume_m3": round(vol, 4),
            "density_kg_m3": round(dens, 1),
            "mass_kg": round(mass, 2),
            "com_local": com_l.round(5).tolist(),
            "fullinertia": [round(float(v), 4) for v in [Ireg[0,0], Ireg[1,1], Ireg[2,2], Ireg[0,1], Ireg[0,2], Ireg[1,2]]],
            "principal_inertia": eig.round(4).tolist(),
        }

    (rig_dir / "inertial_properties.json").write_text(json.dumps({
        "clade": clade, "grid_res": grid_res,
        "total_volume_m3": round(total_vol, 3), "total_mass_kg": round(total_mass, 2),
        "segments": inert_segs,
    }, indent=2))

    xml_path = rig_dir / f"{species}.xml"
    build_mjcf(rig_dir, xml_path)
    mj_report = verify_standing(xml_path, Path(f"outputs/{species}_mujoco_standing.png"), duration_s=5.0)

    # Render tight 4-view skinned showcase PNG
    b_r = _decimate_for_render(bone_mesh, max_faces=14000)
    s_r = _decimate_for_render(env_mesh, max_faces=14000)
    light = np.array([0.4, 0.5, 0.77]); light /= np.linalg.norm(light)
    b_tris = b_r.vertices[b_r.faces]
    b_sh = np.clip(0.35 + 0.65 * np.abs(b_r.face_normals @ light), 0.25, 1.0)
    b_col = np.column_stack([0.92*b_sh, 0.85*b_sh, 0.72*b_sh, np.ones(len(b_sh))])
    s_tris = s_r.vertices[s_r.faces]
    s_sh = np.clip(0.35 + 0.65 * np.abs(s_r.face_normals @ light), 0.25, 1.0)
    s_col = np.column_stack([0.52*s_sh, 0.72*s_sh, 0.90*s_sh, np.full(len(s_sh), 0.36)])
    all_v = np.vstack([s_r.vertices, b_r.vertices])
    c = all_v.mean(0)
    span = (all_v.max(0) - all_v.min(0)).max() * 0.36

    views = [(10, -88, "Side Profile"), (18, -45, "3/4 Isometric Cutaway"), (10, 0, "Front View"), (75, -90, "Top-Down View")]
    fig = plt.figure(figsize=(14, 11), facecolor="#0f172a")
    for idx, (el, az, lbl) in enumerate(views, 1):
        ax = fig.add_subplot(2, 2, idx, projection="3d", facecolor="#0f172a")
        ax.add_collection3d(Poly3DCollection(b_tris, facecolors=b_col, linewidths=0.0))
        ax.add_collection3d(Poly3DCollection(s_tris, facecolors=s_col, linewidths=0.0))
        ax.set_xlim(c[0]-span, c[0]+span); ax.set_ylim(c[1]-span, c[1]+span); ax.set_zlim(c[2]-span, c[2]+span)
        ax.view_init(elev=el, azim=az); ax.set_box_aspect([1,1,1]); ax.set_axis_off()
        ax.set_title(lbl, fontsize=12, color="#f1f5f9", pad=2)
    fig.suptitle(f"Smithsonian {species.title()} — OsteoWrap 80³ Skinning ({total_mass:,.0f} kg, {total_vol:.2f} m³)", color="#f8fafc", fontsize=14, y=0.98)
    plt.subplots_adjust(left=0.01, right=0.99, top=0.93, bottom=0.01, wspace=0.02, hspace=0.05)
    out_png = Path(f"outputs/{species}_standing_skinned.png")
    plt.savefig(out_png, dpi=180, facecolor="#0f172a")
    plt.close(fig)
    print(f"[{species}] DONE: mass={total_mass:.1f} kg, vol={total_vol:.2f} m^3, mujoco_stable={mj_report['stable']}, png={out_png}")
    return {"total_mass_kg": total_mass, "total_vol_m3": total_vol, "mujoco": mj_report, "png": str(out_png), "glb": str(out_glb), "xml": str(xml_path)}


def main() -> None:
    ckpt = Path("checkpoints/osteowrap-transformer-mvp.pt")

    print("=== Processing Mammoth ===")
    m_dir = Path("dino_rl/assets/mammoth")
    prepare_mammoth(Path("dino_rl/assets/smithsonian_mammuthus.glb"), m_dir)
    mammoth_traits = {"habitat": "terrestrial", "climate": "temperate", "diet": "herbivore", "posture": "quadruped", "size_tier": "giant"}
    skin_and_render("mammoth", m_dir, ckpt, clade="mammalia", traits=mammoth_traits, grid_res=80)

    print("=== Processing T-rex ===")
    t_dir = Path("dino_rl/assets/trex")
    prepare_trex(Path("dino_rl/assets/smithsonian_trex.glb"), t_dir)
    skin_and_render("trex", t_dir, ckpt, clade="crocodylia", traits=GENUS_TRAIT_PRIORS["tyrannosaurus"], grid_res=80)


if __name__ == "__main__":
    main()

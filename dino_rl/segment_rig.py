"""Segment the Smithsonian Triceratops horridus skeleton into 18 rigid bodies and repose to standing (z=0)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation


SEGMENT_NAMES = [
    "pelvis",
    "torso",
    "neck_head_frill",
    "tail_1",
    "tail_2",
    "tail_3",
    "fl_upper",
    "fl_lower",
    "fl_foot",
    "fr_upper",
    "fr_lower",
    "fr_foot",
    "hl_upper",
    "hl_lower",
    "hl_foot",
    "hr_upper",
    "hr_lower",
    "hr_foot",
]


def _stand_up_smithsonian(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Rotate the lying-down Smithsonian Triceratops upright into (+X forward, +Y left, +Z up)."""
    out = mesh.copy()
    v = mesh.vertices
    v_up = np.column_stack([-v[:, 1], -v[:, 2], v[:, 0]])
    v_up[:, 2] -= v_up[:, 2].min()
    v_up[:, 1] -= v_up[:, 1].mean()
    out.vertices = v_up
    return out


def _assign_face_segments(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Assign each triangle face of the upright Smithsonian Triceratops to one of the 18 segments."""
    tri_centers = vertices[faces].mean(axis=1)
    x = tri_centers[:, 0]
    y = tri_centers[:, 1]
    z = tri_centers[:, 2]

    labels = np.full(len(tri_centers), "torso", dtype=object)

    # 1. Neck, Head & Frill (anterior X >= 1.78, or cervical neck X >= 1.55 & Z >= 1.05)
    m_head = (x >= 1.78) | ((x >= 1.55) & (z >= 1.05))
    labels[m_head] = "neck_head_frill"

    # 2. Tail (posterior X < -0.70 and Z >= 1.15, or X < -1.45)
    m_tail = (x < -1.45) | ((x < -0.70) & (z >= 1.35))
    labels[m_tail & (x < -1.75)] = "tail_3"
    labels[m_tail & (x >= -1.75) & (x < -1.25)] = "tail_2"
    labels[m_tail & (x >= -1.25)] = "tail_1"

    # 3. Pelvis & Hindlimbs (-1.45 <= X < 0.25, not tail)
    m_pelvis_region = (~m_tail) & (x < 0.25)
    m_hind_limb = m_pelvis_region & (z < 1.58)
    labels[m_pelvis_region & (z >= 1.58)] = "pelvis"

    y_mid_hind = float(np.median(y[m_hind_limb])) if np.any(m_hind_limb) else 0.0
    for side, cond_y in [("hl", y >= y_mid_hind), ("hr", y < y_mid_hind)]:
        m_side = m_hind_limb & cond_y
        labels[m_side & (z >= 1.15)] = f"{side}_upper"
        labels[m_side & (z >= 0.80) & (z < 1.15)] = f"{side}_lower"
        labels[m_side & (z < 0.80)] = f"{side}_foot"

    # 4. Forelimbs (0.25 <= X < 1.78, Z < 1.15, not head)
    m_fore_limb = (~m_head) & (x >= 0.25) & (z < 1.15)
    y_mid_fore = float(np.median(y[m_fore_limb])) if np.any(m_fore_limb) else 0.0
    for side, cond_y in [("fl", y >= y_mid_fore), ("fr", y < y_mid_fore)]:
        m_side = m_fore_limb & cond_y
        labels[m_side & (z >= 0.72)] = f"{side}_upper"
        labels[m_side & (z >= 0.36) & (z < 0.72)] = f"{side}_lower"
        labels[m_side & (z < 0.36)] = f"{side}_foot"

    return labels


def _extract_submesh(mesh: trimesh.Trimesh, face_mask: np.ndarray) -> trimesh.Trimesh:
    sub = mesh.submesh([np.where(face_mask)[0]], append=True, repair=False)
    if not isinstance(sub, trimesh.Trimesh) or len(sub.faces) == 0:
        raise ValueError("Empty submesh extracted during segmentation")
    return sub


def _rotate_around_pivot(pts: np.ndarray, pivot: np.ndarray, rot: Rotation) -> np.ndarray:
    return rot.apply(pts - pivot) + pivot


def segment_and_repose(
    mesh_path: Path,
    out_dir: Path,
    scale: float = 1.0,
) -> dict[str, Any]:
    """Segment Smithsonian Triceratops into 18 rigid bodies and repose into standing stance (z=0)."""
    loaded = trimesh.load(mesh_path)
    raw_mesh = loaded.to_mesh() if isinstance(loaded, trimesh.Scene) else loaded.copy()
    if scale != 1.0:
        raw_mesh.vertices = raw_mesh.vertices * scale

    upright = _stand_up_smithsonian(raw_mesh)
    face_labels = _assign_face_segments(upright.vertices, upright.faces)

    meshes_dir = out_dir / "meshes"
    meshes_dir.mkdir(parents=True, exist_ok=True)

    seg_meshes: dict[str, trimesh.Trimesh] = {}
    for name in SEGMENT_NAMES:
        mask = face_labels == name
        if not np.any(mask):
            raise RuntimeError(f"Segment '{name}' has 0 faces!")
        seg_meshes[name] = _extract_submesh(upright, mask)

    # --- Repose from lying-on-side museum pose to balanced quadrupedal standing (z=0) ---
    # 1. Lift tail up (+28 deg around Y at pelvis-tail pivot) so it balances horizontally
    tail_pivot = np.array([-0.70, 0.0, 2.15], dtype=np.float64)
    tail_rot = Rotation.from_euler("y", 28.0, degrees=True)
    for tname in ["tail_1", "tail_2", "tail_3"]:
        seg_meshes[tname].vertices = _rotate_around_pivot(seg_meshes[tname].vertices, tail_pivot, tail_rot)

    # 2. Lift neck/head/frill up (-22 deg around Y at cervical pivot) so head is alert & off ground
    cervical_pivot = np.array([1.75, 0.0, 1.45], dtype=np.float64)
    head_rot = Rotation.from_euler("y", -22.0, degrees=True)
    seg_meshes["neck_head_frill"].vertices = _rotate_around_pivot(
        seg_meshes["neck_head_frill"].vertices, cervical_pivot, head_rot
    )

    # 3. Swing hindlimbs forward (-32 deg around Y at hip) and plant hindfeet at z = 0
    for side, y_sign in [("hl", 1.0), ("hr", -1.0)]:
        hip_pivot = np.array([-0.20, y_sign * 0.45, 1.65], dtype=np.float64)
        hind_rot = Rotation.from_euler("y", -32.0, degrees=True)
        for part in ["upper", "lower", "foot"]:
            m = seg_meshes[f"{side}_{part}"]
            m.vertices = _rotate_around_pivot(m.vertices, hip_pivot, hind_rot)
        dy = y_sign * 0.48 - float(seg_meshes[f"{side}_upper"].vertices[:, 1].mean())
        for part in ["upper", "lower", "foot"]:
            seg_meshes[f"{side}_{part}"].vertices[:, 1] += dy
        z_foot_min = float(seg_meshes[f"{side}_foot"].vertices[:, 2].min())
        seg_meshes[f"{side}_foot"].vertices[:, 2] -= z_foot_min
        seg_meshes[f"{side}_lower"].vertices[:, 2] -= 0.65 * z_foot_min
        seg_meshes[f"{side}_upper"].vertices[:, 2] -= 0.25 * z_foot_min

    # 4. Align forelimbs squarely under shoulders (-10 deg around Y) and plant forefeet at z = 0
    for side, y_sign in [("fl", 1.0), ("fr", -1.0)]:
        sh_pivot = np.array([0.95, y_sign * 0.50, 1.25], dtype=np.float64)
        fore_rot = Rotation.from_euler("y", -10.0, degrees=True)
        for part in ["upper", "lower", "foot"]:
            m = seg_meshes[f"{side}_{part}"]
            m.vertices = _rotate_around_pivot(m.vertices, sh_pivot, fore_rot)
        dy = y_sign * 0.52 - float(seg_meshes[f"{side}_upper"].vertices[:, 1].mean())
        for part in ["upper", "lower", "foot"]:
            seg_meshes[f"{side}_{part}"].vertices[:, 1] += dy
        z_foot_min = float(seg_meshes[f"{side}_foot"].vertices[:, 2].min())
        seg_meshes[f"{side}_foot"].vertices[:, 2] -= z_foot_min
        seg_meshes[f"{side}_lower"].vertices[:, 2] -= 0.65 * z_foot_min
        seg_meshes[f"{side}_upper"].vertices[:, 2] -= 0.25 * z_foot_min

    # Body origins (joint pivots in world frame)
    body_origins_world: dict[str, np.ndarray] = {
        "pelvis": seg_meshes["pelvis"].vertices.mean(axis=0),
        "torso": np.array([0.25, 0.0, 2.00], dtype=np.float64),
        "neck_head_frill": cervical_pivot,
        "tail_1": tail_pivot,
        "tail_2": np.array([seg_meshes["tail_1"].vertices[:, 0].min(), 0.0, float(seg_meshes["tail_1"].vertices[:, 2].mean())]),
        "tail_3": np.array([seg_meshes["tail_2"].vertices[:, 0].min(), 0.0, float(seg_meshes["tail_2"].vertices[:, 2].mean())]),
    }
    for prefix in ["hl", "hr", "fl", "fr"]:
        u_m = seg_meshes[f"{prefix}_upper"]
        l_m = seg_meshes[f"{prefix}_lower"]
        f_m = seg_meshes[f"{prefix}_foot"]
        body_origins_world[f"{prefix}_upper"] = np.array([float(u_m.vertices[:, 0].mean()), float(u_m.vertices[:, 1].mean()), float(u_m.vertices[:, 2].max())])
        body_origins_world[f"{prefix}_lower"] = np.array([float(l_m.vertices[:, 0].mean()), float(l_m.vertices[:, 1].mean()), float(l_m.vertices[:, 2].max())])
        body_origins_world[f"{prefix}_foot"] = np.array([float(f_m.vertices[:, 0].mean()), float(f_m.vertices[:, 1].mean()), float(f_m.vertices[:, 2].max())])

    combined_standing = trimesh.util.concatenate(list(seg_meshes.values()))
    combined_path = out_dir / "triceratops_standing_skeleton.ply"
    combined_standing.export(combined_path)

    segment_info: dict[str, Any] = {}
    for name in SEGMENT_NAMES:
        m_world = seg_meshes[name]
        origin = body_origins_world[name]
        m_local = m_world.copy()
        m_local.vertices = m_world.vertices - origin
        stl_path = meshes_dir / f"{name}.stl"
        m_local.export(stl_path)

        segment_info[name] = {
            "mesh_file": f"meshes/{name}.stl",
            "origin_world": origin.round(5).tolist(),
            "num_faces": int(len(m_local.faces)),
            "bounds_local": m_local.bounds.round(5).tolist(),
            "bounds_world": m_world.bounds.round(5).tolist(),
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

    metadata = {
        "scale": scale,
        "standing_skeleton_ply": str(combined_path),
        "segments": segment_info,
        "hierarchy": hierarchy,
        "foot_segments": ["fl_foot", "fr_foot", "hl_foot", "hr_foot"],
    }
    meta_path = out_dir / "rig_metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2))
    print(f"Segmented 18 bodies from Smithsonian Triceratops -> {meshes_dir}")
    print(f"Exported standing skeleton -> {combined_path}")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Segment and repose Smithsonian Triceratops to standing pose.")
    parser.add_argument("--mesh", type=Path, default=Path("dino_rl/assets/triceratops_smithsonian.glb"))
    parser.add_argument("--out-dir", type=Path, default=Path("dino_rl/assets"))
    parser.add_argument("--scale", type=float, default=1.0)
    args = parser.parse_args()
    segment_and_repose(args.mesh, args.out_dir, scale=args.scale)


if __name__ == "__main__":
    main()

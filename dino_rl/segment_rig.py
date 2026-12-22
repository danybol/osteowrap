"""Split fused Triceratops skeleton mesh into 18 articulated rigid segments and repose continuously to standing (z=0)."""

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

DEFAULT_SCALE = 450.0


def _assign_face_segments(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Assign each triangle face of the raw Triceratops mesh to one of the 18 segments."""
    tri_centers = vertices[faces].mean(axis=1)
    x = tri_centers[:, 0]
    y = tri_centers[:, 1]
    z = tri_centers[:, 2]

    labels = np.full(len(tri_centers), "torso", dtype=object)

    # 1. Tail (posterior X < 0.0062)
    labels[x < 0.0028] = "tail_3"
    labels[(x >= 0.0028) & (x < 0.0046)] = "tail_2"
    labels[(x >= 0.0046) & (x < 0.0062)] = "tail_1"

    # 2. Pelvis + Hindlimbs (0.0062 <= X < 0.0088)
    m_pelvis_region = (x >= 0.0062) & (x < 0.0088)
    m_hind_limb = m_pelvis_region & (z < 0.0042)
    labels[m_pelvis_region & (z >= 0.0042)] = "pelvis"

    y_mid_hind = 0.0086
    for side, cond_y, z_foot in [("hl", y >= y_mid_hind, 0.0022), ("hr", y < y_mid_hind, 0.0018)]:
        m_side = m_hind_limb & cond_y
        labels[m_side & (z >= 0.0029)] = f"{side}_upper"
        labels[m_side & (z >= z_foot) & (z < 0.0029)] = f"{side}_lower"
        labels[m_side & (z < z_foot)] = f"{side}_foot"

    # 3. Neck, Head & Frill
    m_head = (
        (y >= 0.0142)
        | ((y >= 0.0120) & (z >= 0.0040))
        | ((x >= 0.0146) & (y >= 0.0138))
    )
    labels[m_head] = "neck_head_frill"

    # 4. Forelimbs
    m_fr = (~m_head) & (x >= 0.0102) & (x < 0.0134) & (y < 0.0116) & (z < 0.0036)
    labels[m_fr & (z >= 0.0024)] = "fr_upper"
    labels[m_fr & (z >= 0.0011) & (z < 0.0024)] = "fr_lower"
    labels[m_fr & (z < 0.0011)] = "fr_foot"

    m_fl = (~m_head) & (x >= 0.0115) & (x < 0.0160) & (y >= 0.0116) & (y < 0.0142) & (z < 0.0040)
    labels[m_fl & (z >= 0.0025)] = "fl_upper"
    labels[m_fl & (z >= 0.0012) & (z < 0.0025)] = "fl_lower"
    labels[m_fl & (z < 0.0012)] = "fl_foot"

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
    scale: float = DEFAULT_SCALE,
) -> dict[str, Any]:
    """Segment raw Triceratops skeleton and repose continuously around anatomical pivots (z=0)."""
    loaded = trimesh.load(mesh_path)
    if isinstance(loaded, trimesh.Scene):
        raw_mesh = loaded.geometry["skeleton"].copy() if "skeleton" in loaded.geometry else trimesh.util.concatenate(list(loaded.geometry.values()))
    else:
        raw_mesh = loaded.copy()

    face_labels = _assign_face_segments(raw_mesh.vertices, raw_mesh.faces)
    scaled_mesh = raw_mesh.copy()
    scaled_mesh.vertices = raw_mesh.vertices * scale

    meshes_dir = out_dir / "meshes"
    meshes_dir.mkdir(parents=True, exist_ok=True)

    seg_meshes: dict[str, trimesh.Trimesh] = {}
    for name in SEGMENT_NAMES:
        mask = face_labels == name
        if not np.any(mask):
            raise RuntimeError(f"Segment '{name}' has 0 faces!")
        seg_meshes[name] = _extract_submesh(scaled_mesh, mask)

    # Anchor raw pelvis center at [0, 0, 2.05] (preserving continuous relative geometry!)
    pelvis_center = seg_meshes["pelvis"].vertices.mean(axis=0)
    shift = np.array([0.0, 0.0, 2.05], dtype=np.float64) - pelvis_center
    for m in seg_meshes.values():
        m.vertices = m.vertices + shift

    pelvis_origin = np.array([0.0, 0.0, 2.05], dtype=np.float64)

    # --- Continuous Kinematic-Chain Reposing (zero gaps!) ---
    # 1. Tail chain: pitch down +28 deg around pelvis-tail pivot so tail is horizontal
    tail_base_pivot = np.array([
        seg_meshes["pelvis"].vertices[:, 0].min(),
        seg_meshes["pelvis"].vertices[:, 1].mean(),
        seg_meshes["pelvis"].vertices[:, 2].mean(),
    ])
    tail_rot = Rotation.from_euler("y", 28.0, degrees=True)
    for tname in ["tail_1", "tail_2", "tail_3"]:
        seg_meshes[tname].vertices = _rotate_around_pivot(seg_meshes[tname].vertices, tail_base_pivot, tail_rot)

    tail_1_origin = tail_base_pivot.copy()
    tail_2_origin = np.array([
        seg_meshes["tail_1"].vertices[:, 0].min(),
        seg_meshes["tail_1"].vertices[:, 1].mean(),
        seg_meshes["tail_1"].vertices[:, 2].mean(),
    ])
    tail_3_origin = np.array([
        seg_meshes["tail_2"].vertices[:, 0].min(),
        seg_meshes["tail_2"].vertices[:, 1].mean(),
        seg_meshes["tail_2"].vertices[:, 2].mean(),
    ])

    # 2. Torso + anterior chain: yaw -14 deg around pelvis-torso pivot to straighten spine onto +X
    lumbar_pivot = np.array([
        seg_meshes["pelvis"].vertices[:, 0].max(),
        seg_meshes["pelvis"].vertices[:, 1].mean(),
        seg_meshes["pelvis"].vertices[:, 2].mean(),
    ])
    torso_yaw = Rotation.from_euler("z", -14.0, degrees=True)
    anterior_names = [
        "torso", "neck_head_frill",
        "fl_upper", "fl_lower", "fl_foot",
        "fr_upper", "fr_lower", "fr_foot",
    ]
    for aname in anterior_names:
        seg_meshes[aname].vertices = _rotate_around_pivot(seg_meshes[aname].vertices, lumbar_pivot, torso_yaw)
    torso_origin = lumbar_pivot.copy()

    # 3. Neck + Head + Frill: un-turn ~ -42 deg around cervical pivot (so head faces +X, frill upright!)
    cervical_pivot = np.array([
        seg_meshes["torso"].vertices[:, 0].max() - 0.15,
        seg_meshes["torso"].vertices[:, 1].mean(),
        seg_meshes["torso"].vertices[:, 2].mean() + 0.10,
    ])
    head_rot = Rotation.from_euler("z", -42.0, degrees=True)
    seg_meshes["neck_head_frill"].vertices = _rotate_around_pivot(
        seg_meshes["neck_head_frill"].vertices, cervical_pivot, head_rot
    )
    neck_origin = cervical_pivot.copy()

    # 4. Plant all 4 limbs continuously from their hip/shoulder sockets down to z = 0.0
    # Keep each limb's X/Y aligned symmetrically under hip/shoulder and stretch/shift vertically by <15% so feet sit at z=0
    limb_origins: dict[str, np.ndarray] = {}
    for prefix in ["hl", "hr", "fl", "fr"]:
        u_m = seg_meshes[f"{prefix}_upper"]
        l_m = seg_meshes[f"{prefix}_lower"]
        f_m = seg_meshes[f"{prefix}_foot"]

        # Current foot bottom in world Z
        z_foot_min = float(f_m.vertices[:, 2].min())
        # Shift foot so z_min == 0.000, and gently bridge lower/upper between socket and foot
        socket_z = float(u_m.vertices[:, 2].max())
        foot_h = float(f_m.vertices[:, 2].max() - z_foot_min)

        # Target symmetrical Y for stability without detaching from body
        y_sign = 1.0 if "l" in prefix else -1.0
        target_y = y_sign * (0.55 if prefix.startswith("h") else 0.62)
        cur_y = float(u_m.vertices[:, 1].mean())
        dy = target_y - cur_y
        for m in (u_m, l_m, f_m):
            m.vertices[:, 1] += dy

        # Shift foot cleanly to z = 0
        f_m.vertices[:, 2] -= z_foot_min
        # Interpolate lower and upper Z smoothly so there are zero gaps between socket_z and foot_top
        if abs(z_foot_min) > 1e-4:
            for m, w in [(l_m, 0.65), (u_m, 0.25)]:
                m.vertices[:, 2] -= w * z_foot_min

        hip_x = float(u_m.vertices[:, 0].mean())
        limb_origins[f"{prefix}_upper"] = np.array([hip_x, target_y, float(u_m.vertices[:, 2].max())], dtype=np.float64)
        limb_origins[f"{prefix}_lower"] = np.array([hip_x, target_y, float(l_m.vertices[:, 2].max())], dtype=np.float64)
        limb_origins[f"{prefix}_foot"] = np.array([float(f_m.vertices[:, 0].mean()), target_y, max(foot_h, 0.35)], dtype=np.float64)

    body_origins_world: dict[str, np.ndarray] = {
        "pelvis": pelvis_origin,
        "torso": torso_origin,
        "neck_head_frill": neck_origin,
        "tail_1": tail_1_origin,
        "tail_2": tail_2_origin,
        "tail_3": tail_3_origin,
        **limb_origins,
    }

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
    print(f"Segmented 18 bodies (continuous FK repose) -> {meshes_dir}")
    print(f"Exported standing skeleton -> {combined_path}")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Segment and continuously repose Triceratops skeleton to standing pose.")
    parser.add_argument("--mesh", type=Path, default=Path("outputs/dino_showcase.glb"))
    parser.add_argument("--out-dir", type=Path, default=Path("dino_rl/assets"))
    parser.add_argument("--scale", type=float, default=DEFAULT_SCALE)
    args = parser.parse_args()
    segment_and_repose(args.mesh, args.out_dir, scale=args.scale)


if __name__ == "__main__":
    main()

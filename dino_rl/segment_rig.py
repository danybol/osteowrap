"""Split fused Triceratops skeleton mesh into 18 articulated rigid segments and repose to standing (z=0)."""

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

# Scale raw museum-scan units (~0.016 long) to realistic Triceratops meters (~7.5 m)
DEFAULT_SCALE = 450.0


def _assign_face_segments(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Assign each triangle face of the raw Triceratops mesh to one of the 18 segments."""
    tri_centers = vertices[faces].mean(axis=1)
    x = tri_centers[:, 0]
    y = tri_centers[:, 1]
    z = tri_centers[:, 2]

    labels = np.full(len(tri_centers), "torso", dtype=object)

    # 1. Tail (posterior X < 0.0062)
    m_t3 = x < 0.0028
    m_t2 = (x >= 0.0028) & (x < 0.0046)
    m_t1 = (x >= 0.0046) & (x < 0.0062)
    labels[m_t3] = "tail_3"
    labels[m_t2] = "tail_2"
    labels[m_t1] = "tail_1"

    # 2. Pelvis + Hindlimbs (0.0062 <= X < 0.0088)
    m_pelvis_region = (x >= 0.0062) & (x < 0.0088)
    m_hind_limb = m_pelvis_region & (z < 0.0042)
    m_pelvis = m_pelvis_region & (z >= 0.0042)
    labels[m_pelvis] = "pelvis"

    y_mid_hind = 0.0086
    for side, cond_y, z_foot in [("hl", y >= y_mid_hind, 0.0022), ("hr", y < y_mid_hind, 0.0018)]:
        m_side = m_hind_limb & cond_y
        labels[m_side & (z >= 0.0029)] = f"{side}_upper"
        labels[m_side & (z >= z_foot) & (z < 0.0029)] = f"{side}_lower"
        labels[m_side & (z < z_foot)] = f"{side}_foot"

    # 3. Neck, Head & Frill (turned toward +Y/-X in raw museum mount)
    m_head = (
        (y >= 0.0142)
        | ((y >= 0.0120) & (z >= 0.0040))
        | ((x >= 0.0146) & (y >= 0.0138))
    )
    labels[m_head] = "neck_head_frill"

    # 4. Forelimbs (below shoulder, not head/pelvis/tail)
    # Right forelimb (fr): X in [0.0102, 0.0134], Y < 0.0116, Z < 0.0036
    m_fr = (~m_head) & (x >= 0.0102) & (x < 0.0134) & (y < 0.0116) & (z < 0.0036)
    labels[m_fr & (z >= 0.0024)] = "fr_upper"
    labels[m_fr & (z >= 0.0011) & (z < 0.0024)] = "fr_lower"
    labels[m_fr & (z < 0.0011)] = "fr_foot"

    # Left forelimb (fl): X in [0.0115, 0.0160], Y in [0.0116, 0.0142), Z < 0.0040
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
    """Segment raw Triceratops skeleton into 18 rigid bodies and repose into standing stance (z=0)."""
    loaded = trimesh.load(mesh_path)
    if isinstance(loaded, trimesh.Scene):
        if "skeleton" in loaded.geometry:
            raw_mesh = loaded.geometry["skeleton"].copy()
        else:
            raw_mesh = trimesh.util.concatenate(list(loaded.geometry.values()))
    else:
        raw_mesh = loaded.copy()

    face_labels = _assign_face_segments(raw_mesh.vertices, raw_mesh.faces)

    # Scale raw mesh to meters
    scaled_mesh = raw_mesh.copy()
    scaled_mesh.vertices = raw_mesh.vertices * scale

    meshes_dir = out_dir / "meshes"
    meshes_dir.mkdir(parents=True, exist_ok=True)

    # Extract raw-scaled submeshes
    seg_meshes: dict[str, trimesh.Trimesh] = {}
    for name in SEGMENT_NAMES:
        mask = face_labels == name
        if not np.any(mask):
            raise RuntimeError(f"Segment '{name}' has 0 faces! Check segmentation thresholds.")
        seg_meshes[name] = _extract_submesh(scaled_mesh, mask)

    # Compute raw pelvis center to use as world origin anchor before reposing
    pelvis_raw_center = seg_meshes["pelvis"].vertices.mean(axis=0)
    # Shift all segments so pelvis_raw_center sits at [0, 0, 2.05] initially
    pelvis_target_world = np.array([0.0, 0.0, 2.05], dtype=np.float64)
    shift = pelvis_target_world - pelvis_raw_center
    for m in seg_meshes.values():
        m.vertices = m.vertices + shift

    # --- Repose each segment into a balanced, symmetric quadrupedal standing stance ---
    # 1. Pelvis (root): centered at [0, 0, 2.05]
    pelvis_origin = pelvis_target_world.copy()

    # 2. Torso: straighten slightly toward Y=0, centered ahead of pelvis
    torso_m = seg_meshes["torso"]
    torso_c = torso_m.vertices.mean(axis=0)
    torso_yaw = Rotation.from_euler("z", -14.0, degrees=True)
    torso_m.vertices = _rotate_around_pivot(torso_m.vertices, torso_c, torso_yaw)
    torso_m.vertices[:, 1] -= torso_m.vertices[:, 1].mean()
    torso_m.vertices[:, 2] += (2.05 - torso_m.vertices[:, 2].mean())
    torso_origin = np.array([0.55, 0.0, 2.05], dtype=np.float64)

    # 3. Neck + Head + Frill: un-turn (-140 deg yaw) to face straight +X, center Y=0, natural standing height
    head_m = seg_meshes["neck_head_frill"]
    head_c = head_m.vertices.mean(axis=0)
    head_rot = Rotation.from_euler("y", -20.0, degrees=True) * Rotation.from_euler("z", -140.0, degrees=True)
    head_m.vertices = _rotate_around_pivot(head_m.vertices, head_c, head_rot)
    # Place neck base cleanly at anterior torso (X ~ 2.05, Y = 0, Z ~ 2.00)
    head_m.vertices[:, 0] += 2.55 - head_m.vertices[:, 0].mean()
    head_m.vertices[:, 1] -= head_m.vertices[:, 1].mean()
    head_m.vertices[:, 2] += 1.75 - head_m.vertices[:, 2].mean()
    z_min_head = head_m.vertices[:, 2].min()
    if z_min_head < 0.70:
        head_m.vertices[:, 2] += 0.70 - z_min_head
    neck_origin = np.array([2.05, 0.0, 2.00], dtype=np.float64)

    # 4. Tail (tail_1, tail_2, tail_3): pitch down from museum-mount +35 deg to ~ -4 deg horizontal counterbalance
    tail_origins = {
        "tail_1": np.array([-0.55, 0.0, 2.05], dtype=np.float64),
        "tail_2": np.array([-1.45, 0.0, 1.98], dtype=np.float64),
        "tail_3": np.array([-2.35, 0.0, 1.90], dtype=np.float64),
    }
    tail_pitch = Rotation.from_euler("y", 30.0, degrees=True)
    prev_anchor = np.array([-0.55, 0.0, 2.05], dtype=np.float64)
    for tname in ["tail_1", "tail_2", "tail_3"]:
        tm = seg_meshes[tname]
        tc = tm.vertices.mean(axis=0)
        tm.vertices = _rotate_around_pivot(tm.vertices, tc, tail_pitch)
        tm.vertices[:, 1] -= tm.vertices[:, 1].mean()
        # Chain posteriorly along -X
        x_max_t = tm.vertices[:, 0].max()
        tm.vertices[:, 0] += prev_anchor[0] - x_max_t
        tm.vertices[:, 2] += prev_anchor[2] - tm.vertices[:, 2].mean()
        prev_anchor = np.array([tm.vertices[:, 0].min(), 0.0, tm.vertices[:, 2].mean()], dtype=np.float64)

    # 5. Symmetric Limb Placement (planted at z = 0!)
    # Helper to place upper -> lower -> foot vertically stacked with foot bottom at z = 0.0
    limb_specs = {
        "hl": {"x": 0.00, "y": +0.55, "hip_z": 1.95, "knee_z": 1.20, "ankle_z": 0.45},
        "hr": {"x": 0.00, "y": -0.55, "hip_z": 1.95, "knee_z": 1.20, "ankle_z": 0.45},
        "fl": {"x": 2.00, "y": +0.58, "hip_z": 1.65, "knee_z": 1.05, "ankle_z": 0.45},
        "fr": {"x": 2.00, "y": -0.58, "hip_z": 1.65, "knee_z": 1.05, "ankle_z": 0.45},
    }
    limb_origins: dict[str, np.ndarray] = {}
    for prefix, spec in limb_specs.items():
        upper_m = seg_meshes[f"{prefix}_upper"]
        lower_m = seg_meshes[f"{prefix}_lower"]
        foot_m = seg_meshes[f"{prefix}_foot"]

        # Place foot with z_min == 0.00 exactly
        foot_m.vertices[:, 0] += spec["x"] - foot_m.vertices[:, 0].mean()
        foot_m.vertices[:, 1] += spec["y"] - foot_m.vertices[:, 1].mean()
        foot_m.vertices[:, 2] -= foot_m.vertices[:, 2].min()
        foot_top = min(float(foot_m.vertices[:, 2].max()), spec["ankle_z"])

        # Place lower segment spanning [ankle_z, knee_z]
        lower_m.vertices[:, 0] += spec["x"] - lower_m.vertices[:, 0].mean()
        lower_m.vertices[:, 1] += spec["y"] - lower_m.vertices[:, 1].mean()
        lower_mid_target = 0.5 * (spec["ankle_z"] + spec["knee_z"])
        lower_m.vertices[:, 2] += lower_mid_target - lower_m.vertices[:, 2].mean()

        # Place upper segment spanning [knee_z, hip_z]
        upper_m.vertices[:, 0] += spec["x"] - upper_m.vertices[:, 0].mean()
        upper_m.vertices[:, 1] += spec["y"] - upper_m.vertices[:, 1].mean()
        upper_mid_target = 0.5 * (spec["knee_z"] + spec["hip_z"])
        upper_m.vertices[:, 2] += upper_mid_target - upper_m.vertices[:, 2].mean()

        limb_origins[f"{prefix}_upper"] = np.array([spec["x"], spec["y"], spec["hip_z"]], dtype=np.float64)
        limb_origins[f"{prefix}_lower"] = np.array([spec["x"], spec["y"], spec["knee_z"]], dtype=np.float64)
        limb_origins[f"{prefix}_foot"] = np.array([spec["x"], spec["y"], spec["ankle_z"]], dtype=np.float64)

    body_origins_world: dict[str, np.ndarray] = {
        "pelvis": pelvis_origin,
        "torso": torso_origin,
        "neck_head_frill": neck_origin,
        **tail_origins,
        **limb_origins,
    }

    # Export combined standing skeleton in world coordinates
    combined_standing = trimesh.util.concatenate(list(seg_meshes.values()))
    combined_path = out_dir / "triceratops_standing_skeleton.ply"
    combined_standing.export(combined_path)

    # Export each segment STL in its local body frame (relative to body_origins_world[name])
    segment_info: dict[str, Any] = {}
    for name in SEGMENT_NAMES:
        m_world = seg_meshes[name]
        origin = body_origins_world[name]
        m_local = m_world.copy()
        m_local.vertices = m_world.vertices - origin
        stl_path = meshes_dir / f"{name}.stl"
        m_local.export(stl_path)

        bounds_local = m_local.bounds
        bounds_world = m_world.bounds
        segment_info[name] = {
            "mesh_file": f"meshes/{name}.stl",
            "origin_world": origin.round(5).tolist(),
            "num_faces": int(len(m_local.faces)),
            "bounds_local": bounds_local.round(5).tolist(),
            "bounds_world": bounds_world.round(5).tolist(),
        }

    # Joint & hierarchy specification (parent -> child, relative offset, joint type, axis, ROM limits in deg)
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
    print(f"Segmented 18 bodies -> {meshes_dir}")
    print(f"Exported standing skeleton -> {combined_path}")
    print(f"Wrote rig metadata -> {meta_path}")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Segment and repose Triceratops skeleton to standing pose.")
    parser.add_argument("--mesh", type=Path, default=Path("outputs/dino_showcase.glb"))
    parser.add_argument("--out-dir", type=Path, default=Path("dino_rl/assets"))
    parser.add_argument("--scale", type=float, default=DEFAULT_SCALE)
    args = parser.parse_args()
    segment_and_repose(args.mesh, args.out_dir, scale=args.scale)


if __name__ == "__main__":
    main()

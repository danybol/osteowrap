"""Build simulation-ready articulated MuJoCo MJCF (triceratops.xml) from rig metadata and osteowrap inertia."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET


def _fmt(vals: list[float] | tuple[float, ...]) -> str:
    return " ".join(f"{v:.5f}" for v in vals)


def _indent(elem: ET.Element, level: int = 0) -> None:
    i = "\n" + level * "  "
    if len(elem):
        if not elem.text or not elem.text.strip():
            elem.text = i + "  "
        for child in elem:
            _indent(child, level + 1)
        if not elem.tail or not elem.tail.strip():
            elem.tail = i
    elif level and (not elem.tail or not elem.tail.strip()):
        elem.tail = i


def build_mjcf(rig_dir: Path, out_xml: Path) -> Path:
    """Generate dino_rl/assets/triceratops.xml with anatomical joints, collision proxies, and osteowrap inertia."""
    meta = json.loads((rig_dir / "rig_metadata.json").read_text())
    inert = json.loads((rig_dir / "inertial_properties.json").read_text())

    segments: dict[str, Any] = meta["segments"]
    hierarchy: dict[str, Any] = meta["hierarchy"]
    inert_segs: dict[str, Any] = inert["segments"]

    # Build children map
    children_map: dict[str, list[str]] = {name: [] for name in segments}
    for name, h in hierarchy.items():
        parent = h["parent"]
        if parent is not None:
            children_map[parent].append(name)

    root = ET.Element("mujoco", model="triceratops_standing")
    ET.SubElement(
        root,
        "compiler",
        angle="degree",
        coordinate="local",
        inertiafromgeom="false",
        meshdir="meshes",
    )
    ET.SubElement(root, "option", timestep="0.002", gravity="0 0 -9.81", integrator="implicitfast")

    default = ET.SubElement(root, "default")
    ET.SubElement(default, "joint", damping="120.0", armature="2.0", limited="true")
    ET.SubElement(
        default,
        "geom",
        contype="4",
        conaffinity="0",
        condim="3",
        friction="1.0 0.01 0.001",
        solref="0.02 1.0",
        solimp="0.9 0.95 0.001",
    )

    asset = ET.SubElement(root, "asset")
    ET.SubElement(
        asset,
        "texture",
        name="grid",
        type="2d",
        builtin="checker",
        width="512",
        height="512",
        rgb1="0.14 0.17 0.22",
        rgb2="0.22 0.26 0.32",
    )
    ET.SubElement(asset, "material", name="grid", texture="grid", texrepeat="20 20", reflectance="0.1")
    ET.SubElement(asset, "material", name="bone_mat", rgba="0.88 0.82 0.70 1.0")
    ET.SubElement(asset, "material", name="proxy_mat", rgba="0.25 0.65 0.90 0.20")
    for name in segments:
        ET.SubElement(asset, "mesh", name=f"mesh_{name}", file=f"{name}.stl")

    worldbody = ET.SubElement(root, "worldbody")
    ET.SubElement(worldbody, "light", pos="0 0 10", dir="0 0 -1", diffuse="0.9 0.9 0.9")
    ET.SubElement(
        worldbody,
        "geom",
        name="floor",
        type="plane",
        size="25 25 0.1",
        material="grid",
        contype="1",
        conaffinity="5",
    )

    actuator_specs: list[tuple[str, float, float]] = []

    def _add_body(parent_elem: ET.Element, name: str) -> None:
        info = segments[name]
        h = hierarchy[name]
        parent_name = h["parent"]
        origin_world = info["origin_world"]
        if parent_name is None:
            rel_pos = origin_world
        else:
            p_origin = segments[parent_name]["origin_world"]
            rel_pos = [origin_world[i] - p_origin[i] for i in range(3)]

        body = ET.SubElement(parent_elem, "body", name=name, pos=_fmt(rel_pos))

        # Joint(s)
        if parent_name is None:
            ET.SubElement(body, "freejoint", name="root")
        else:
            jtype = h["joint_type"]
            rmin, rmax = h["range_deg"]
            if jtype == "ball":
                # Pitch + Yaw hinge pair for clean PD actuation
                j_pitch = f"{name}_pitch"
                j_yaw = f"{name}_yaw"
                ET.SubElement(body, "joint", name=j_pitch, type="hinge", axis="0 1 0", range=f"{rmin} {rmax}")
                ET.SubElement(body, "joint", name=j_yaw, type="hinge", axis="0 0 1", range=f"{rmin} {rmax}")
                kp = 300000.0 if name in ("torso", "neck_head_frill") else 120000.0
                actuator_specs.append((j_pitch, kp, kp * 0.15))
                actuator_specs.append((j_yaw, kp, kp * 0.15))
            else:
                j_name = f"{name}_joint"
                axis = h.get("axis", [0, 1, 0])
                ET.SubElement(body, "joint", name=j_name, type="hinge", axis=_fmt(axis), range=f"{rmin} {rmax}")
                if "upper" in name:
                    kp = 300000.0
                elif "lower" in name:
                    kp = 180000.0
                else:
                    kp = 80000.0
                actuator_specs.append((j_name, kp, kp * 0.15))

        # Osteowrap inertial properties
        in_seg = inert_segs[name]
        ET.SubElement(
            body,
            "inertial",
            pos=_fmt(in_seg["com_local"]),
            mass=f"{in_seg['mass_kg']:.2f}",
            fullinertia=_fmt(in_seg["fullinertia"]),
        )

        # Visual bone mesh geom
        ET.SubElement(
            body,
            "geom",
            name=f"vis_{name}",
            type="mesh",
            mesh=f"mesh_{name}",
            material="bone_mat",
            contype="0",
            conaffinity="0",
        )

        # Simplified collision proxy geom
        b_min, b_max = info["bounds_local"]
        center = [0.5 * (b_min[i] + b_max[i]) for i in range(3)]
        half = [max(0.5 * (b_max[i] - b_min[i]), 0.08) for i in range(3)]

        if name.endswith("_foot"):
            # Flat-bottomed foot box planted at world z = 0 (origin_world[2] == 0.45)
            foot_h = origin_world[2]
            ET.SubElement(
                body,
                "geom",
                name=f"col_{name}",
                type="box",
                pos=_fmt([0.0, 0.0, -0.5 * foot_h]),
                size=_fmt([max(half[0], 0.22), max(half[1], 0.18), 0.5 * foot_h]),
                material="proxy_mat",
                contype="1",
                conaffinity="0",
            )
        elif "upper" in name or "lower" in name:
            rad = max(min(half[0], half[1]), 0.12)
            hz = min(max(half[2] * 0.55, 0.12), 0.28)
            ET.SubElement(
                body,
                "geom",
                name=f"col_{name}",
                type="capsule",
                pos=_fmt(center),
                size=f"{rad:.4f} {hz:.4f}",
                material="proxy_mat",
            )
        else:
            ET.SubElement(
                body,
                "geom",
                name=f"col_{name}",
                type="box",
                pos=_fmt(center),
                size=_fmt([half[0] * 0.85, half[1] * 0.85, half[2] * 0.85]),
                material="proxy_mat",
            )

        for child in children_map[name]:
            _add_body(body, child)

    _add_body(worldbody, "pelvis")

    actuator = ET.SubElement(root, "actuator")
    for j_name, kp, kv in actuator_specs:
        ET.SubElement(
            actuator,
            "position",
            name=f"act_{j_name}",
            joint=j_name,
            kp=f"{kp:.1f}",
            kv=f"{kv:.1f}",
            forcerange="-1000000 1000000",
        )

    # Standing keyframe: pelvis pos + identity quat + all hinge joints at 0.0
    pelvis_pos = segments["pelvis"]["origin_world"]
    qpos_standing = list(pelvis_pos) + [1.0, 0.0, 0.0, 0.0] + [0.0] * len(actuator_specs)
    keyframe = ET.SubElement(root, "keyframe")
    ET.SubElement(keyframe, "key", name="standing", qpos=_fmt(qpos_standing))

    _indent(root)
    out_xml.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root).write(out_xml, encoding="unicode", xml_declaration=True)
    print(f"Built MJCF -> {out_xml} ({len(actuator_specs)} actuated DOFs)")
    return out_xml


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Triceratops MJCF XML.")
    parser.add_argument("--rig-dir", type=Path, default=Path("dino_rl/assets"))
    parser.add_argument("--out-xml", type=Path, default=Path("dino_rl/assets/triceratops.xml"))
    args = parser.parse_args()
    build_mjcf(args.rig_dir, args.out_xml)


if __name__ == "__main__":
    main()

"""Verify Triceratops MJCF static standing stability in MuJoCo CPU for >= 5s."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np


def verify_standing(
    xml_path: Path,
    out_png: Path,
    duration_s: float = 5.0,
) -> dict[str, Any]:
    """Simulate static standing in MuJoCo CPU and verify stability, CoM projection, and foot forces."""
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)

    key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "standing")
    if key_id >= 0:
        mujoco.mj_resetDataKeyframe(model, data, key_id)
    else:
        mujoco.mj_resetData(model, data)

    mujoco.mj_forward(model, data)
    # Hold standing joint targets
    data.ctrl[:] = 0.0

    total_mass = float(model.body_subtreemass[1])  # pelvis subtree
    expected_weight = total_mass * 9.81

    foot_geom_ids: dict[str, int] = {}
    for name in ("fl_foot", "fr_foot", "hl_foot", "hr_foot"):
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"col_{name}")
        if gid >= 0:
            foot_geom_ids[name] = gid
    if not foot_geom_ids:
        raise RuntimeError(f"No foot collision geoms (col_*_foot) found in {xml_path}")
    floor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")

    dt = float(model.opt.timestep)
    n_steps = int(round(duration_s / dt))

    times = []
    pelvis_z = []
    roll_deg = []
    pitch_deg = []
    total_fz = []

    init_pelvis_z = float(data.qpos[2])

    for step in range(n_steps):
        mujoco.mj_step(model, data)
        if np.any(np.isnan(data.qpos)) or np.any(np.isnan(data.qvel)):
            raise RuntimeError(f"NaN detected in MuJoCo state at t={data.time:.3f}s")

        if step % 10 == 0 or step == n_steps - 1:
            times.append(float(data.time))
            pelvis_z.append(float(data.qpos[2]))
            w, x, y, z = data.qpos[3:7]
            # Roll and pitch in degrees
            r = np.degrees(np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)))
            p = np.degrees(np.arcsin(np.clip(2 * (w * y - z * x), -1.0, 1.0)))
            roll_deg.append(float(r))
            pitch_deg.append(float(p))

            # Sum normal contact forces on the 4 feet
            fz_sum = 0.0
            c_force = np.zeros(6, dtype=np.float64)
            for c_idx in range(data.ncon):
                con = data.contact[c_idx]
                if (con.geom1 == floor_id and con.geom2 in foot_geom_ids.values()) or (
                    con.geom2 == floor_id and con.geom1 in foot_geom_ids.values()
                ):
                    mujoco.mj_contactForce(model, data, c_idx, c_force)
                    fz_sum += abs(float(c_force[0]))
            total_fz.append(fz_sum)

    com_world = data.subtree_com[1].copy()
    final_z = pelvis_z[-1]
    max_roll = max(abs(r) for r in roll_deg)
    max_pitch = max(abs(p) for p in pitch_deg)
    final_fz = total_fz[-1]

    # Foot XY positions for support polygon check
    foot_xy = {
        name: data.geom_xpos[gid][:2].copy().tolist()
        for name, gid in foot_geom_ids.items()
    }
    xs = [p[0] for p in foot_xy.values()]
    ys = [p[1] for p in foot_xy.values()]
    com_inside_box = bool(
        (min(xs) - 0.2 <= com_world[0] <= max(xs) + 0.2)
        and (min(ys) - 0.2 <= com_world[1] <= max(ys) + 0.2)
    )

    stable = bool(
        abs(final_z - init_pelvis_z) < 0.35
        and max_roll < 15.0
        and max_pitch < 15.0
        and final_fz > 0.5 * expected_weight
        and com_inside_box
    )

    # Render telemetry + top-down CoM/support polygon + 3D body positions PNG
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    axes[0, 0].plot(times, pelvis_z, lw=2, color="#2563eb")
    axes[0, 0].axhline(init_pelvis_z, color="#64748b", ls="--", label="initial")
    axes[0, 0].set_title(f"Pelvis Height (final={final_z:.3f} m)")
    axes[0, 0].set_xlabel("Time (s)")
    axes[0, 0].set_ylabel("Z (m)")
    axes[0, 0].grid(alpha=0.3)

    axes[0, 1].plot(times, roll_deg, lw=1.8, label="Roll (deg)")
    axes[0, 1].plot(times, pitch_deg, lw=1.8, label="Pitch (deg)")
    axes[0, 1].set_title(f"Body Orientation (max |roll|={max_roll:.2f}°, |pitch|={max_pitch:.2f}°)")
    axes[0, 1].set_xlabel("Time (s)")
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.3)

    axes[1, 0].plot(times, np.array(total_fz) / 1000.0, lw=2, color="#16a34a", label="Foot Contact Fz")
    axes[1, 0].axhline(expected_weight / 1000.0, color="#dc2626", ls="--", label=f"Weight ({expected_weight/1000:.1f} kN)")
    axes[1, 0].set_title("Total Foot Contact Force vs Weight")
    axes[1, 0].set_xlabel("Time (s)")
    axes[1, 0].set_ylabel("Force (kN)")
    axes[1, 0].legend()
    axes[1, 0].grid(alpha=0.3)

    # Support polygon & CoM projection
    poly_order = [k for k in ("fl_foot", "fr_foot", "hr_foot", "hl_foot") if k in foot_xy]
    if len(poly_order) >= 2:
        poly_order.append(poly_order[0])
    px = [foot_xy[k][0] for k in poly_order]
    py = [foot_xy[k][1] for k in poly_order]
    axes[1, 1].plot(px, py, "o-", color="#0f172a", lw=2, label="Foot Support Polygon")
    axes[1, 1].scatter([com_world[0]], [com_world[1]], s=120, color="#ef4444", zorder=5, label=f"CoM ({com_world[0]:.2f}, {com_world[1]:.2f})")
    axes[1, 1].set_title("Top-Down CoM Projection (t=5s)")
    axes[1, 1].set_xlabel("X (m)")
    axes[1, 1].set_ylabel("Y (m)")
    axes[1, 1].set_aspect("equal")
    axes[1, 1].legend()
    axes[1, 1].grid(alpha=0.3)

    status_str = "PASS" if stable else "FAIL"
    fig.suptitle(f"Triceratops MuJoCo CPU Standing Check ({duration_s:.1f}s) — {status_str} (mass={total_mass:.0f} kg)", fontsize=13)
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close(fig)

    report = {
        "stable": stable,
        "duration_s": duration_s,
        "total_mass_kg": round(total_mass, 2),
        "expected_weight_n": round(expected_weight, 1),
        "final_foot_fz_n": round(final_fz, 1),
        "init_pelvis_z_m": round(init_pelvis_z, 4),
        "final_pelvis_z_m": round(final_z, 4),
        "max_roll_deg": round(max_roll, 3),
        "max_pitch_deg": round(max_pitch, 3),
        "com_world": com_world.round(4).tolist(),
        "com_inside_support": com_inside_box,
        "out_png": str(out_png),
    }
    print(f"MuJoCo {duration_s:.1f}s check: {status_str} | mass={total_mass:.1f} kg | z: {init_pelvis_z:.3f}->{final_z:.3f} m | max_roll={max_roll:.2f}° | max_pitch={max_pitch:.2f}° | Fz={final_fz:.0f}/{expected_weight:.0f} N")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Triceratops static standing in MuJoCo CPU.")
    parser.add_argument("--xml", type=Path, default=Path("dino_rl/assets/triceratops.xml"))
    parser.add_argument("--out-png", type=Path, default=Path("outputs/triceratops_mujoco_standing.png"))
    parser.add_argument("--duration", type=float, default=5.0)
    args = parser.parse_args()
    res = verify_standing(args.xml, args.out_png, duration_s=args.duration)
    if not res["stable"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

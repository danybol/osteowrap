"""Tests for Phase 16 (dino_rl): Triceratops segmentation, MJCF build, and MuJoCo CPU standing stability."""

from __future__ import annotations

import json
from pathlib import Path

import mujoco
import pytest


def test_triceratops_mjcf_exists_and_stands_5s(tmp_path: Path) -> None:
    xml_path = Path("dino_rl/assets/triceratops.xml")
    meta_path = Path("dino_rl/assets/rig_metadata.json")
    inert_path = Path("dino_rl/assets/inertial_properties.json")

    if not xml_path.exists():
        pytest.skip("dino_rl/assets/triceratops.xml not generated in this workspace")

    meta = json.loads(meta_path.read_text())
    inert = json.loads(inert_path.read_text())
    assert len(meta["segments"]) == 18
    assert inert["total_mass_kg"] > 5000.0

    # Verify all 4 feet start at z == 0
    for foot in meta["foot_segments"]:
        z_min = meta["segments"][foot]["bounds_world"][0][2]
        assert abs(z_min) < 1e-4, f"{foot} not planted at z=0 (z_min={z_min})"

    from dino_rl.verify_mujoco import verify_standing

    out_png = tmp_path / "standing_test.png"
    report = verify_standing(xml_path, out_png, duration_s=5.0)
    assert report["stable"] is True
    assert report["max_roll_deg"] < 10.0
    assert report["max_pitch_deg"] < 10.0
    assert report["com_inside_support"] is True
    assert out_png.exists()

"""Unit tests for Phase 25 (OST-042 visual comparison suite & OST-043 Bates/MCH benchmark)."""

from __future__ import annotations

from pathlib import Path

import trimesh

from src.eval.benchmark_bates_mch import compute_segment_volumetrics
from src.eval.compare_manual import co_register_meshes, render_4view_comparison, render_cross_section_overlays


def test_phase25_manual_comparison_and_volumetrics(tmp_path: Path) -> None:
    bone = trimesh.creation.box(extents=[1.6, 0.3, 0.3])
    skin = trimesh.creation.box(extents=[1.8, 0.5, 0.5])
    b_reg, s_reg, r_reg = co_register_meshes(bone, skin, None)

    p4 = render_4view_comparison(b_reg, s_reg, r_reg, tmp_path / "4v.png", label="Test")
    ps = render_cross_section_overlays(b_reg, s_reg, r_reg, tmp_path / "sl.png", label="Test")
    assert p4.exists() and p4.stat().st_size > 1000
    assert ps.exists() and ps.stat().st_size > 1000

    stats = compute_segment_volumetrics(bone, skin, physical_length_m=10.0)
    assert stats["total_volume_m3"] > 0.0
    assert stats["total_mass_kg"] > 0.0
    assert set(stats["segments"].keys()) == {"anterior_head_neck", "mid_torso_limbs", "posterior_tail"}

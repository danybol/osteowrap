"""Phase 48 smoke tests: narrow-band 256^3 SDF evaluation (OST-145) & studio 360° renderer (OST-146)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import trimesh

from src.eval.highres_export import evaluate_narrowband_sdf_grid
from src.eval.showcase_render import render_specimen_showcase


class _SphereMockModel(torch.nn.Module):
    def decode_queries(
        self,
        ctx: dict[str, torch.Tensor],
        query_xyz: torch.Tensor,
        use_exposure_floor: bool = True,
        external_p_exposed: torch.Tensor | None = None,
        hard_exclude_tau: float | None = None,
    ) -> torch.Tensor:
        return torch.linalg.norm(query_xyz, dim=-1) - 0.5


def test_ost145_narrowband_sdf_grid_matches_zero_crossing() -> None:
    pts = np.array([[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]], dtype=np.float32)
    grid, g_min, step = evaluate_narrowband_sdf_grid(
        _SphereMockModel(),
        ctx={},
        vertices=pts,
        device=torch.device("cpu"),
        fine_res=32,
        coarse_res=8,
        pad=0.35,
        band_thresh=0.25,
        hard_exclude_tau=None,
    )
    assert grid.shape == (32, 32, 32)
    assert grid.min() < 0.0 < grid.max()
    assert step > 0.0
    assert len(g_min) == 3


def test_ost146_studio_showcase_smoke(tmp_path: Path) -> None:
    bone = trimesh.creation.icosphere(subdivisions=1, radius=0.35)
    # Offset bone slightly so part of it protrudes cleanly in solid_ivory mode
    bone.apply_translation([0.0, -0.15, 0.0])
    skin = trimesh.creation.icosphere(subdivisions=2, radius=0.45)

    paths = render_specimen_showcase(
        bone,
        skin,
        out_dir=tmp_path,
        slug="smoke",
        label="Smoke Specimen",
        palette="mammuthus",
        n_frames=4,
        spin_h=120,
        spin_w=160,
        max_render_faces=500,
        device=torch.device("cpu"),
    )
    for key in ("spin_solid_mp4", "spin_solid_gif", "spin_cutaway_mp4", "spin_cutaway_gif", "hero_studio_png", "closeup_studio_png"):
        assert paths[key].exists() and paths[key].stat().st_size > 0

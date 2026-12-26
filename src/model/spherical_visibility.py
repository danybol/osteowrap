"""OST-119: GPU ray-cast Spherical Visibility & rotation-equivariant Spherical Harmonics (L <= 2) cavity encoder."""

from __future__ import annotations

import math
from functools import lru_cache

import torch


@lru_cache(maxsize=8)
def _fibonacci_antipodal_dirs_np(num_rays: int) -> tuple[tuple[tuple[float, float, float], ...], tuple[int, ...]]:
    """Generate `num_rays` (even) antipodally symmetric Fibonacci-sphere unit directions."""
    if num_rays < 8 or num_rays % 2 != 0:
        raise ValueError(f"num_rays must be an even integer >= 8, got {num_rays}")
    half = num_rays // 2
    golden_angle = math.pi * (3.0 - math.sqrt(5.0))
    dirs: list[tuple[float, float, float]] = []
    # Sample upper hemisphere (z in (0, 1]) via Fibonacci spiral, then mirror for exact antipodal symmetry
    for i in range(half):
        z = 1.0 - (i + 0.5) / float(half)
        r = math.sqrt(max(0.0, 1.0 - z * z))
        phi = golden_angle * i
        dirs.append((r * math.cos(phi), r * math.sin(phi), z))
    for x, y, z in dirs[:half]:
        dirs.append((-x, -y, -z))
    opp_idx = tuple((i + half) % num_rays for i in range(num_rays))
    return tuple(dirs), opp_idx


def fibonacci_sphere_directions(
    num_rays: int = 48,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return unit ray directions `(R, 3)` and antipodal indices `(R,)`."""
    dirs_tup, opp_tup = _fibonacci_antipodal_dirs_np(num_rays)
    dirs = torch.tensor(dirs_tup, device=device, dtype=dtype)
    opp_idx = torch.tensor(opp_tup, device=device, dtype=torch.long)
    return dirs, opp_idx


def eval_real_sh_basis_l2(dirs: torch.Tensor) -> torch.Tensor:
    """Evaluate orthonormal real Spherical Harmonics basis `Y_lm` for `L <= 2` at unit vectors `(..., 3)`.

    Returns `(..., 9)` ordered as:
    `[Y_00, Y_1-1, Y_10, Y_11, Y_2-2, Y_2-1, Y_20, Y_21, Y_22]`.
    """
    x = dirs[..., 0]
    y = dirs[..., 1]
    z = dirs[..., 2]

    c0 = 0.28209479177387814  # 1 / (2 * sqrt(pi))
    c1 = 0.4886025119029199   # sqrt(3 / (4 * pi))
    c2a = 1.0925484305920792  # sqrt(15 / (4 * pi))
    c2b = 0.31539156525252005 # sqrt(5 / (16 * pi))
    c2c = 0.5462742152960396  # sqrt(15 / (16 * pi))

    y00 = torch.full_like(x, c0)
    y1m1 = c1 * y
    y10 = c1 * z
    y1p1 = c1 * x
    y2m2 = c2a * x * y
    y2m1 = c2a * y * z
    y20 = c2b * (3.0 * z * z - 1.0)
    y2p1 = c2a * x * z
    y2p2 = c2c * (x * x - y * y)
    return torch.stack([y00, y1m1, y10, y1p1, y2m2, y2m1, y20, y2p1, y2p2], dim=-1)


SPHERICAL_VIS_DIM = 17


@torch.no_grad()
def compute_spherical_visibility_sh(
    bone_xyz_rms: torch.Tensor,
    query_xyz_rms: torch.Tensor,
    num_rays: int = 48,
    max_bone_pts: int = 2048,
    r_hit: float = 0.055,
    t_max: float = 1.25,
    q_chunk: int = 256,
    sh_max_l: int = 2,
) -> dict[str, torch.Tensor]:
    """Cast `num_rays` Fibonacci-sphere rays from each query against `bone_xyz_rms` on GPU/CPU.

    Args:
        bone_xyz_rms: `(B, N, 3)` RMS-normalized bone point cloud.
        query_xyz_rms: `(B, Q, 3)` RMS-normalized query coordinates.
        num_rays: Even number of antipodally symmetric Fibonacci rays (32-64).
        max_bone_pts: Subsample bone cloud to at most this many points for ray-casting.
        r_hit: Surfel hit radius in RMS-normalized units.
        t_max: Ray truncation distance in RMS-normalized units.
        q_chunk: Query chunk size to bound peak memory.
        sh_max_l: Maximum SH degree (`2` uses `L <= 2`, `3` reserved/clamped to 2 here).

    Returns:
        Dict with:
          - `features`: `(B, Q, 17)` scale-invariant cavity & directional enclosure features:
              `[ao_hit (1), ao_prox (1), both_hit_frac (1), mean_trunc_dist (1),
                sh_hit (9: L0+L1+L2), sh_hit_L1_norm (1), sh_hit_L2_norm (1),
                sh_prox_L1_norm (1), sh_prox_L2_norm (1)]`
          - `ao_hit`: `(B, Q, 1)` ray hit fraction in `[0, 1]`
          - `ao_prox`: `(B, Q, 1)` proximity-weighted ambient occlusion in `[0, 1]`
          - `both_hit_frac`: `(B, Q, 1)` antipodal co-occlusion fraction in `[0, 1]`
          - `sh_hit`: `(B, Q, 9)` real SH coefficients (`L <= 2`) of ray hit mask
          - `sh_prox`: `(B, Q, 9)` real SH coefficients (`L <= 2`) of truncated hit proximity
    """
    del sh_max_l  # L <= 2 basis is standard; parameter kept for ablation API compatibility
    b, n_bone, _ = bone_xyz_rms.shape
    _, q_len, _ = query_xyz_rms.shape
    device = query_xyz_rms.device
    out_dtype = query_xyz_rms.dtype

    # Use float32 for geometric ray-casting stability, then cast back to out_dtype
    b_pts = bone_xyz_rms.detach().float()
    q_pts = query_xyz_rms.detach().float()
    if n_bone > max_bone_pts:
        idx = torch.linspace(0, n_bone - 1, steps=max_bone_pts, device=device).long()
        b_pts = b_pts[:, idx, :]

    dirs, opp_idx = fibonacci_sphere_directions(num_rays=num_rays, device=device, dtype=torch.float32)
    y_basis = eval_real_sh_basis_l2(dirs)  # (R, 9)
    sh_weight = (4.0 * math.pi) / float(num_rays)

    ao_hit_chunks: list[torch.Tensor] = []
    ao_prox_chunks: list[torch.Tensor] = []
    both_chunks: list[torch.Tensor] = []
    mean_d_chunks: list[torch.Tensor] = []
    sh_hit_chunks: list[torch.Tensor] = []
    sh_prox_chunks: list[torch.Tensor] = []

    r_hit_f = float(r_hit)
    t_max_f = float(t_max)

    for qs in range(0, q_len, q_chunk):
        qe = min(qs + q_chunk, q_len)
        qc = q_pts[:, qs:qe, :]  # (B, Qc, 3)

        # (B, Qc, N_ray, 3)
        diff = b_pts.unsqueeze(1) - qc.unsqueeze(2)
        dist = torch.sqrt((diff * diff).sum(dim=-1) + 1e-10)  # (B, Qc, N_ray)
        in_range = (dist > 1e-5) & (dist < t_max_f)

        u = diff / dist.unsqueeze(-1)
        sin_a = torch.clamp(r_hit_f / dist, max=1.0)
        cos_a = torch.sqrt(torch.clamp(1.0 - sin_a * sin_a, min=0.0))

        # (B, Qc, N_ray, R)
        cos_theta = torch.matmul(u, dirs.t())
        hit_mask = in_range.unsqueeze(-1) & (cos_theta >= cos_a.unsqueeze(-1))

        hit_dists = torch.where(hit_mask, dist.unsqueeze(-1), t_max_f)
        t_hit = hit_dists.min(dim=2).values  # (B, Qc, R)
        hit = (t_hit < (t_max_f - 1e-5)).float()
        prox = torch.clamp(1.0 - t_hit / t_max_f, min=0.0, max=1.0) * hit

        ao_hit_c = hit.mean(dim=-1, keepdim=True)
        ao_prox_c = prox.mean(dim=-1, keepdim=True)
        both_c = (hit * hit[..., opp_idx]).mean(dim=-1, keepdim=True)
        mean_d_c = (t_hit / t_max_f).mean(dim=-1, keepdim=True)

        sh_hit_c = sh_weight * torch.matmul(hit, y_basis)    # (B, Qc, 9)
        sh_prox_c = sh_weight * torch.matmul(prox, y_basis)  # (B, Qc, 9)

        ao_hit_chunks.append(ao_hit_c)
        ao_prox_chunks.append(ao_prox_c)
        both_chunks.append(both_c)
        mean_d_chunks.append(mean_d_c)
        sh_hit_chunks.append(sh_hit_c)
        sh_prox_chunks.append(sh_prox_c)

    ao_hit = torch.cat(ao_hit_chunks, dim=1)
    ao_prox = torch.cat(ao_prox_chunks, dim=1)
    both_hit = torch.cat(both_chunks, dim=1)
    mean_d = torch.cat(mean_d_chunks, dim=1)
    sh_hit = torch.cat(sh_hit_chunks, dim=1)
    sh_prox = torch.cat(sh_prox_chunks, dim=1)

    sh_hit_l1_norm = torch.linalg.norm(sh_hit[..., 1:4], dim=-1, keepdim=True)
    sh_hit_l2_norm = torch.linalg.norm(sh_hit[..., 4:9], dim=-1, keepdim=True)
    sh_prox_l1_norm = torch.linalg.norm(sh_prox[..., 1:4], dim=-1, keepdim=True)
    sh_prox_l2_norm = torch.linalg.norm(sh_prox[..., 4:9], dim=-1, keepdim=True)

    features = torch.cat(
        [
            ao_hit,
            ao_prox,
            both_hit,
            mean_d,
            sh_hit,
            sh_hit_l1_norm,
            sh_hit_l2_norm,
            sh_prox_l1_norm,
            sh_prox_l2_norm,
        ],
        dim=-1,
    )
    return {
        "features": features.to(out_dtype),
        "ao_hit": ao_hit.to(out_dtype),
        "ao_prox": ao_prox.to(out_dtype),
        "both_hit_frac": both_hit.to(out_dtype),
        "mean_trunc_dist": mean_d.to(out_dtype),
        "sh_hit": sh_hit.to(out_dtype),
        "sh_prox": sh_prox.to(out_dtype),
    }

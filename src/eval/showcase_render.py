# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "torch>=2.1",
#   "numpy>=1.24",
#   "scipy>=1.11",
#   "trimesh>=4.0",
#   "fast-simplification>=0.1.7",
#   "pillow>=10.0",
#   "imageio>=2.34",
#   "imageio-ffmpeg>=0.5",
#   "huggingface-hub>=0.24",
#   "osteowrap @ git+https://github.com/danybol/osteowrap.git@main",
# ]
# ///
"""OST-146 & OST-147: Publication-grade 3-point studio 360° turntable MP4/GIF & hero close-up renderer."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

import fast_simplification
import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
import trimesh


SPECIES_SKIN_RGB: dict[str, tuple[float, float, float]] = {
    "mammuthus": (0.44, 0.29, 0.20),
    "trex": (0.42, 0.39, 0.29),
    "ceratopsian": (0.37, 0.42, 0.28),
}


def _decimate(mesh: trimesh.Trimesh, max_faces: int = 45000) -> trimesh.Trimesh:
    if len(mesh.faces) <= max_faces:
        return mesh
    ratio = 1.0 - (max_faces / float(len(mesh.faces)))
    v, f = fast_simplification.simplify(
        mesh.vertices, mesh.faces, target_reduction=float(np.clip(ratio, 0.05, 0.96))
    )
    return trimesh.Trimesh(vertices=v, faces=f, process=True)


def align_mesh_pair_pca(
    bone: trimesh.Trimesh,
    skin: trimesh.Trimesh,
    level_standing: bool = True,
    is_biped: bool = False,
) -> tuple[trimesh.Trimesh, trimesh.Trimesh]:
    """Align longest horizontal XY PCA axis to Y and rigidly rotate (SO(3), zero deformation) to level standing pose."""
    b_out = bone.copy()
    s_out = skin.copy()
    b_xy = b_out.vertices[:, :2] - b_out.vertices[:, :2].mean(axis=0)
    evals, evecs = np.linalg.eigh(np.cov(b_xy.T))
    major_xy = evecs[:, np.argmax(evals)]
    angle = np.arctan2(major_xy[0], major_xy[1])
    c, s = np.cos(angle), np.sin(angle)
    rot_z = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    b_out.vertices = b_out.vertices @ rot_z.T
    s_out.vertices = s_out.vertices @ rot_z.T

    if level_standing and len(b_out.vertices) > 16:
        v = b_out.vertices
        ym = float(np.median(v[:, 1]))
        y_span = float(v[:, 1].max() - v[:, 1].min())
        torso = v[np.abs(v[:, 1] - ym) < 0.25 * y_span]
        if len(torso) > 16:
            z25, z75 = np.percentile(torso[:, 2], [25.0, 75.0])
            bot = torso[torso[:, 2] <= z25].mean(axis=0)
            top = torso[torso[:, 2] >= z75].mean(axis=0)
            dx_roll = float(top[0] - bot[0])
            dz_roll = float(top[2] - bot[2])
            if abs(dz_roll) > 1e-4:
                ry = float(np.clip(-np.arctan2(dx_roll, dz_roll), -np.deg2rad(20.0), np.deg2rad(20.0)))
                cy, sy = np.cos(ry), np.sin(ry)
                rot_y = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
                b_out.vertices = b_out.vertices @ rot_y.T
                s_out.vertices = s_out.vertices @ rot_y.T

        if not is_biped:
            v = b_out.vertices
            ym = float(np.median(v[:, 1]))
            p_front = v[v[:, 1] < ym]
            p_back = v[v[:, 1] >= ym]
            if len(p_front) > 8 and len(p_back) > 8:
                zf = float(np.percentile(p_front[:, 2], 10.0))
                zb = float(np.percentile(p_back[:, 2], 10.0))
                yf = float(p_front[p_front[:, 2] <= zf, 1].mean())
                yb = float(p_back[p_back[:, 2] <= zb, 1].mean())
                dy_pitch = yb - yf
                dz_pitch = zb - zf
                if abs(dy_pitch) > 1e-4:
                    rx = float(np.clip(-np.arctan2(dz_pitch, dy_pitch), -np.deg2rad(20.0), np.deg2rad(20.0)))
                    cx, sx = np.cos(rx), np.sin(rx)
                    rot_x = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
                    b_out.vertices = b_out.vertices @ rot_x.T
                    s_out.vertices = s_out.vertices @ rot_x.T
    return b_out, s_out


def _make_pedestal_mesh(center_xy: np.ndarray, z_bottom: float, radius: float, thickness: float = 0.04) -> trimesh.Trimesh:
    cyl = trimesh.creation.cylinder(radius=radius, height=thickness, sections=72)
    cyl.apply_translation([float(center_xy[0]), float(center_xy[1]), float(z_bottom - thickness * 0.5)])
    return cyl


def _studio_backdrop(h: int, w: int, device: torch.device) -> torch.Tensor:
    yy = torch.linspace(-1.0, 1.0, h, device=device)[:, None]
    xx = torch.linspace(-1.0, 1.0, w, device=device)[None, :]
    r2 = (xx * 0.85) ** 2 + (yy + 0.10) ** 2
    glow = torch.exp(-r2 * 1.6).unsqueeze(-1)
    top = torch.tensor([0.045, 0.062, 0.105], device=device).view(1, 1, 3)
    mid = torch.tensor([0.115, 0.155, 0.235], device=device).view(1, 1, 3)
    return top + (mid - top) * glow


def _camera_matrix(
    target: np.ndarray,
    dist: float,
    elev_deg: float,
    azim_deg: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    el = np.deg2rad(elev_deg)
    az = np.deg2rad(azim_deg)
    cam_pos = target + dist * np.array(
        [np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], dtype=np.float32
    )
    fwd = target - cam_pos
    fwd /= np.linalg.norm(fwd)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    right = np.cross(fwd, world_up)
    if np.linalg.norm(right) < 1e-4:
        right = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    up /= np.linalg.norm(up)
    return cam_pos.astype(np.float32), right.astype(np.float32), up.astype(np.float32), fwd.astype(np.float32), target.astype(np.float32)


def _rasterize_layer(
    verts: torch.Tensor,      # (V, 3)
    faces: torch.Tensor,      # (F, 3) long
    v_nrm: torch.Tensor,      # (V, 3)
    f_col: torch.Tensor,      # (F, 3) base RGB in [0, 1]
    f_spec: torch.Tensor,     # (F,) specular strength
    f_shine: torch.Tensor,    # (F,) shininess
    f_is_pedestal: torch.Tensor,  # (F,) bool
    cam_pos: np.ndarray,
    right: np.ndarray,
    up: np.ndarray,
    fwd: np.ndarray,
    h: int,
    w: int,
    fov_deg: float = 32.0,
    shadow_center_xy: tuple[float, float] = (0.0, 0.0),
    shadow_radius: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact per-pixel Z-buffer rasterizer with smooth Phong 3-point studio lighting."""
    device = verts.device
    cp = torch.from_numpy(cam_pos).to(device)
    r_v = torch.from_numpy(right).to(device)
    u_v = torch.from_numpy(up).to(device)
    f_v = torch.from_numpy(fwd).to(device)

    rel = verts - cp[None, :]
    x_cam = rel @ r_v
    y_cam = rel @ u_v
    z_cam = rel @ f_v
    z_safe = z_cam.clamp(min=0.05)

    f_len = 0.5 * float(h) / np.tan(np.deg2rad(fov_deg * 0.5))
    sx = 0.5 * float(w) + f_len * (x_cam / z_safe)
    sy = 0.5 * float(h) - f_len * (y_cam / z_safe)

    v0 = faces[:, 0]
    v1 = faces[:, 1]
    v2 = faces[:, 2]

    x0, y0, z0 = sx[v0], sy[v0], z_cam[v0]
    x1, y1, z1 = sx[v1], sy[v1], z_cam[v1]
    x2, y2, z2 = sx[v2], sy[v2], z_cam[v2]

    area2 = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
    vis = (z0 > 0.05) & (z1 > 0.05) & (z2 > 0.05) & (area2.abs() > 1e-4)
    if not bool(vis.any().item()):
        return (
            torch.zeros((h, w, 3), device=device),
            torch.full((h, w), 1e9, device=device),
            torch.zeros((h, w, 3), device=device),
        )

    f_idx_vis = torch.nonzero(vis, as_tuple=False).squeeze(-1)
    x0, y0, z0 = x0[f_idx_vis], y0[f_idx_vis], z0[f_idx_vis]
    x1, y1, z1 = x1[f_idx_vis], y1[f_idx_vis], z1[f_idx_vis]
    x2, y2, z2 = x2[f_idx_vis], y2[f_idx_vis], z2[f_idx_vis]
    area2 = area2[f_idx_vis]

    xmin = torch.floor(torch.minimum(x0, torch.minimum(x1, x2))).to(torch.int64).clamp(0, w - 1)
    xmax = torch.ceil(torch.maximum(x0, torch.maximum(x1, x2))).to(torch.int64).clamp(0, w - 1)
    ymin = torch.floor(torch.minimum(y0, torch.minimum(y1, y2))).to(torch.int64).clamp(0, h - 1)
    ymax = torch.ceil(torch.maximum(y0, torch.maximum(y1, y2))).to(torch.int64).clamp(0, h - 1)

    bw = (xmax - xmin + 1).clamp(min=1)
    bh = (ymax - ymin + 1).clamp(min=1)
    bmax = torch.maximum(bw, bh)

    zbuf = torch.full((h * w,), 1e9, device=device, dtype=torch.float32)
    best_tri = torch.full((h * w,), -1, device=device, dtype=torch.int64)
    best_b0 = torch.zeros((h * w,), device=device, dtype=torch.float32)
    best_b1 = torch.zeros((h * w,), device=device, dtype=torch.float32)

    buckets = [(1, 8), (9, 16), (17, 32), (33, 64), (65, 160), (161, 2000)]
    for lo, hi in buckets:
        sel = torch.nonzero((bmax >= lo) & (bmax <= hi), as_tuple=False).squeeze(-1)
        if len(sel) == 0:
            continue
        # Process in chunks to keep peak GPU/CPU memory bounded
        chunk_m = 65536 if hi <= 16 else (16384 if hi <= 64 else 1024)
        for s in range(0, len(sel), chunk_m):
            sub = sel[s : s + chunk_m]
            cw = int(bw[sub].max().item())
            ch = int(bh[sub].max().item())
            ox = torch.arange(cw, device=device, dtype=torch.int64)
            oy = torch.arange(ch, device=device, dtype=torch.int64)
            gy, gx = torch.meshgrid(oy, ox, indexing="ij")
            px = xmin[sub, None, None] + gx[None, :, :]  # (M, ch, cw)
            py = ymin[sub, None, None] + gy[None, :, :]
            in_b = (px <= xmax[sub, None, None]) & (py <= ymax[sub, None, None])

            pxf = px.float() + 0.5
            pyf = py.float() + 0.5
            inv_a = 1.0 / area2[sub, None, None]
            e0 = ((x1[sub, None, None] - pxf) * (y2[sub, None, None] - pyf) - (y1[sub, None, None] - pyf) * (x2[sub, None, None] - pxf)) * inv_a
            e1 = ((x2[sub, None, None] - pxf) * (y0[sub, None, None] - pyf) - (y2[sub, None, None] - pyf) * (x0[sub, None, None] - pxf)) * inv_a
            e2 = 1.0 - e0 - e1
            hit = in_b & (e0 >= -1e-4) & (e1 >= -1e-4) & (e2 >= -1e-4)
            if not bool(hit.any().item()):
                continue

            z_val = e0 * z0[sub, None, None] + e1 * z1[sub, None, None] + e2 * z2[sub, None, None]
            flat_pix = (py * w + px)[hit]
            flat_z = z_val[hit]
            flat_tri = f_idx_vis[sub][:, None, None].expand_as(hit)[hit]
            flat_b0 = e0[hit]
            flat_b1 = e1[hit]

            zbuf.scatter_reduce_(0, flat_pix, flat_z, reduce="amin", include_self=True)
            won = flat_z <= zbuf[flat_pix] + 1e-6
            if bool(won.any().item()):
                wp = flat_pix[won]
                best_tri[wp] = flat_tri[won]
                best_b0[wp] = flat_b0[won]
                best_b1[wp] = flat_b1[won]

    fg = best_tri >= 0
    rgb = torch.zeros((h * w, 3), device=device, dtype=torch.float32)
    nrm_out = torch.zeros((h * w, 3), device=device, dtype=torch.float32)
    if not bool(fg.any().item()):
        return rgb.view(h, w, 3), zbuf.view(h, w), nrm_out.view(h, w, 3)

    fg_tri = best_tri[fg]
    b0 = best_b0[fg].unsqueeze(-1)
    b1 = best_b1[fg].unsqueeze(-1)
    b2 = (1.0 - b0 - b1)

    t_v0 = faces[fg_tri, 0]
    t_v1 = faces[fg_tri, 1]
    t_v2 = faces[fg_tri, 2]
    nrm = b0 * v_nrm[t_v0] + b1 * v_nrm[t_v1] + b2 * v_nrm[t_v2]
    nrm = nrm / nrm.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    pos_w = b0 * verts[t_v0] + b1 * verts[t_v1] + b2 * verts[t_v2]

    view_dir = cp[None, :] - pos_w
    view_dir = view_dir / view_dir.norm(dim=-1, keepdim=True).clamp(min=1e-6)

    # 3-Point Studio Lighting (Key, Fill, Rim) in camera-aligned world space
    key_dir = (0.55 * r_v + 0.65 * u_v - 0.52 * f_v)
    key_dir = key_dir / key_dir.norm()
    fill_dir = (-0.70 * r_v + 0.25 * u_v - 0.67 * f_v)
    fill_dir = fill_dir / fill_dir.norm()
    rim_dir = (-0.15 * r_v + 0.55 * u_v + 0.82 * f_v)
    rim_dir = rim_dir / rim_dir.norm()

    ndotl_k = torch.clamp((nrm * key_dir[None, :]).sum(dim=-1, keepdim=True), 0.0, 1.0)
    ndotl_f = torch.clamp((nrm * fill_dir[None, :]).sum(dim=-1, keepdim=True), 0.0, 1.0)
    ndotl_r = torch.clamp((nrm * rim_dir[None, :]).sum(dim=-1, keepdim=True), 0.0, 1.0)

    half_k = key_dir[None, :] + view_dir
    half_k = half_k / half_k.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    spec_k = torch.pow(torch.clamp((nrm * half_k).sum(dim=-1, keepdim=True), 0.0, 1.0), f_shine[fg_tri].unsqueeze(-1)) * f_spec[fg_tri].unsqueeze(-1)

    ndotv = torch.clamp((nrm * view_dir).sum(dim=-1, keepdim=True), 0.0, 1.0)
    fresnel = torch.pow(1.0 - ndotv, 2.6) * 0.26

    # Hemisphere ambient (warm sky, cool ground)
    hemi = 0.5 + 0.5 * nrm[:, 2:3]
    amb = 0.16 * (1.0 - hemi) * torch.tensor([0.75, 0.82, 0.95], device=device) + 0.24 * hemi * torch.tensor([1.0, 0.98, 0.94], device=device)

    lit = (
        amb
        + 0.78 * ndotl_k * torch.tensor([1.00, 0.96, 0.90], device=device)
        + 0.34 * ndotl_f * torch.tensor([0.74, 0.85, 1.00], device=device)
        + 0.38 * ndotl_r * torch.tensor([0.92, 0.96, 1.00], device=device)
        + fresnel * torch.tensor([0.85, 0.92, 1.00], device=device)
    )
    col = f_col[fg_tri] * lit + spec_k * torch.tensor([1.0, 0.98, 0.95], device=device)

    # Soft radial contact shadow on turntable pedestal
    is_ped = f_is_pedestal[fg_tri]
    if bool(is_ped.any().item()):
        dx = pos_w[is_ped, 0] - float(shadow_center_xy[0])
        dy = pos_w[is_ped, 1] - float(shadow_center_xy[1])
        r_norm = torch.sqrt(dx * dx + dy * dy) / max(float(shadow_radius), 1e-4)
        shadow = 1.0 - 0.62 * torch.exp(-(r_norm ** 2) * 2.4)
        col[is_ped] = col[is_ped] * shadow.unsqueeze(-1)

    rgb[fg] = col.clamp(0.0, 1.0)
    nrm_out[fg] = nrm
    return rgb.view(h, w, 3), zbuf.view(h, w), nrm_out.view(h, w, 3)


def _mesh_to_tensors(
    mesh: trimesh.Trimesh,
    color_rgb: tuple[float, float, float],
    spec: float,
    shine: float,
    is_pedestal: bool,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    v = torch.from_numpy(np.asarray(mesh.vertices, dtype=np.float32)).to(device)
    f = torch.from_numpy(np.asarray(mesh.faces, dtype=np.int64)).to(device)
    vn = torch.from_numpy(np.asarray(mesh.vertex_normals, dtype=np.float32)).to(device)
    fc = torch.tensor(color_rgb, device=device, dtype=torch.float32).unsqueeze(0).expand(len(f), 3)
    fs = torch.full((len(f),), float(spec), device=device, dtype=torch.float32)
    fsh = torch.full((len(f),), float(shine), device=device, dtype=torch.float32)
    fp = torch.full((len(f),), bool(is_pedestal), device=device, dtype=torch.bool)
    return v, f, vn, fc, fs, fsh, fp


def _concat_layers(layers: list[tuple[torch.Tensor, ...]]) -> tuple[torch.Tensor, ...]:
    v_all, f_all, vn_all, fc_all, fs_all, fsh_all, fp_all = [], [], [], [], [], [], []
    v_off = 0
    for v, f, vn, fc, fs, fsh, fp in layers:
        v_all.append(v)
        f_all.append(f + v_off)
        vn_all.append(vn)
        fc_all.append(fc)
        fs_all.append(fs)
        fsh_all.append(fsh)
        fp_all.append(fp)
        v_off += len(v)
    return (
        torch.cat(v_all, dim=0),
        torch.cat(f_all, dim=0),
        torch.cat(vn_all, dim=0),
        torch.cat(fc_all, dim=0),
        torch.cat(fs_all, dim=0),
        torch.cat(fsh_all, dim=0),
        torch.cat(fp_all, dim=0),
    )


def render_studio_frame(
    bone: trimesh.Trimesh,
    skin: trimesh.Trimesh,
    pedestal: trimesh.Trimesh | None,
    target: np.ndarray,
    dist: float,
    elev_deg: float,
    azim_deg: float,
    h: int,
    w: int,
    palette: str = "ceratopsian",
    mode: str = "solid_ivory",
    device: torch.device | None = None,
) -> np.ndarray:
    """Render a single studio-lit frame in 'solid_ivory' or 'cutaway' mode."""
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cp, r_v, u_v, f_v, _ = _camera_matrix(target, dist, elev_deg, azim_deg)
    bg = _studio_backdrop(h, w, dev)

    all_v = np.vstack([bone.vertices, skin.vertices])
    s_xy = (float(all_v[:, 0].mean()), float(all_v[:, 1].mean()))
    s_rad = float((all_v[:, :2].max(axis=0) - all_v[:, :2].min(axis=0)).max()) * 0.45

    bone_layer = _mesh_to_tensors(bone, (0.91, 0.87, 0.76), spec=0.22, shine=24.0, is_pedestal=False, device=dev)
    skin_rgb = SPECIES_SKIN_RGB.get(palette, (0.40, 0.44, 0.36))
    ped_layer = (
        _mesh_to_tensors(pedestal, (0.11, 0.14, 0.21), spec=0.14, shine=16.0, is_pedestal=True, device=dev)
        if pedestal is not None
        else None
    )

    if mode == "solid_ivory":
        skin_layer = _mesh_to_tensors(skin, skin_rgb, spec=0.07, shine=8.0, is_pedestal=False, device=dev)
        layers = [bone_layer, skin_layer] + ([ped_layer] if ped_layer is not None else [])
        v, f, vn, fc, fs, fsh, fp = _concat_layers(layers)
        rgb, zbuf, _ = _rasterize_layer(v, f, vn, fc, fs, fsh, fp, cp, r_v, u_v, f_v, h, w, shadow_center_xy=s_xy, shadow_radius=s_rad)
        fg = (zbuf < 1e8).unsqueeze(-1)
        out = torch.where(fg, rgb, bg)
    else:
        # Translucent cutaway: opaque bone+pedestal, then Fresnel-alpha skin layer composited on top
        bg_layers = [bone_layer] + ([ped_layer] if ped_layer is not None else [])
        vb, fb, vnb, fcb, fsb, fshb, fpb = _concat_layers(bg_layers)
        b_rgb, b_z, _ = _rasterize_layer(vb, fb, vnb, fcb, fsb, fshb, fpb, cp, r_v, u_v, f_v, h, w, shadow_center_xy=s_xy, shadow_radius=s_rad)
        base_img = torch.where((b_z < 1e8).unsqueeze(-1), b_rgb, bg)

        vs, fs_t, vns, fcs, fss, fshs, fps = _mesh_to_tensors(
            skin, (0.42, 0.68, 0.92), spec=0.18, shine=18.0, is_pedestal=False, device=dev
        )
        s_rgb, s_z, s_nrm = _rasterize_layer(vs, fs_t, vns, fcs, fss, fshs, fps, cp, r_v, u_v, f_v, h, w, shadow_center_xy=s_xy, shadow_radius=s_rad)
        in_front = (s_z < b_z) & (s_z < 1e8)
        fres = torch.pow(1.0 - torch.clamp((s_nrm[..., 2:3]).abs(), 0.0, 1.0), 1.8)
        alpha = (0.30 + 0.28 * fres) * in_front.unsqueeze(-1).float()
        out = alpha * s_rgb + (1.0 - alpha) * base_img

    img_u8 = (out.clamp(0.0, 1.0) * 255.0).to(torch.uint8).cpu().numpy()
    return img_u8


def _annotate_image(img: Image.Image, text: str) -> Image.Image:
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()
    draw.rectangle([0, 0, img.width, 40], fill=(10, 14, 23))
    draw.text((18, 12), text, fill=(241, 245, 249), font=font)
    return img


def render_turntable_pair(
    bone: trimesh.Trimesh,
    skin: trimesh.Trimesh,
    pedestal: trimesh.Trimesh | None,
    target: np.ndarray,
    dist: float,
    out_mp4: Path,
    out_gif: Path,
    palette: str,
    mode: str,
    n_frames: int = 72,
    h: int = 720,
    w: int = 1280,
    elev_deg: float = 14.0,
    device: torch.device | None = None,
) -> None:
    """Render 360° turntable MP4 (H.264) and GIF."""
    frames: list[np.ndarray] = []
    for i in range(n_frames):
        azim = -90.0 + (360.0 * i / float(n_frames))
        frames.append(
            render_studio_frame(
                bone, skin, pedestal, target, dist, elev_deg, azim, h=h, w=w, palette=palette, mode=mode, device=device
            )
        )
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(out_mp4, fps=24, codec="libx264", quality=8, macro_block_size=1) as writer:
        for fr in frames:
            writer.append_data(fr)

    gif_w, gif_h = min(720, w), int(min(720, w) * h / w)
    pil_frames = [Image.fromarray(fr).resize((gif_w, gif_h), Image.Resampling.BILINEAR) for fr in frames]
    pil_frames[0].save(
        out_gif,
        save_all=True,
        append_images=pil_frames[1:],
        duration=55,
        loop=0,
        optimize=True,
    )


def render_specimen_showcase(
    bone: trimesh.Trimesh,
    skin: trimesh.Trimesh,
    out_dir: Path,
    slug: str,
    label: str,
    palette: str = "ceratopsian",
    n_frames: int = 72,
    spin_h: int = 720,
    spin_w: int = 1280,
    max_render_faces: int = 45000,
    device: torch.device | None = None,
) -> dict[str, Path]:
    """Generate full studio showcase package (solid+ivory & cutaway 360° spins, hero 1080p still, auto-zoomed close-up)."""
    b_r, s_r = align_mesh_pair_pca(
        _decimate(bone, max_render_faces),
        _decimate(skin, max_render_faces),
        level_standing=True,
        is_biped=(slug == "trex"),
    )
    all_v = np.vstack([b_r.vertices, s_r.vertices])
    b_min, b_max = all_v.min(axis=0), all_v.max(axis=0)
    center = 0.5 * (b_min + b_max)
    span = float(np.linalg.norm(b_max - b_min))
    dist = span * 1.45

    ped = _make_pedestal_mesh(center[:2], float(b_min[2]) - 0.01 * span, radius=span * 0.42, thickness=0.025 * span)

    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    # 1. 360° Solid+Ivory spin
    p_mp4_s = out_dir / f"{slug}_spin_solid.mp4"
    p_gif_s = out_dir / f"{slug}_spin_solid.gif"
    render_turntable_pair(b_r, s_r, ped, center, dist, p_mp4_s, p_gif_s, palette, "solid_ivory", n_frames=n_frames, h=spin_h, w=spin_w, device=device)
    paths["spin_solid_mp4"] = p_mp4_s
    paths["spin_solid_gif"] = p_gif_s

    # 2. 360° Translucent Cutaway spin
    p_mp4_c = out_dir / f"{slug}_spin_cutaway.mp4"
    p_gif_c = out_dir / f"{slug}_spin_cutaway.gif"
    render_turntable_pair(b_r, s_r, ped, center, dist, p_mp4_c, p_gif_c, palette, "cutaway", n_frames=n_frames, h=spin_h, w=spin_w, device=device)
    paths["spin_cutaway_mp4"] = p_mp4_c
    paths["spin_cutaway_gif"] = p_gif_c

    # 3. 1080p Hero Multi-Angle Studio Still (2x2: 3/4 Solid, Lateral Solid, 3/4 Cutaway, Front Solid)
    hero_views = [
        ("3/4 Hero · Solid + Ivory", 14.0, -45.0, "solid_ivory"),
        ("Lateral · Solid + Ivory", 10.0, 0.0, "solid_ivory"),
        ("3/4 Hero · Cutaway", 14.0, -45.0, "cutaway"),
        ("Anterior · Solid + Ivory", 12.0, -90.0, "solid_ivory"),
    ]
    pw, ph = 960, 540
    hero_canvas = Image.new("RGB", (pw * 2, ph * 2), (10, 14, 23))
    for idx, (vtitle, el, az, m) in enumerate(hero_views):
        fr = render_studio_frame(b_r, s_r, ped, center, dist, el, az, h=ph, w=pw, palette=palette, mode=m, device=device)
        tile = _annotate_image(Image.fromarray(fr), f"{label} — {vtitle}")
        hero_canvas.paste(tile, ((idx % 2) * pw, (idx // 2) * ph))
    p_hero = out_dir / f"{slug}_hero_studio.png"
    hero_canvas.save(p_hero)
    paths["hero_studio_png"] = p_hero

    # 4. Auto-zoomed Anterior/Cranial Hero Close-Up (Tusks / Horns / Skull & Jaws)
    ant_q = np.quantile(b_r.vertices[:, 1], 0.14)
    ant_pts = b_r.vertices[b_r.vertices[:, 1] <= ant_q]
    zoom_target = ant_pts.mean(axis=0) if len(ant_pts) > 0 else center
    zoom_dist = span * 0.62
    cw, ch = 800, 900
    close_canvas = Image.new("RGB", (cw * 2, ch), (10, 14, 23))
    for idx, (m, mtitle) in enumerate([("solid_ivory", "Solid + Exposed Ivory/Bone"), ("cutaway", "Translucent Cutaway")]):
        fr = render_studio_frame(b_r, s_r, None, zoom_target, zoom_dist, 14.0, -35.0, h=ch, w=cw, palette=palette, mode=m, device=device)
        tile = _annotate_image(Image.fromarray(fr), f"{label} Close-Up — {mtitle}")
        close_canvas.paste(tile, (idx * cw, 0))
    p_close = out_dir / f"{slug}_closeup_studio.png"
    close_canvas.save(p_close)
    paths["closeup_studio_png"] = p_close

    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="OST-146/147 Studio 360° Showcase Renderer")
    parser.add_argument("--meshes-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--fine-res", type=int, default=256)
    parser.add_argument("--n-frames", type=int, default=72)
    parser.add_argument("--upload-hf-tag", default="")
    parser.add_argument("--hf-repo", default="Danybol2/osteowrap-mvp")
    args = parser.parse_args()

    from src.eval.highres_export import TARGET_SPECS

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for spec in TARGET_SPECS:
        slug = spec["slug"]
        b_p = args.meshes_dir / f"{slug}_bone.ply"
        s_p = args.meshes_dir / f"{slug}_skin_{args.fine_res}.ply"
        if not (b_p.exists() and s_p.exists()):
            continue
        bone = trimesh.load(b_p, force="mesh")
        skin = trimesh.load(s_p, force="mesh")
        render_specimen_showcase(
            bone,
            skin,
            out_dir=args.out_dir,
            slug=slug,
            label=spec["label"],
            palette=spec["palette"],
            n_frames=args.n_frames,
            device=device,
        )
        print(f"[{slug}] Showcase rendered to {args.out_dir}")

    token = os.environ.get("HF_TOKEN")
    if token and args.upload_hf_tag:
        from huggingface_hub import HfApi

        api = HfApi(token=token)
        api.upload_folder(
            folder_path=str(args.out_dir),
            path_in_repo=f"eval_outputs/{args.upload_hf_tag}",
            repo_id=args.hf_repo,
        )
        print(f"Uploaded eval_outputs/{args.upload_hf_tag} to hf://{args.hf_repo}")


if __name__ == "__main__":
    main()

"""OST-123: Zero-Shot Multi-View 2D->3D Semantic Exposed-Structure Tagging Pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
import torch
import trimesh


EXPOSED_SEMANTIC_CLASSES: tuple[str, ...] = (
    "endoskeleton",
    "tusk",
    "teeth",
    "horn_antler",
    "claw_beak",
)

DEFAULT_EXPOSED_PROMPTS: tuple[str, ...] = (
    "elephant tusk",
    "ivory tusk",
    "animal teeth",
    "dinosaur teeth",
    "fangs",
    "horn",
    "antler",
    "claw",
    "beak",
)


@dataclass
class MultiViewRenderResult:
    images: list[np.ndarray]          # List of (H, W, 3) uint8 RGB renders
    pix_to_vert: list[np.ndarray]     # List of (H, W) int32 vertex index (-1 for background)
    view_dirs: np.ndarray             # (V, 3) camera-to-origin unit vectors


def _canonical_camera_dirs(num_views: int = 10) -> np.ndarray:
    """Generate `num_views` canonical camera directions (8 azimuth ring + elevated oblique views)."""
    dirs: list[np.ndarray] = []
    n_ring = max(4, num_views - 2) if num_views >= 6 else num_views
    for i in range(n_ring):
        az = 2.0 * np.pi * i / float(n_ring)
        el = np.deg2rad(12.0 if i % 2 == 0 else -8.0)
        dirs.append(np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], dtype=np.float32))
    if num_views >= 6:
        for az in (np.deg2rad(35.0), np.deg2rad(215.0)):
            el = np.deg2rad(38.0)
            dirs.append(np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], dtype=np.float32))
    return np.stack(dirs[:num_views], axis=0)


def render_canonical_views(
    vertices: np.ndarray,
    normals: np.ndarray | None = None,
    faces: np.ndarray | None = None,
    num_views: int = 10,
    image_size: int = 384,
    splat_radius: int = 2,
) -> MultiViewRenderResult:
    """Headless vectorized Z-buffer renderer producing canonical RGB views and exact pixel-to-vertex maps."""
    verts = np.asarray(vertices, dtype=np.float32)
    if normals is None:
        if faces is not None and len(faces) > 0:
            mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
            nrms = np.asarray(mesh.vertex_normals, dtype=np.float32)
        else:
            c = verts.mean(axis=0, keepdims=True)
            nrms = verts - c
            nrms /= np.maximum(np.linalg.norm(nrms, axis=-1, keepdims=True), 1e-6)
    else:
        nrms = np.asarray(normals, dtype=np.float32)

    center = 0.5 * (verts.min(axis=0) + verts.max(axis=0))
    verts_c = verts - center[None, :]
    radius = float(np.linalg.norm(verts_c, axis=-1).max())
    radius = max(radius, 1e-5)
    verts_n = verts_c / radius

    cam_dirs = _canonical_camera_dirs(num_views=num_views)
    images: list[np.ndarray] = []
    pix_to_vert: list[np.ndarray] = []
    h = w = int(image_size)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    scale_px = 0.44 * min(h, w)

    # Precompute splat offsets for point-based Z-buffer
    offs = [(dy, dx) for dy in range(-splat_radius, splat_radius + 1) for dx in range(-splat_radius, splat_radius + 1) if dy * dy + dx * dx <= splat_radius * splat_radius + 1]

    for cam_dir in cam_dirs:
        forward = -cam_dir / np.linalg.norm(cam_dir)
        right = np.cross(forward, world_up)
        if np.linalg.norm(right) < 1e-4:
            right = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        right /= np.linalg.norm(right)
        up = np.cross(right, forward)
        up /= np.linalg.norm(up)

        u = verts_n @ right
        v = verts_n @ up
        depth = verts_n @ forward  # larger = further away along forward

        px = np.round(0.5 * w + u * scale_px).astype(np.int32)
        py = np.round(0.5 * h - v * scale_px).astype(np.int32)

        # Lambertian + ambient shading from camera-aligned light
        light_dir = (cam_dir + 0.35 * up + 0.25 * right)
        light_dir /= np.linalg.norm(light_dir)
        ndotl = np.clip((nrms * light_dir[None, :]).sum(axis=-1), 0.0, 1.0)
        shade = (0.30 + 0.70 * ndotl).astype(np.float32)

        z_buf = np.full((h, w), np.inf, dtype=np.float32)
        vid_buf = np.full((h, w), -1, dtype=np.int32)
        img = np.full((h, w, 3), 24, dtype=np.uint8)

        valid = (px >= 0) & (px < w) & (py >= 0) & (py < h)
        v_idx = np.nonzero(valid)[0]
        # Sort far-to-near so nearer points overwrite cleanly
        order = v_idx[np.argsort(depth[v_idx])[::-1]]
        px_o = px[order]
        py_o = py[order]
        d_o = depth[order]
        s_o = shade[order]

        for dy, dx in offs:
            yy = np.clip(py_o + dy, 0, h - 1)
            xx = np.clip(px_o + dx, 0, w - 1)
            closer = d_o <= z_buf[yy, xx]
            if np.any(closer):
                yy_c = yy[closer]
                xx_c = xx[closer]
                z_buf[yy_c, xx_c] = d_o[closer]
                vid_buf[yy_c, xx_c] = order[closer]
                lum = np.clip(s_o[closer] * 225.0 + 25.0, 0, 255).astype(np.uint8)
                img[yy_c, xx_c] = np.stack([lum, np.clip(lum * 0.96, 0, 255).astype(np.uint8), np.clip(lum * 0.90, 0, 255).astype(np.uint8)], axis=-1)

        images.append(img)
        pix_to_vert.append(vid_buf)

    return MultiViewRenderResult(images=images, pix_to_vert=pix_to_vert, view_dirs=cam_dirs)


def backproject_multiview_masks(
    num_vertices: int,
    pix_to_vert: Sequence[np.ndarray],
    masks_2d: Sequence[np.ndarray],
    min_visible_views: int = 2,
    consensus_thresh: float = 0.45,
    max_exposed_frac: float = 0.20,
) -> tuple[np.ndarray, np.ndarray]:
    """Back-project 2D confidence masks `[0, 1]` onto 3D vertices via visibility-normalized consensus.

    Returns:
        `p_exposed`: `(N,)` float32 consensus probability in `[0, 1]`.
        `is_exposed`: `(N,)` bool mask (`vis_count >= min_visible_views` and `p_exposed >= eff_thresh`).
    """
    hit_sum = np.zeros(num_vertices, dtype=np.float64)
    vis_cnt = np.zeros(num_vertices, dtype=np.float64)

    for vid_map, mask in zip(pix_to_vert, masks_2d):
        fg = vid_map >= 0
        if not np.any(fg):
            continue
        vids = vid_map[fg]
        scores = np.asarray(mask, dtype=np.float64)[fg]
        u_vids, inv = np.unique(vids, return_inverse=True)
        v_max = np.zeros(len(u_vids), dtype=np.float64)
        np.maximum.at(v_max, inv, np.clip(scores, 0.0, 1.0))
        vis_cnt[u_vids] += 1.0
        hit_sum[u_vids] += v_max

    p_exposed = np.zeros(num_vertices, dtype=np.float32)
    valid = vis_cnt > 0
    p_exposed[valid] = (hit_sum[valid] / vis_cnt[valid]).astype(np.float32)
    eff_thresh = float(consensus_thresh)
    is_exposed = (vis_cnt >= float(min_visible_views)) & (p_exposed >= eff_thresh)
    if max_exposed_frac < 1.0 and float(np.mean(is_exposed)) > max_exposed_frac:
        q_thresh = float(np.quantile(p_exposed[vis_cnt >= float(min_visible_views)], 1.0 - max_exposed_frac)) if np.any(vis_cnt >= float(min_visible_views)) else eff_thresh
        eff_thresh = max(eff_thresh, q_thresh)
        is_exposed = (vis_cnt >= float(min_visible_views)) & (p_exposed >= eff_thresh)
    return p_exposed, is_exposed


def _load_clipseg_segmenter(device: str = "cpu") -> Callable[[Sequence[np.ndarray], Sequence[str]], list[np.ndarray]]:
    """Lazy-load zero-shot CLIPSeg with contrastive endoskeleton-vs-exposed prompting."""
    from PIL import Image
    from transformers import CLIPSegForImageSegmentation, CLIPSegProcessor

    model_id = "CIDAS/clipseg-rd64-refined"
    processor = CLIPSegProcessor.from_pretrained(model_id)
    model = CLIPSegForImageSegmentation.from_pretrained(model_id).to(device)
    model.eval()
    neg_prompts = ["skeleton bone", "ribcage", "vertebrae spine", "limb bone", "skull bone"]

    def _run(images: Sequence[np.ndarray], prompts: Sequence[str]) -> list[np.ndarray]:
        out_masks: list[np.ndarray] = []
        pos_list = list(prompts)
        all_prompts = pos_list + neg_prompts
        n_pos = len(pos_list)
        for img_np in images:
            h, w = img_np.shape[:2]
            pil_img = Image.fromarray(img_np)
            inputs = processor(
                text=all_prompts,
                images=[pil_img] * len(all_prompts),
                padding="max_length",
                return_tensors="pt",
            ).to(device)
            with torch.no_grad():
                logits = model(**inputs).logits  # (P, H', W')
                pos_max = logits[:n_pos].max(dim=0).values
                neg_max = logits[n_pos:].max(dim=0).values
                probs = torch.sigmoid(pos_max - neg_max - 1.0)
                prob_rs = torch.nn.functional.interpolate(
                    probs.unsqueeze(0).unsqueeze(0),
                    size=(h, w),
                    mode="bilinear",
                    align_corners=False,
                ).squeeze()
            out_masks.append(prob_rs.float().cpu().numpy())
        return out_masks

    return _run


class MultiViewSemanticExposureTagger:
    """Zero-shot 2D->3D exposed-structure tagger (tusks, teeth, horns, claws, beaks)."""

    def __init__(
        self,
        num_views: int = 10,
        image_size: int = 384,
        min_visible_views: int = 2,
        consensus_thresh: float = 0.45,
        prompts: Sequence[str] = DEFAULT_EXPOSED_PROMPTS,
        segmenter_fn: Callable[[Sequence[np.ndarray], Sequence[str]], list[np.ndarray]] | None = None,
        device: str = "cpu",
    ) -> None:
        self.num_views = num_views
        self.image_size = image_size
        self.min_visible_views = min_visible_views
        self.consensus_thresh = consensus_thresh
        self.prompts = tuple(prompts)
        self.device = device
        self._segmenter_fn = segmenter_fn

    def _get_segmenter(self) -> Callable[[Sequence[np.ndarray], Sequence[str]], list[np.ndarray]]:
        if self._segmenter_fn is None:
            self._segmenter_fn = _load_clipseg_segmenter(device=self.device)
        return self._segmenter_fn

    def tag_points(
        self,
        vertices: np.ndarray,
        normals: np.ndarray | None = None,
        faces: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        render = render_canonical_views(
            vertices=vertices,
            normals=normals,
            faces=faces,
            num_views=self.num_views,
            image_size=self.image_size,
        )
        segmenter = self._get_segmenter()
        masks_2d = segmenter(render.images, self.prompts)
        p_exposed, is_exposed = backproject_multiview_masks(
            num_vertices=len(vertices),
            pix_to_vert=render.pix_to_vert,
            masks_2d=masks_2d,
            min_visible_views=self.min_visible_views,
            consensus_thresh=self.consensus_thresh,
        )
        return {
            "p_exposed": p_exposed,
            "is_exposed": is_exposed,
            "semantic_class": is_exposed.astype(np.int64),
        }

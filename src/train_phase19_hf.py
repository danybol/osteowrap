# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "torch>=2.1",
#   "numpy>=1.24",
#   "scipy>=1.11",
#   "scikit-image>=0.22",
#   "trimesh>=4.0",
#   "huggingface-hub>=0.24",
#   "pyyaml>=6.0",
#   "osteowrap @ git+https://github.com/danybol/osteowrap.git@feat/unet-macro-sdf",
# ]
# ///
"""Phase 19 HF Jobs training script for Track A (cvae_sdf) and Track B (hull_flow)."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import random
import time

from huggingface_hub import HfApi, snapshot_download
import numpy as np
from skimage.measure import marching_cubes
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from src.data.build_dataset import synthetic_crop_specimen
from src.data.traits import REGION_TO_ID
from src.model.cvae_sdf import CVAEEikonalSDF
from src.model.geometry import generate_genus0_outer_hull, normalize_by_rms, sinkhorn_ot_match
from src.model.hull_flow import HullToSkinFlowNet
from src.model.hybrid_sdf import HybridHullEikonalSDF
from src.model.losses import (
    alpha_void_prior_loss,
    chamfer_distance,
    clamped_sdf_loss,
    eikonal_loss,
    exposure_ranking_loss,
    focal_bce_with_logits,
    kl_divergence_gaussians,
    soft_dice_loss_with_logits,
)
from src.model.shell_sdf import CoarseToFineShellNet
from src.model.unet_macro_sdf import UNetMacroSDF


class Phase19Dataset(Dataset):
    """Loads .npz specimens with near-surface GT skin points, genus-0 outer hull, and partial-scan fields."""

    def __init__(
        self,
        split_dir: Path,
        augment: bool = False,
        n_skin_pts: int = 1024,
        hull_subdiv: int = 4,
        crop_prob: float = 0.25,
        smoke_limit: int | None = None,
    ) -> None:
        self.files = sorted(split_dir.glob("*.npz"))
        if smoke_limit:
            self.files = self.files[:smoke_limit]
        self.augment = augment
        self.n_skin_pts = n_skin_pts
        self.hull_subdiv = hull_subdiv
        self.crop_prob = crop_prob if augment else 0.0

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int):
        with np.load(self.files[idx]) as data:
            b_pts = data["bone_points"].astype(np.float32)
            b_nrm = data["bone_normals"].astype(np.float32)
            q_pts = data["query_points"].astype(np.float32)
            q_sdf = data["query_sdf"].astype(np.float32)
            clade_id = int(data["clade_id"]) if "clade_id" in data else 0
            trait_ids = data["trait_ids"].astype(np.int64) if "trait_ids" in data else np.zeros(5, dtype=np.int64)
            region_id = int(data["body_region_id"]) if "body_region_id" in data else REGION_TO_ID["full_body"]
            scale_prior = float(data["scan_scale_prior"]) if "scan_scale_prior" in data else 1.0
            is_crop_bnd = data["is_crop_boundary"].astype(bool) if "is_crop_boundary" in data else np.zeros(len(q_pts), dtype=bool)
            has_density_gt = bool(data["has_density_gt"]) if "has_density_gt" in data else False
            q_density = data["query_density"].astype(np.float32) if "query_density" in data else np.zeros(len(q_pts), dtype=np.float32)
            q_material = data["query_material"].astype(np.int64) if "query_material" in data else np.zeros(len(q_pts), dtype=np.int64)
            q_exposed = data["query_is_exposed"].astype(np.float32) if "query_is_exposed" in data else np.zeros(len(q_pts), dtype=np.float32)
            pres_id = int(data["preservation_state_id"]) if "preservation_state_id" in data else 0
            log_phys_scale = float(data["log_physical_scale"]) if "log_physical_scale" in data else 0.0
            has_phys_scale = bool(data["has_physical_scale"]) if "has_physical_scale" in data else False

        # OST-034: Synthetic cropping augmentation on full-body scans
        if self.augment and region_id == REGION_TO_ID["full_body"] and random.random() < self.crop_prob:
            b_pts, b_nrm, q_pts, q_sdf, is_crop_bnd, region_name, scale_prior, sliced_extras = synthetic_crop_specimen(
                b_pts,
                b_nrm,
                q_pts,
                q_sdf,
                extra_query_arrays={"q_exposed": q_exposed, "q_density": q_density, "q_material": q_material},
            )
            q_exposed = sliced_extras["q_exposed"]
            q_density = sliced_extras["q_density"]
            q_material = sliced_extras["q_material"]
            region_id = REGION_TO_ID.get(region_name, 0)
            has_density_gt = False

        # Extract near-surface GT skin points for CVAE posterior & Hull-Flow OT
        surf_mask = np.abs(q_sdf) < 0.045
        if surf_mask.sum() < 64:
            order = np.argsort(np.abs(q_sdf))[:256]
            skin_pool = q_pts[order]
        else:
            skin_pool = q_pts[surf_mask]

        sel = np.random.choice(len(skin_pool), size=self.n_skin_pts, replace=len(skin_pool) < self.n_skin_pts)
        skin_pts = skin_pool[sel].astype(np.float32)

        if self.augment:
            # Random Z-axis rotation
            theta = random.uniform(0, 2 * np.pi)
            c, s = np.cos(theta), np.sin(theta)
            rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float32)
            b_pts = b_pts @ rot.T
            b_nrm = b_nrm @ rot.T
            q_pts = q_pts @ rot.T
            skin_pts = skin_pts @ rot.T
            # Optional bilateral X-mirror symmetry (50%)
            if random.random() < 0.5:
                b_pts[:, 0] *= -1.0
                b_nrm[:, 0] *= -1.0
                q_pts[:, 0] *= -1.0
                skin_pts[:, 0] *= -1.0

        hull = generate_genus0_outer_hull(b_pts, subdivisions=self.hull_subdiv, margin=0.28)
        hull_verts = hull.vertices.astype(np.float32)
        bone_in = np.concatenate([b_pts, b_nrm], axis=-1)

        return (
            torch.from_numpy(bone_in),
            torch.from_numpy(q_pts),
            torch.from_numpy(q_sdf),
            torch.from_numpy(skin_pts),
            torch.from_numpy(hull_verts),
            torch.tensor(clade_id, dtype=torch.long),
            torch.from_numpy(trait_ids),
            torch.tensor(region_id, dtype=torch.long),
            torch.tensor(scale_prior, dtype=torch.float32),
            torch.from_numpy(is_crop_bnd),
            torch.tensor(has_density_gt, dtype=torch.bool),
            torch.from_numpy(q_density),
            torch.from_numpy(q_material),
            torch.from_numpy(q_exposed),
            torch.tensor(pres_id, dtype=torch.long),
            torch.tensor(log_phys_scale, dtype=torch.float32),
            torch.tensor(has_phys_scale, dtype=torch.bool),
        )


def _apply_dropout(
    clade_id: torch.Tensor,
    trait_id: torch.Tensor,
    region_id: torch.Tensor | None = None,
    pres_id: torch.Tensor | None = None,
    has_phys_scale: torch.Tensor | None = None,
    p: float = 0.30,
):
    drop_c = torch.rand_like(clade_id.float()) < p
    clade_in = torch.where(drop_c, torch.zeros_like(clade_id), clade_id)
    drop_t = torch.rand_like(trait_id.float()) < p
    trait_in = torch.where(drop_t, torch.zeros_like(trait_id), trait_id)
    if region_id is None:
        return clade_in, trait_in
    drop_r = torch.rand_like(region_id.float()) < p
    region_in = torch.where(drop_r, torch.zeros_like(region_id), region_id)
    if pres_id is None or has_phys_scale is None:
        return clade_in, trait_in, region_in
    drop_p = torch.rand_like(pres_id.float()) < p
    pres_in = torch.where(drop_p, torch.zeros_like(pres_id), pres_id)
    drop_s = torch.rand_like(has_phys_scale.float()) < p
    scale_mask_in = has_phys_scale & (~drop_s)
    return clade_in, trait_in, region_in, pres_in, scale_mask_in


def train_cvae_sdf(
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float,
    smoke_test: bool,
    hybrid: bool = False,
    num_freqs: int = 4,
    bridged_grid_res: int = 80,
    smooth_w: float = 0.15,
    alpha_smooth_w: float = 0.05,
    void_w: float = 0.10,
    exp_pos_weight: float = 35.0,
    exp_focal_gamma: float = 2.0,
    exp_loss_w: float = 0.12,
    min_thickness: float = 0.002,
    gate_thickness_by_alpha: bool = True,
    under_weight: float = 1.0,
    torso_only_bridged: bool = False,
    num_tokens: int = 512,
    anchor_sampling: str = "uniform",
    pe_anneal: bool = False,
    use_local_knn_bypass: bool = False,
    local_knn_k: int = 24,
    roi_query_frac: float = 0.0,
    query_mode: str = "pe_bypass",
    zero_alpha: bool = False,
    smin_fallback: bool = False,
    smin_k: float = 0.08,
    use_spherical_visibility: bool = False,
    sv_num_rays: int = 48,
    sv_r_hit: float = 0.055,
    sv_t_max: float = 1.25,
    use_semantic_exposure: bool = False,
    ext_concav_weight: float = 1.0,
    head_section_weight: float = 1.0,
):
    model = (
        HybridHullEikonalSDF(
            num_tokens=num_tokens,
            num_freqs=num_freqs,
            bridged_grid_res=bridged_grid_res,
            min_thickness=min_thickness,
            gate_thickness_by_alpha=gate_thickness_by_alpha,
            torso_only_bridged=torso_only_bridged,
            anchor_sampling=anchor_sampling,
            use_local_knn_bypass=use_local_knn_bypass,
            local_knn_k=local_knn_k,
            query_mode=query_mode,
            zero_alpha=zero_alpha,
            smin_fallback=smin_fallback,
            smin_k=smin_k,
            use_spherical_visibility=use_spherical_visibility,
            sv_num_rays=sv_num_rays,
            sv_r_hit=sv_r_hit,
            sv_t_max=sv_t_max,
            use_semantic_exposure=use_semantic_exposure,
        ).to(device)
        if hybrid
        else CVAEEikonalSDF(num_freqs=num_freqs, num_tokens=num_tokens).to(device)
    )
    arch_label = "hybrid_sdf" if hybrid else "cvae_sdf"
    print(
        f"Arch={arch_label} | Params={model.count_parameters():,} | query_mode={query_mode} | zero_alpha={zero_alpha} | sv={use_spherical_visibility}(R={sv_num_rays}) | num_tokens={num_tokens}({anchor_sampling}) "
        f"| num_freqs={num_freqs}(anneal={pe_anneal}) | knn_bypass={use_local_knn_bypass}(k={local_knn_k}) "
        f"| roi_q={roi_query_frac} | bridged_res={bridged_grid_res} | min_t={min_thickness} "
        f"| gate_t={gate_thickness_by_alpha} | under_w={under_weight} | torso_only={torso_only_bridged}"
    )
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    best_val = float("inf")
    best_state = None
    max_steps = 20 if smoke_test else None
    step = 0

    for epoch in range(1, epochs + 1):
        model.train()
        if hybrid and pe_anneal and hasattr(model, "set_pe_progress"):
            model.set_pe_progress((epoch - 1) / max(epochs - 1, 1))
        total_loss = 0.0
        kl_target = 0.002 if hybrid else 0.005
        kl_w = kl_target * min(1.0, max(0.0, (epoch - 5) / 25.0))
        under_w = under_weight if hybrid else 1.0

        for (
            bone_in,
            q_pts,
            q_sdf,
            skin_pts,
            _,
            clade_id,
            trait_id,
            region_id,
            scale_prior,
            is_crop_bnd,
            has_density_gt,
            q_density,
            q_material,
            q_exposed,
            pres_id,
            log_phys_scale,
            has_phys_scale,
        ) in train_loader:
            bone_in = bone_in.to(device)
            # Subsample 2048 query points per batch (with optional ROI-weighted peripheral/near-surface sampling)
            b_sz, n_q = q_pts.shape[:2]
            n_sub = min(2048, n_q)
            if roi_query_frac > 0.0:
                n_roi = int(n_sub * roi_query_frac)
                idx_list = []
                for bi in range(b_sz):
                    r_q = torch.linalg.norm(q_pts[bi], dim=-1)
                    r_thresh = torch.quantile(r_q, 0.55)
                    roi_mask = (~is_crop_bnd[bi]) & (q_sdf[bi].abs() <= 0.045) & ((r_q >= r_thresh) | (q_exposed[bi] > 0.25))
                    roi_pool = torch.nonzero(roi_mask, as_tuple=False).squeeze(-1)
                    if len(roi_pool) >= n_roi and n_roi > 0:
                        sel_roi = roi_pool[torch.randperm(len(roi_pool))[:n_roi]]
                        keep_mask = torch.ones(n_q, dtype=torch.bool)
                        keep_mask[sel_roi] = False
                        rest_pool = torch.nonzero(keep_mask, as_tuple=False).squeeze(-1)
                        sel_rest = rest_pool[torch.randperm(len(rest_pool))[: n_sub - n_roi]]
                        idx_list.append(torch.cat([sel_roi, sel_rest], dim=0))
                    else:
                        idx_list.append(torch.randperm(n_q)[:n_sub])
                idx_b = torch.stack(idx_list, dim=0)
            else:
                idx_b = torch.stack([torch.randperm(n_q)[:n_sub] for _ in range(b_sz)], dim=0)
            b_range_q = torch.arange(b_sz)[:, None]
            q_sub = q_pts[b_range_q, idx_b].to(device).requires_grad_(True)
            sdf_sub = q_sdf[b_range_q, idx_b].to(device)
            loss_mask = (~is_crop_bnd[b_range_q, idx_b]).to(device)
            exp_sub = q_exposed[b_range_q, idx_b].to(device)
            dens_sub = q_density[b_range_q, idx_b].to(device)
            mat_sub = q_material[b_range_q, idx_b].to(device)
            skin_pts = skin_pts.to(device)
            clade_in, trait_in, region_in, pres_in, scale_mask_in = _apply_dropout(
                clade_id.to(device),
                trait_id.to(device),
                region_id.to(device),
                pres_id.to(device),
                has_phys_scale.to(device),
            )
            scale_in = scale_prior.to(device)

            opt.zero_grad()
            fwd_kwargs = dict(
                clade_ids=clade_in,
                trait_ids=trait_in,
                skin_pts=skin_pts,
                sample_z=True,
                return_stats=True,
            )
            if hybrid:
                fwd_kwargs["body_region_ids"] = region_in
                fwd_kwargs["scan_scale_prior"] = scale_in
                fwd_kwargs["preservation_state_ids"] = pres_in
                fwd_kwargs["log_physical_scale"] = log_phys_scale.to(device)
                fwd_kwargs["has_physical_scale"] = scale_mask_in
                # OST-092: Feed per-bone-point exposure conditioning with 25% dropout + noise
                with torch.no_grad():
                    q_all_dev = q_pts.to(device)
                    q_exp_all = q_exposed.to(device)
                    nn_q = torch.cdist(bone_in[..., :3], q_all_dev, p=2).argmin(dim=-1)
                    b_idx = torch.arange(bone_in.shape[0], device=device)[:, None]
                    bone_p_exp = q_exp_all[b_idx, nn_q]
                    bone_p_exp = (bone_p_exp + 0.08 * torch.randn_like(bone_p_exp)).clamp(0.0, 1.0)
                    keep = (torch.rand(bone_in.shape[0], 1, device=device) >= 0.25).float()
                    bone_p_exp = bone_p_exp * keep
                fwd_kwargs["bone_p_exposed"] = bone_p_exp
            pred_sdf, ctx = model(bone_in, q_sub, **fwd_kwargs)
            bd_sub = torch.cdist(q_sub.detach(), bone_in[..., :3]).min(dim=-1).values
            if hybrid:
                exp_sub_w = 1.0 + 3.0 * exp_sub
                if ext_concav_weight != 1.0:
                    ext_fp_mask = (sdf_sub > 0.01) & (pred_sdf.detach() < 0.0) & (bd_sub < 0.25)
                    exp_sub_w = exp_sub_w * torch.where(ext_fp_mask, float(ext_concav_weight), 1.0)
                if head_section_weight != 1.0:
                    is_head = (region_id.to(device) == REGION_TO_ID["head_neck"]).unsqueeze(1)
                    exp_sub_w = exp_sub_w * torch.where(is_head, float(head_section_weight), 1.0)
            else:
                exp_sub_w = None
            l_sdf = clamped_sdf_loss(
                pred_sdf, sdf_sub, under_weight=under_w, loss_mask=loss_mask, point_weights=exp_sub_w
            )

            grads = torch.autograd.grad(
                outputs=pred_sdf.sum(),
                inputs=q_sub,
                create_graph=True,
                retain_graph=True,
                only_inputs=True,
            )[0]
            grad_norm = torch.sqrt((grads**2).sum(dim=-1) + 1e-8)
            m_valid = loss_mask.float()
            l_eik = (((grad_norm - 1.0) ** 2) * m_valid).sum() / m_valid.sum().clamp(min=1.0)

            l_kl = kl_divergence_gaussians(
                ctx["post_mu"], ctx["post_logvar"], ctx["prior_mu"], ctx["prior_logvar"], free_bits=0.10
            )
            # Prevent prior std collapse (OST-029)
            l_prior_floor = F.relu(-2.5 - ctx["prior_logvar"]).mean()
            loss = l_sdf + 0.05 * l_eik + kl_w * l_kl + 0.01 * l_prior_floor

            # OST-124: Supervise exposed-class vertices to sit at SDF >= 0 (clean socket/gumline termination)
            if hybrid and use_semantic_exposure and "bone_p_exposed" in ctx and ctx["bone_p_exposed"] is not None:
                b_exp_mask = ctx["bone_p_exposed"] >= 0.50
                if bool(b_exp_mask.any().item()):
                    b_sub_idx = torch.linspace(0, bone_in.shape[1] - 1, steps=min(512, bone_in.shape[1]), device=device).long()
                    b_sub_xyz = bone_in[:, b_sub_idx, :3]
                    b_sub_exp = b_exp_mask[:, b_sub_idx]
                    if bool(b_sub_exp.any().item()):
                        sdf_b_exp = model.decode_queries(ctx, b_sub_xyz, use_exposure_floor=True)
                        l_exp_protrude = (F.relu(-sdf_b_exp) * b_sub_exp.float()).sum() / b_sub_exp.float().sum().clamp(min=1.0)
                        loss = loss + 0.15 * l_exp_protrude

            # OST-049: Spatial SDF curvature & alpha(q) smoothness penalty
            if hybrid and "alpha" in ctx:
                q_pert = (q_sub.detach() + 0.025 * torch.randn_like(q_sub)).detach()
                pred_sdf_pert, aux_pert = model.decode_queries(ctx, q_pert, return_aux=True)
                taylor_pred = pred_sdf + (grads * (q_pert - q_sub)).sum(dim=-1)
                l_sdf_smooth = (((pred_sdf_pert - taylor_pred) ** 2) * m_valid).sum() / m_valid.sum().clamp(min=1.0)
                loss = loss + smooth_w * l_sdf_smooth
                if not zero_alpha:
                    l_alpha_smooth = (((ctx["alpha"] - aux_pert["alpha"]) ** 2) * m_valid).sum() / m_valid.sum().clamp(min=1.0)
                    loss = loss + alpha_smooth_w * l_alpha_smooth

            # OST-054: Soft prior encouraging alpha(q) -> 1.0 (bridged_sdf) in deep interior voids
            if hybrid and (not zero_alpha) and void_w > 0.0 and "min_bone_dist" in ctx and "bridged_sdf" in ctx:
                l_alpha_void = alpha_void_prior_loss(
                    ctx["alpha"],
                    ctx["min_bone_dist"],
                    ctx["bridged_sdf"],
                    is_exposed=exp_sub,
                    loss_mask=loss_mask,
                )
                loss = loss + void_w * l_alpha_void

            # OST-039 & OST-051 & OST-061: Masked Density/Material loss + focal pos-weighted near-bone is_exposed
            if hybrid and "pred_density" in ctx:
                m_dens = (has_density_gt.to(device).unsqueeze(1) & loss_mask).float()
                if m_dens.sum() > 0:
                    d_tgt = dens_sub
                    l_dens = (F.smooth_l1_loss(ctx["pred_density"], d_tgt, reduction="none") * m_dens).sum() / m_dens.sum().clamp(min=1.0)
                    mat_tgt = mat_sub
                    l_mat = (F.cross_entropy(ctx["pred_material_logits"].transpose(1, 2), mat_tgt, reduction="none") * m_dens).sum() / m_dens.sum().clamp(min=1.0)
                    loss = loss + 0.05 * l_dens + 0.02 * l_mat
                exp_tgt = exp_sub
                m_exp = loss_mask.float()
                l_exp_bce = focal_bce_with_logits(
                    ctx["pred_exposed_logits"],
                    exp_tgt,
                    pos_weight=exp_pos_weight,
                    gamma=exp_focal_gamma,
                    mask=m_exp,
                )
                l_exp_dice = soft_dice_loss_with_logits(
                    ctx["pred_exposed_logits"],
                    exp_tgt,
                    mask=m_exp,
                )
                l_exp_rank = exposure_ranking_loss(
                    ctx["pred_exposed_logits"],
                    exp_tgt,
                    hard_neg_mask=(bd_sub <= 0.05) & loss_mask,
                )
                l_exp = l_exp_bce + 0.5 * l_exp_dice + 0.25 * l_exp_rank
                loss = loss + exp_loss_w * l_exp

            if not torch.isfinite(loss):
                print(f"[warn] Non-finite loss at epoch={epoch} step={step}: {float(loss.item())}; skipping batch")
                opt.zero_grad()
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            total_loss += float(loss.item())
            step += 1
            if max_steps and step >= max_steps:
                break

        scheduler.step()
        model.eval()
        if hybrid and pe_anneal and hasattr(model, "set_pe_progress"):
            model.set_pe_progress(1.0)
        val_loss = 0.0
        with torch.no_grad():
            for bone_in, q_pts, q_sdf, _, _, clade_id, trait_id, region_id, scale_prior, is_crop_bnd, _, _, _, _, pres_id, log_phys_scale, has_phys_scale in val_loader:
                val_kwargs = dict(
                    clade_ids=clade_id.to(device),
                    trait_ids=trait_id.to(device),
                    sample_z=False,
                )
                if hybrid:
                    val_kwargs["body_region_ids"] = region_id.to(device)
                    val_kwargs["scan_scale_prior"] = scale_prior.to(device)
                    val_kwargs["preservation_state_ids"] = pres_id.to(device)
                    val_kwargs["log_physical_scale"] = log_phys_scale.to(device)
                    val_kwargs["has_physical_scale"] = has_phys_scale.to(device)
                pred = model(bone_in.to(device), q_pts.to(device), **val_kwargs)
                val_mask = (~is_crop_bnd).to(device)
                val_loss += float(clamped_sdf_loss(pred, q_sdf.to(device), loss_mask=val_mask).item())
        val_loss /= max(1, len(val_loader))
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"Epoch {epoch:03d} | train={total_loss/max(1,len(train_loader)):.5f} | val_sdf={val_loss:.5f}")
        if max_steps and step >= max_steps:
            break

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    # Eval Val Chamfer on bbox-centered grid to avoid clipping elongated specimens
    model.eval()
    grid_res = 48
    cds = []
    with torch.no_grad():
        for bone_in, q_pts, q_sdf, _, _, clade_id, trait_id, region_id, scale_prior, _, _, _, _, _, pres_id, log_phys_scale, has_phys_scale in val_loader:
            gt_mask = q_sdf.squeeze(0).abs() < 0.045
            if gt_mask.sum() < 50:
                continue
            gt_surf = q_pts.squeeze(0)[gt_mask].to(device)
            b_xyz_np = bone_in.squeeze(0)[..., :3].cpu().numpy()
            b_center = 0.5 * (b_xyz_np.min(axis=0) + b_xyz_np.max(axis=0))
            half_span = float((b_xyz_np.max(axis=0) - b_xyz_np.min(axis=0)).max()) * 0.5 + 0.45
            gx = np.linspace(b_center[0] - half_span, b_center[0] + half_span, grid_res, dtype=np.float32)
            gy = np.linspace(b_center[1] - half_span, b_center[1] + half_span, grid_res, dtype=np.float32)
            gz = np.linspace(b_center[2] - half_span, b_center[2] + half_span, grid_res, dtype=np.float32)
            xx, yy, zz = np.meshgrid(gx, gy, gz, indexing="ij")
            grid_pts = np.stack([xx, yy, zz], axis=-1).reshape(-1, 3)
            step_sz = (2.0 * half_span) / (grid_res - 1)
            enc_kwargs = dict(
                clade_ids=clade_id.to(device),
                trait_ids=trait_id.to(device),
                sample_z=False,
            )
            if hybrid:
                enc_kwargs["body_region_ids"] = region_id.to(device)
                enc_kwargs["scan_scale_prior"] = scale_prior.to(device)
                enc_kwargs["preservation_state_ids"] = pres_id.to(device)
                enc_kwargs["log_physical_scale"] = log_phys_scale.to(device)
                enc_kwargs["has_physical_scale"] = has_phys_scale.to(device)
            ctx = model.encode_context(bone_in.to(device), **enc_kwargs)
            preds = []
            for i in range(0, len(grid_pts), 4096):
                c = torch.from_numpy(grid_pts[i : i + 4096]).unsqueeze(0).to(device)
                preds.append(model.decode_queries(ctx, c).squeeze(0).cpu().numpy())
            m_grid = np.concatenate(preds, axis=0).reshape(grid_res, grid_res, grid_res)
            if m_grid.min() < 0.0 < m_grid.max():
                mv, _, _, _ = marching_cubes(m_grid, level=0.0)
                mv_t = torch.from_numpy((mv * step_sz + np.array([gx[0], gy[0], gz[0]], dtype=np.float32)).astype(np.float32)).to(device)
                if len(mv_t) > 4096:
                    mv_t = mv_t[torch.randperm(len(mv_t), device=device)[:4096]]
                cds.append(float(chamfer_distance(mv_t.unsqueeze(0), gt_surf.unsqueeze(0)).item()))
    if cds:
        print(f"Val Chamfer Distance ({arch_label}) = {np.mean(cds):.5f} (n={len(cds)})")
    return model, best_val


def train_hull_flow(
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float,
    smoke_test: bool,
):
    model = HullToSkinFlowNet().to(device)
    print(f"Arch=hull_flow | Params={model.count_parameters():,}")
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    best_val = float("inf")
    best_state = None
    max_steps = 20 if smoke_test else None
    step = 0

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for bone_in, _, _, skin_pts, hull_verts, clade_id, trait_id, *_ in train_loader:
            bone_in = bone_in.to(device)
            skin_pts = skin_pts.to(device)
            hull_verts = hull_verts.to(device)
            # Subsample 2048 hull verts for higher-res Sinkhorn OT (OST-030)
            n_ot = min(2048, hull_verts.shape[1])
            h_idx = torch.randperm(hull_verts.shape[1], device=device)[:n_ot]
            x0 = hull_verts[:, h_idx]
            with torch.no_grad():
                x1 = sinkhorn_ot_match(x0, skin_pts)

            b = x0.shape[0]
            t = torch.rand(b, device=device)
            t_view = t.view(b, 1, 1)
            x_t = (1.0 - t_view) * x0 + t_view * x1
            u_t = x1 - x0

            clade_in, trait_in = _apply_dropout(clade_id.to(device), trait_id.to(device))
            opt.zero_grad()
            v_pred = model(bone_in, x_t, t, clade_ids=clade_in, trait_ids=trait_in)
            l_vel = F.smooth_l1_loss(v_pred, u_t, beta=0.05)
            # Endpoint Chamfer term sharpens distal limbs (OST-030)
            x1_pred = x_t + (1.0 - t_view) * v_pred
            l_cd = chamfer_distance(x1_pred, skin_pts)
            loss = l_vel + 0.25 * l_cd
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            total_loss += float(loss.item())
            step += 1
            if max_steps and step >= max_steps:
                break

        scheduler.step()
        model.eval()
        cds = []
        with torch.no_grad():
            for bone_in, q_pts, q_sdf, _, _, clade_id, trait_id, *_ in val_loader:
                gt_mask = q_sdf.squeeze(0).abs() < 0.045
                if gt_mask.sum() < 50:
                    continue
                gt_surf = q_pts.squeeze(0)[gt_mask].to(device)
                meshes = model.deform_hull(
                    bone_in.to(device),
                    clade_ids=clade_id.to(device),
                    trait_ids=trait_id.to(device),
                    subdivisions=5,
                    steps=16,
                )
                pred_v = torch.from_numpy(meshes[0].vertices.astype(np.float32)).to(device)
                cds.append(float(chamfer_distance(pred_v.unsqueeze(0), gt_surf.unsqueeze(0)).item()))
        val_cd = float(np.mean(cds)) if cds else float("inf")
        if val_cd < best_val:
            best_val = val_cd
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"Epoch {epoch:03d} | train_flow={total_loss/max(1,len(train_loader)):.5f} | val_chamfer={val_cd:.5f}")
        if max_steps and step >= max_steps:
            break

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    print(f"Val Chamfer Distance (hull_flow) = {best_val:.5f}")
    return model, best_val


def train_shell_sdf(
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float,
    smoke_test: bool,
    num_freqs: int = 3,
    smooth_w: float = 0.20,
    exp_pos_weight: float = 40.0,
    exp_focal_gamma: float = 2.0,
    exp_loss_w: float = 0.15,
):
    model = CoarseToFineShellNet(num_freqs=num_freqs, hull_subdiv=4).to(device)
    print(f"Arch=shell_sdf | Params={model.count_parameters():,} | num_freqs={num_freqs}")
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    best_val = float("inf")
    best_state = None
    max_steps = 20 if smoke_test else None
    step = 0

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for (
            bone_in,
            q_pts,
            q_sdf,
            skin_pts,
            _,
            clade_id,
            trait_id,
            region_id,
            scale_prior,
            is_crop_bnd,
            has_density_gt,
            q_density,
            q_material,
            q_exposed,
            pres_id,
            log_phys_scale,
            has_phys_scale,
        ) in train_loader:
            bone_in = bone_in.to(device)
            idx = torch.randperm(q_pts.shape[1])[:2048]
            q_sub = q_pts[:, idx].to(device).requires_grad_(True)
            sdf_sub = q_sdf[:, idx].to(device)
            loss_mask = (~is_crop_bnd[:, idx]).to(device)
            skin_pts = skin_pts.to(device)
            clade_in, trait_in, region_in, pres_in, scale_mask_in = _apply_dropout(
                clade_id.to(device),
                trait_id.to(device),
                region_id.to(device),
                pres_id.to(device),
                has_phys_scale.to(device),
            )

            opt.zero_grad()
            pred_sdf, ctx = model(
                bone_in,
                q_sub,
                clade_ids=clade_in,
                trait_ids=trait_in,
                body_region_ids=region_in,
                scan_scale_prior=scale_prior.to(device),
                preservation_state_ids=pres_in,
                log_physical_scale=log_phys_scale.to(device),
                has_physical_scale=scale_mask_in,
                return_stats=True,
            )
            skin_rms = normalize_by_rms(skin_pts, ctx["centroid"], ctx["rms"])
            l_shell = chamfer_distance(ctx["shell_verts_rms"], skin_rms)
            l_sdf = clamped_sdf_loss(pred_sdf, sdf_sub, under_weight=1.35, loss_mask=loss_mask)

            grads = torch.autograd.grad(
                outputs=pred_sdf.sum(),
                inputs=q_sub,
                create_graph=True,
                retain_graph=True,
                only_inputs=True,
            )[0]
            grad_norm = torch.sqrt((grads**2).sum(dim=-1) + 1e-8)
            m_valid = loss_mask.float()
            l_eik = (((grad_norm - 1.0) ** 2) * m_valid).sum() / m_valid.sum().clamp(min=1.0)

            q_pert = (q_sub.detach() + 0.025 * torch.randn_like(q_sub)).detach()
            pred_sdf_pert = model.decode_queries(ctx, q_pert)
            taylor_pred = pred_sdf + (grads * (q_pert - q_sub)).sum(dim=-1)
            l_sdf_smooth = (((pred_sdf_pert - taylor_pred) ** 2) * m_valid).sum() / m_valid.sum().clamp(min=1.0)

            exp_tgt = q_exposed[:, idx].to(device)
            near_bone = (torch.cdist(q_sub.detach(), bone_in[..., :3]).min(dim=-1).values <= 0.12) | (exp_tgt > 0.5)
            m_exp = (loss_mask & near_bone).float()
            l_exp = focal_bce_with_logits(
                ctx["pred_exposed_logits"],
                exp_tgt,
                pos_weight=exp_pos_weight,
                gamma=exp_focal_gamma,
                mask=m_exp,
            )

            loss = l_sdf + 0.25 * l_shell + 0.05 * l_eik + smooth_w * l_sdf_smooth + exp_loss_w * l_exp
            if not torch.isfinite(loss):
                opt.zero_grad()
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total_loss += float(loss.item())
            step += 1
            if max_steps and step >= max_steps:
                break

        scheduler.step()
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for bone_in, q_pts, q_sdf, _, _, clade_id, trait_id, region_id, scale_prior, _, _, _, _, _, pres_id, log_phys_scale, has_phys_scale in val_loader:
                pred = model(
                    bone_in.to(device),
                    q_pts.to(device),
                    clade_ids=clade_id.to(device),
                    trait_ids=trait_id.to(device),
                    body_region_ids=region_id.to(device),
                    scan_scale_prior=scale_prior.to(device),
                    preservation_state_ids=pres_id.to(device),
                    log_physical_scale=log_phys_scale.to(device),
                    has_physical_scale=has_phys_scale.to(device),
                )
                val_loss += float(clamped_sdf_loss(pred, q_sdf.to(device)).item())
        val_loss /= max(1, len(val_loader))
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"Epoch {epoch:03d} | train={total_loss/max(1,len(train_loader)):.5f} | val_sdf={val_loss:.5f}")
        if max_steps and step >= max_steps:
            break

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    model.eval()
    grid_res = 40
    g = np.linspace(-1.55, 1.55, grid_res, dtype=np.float32)
    xx, yy, zz = np.meshgrid(g, g, g, indexing="ij")
    grid_pts = np.stack([xx, yy, zz], axis=-1).reshape(-1, 3)
    step_sz = (g[-1] - g[0]) / (grid_res - 1)
    cds = []
    with torch.no_grad():
        for bone_in, q_pts, q_sdf, _, _, clade_id, trait_id, region_id, scale_prior, _, _, _, _, _, pres_id, log_phys_scale, has_phys_scale in val_loader:
            gt_mask = q_sdf.squeeze(0).abs() < 0.045
            if gt_mask.sum() < 50:
                continue
            gt_surf = q_pts.squeeze(0)[gt_mask].to(device)
            ctx = model.encode_context(
                bone_in.to(device),
                clade_ids=clade_id.to(device),
                trait_ids=trait_id.to(device),
                body_region_ids=region_id.to(device),
                scan_scale_prior=scale_prior.to(device),
                preservation_state_ids=pres_id.to(device),
                log_physical_scale=log_phys_scale.to(device),
                has_physical_scale=has_phys_scale.to(device),
            )
            preds = []
            for i in range(0, len(grid_pts), 4096):
                chunk = torch.from_numpy(grid_pts[i : i + 4096]).unsqueeze(0).to(device)
                preds.append(model.decode_queries(ctx, chunk).squeeze(0).cpu().numpy())
            sdf_grid = np.concatenate(preds, axis=0).reshape(grid_res, grid_res, grid_res)
            if not (sdf_grid.min() < 0.0 < sdf_grid.max()):
                continue
            verts, _, _, _ = marching_cubes(sdf_grid, level=0.0)
            pred_surf = torch.from_numpy((verts * step_sz + g[0]).astype(np.float32)).to(device)
            if len(pred_surf) > 2048:
                pred_surf = pred_surf[torch.randperm(len(pred_surf), device=device)[:2048]]
            if len(gt_surf) > 2048:
                gt_surf = gt_surf[torch.randperm(len(gt_surf), device=device)[:2048]]
            cds.append(float(chamfer_distance(pred_surf.unsqueeze(0), gt_surf.unsqueeze(0)).item()))
    val_cd = float(np.mean(cds)) if cds else float("nan")
    print(f"Val Chamfer Distance (shell_sdf) = {val_cd:.5f} (n={len(cds)})")
    return model, best_val


def train_unet_macro_sdf(
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float,
    smoke_test: bool,
    grid_res: int = 48,
    base_channels: int = 32,
    smooth_w: float = 0.15,
    exp_pos_weight: float = 35.0,
    exp_focal_gamma: float = 2.0,
    exp_loss_w: float = 0.12,
    under_weight: float = 1.5,
    roi_query_frac: float = 0.35,
    ext_concav_weight: float = 2.5,
    head_section_weight: float = 0.35,
):
    model = UNetMacroSDF(grid_res=grid_res, base_channels=base_channels).to(device)
    print(
        f"Arch=unet_macro_sdf | Params={model.count_parameters():,} | grid_res={grid_res} "
        f"| base_ch={base_channels} | roi_q={roi_query_frac} | under_w={under_weight} "
        f"| ext_concav_w={ext_concav_weight} | head_w={head_section_weight}"
    )
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    best_val = float("inf")
    best_state = None
    max_steps = 20 if smoke_test else None
    step = 0

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        total_sdf = 0.0
        total_macro = 0.0
        n_batches = 0

        for (
            bone_in,
            q_pts,
            q_sdf,
            _skin_pts,
            _,
            clade_id,
            trait_id,
            region_id,
            scale_prior,
            is_crop_bnd,
            has_density_gt,
            q_density,
            q_material,
            q_exposed,
            pres_id,
            log_phys_scale,
            has_phys_scale,
        ) in train_loader:
            bone_in = bone_in.to(device)
            b_sz, n_q = q_pts.shape[:2]
            n_sub = min(2048, n_q)
            if roi_query_frac > 0.0:
                n_roi = int(n_sub * roi_query_frac)
                idx_list = []
                for bi in range(b_sz):
                    r_q = torch.linalg.norm(q_pts[bi], dim=-1)
                    r_thresh = torch.quantile(r_q, 0.55)
                    roi_mask = (~is_crop_bnd[bi]) & (q_sdf[bi].abs() <= 0.045) & ((r_q >= r_thresh) | (q_exposed[bi] > 0.25))
                    roi_pool = torch.nonzero(roi_mask, as_tuple=False).squeeze(-1)
                    if len(roi_pool) >= n_roi and n_roi > 0:
                        sel_roi = roi_pool[torch.randperm(len(roi_pool))[:n_roi]]
                        keep_mask = torch.ones(n_q, dtype=torch.bool)
                        keep_mask[sel_roi] = False
                        rest_pool = torch.nonzero(keep_mask, as_tuple=False).squeeze(-1)
                        sel_rest = rest_pool[torch.randperm(len(rest_pool))[: n_sub - n_roi]]
                        idx_list.append(torch.cat([sel_roi, sel_rest], dim=0))
                    else:
                        idx_list.append(torch.randperm(n_q)[:n_sub])
                idx_b = torch.stack(idx_list, dim=0)
            else:
                idx_b = torch.stack([torch.randperm(n_q)[:n_sub] for _ in range(b_sz)], dim=0)

            b_range_q = torch.arange(b_sz)[:, None]
            q_sub = q_pts[b_range_q, idx_b].to(device).requires_grad_(True)
            sdf_sub = q_sdf[b_range_q, idx_b].to(device)
            loss_mask = (~is_crop_bnd[b_range_q, idx_b]).to(device)
            exp_sub = q_exposed[b_range_q, idx_b].to(device)
            dens_sub = q_density[b_range_q, idx_b].to(device)
            mat_sub = q_material[b_range_q, idx_b].to(device)
            clade_in, trait_in, region_in, pres_in, scale_mask_in = _apply_dropout(
                clade_id.to(device),
                trait_id.to(device),
                region_id.to(device),
                pres_id.to(device),
                has_phys_scale.to(device),
            )
            scale_in = scale_prior.to(device)

            opt.zero_grad()
            pred_sdf, ctx = model(
                bone_in,
                q_sub,
                clade_ids=clade_in,
                trait_ids=trait_in,
                body_region_ids=region_in,
                scan_scale_prior=scale_in,
                preservation_state_ids=pres_in,
                log_physical_scale=log_phys_scale.to(device),
                has_physical_scale=scale_mask_in,
                return_stats=True,
            )
            bd_sub = torch.cdist(q_sub.detach(), bone_in[..., :3]).min(dim=-1).values
            exp_sub_w = 1.0 + 3.0 * exp_sub
            if ext_concav_weight != 1.0:
                ext_fp_mask = (sdf_sub > 0.01) & (pred_sdf.detach() < 0.0) & (bd_sub < 0.25)
                exp_sub_w = exp_sub_w * torch.where(ext_fp_mask, float(ext_concav_weight), 1.0)
            if head_section_weight != 1.0:
                is_head = (region_id.to(device) == REGION_TO_ID["head_neck"]).unsqueeze(1)
                exp_sub_w = exp_sub_w * torch.where(is_head, float(head_section_weight), 1.0)

            l_sdf = clamped_sdf_loss(
                pred_sdf, sdf_sub, under_weight=under_weight, loss_mask=loss_mask, point_weights=exp_sub_w
            )
            macro_sdf_world = ctx["macro_sdf"] * ctx["rms"].squeeze(-1)
            l_macro = clamped_sdf_loss(
                macro_sdf_world, sdf_sub, under_weight=under_weight, loss_mask=loss_mask, point_weights=exp_sub_w
            )

            grads = torch.autograd.grad(
                outputs=pred_sdf.sum(),
                inputs=q_sub,
                create_graph=True,
                retain_graph=True,
                only_inputs=True,
            )[0]
            grad_norm = torch.sqrt((grads**2).sum(dim=-1) + 1e-8)
            m_valid = loss_mask.float()
            l_eik = (((grad_norm - 1.0) ** 2) * m_valid).sum() / m_valid.sum().clamp(min=1.0)

            loss = l_sdf + 0.5 * l_macro + 0.05 * l_eik

            if smooth_w > 0.0:
                q_pert = (q_sub.detach() + 0.025 * torch.randn_like(q_sub)).detach()
                pred_sdf_pert = model.decode_queries(ctx, q_pert)
                taylor_pred = pred_sdf + (grads * (q_pert - q_sub)).sum(dim=-1)
                l_sdf_smooth = (((pred_sdf_pert - taylor_pred) ** 2) * m_valid).sum() / m_valid.sum().clamp(min=1.0)
                loss = loss + smooth_w * l_sdf_smooth

            m_dens = (has_density_gt.to(device).unsqueeze(1) & loss_mask).float()
            if m_dens.sum() > 0:
                l_dens = (F.smooth_l1_loss(ctx["pred_density"], dens_sub, reduction="none") * m_dens).sum() / m_dens.sum().clamp(min=1.0)
                l_mat = (F.cross_entropy(ctx["pred_material_logits"].transpose(1, 2), mat_sub, reduction="none") * m_dens).sum() / m_dens.sum().clamp(min=1.0)
                loss = loss + 0.05 * l_dens + 0.02 * l_mat

            m_exp = loss_mask.float()
            l_exp_bce = focal_bce_with_logits(
                ctx["pred_exposed_logits"], exp_sub, pos_weight=exp_pos_weight, gamma=exp_focal_gamma, mask=m_exp
            )
            l_exp_dice = soft_dice_loss_with_logits(ctx["pred_exposed_logits"], exp_sub, mask=m_exp)
            l_exp_rank = exposure_ranking_loss(
                ctx["pred_exposed_logits"], exp_sub, hard_neg_mask=(bd_sub <= 0.05) & loss_mask
            )
            loss = loss + exp_loss_w * (l_exp_bce + 0.5 * l_exp_dice + 0.25 * l_exp_rank)

            if not torch.isfinite(loss):
                print(f"[warn] Non-finite loss at epoch={epoch} step={step}: {float(loss.item())}; skipping batch")
                opt.zero_grad()
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            total_loss += float(loss.item())
            total_sdf += float(l_sdf.item())
            total_macro += float(l_macro.item())
            n_batches += 1
            step += 1
            if max_steps and step >= max_steps:
                break

        scheduler.step()
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for bone_in, q_pts, q_sdf, _, _, clade_id, trait_id, region_id, scale_prior, is_crop_bnd, _, _, _, _, pres_id, log_phys_scale, has_phys_scale in val_loader:
                pred = model(
                    bone_in.to(device),
                    q_pts.to(device),
                    clade_ids=clade_id.to(device),
                    trait_ids=trait_id.to(device),
                    body_region_ids=region_id.to(device),
                    scan_scale_prior=scale_prior.to(device),
                    preservation_state_ids=pres_id.to(device),
                    log_physical_scale=log_phys_scale.to(device),
                    has_physical_scale=has_phys_scale.to(device),
                )
                val_mask = (~is_crop_bnd).to(device)
                val_loss += float(clamped_sdf_loss(pred, q_sdf.to(device), loss_mask=val_mask).item())
        val_loss /= max(1, len(val_loader))
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        nb = max(1, n_batches)
        print(
            f"Epoch {epoch:03d} | train={total_loss/nb:.5f} | train_sdf={total_sdf/nb:.5f} "
            f"| train_macro={total_macro/nb:.5f} | val_sdf={val_loss:.5f}"
        )
        if max_steps and step >= max_steps:
            break

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    model.eval()
    val_grid_res = 48
    cds = []
    with torch.no_grad():
        for bone_in, q_pts, q_sdf, _, _, clade_id, trait_id, region_id, scale_prior, _, _, _, _, _, pres_id, log_phys_scale, has_phys_scale in val_loader:
            gt_mask = q_sdf.squeeze(0).abs() < 0.045
            if gt_mask.sum() < 50:
                continue
            gt_surf = q_pts.squeeze(0)[gt_mask].to(device)
            b_xyz_np = bone_in.squeeze(0)[..., :3].cpu().numpy()
            b_center = 0.5 * (b_xyz_np.min(axis=0) + b_xyz_np.max(axis=0))
            half_span = float((b_xyz_np.max(axis=0) - b_xyz_np.min(axis=0)).max()) * 0.5 + 0.45
            gx = np.linspace(b_center[0] - half_span, b_center[0] + half_span, val_grid_res, dtype=np.float32)
            gy = np.linspace(b_center[1] - half_span, b_center[1] + half_span, val_grid_res, dtype=np.float32)
            gz = np.linspace(b_center[2] - half_span, b_center[2] + half_span, val_grid_res, dtype=np.float32)
            xx, yy, zz = np.meshgrid(gx, gy, gz, indexing="ij")
            grid_pts = np.stack([xx, yy, zz], axis=-1).reshape(-1, 3)
            step_sz = (2.0 * half_span) / (val_grid_res - 1)
            ctx = model.encode_context(
                bone_in.to(device),
                clade_ids=clade_id.to(device),
                trait_ids=trait_id.to(device),
                body_region_ids=region_id.to(device),
                scan_scale_prior=scale_prior.to(device),
                preservation_state_ids=pres_id.to(device),
                log_physical_scale=log_phys_scale.to(device),
                has_physical_scale=has_phys_scale.to(device),
            )
            preds = []
            for i in range(0, len(grid_pts), 4096):
                chunk = torch.from_numpy(grid_pts[i : i + 4096]).unsqueeze(0).to(device)
                preds.append(model.decode_queries(ctx, chunk).squeeze(0).cpu().numpy())
            sdf_grid = np.concatenate(preds, axis=0).reshape(val_grid_res, val_grid_res, val_grid_res)
            if not (sdf_grid.min() < 0.0 < sdf_grid.max()):
                continue
            pad_val = float(max(sdf_grid.max(), 0.05))
            verts, _, _, _ = marching_cubes(np.pad(sdf_grid, 1, mode="constant", constant_values=pad_val), level=0.0)
            verts = (verts - 1.0) * step_sz + np.array([gx[0], gy[0], gz[0]], dtype=np.float32)
            pred_surf = torch.from_numpy(verts.astype(np.float32)).to(device)
            if len(pred_surf) > 2048:
                pred_surf = pred_surf[torch.randperm(len(pred_surf), device=device)[:2048]]
            if len(gt_surf) > 2048:
                gt_surf = gt_surf[torch.randperm(len(gt_surf), device=device)[:2048]]
            cds.append(float(chamfer_distance(pred_surf.unsqueeze(0), gt_surf.unsqueeze(0)).item()))
    val_cd = float(np.mean(cds)) if cds else float("nan")
    print(f"Val Chamfer Distance (unet_macro_sdf) = {val_cd:.5f} (n={len(cds)})")
    return model, best_val


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", choices=["cvae_sdf", "hull_flow", "hybrid_sdf", "shell_sdf", "unet_macro_sdf"], required=True)
    parser.add_argument("--dataset-dir", default="data/dataset")
    parser.add_argument("--hf-dataset", default="Danybol2/osteowrap-dataset-full")
    parser.add_argument("--hf-repo", default="Danybol2/osteowrap-mvp")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--hull-subdiv", type=int, default=5)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--full-pool", action="store_true", help="Train on train+val combined (including Crocodylia/Aves) and save as -final.pt")
    parser.add_argument("--num-freqs", type=int, default=4)
    parser.add_argument("--bridged-grid-res", type=int, default=80)
    parser.add_argument("--smooth-w", type=float, default=0.15)
    parser.add_argument("--alpha-smooth-w", type=float, default=0.05)
    parser.add_argument("--void-w", type=float, default=0.10)
    parser.add_argument("--exp-pos-weight", type=float, default=35.0)
    parser.add_argument("--exp-focal-gamma", type=float, default=2.0)
    parser.add_argument("--exp-loss-w", type=float, default=0.12)
    parser.add_argument("--oversample-large", action="store_true", help="Oversample large-bodied / quadruped specimens 2.5x")
    parser.add_argument("--min-thickness", type=float, default=0.002, help="Minimum non-exposed thickness in RMS units")
    parser.add_argument("--under-weight", type=float, default=1.0, help="Asymmetric penalty for under-predicting interior SDF")
    parser.add_argument("--no-gate-thickness", action="store_true", help="Disable OST-095 alpha-gated thickness + signed bridged residual")
    parser.add_argument("--torso-only-bridged", action="store_true", help="Enable OST-099 torso-only part-aware cavity proxy")
    parser.add_argument("--num-tokens", type=int, default=512, help="Number of bone anchor tokens (512, 1024, 2048)")
    parser.add_argument("--anchor-sampling", choices=["uniform", "stratified"], default="uniform", help="OST-102 anchor sampling")
    parser.add_argument("--pe-anneal", action="store_true", help="OST-103 coarse-to-fine PE annealing for freqs >= 4")
    parser.add_argument("--use-local-knn-bypass", action="store_true", help="OST-104 local high-res kNN geometry bypass")
    parser.add_argument("--local-knn-k", type=int, default=24, help="k neighbors for OST-104 local kNN bypass")
    parser.add_argument("--query-mode", choices=["pe_bypass", "unified_knn", "two_stage_knn"], default="pe_bypass", help="Phase 40 query token initialization/decoding mode")
    parser.add_argument("--zero-alpha", action="store_true", help="Zero-Alpha Single-Head Residual SDF (input-only cavity features)")
    parser.add_argument("--smin-fallback", action="store_true", help="OST-109: Conditional Eikonal-safe smin fallback inside torso OBB")
    parser.add_argument("--smin-k", type=float, default=0.08, help="Smooth-union k for OST-109 smin fallback")
    parser.add_argument("--use-spherical-visibility", action="store_true", help="OST-119: GPU ray-cast Spherical Visibility & SH cavity features")
    parser.add_argument("--sv-num-rays", type=int, default=48, help="Number of Fibonacci-sphere rays for OST-119")
    parser.add_argument("--sv-r-hit", type=float, default=0.055, help="Surfel hit radius in RMS space for OST-119")
    parser.add_argument("--sv-t-max", type=float, default=1.25, help="Ray truncation distance in RMS space for OST-119")
    parser.add_argument("--use-semantic-exposure", action="store_true", help="OST-124: Endoskeleton-only d_bone + semantic exposure kNN channel")
    parser.add_argument("--ext-concav-weight", type=float, default=1.0, help="OST-141: Negative-margin weight for exterior-concavity FP")
    parser.add_argument("--head-section-weight", type=float, default=1.0, help="OST-141: Loss weight for partial head_neck scans")
    parser.add_argument("--roi-query-frac", type=float, default=0.0, help="Fraction of batch queries from near-surface peripheral/exposed ROI")
    parser.add_argument("--ckpt-suffix", default="", help="Optional suffix for HF repo checkpoint filename")
    parser.add_argument("--out-dir", default="outputs/checkpoints")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds_dir = Path(args.dataset_dir)
    if args.hf_dataset and not ds_dir.exists():
        dl_dir = snapshot_download(
            repo_id=args.hf_dataset,
            repo_type="dataset",
            token=os.environ.get("HF_TOKEN"),
        )
        ds_dir = Path(dl_dir)

    hull_sub = args.hull_subdiv if args.arch == "hull_flow" else 4
    train_ds = Phase19Dataset(ds_dir / "train", augment=True, hull_subdiv=hull_sub, smoke_limit=2 if args.smoke_test else None)
    val_ds = Phase19Dataset(ds_dir / "val", augment=False, hull_subdiv=hull_sub, smoke_limit=1 if args.smoke_test else None)
    if args.full_pool and not args.smoke_test:
        train_ds.files = sorted(list((ds_dir / "train").glob("*.npz")) + list((ds_dir / "val").glob("*.npz")))
        print(f"[full-pool] Combined train+val: {len(train_ds.files)} specimens")

    if args.oversample_large and len(train_ds.files) > 0:
        weights = []
        for fpath in train_ds.files:
            w = 1.0
            with np.load(fpath) as d:
                cid = int(d["clade_id"]) if "clade_id" in d else 0
                has_sc = bool(d["has_physical_scale"]) if "has_physical_scale" in d else False
                log_sc = float(d["log_physical_scale"]) if "log_physical_scale" in d else 0.0
                if cid in (2, 5, 6) or (has_sc and log_sc > 0.0):
                    w = 2.5
            weights.append(w)
        sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)
        train_loader = DataLoader(train_ds, batch_size=min(args.batch_size, len(train_ds)), sampler=sampler)
        print(f"[oversample-large] Weighted {sum(w > 1.0 for w in weights)}/{len(weights)} specimens at 2.5x")
    else:
        train_loader = DataLoader(train_ds, batch_size=min(args.batch_size, len(train_ds)), shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False)

    t0 = time.time()
    epochs = 20 if args.smoke_test else args.epochs
    model_kwargs = {"num_freqs": args.num_freqs}
    if args.arch == "cvae_sdf":
        model, best_val = train_cvae_sdf(
            train_loader, val_loader, device, epochs, args.lr, args.smoke_test,
            hybrid=False, num_freqs=args.num_freqs,
        )
        prefix = "osteowrap-cvae-sdf"
    elif args.arch == "hybrid_sdf":
        gate_t = not args.no_gate_thickness
        model_kwargs["bridged_grid_res"] = args.bridged_grid_res
        model_kwargs["min_thickness"] = args.min_thickness
        model_kwargs["gate_thickness_by_alpha"] = gate_t
        model_kwargs["torso_only_bridged"] = args.torso_only_bridged
        model_kwargs["num_tokens"] = args.num_tokens
        model_kwargs["anchor_sampling"] = args.anchor_sampling
        model_kwargs["use_local_knn_bypass"] = args.use_local_knn_bypass
        model_kwargs["local_knn_k"] = args.local_knn_k
        model_kwargs["query_mode"] = args.query_mode
        model_kwargs["zero_alpha"] = args.zero_alpha
        model_kwargs["smin_fallback"] = args.smin_fallback
        model_kwargs["smin_k"] = args.smin_k
        model_kwargs["use_spherical_visibility"] = args.use_spherical_visibility
        model_kwargs["sv_num_rays"] = args.sv_num_rays
        model_kwargs["sv_r_hit"] = args.sv_r_hit
        model_kwargs["sv_t_max"] = args.sv_t_max
        model_kwargs["use_semantic_exposure"] = args.use_semantic_exposure
        model, best_val = train_cvae_sdf(
            train_loader, val_loader, device, epochs, args.lr, args.smoke_test,
            hybrid=True, num_freqs=args.num_freqs, bridged_grid_res=args.bridged_grid_res,
            smooth_w=args.smooth_w, alpha_smooth_w=args.alpha_smooth_w, void_w=args.void_w,
            exp_pos_weight=args.exp_pos_weight, exp_focal_gamma=args.exp_focal_gamma, exp_loss_w=args.exp_loss_w,
            min_thickness=args.min_thickness, gate_thickness_by_alpha=gate_t, under_weight=args.under_weight,
            torso_only_bridged=args.torso_only_bridged,
            num_tokens=args.num_tokens,
            anchor_sampling=args.anchor_sampling,
            pe_anneal=args.pe_anneal,
            use_local_knn_bypass=args.use_local_knn_bypass,
            local_knn_k=args.local_knn_k,
            roi_query_frac=args.roi_query_frac,
            query_mode=args.query_mode,
            zero_alpha=args.zero_alpha,
            smin_fallback=args.smin_fallback,
            smin_k=args.smin_k,
            use_spherical_visibility=args.use_spherical_visibility,
            sv_num_rays=args.sv_num_rays,
            sv_r_hit=args.sv_r_hit,
            sv_t_max=args.sv_t_max,
            use_semantic_exposure=args.use_semantic_exposure,
            ext_concav_weight=args.ext_concav_weight,
            head_section_weight=args.head_section_weight,
        )
        prefix = "osteowrap-hybrid-sdf"
    elif args.arch == "shell_sdf":
        model_kwargs["hull_subdiv"] = 4
        model, best_val = train_shell_sdf(
            train_loader, val_loader, device, epochs, args.lr, args.smoke_test,
            num_freqs=args.num_freqs, smooth_w=args.smooth_w,
            exp_pos_weight=args.exp_pos_weight, exp_focal_gamma=args.exp_focal_gamma, exp_loss_w=args.exp_loss_w,
        )
        prefix = "osteowrap-shell-sdf"
    elif args.arch == "unet_macro_sdf":
        model_kwargs = {"grid_res": 48, "base_channels": 32}
        model, best_val = train_unet_macro_sdf(
            train_loader, val_loader, device, epochs, args.lr, args.smoke_test,
            grid_res=48, base_channels=32, smooth_w=args.smooth_w,
            exp_pos_weight=args.exp_pos_weight, exp_focal_gamma=args.exp_focal_gamma, exp_loss_w=args.exp_loss_w,
            under_weight=args.under_weight, roi_query_frac=args.roi_query_frac,
            ext_concav_weight=args.ext_concav_weight, head_section_weight=args.head_section_weight,
        )
        prefix = "osteowrap-unet-macro-sdf"
    else:
        model, best_val = train_hull_flow(train_loader, val_loader, device, epochs, args.lr, args.smoke_test)
        prefix = "osteowrap-hull-flow"
        model_kwargs = {}

    elapsed = time.time() - t0
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base_name = f"{prefix}-smoke" if args.smoke_test else (f"{prefix}-final" if args.full_pool else f"{prefix}-mvp")
    ckpt_name = f"{base_name}{args.ckpt_suffix}.pt"
    ckpt_path = out_dir / ckpt_name
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_kwargs": model_kwargs,
            "arch": args.arch,
            "best_val": best_val,
            "full_pool": args.full_pool,
        },
        ckpt_path,
    )
    print(f"Saved {ckpt_path} | best_val={best_val:.5f} | time={elapsed:.1f}s")

    hf_token = os.environ.get("HF_TOKEN")
    if hf_token:
        api = HfApi(token=hf_token)
        api.upload_file(path_or_fileobj=str(ckpt_path), path_in_repo=ckpt_name, repo_id=args.hf_repo)
        print(f"Pushed {ckpt_name} to hf://{args.hf_repo}")


if __name__ == "__main__":
    main()

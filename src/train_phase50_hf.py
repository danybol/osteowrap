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
#   "matplotlib>=3.8",
#   "pillow>=10.0",
#   "osteowrap @ git+https://github.com/danybol/osteowrap.git@main",
# ]
# ///
"""Phase 50 HF Jobs training & evaluation for DirectMacroSDFNet (synthetic quadrupeds + 75 real CT)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import time

from huggingface_hub import HfApi, hf_hub_download, snapshot_download
import numpy as np
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
import trimesh

from src.data.build_dataset import synthetic_crop_specimen
from src.data.traits import REGION_TO_ID
from src.model.direct_sdf import DirectMacroSDFNet
from src.model.losses import chamfer_distance, clamped_sdf_loss, eikonal_loss, focal_bce_with_logits


class Phase50Dataset(Dataset):
    """Loads real CT + synthetic quadruped .npz specimens with is_synthetic flag."""

    def __init__(
        self,
        npz_files: list[Path],
        augment: bool = False,
        crop_prob: float = 0.25,
        head_section_weight: float = 0.35,
    ) -> None:
        self.files = sorted(npz_files)
        self.augment = augment
        self.crop_prob = crop_prob if augment else 0.0
        self.head_section_weight = head_section_weight

    def __len__(self) -> int:
        return len(self.files)

    def get_sample_weights(self) -> list[float]:
        weights = []
        for p in self.files:
            with np.load(p) as d:
                reg = int(d["body_region_id"]) if "body_region_id" in d else REGION_TO_ID["full_body"]
                is_syn = bool(d["is_synthetic"]) if "is_synthetic" in d else False
            if is_syn:
                weights.append(1.0)
            elif reg == REGION_TO_ID["head_neck"]:
                weights.append(self.head_section_weight)
            elif reg == REGION_TO_ID["full_body"]:
                weights.append(2.0)
            else:
                weights.append(1.0)
        return weights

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
            q_exposed = data["query_is_exposed"].astype(np.float32) if "query_is_exposed" in data else np.zeros(len(q_pts), dtype=np.float32)
            pres_id = int(data["preservation_state_id"]) if "preservation_state_id" in data else 0
            is_syn = int(bool(data["is_synthetic"])) if "is_synthetic" in data else 0

        if self.augment and not is_syn and region_id == REGION_TO_ID["full_body"] and random.random() < self.crop_prob:
            b_pts, b_nrm, q_pts, q_sdf, is_crop_bnd, region_name, scale_prior, sliced = synthetic_crop_specimen(
                b_pts, b_nrm, q_pts, q_sdf, extra_query_arrays={"q_exposed": q_exposed}
            )
            q_exposed = sliced["q_exposed"]
            region_id = REGION_TO_ID.get(region_name, 0)

        if self.augment:
            theta = random.uniform(0, 2 * np.pi)
            c, s = np.cos(theta), np.sin(theta)
            rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
            b_pts = b_pts @ rot.T
            q_pts = q_pts @ rot.T
            scale = random.uniform(0.95, 1.05)
            b_pts = b_pts * scale
            q_pts = q_pts * scale
            q_sdf = q_sdf * scale

        return (
            torch.from_numpy(b_pts),
            torch.from_numpy(q_pts),
            torch.from_numpy(q_sdf),
            torch.tensor(clade_id, dtype=torch.long),
            torch.from_numpy(trait_ids),
            torch.tensor(region_id, dtype=torch.long),
            torch.tensor(pres_id, dtype=torch.long),
            torch.tensor([scale_prior], dtype=torch.float32),
            torch.tensor(is_syn, dtype=torch.long),
            torch.from_numpy(is_crop_bnd),
            torch.from_numpy(q_exposed),
        )


def compute_batch_loss(
    model: DirectMacroSDFNet,
    batch,
    device: torch.device,
    n_queries: int = 4096,
    ext_concav_weight: float = 2.5,
    under_weight: float = 1.5,
    eikonal_weight: float = 0.05,
) -> tuple[torch.Tensor, dict[str, float]]:
    b_pts, q_pts, q_sdf, clade_id, trait_ids, reg_id, pres_id, sc_prior, is_syn, is_bnd, q_exp = [
        x.to(device) for x in batch
    ]
    B, Q, _ = q_pts.shape
    idx = torch.randperm(Q, device=device)[:n_queries]
    q_sub = q_pts[:, idx, :].detach().requires_grad_(True)
    sdf_sub = q_sdf[:, idx]
    bnd_sub = is_bnd[:, idx]
    exp_sub = q_exp[:, idx]

    out = model(
        b_pts,
        q_sub,
        clade_ids=clade_id,
        trait_ids=trait_ids,
        body_region_ids=reg_id,
        preservation_state_ids=pres_id,
        scan_scale_prior=sc_prior,
        is_synthetic=is_syn,
    )
    pred_sdf = out["sdf"]
    macro_sdf = out["macro_sdf"]
    exp_logits = out["exposed_logits"]

    # Asymmetric + ext_concav + boundary-masked SDF loss
    valid = ~bnd_sub
    err_fine = clamped_sdf_loss(pred_sdf, sdf_sub, delta=0.10, reduction="none")
    err_macro = clamped_sdf_loss(macro_sdf, sdf_sub, delta=0.10, reduction="none")

    # Under-prediction penalty (pred > gt inside flesh) & exterior-concavity FP penalty (pred < 0 outside GT)
    w = torch.ones_like(sdf_sub)
    w = torch.where((sdf_sub < 0) & (pred_sdf > sdf_sub), w * under_weight, w)
    w = torch.where((sdf_sub > 0.02) & (pred_sdf < 0.02), w * ext_concav_weight, w)
    w = torch.where(valid, w, torch.zeros_like(w))
    denom = w.sum().clamp(min=1.0)

    l_sdf = (err_fine * w).sum() / denom
    l_macro = (err_macro * w).sum() / denom
    l_eik = eikonal_loss(pred_sdf, q_sub)
    l_exp = focal_bce_with_logits(exp_logits, exp_sub, pos_weight=4.0)

    loss = l_sdf + 0.35 * l_macro + eikonal_weight * l_eik + 0.08 * l_exp
    return loss, {"sdf": float(l_sdf.item()), "macro": float(l_macro.item()), "eik": float(l_eik.item())}


@torch.no_grad()
def evaluate_val_scorecard(
    model: DirectMacroSDFNet,
    val_files: list[Path],
    device: torch.device,
    grid_res: int = 96,
) -> dict[str, float]:
    """Compute held-out real-CT scorecard: Val CD, 3D IoU, Vol Ratio, Ext-Concav FP, Bone Containment."""
    model.eval()
    cds, ious, vols, ext_fps, b_conts = [], [], [], [], []
    coords = torch.linspace(-1.2, 1.2, grid_res, device=device)
    gx, gy, gz = torch.meshgrid(coords, coords, coords, indexing="ij")
    grid_pts = torch.stack([gx, gy, gz], dim=-1).reshape(1, -1, 3)
    voxel_spacing = 2.4 / (grid_res - 1)

    for p in val_files:
        with np.load(p) as d:
            b_pts = torch.from_numpy(d["bone_points"].astype(np.float32)).unsqueeze(0).to(device)
            q_pts = torch.from_numpy(d["query_points"].astype(np.float32)).unsqueeze(0).to(device)
            q_sdf = d["query_sdf"].astype(np.float32)
            clade_id = torch.tensor([int(d["clade_id"]) if "clade_id" in d else 0], dtype=torch.long, device=device)
            trait_ids = torch.from_numpy(d["trait_ids"].astype(np.int64)).unsqueeze(0).to(device) if "trait_ids" in d else None
            reg_id = torch.tensor([int(d["body_region_id"]) if "body_region_id" in d else 1], dtype=torch.long, device=device)
            pres_id = torch.tensor([int(d["preservation_state_id"]) if "preservation_state_id" in d else 0], dtype=torch.long, device=device)
            sc_prior = torch.tensor([[float(d["scan_scale_prior"]) if "scan_scale_prior" in d else 1.0]], dtype=torch.float32, device=device)
            is_syn = torch.zeros(1, dtype=torch.long, device=device)

        macro_grid, feat_grid, cond = model.encode_grid(
            b_pts, clade_ids=clade_id, trait_ids=trait_ids, body_region_ids=reg_id,
            preservation_state_ids=pres_id, scan_scale_prior=sc_prior, is_synthetic=is_syn,
        )
        # Query metrics on GT query_points
        pred_q, _, _ = model.decode_queries(q_pts, macro_grid, feat_grid, cond)
        pred_q_np = pred_q.squeeze(0).cpu().numpy()

        gt_in = q_sdf <= 0.0
        pr_in = pred_q_np <= 0.0
        inter = float((gt_in & pr_in).sum())
        union = float((gt_in | pr_in).sum())
        ious.append(inter / max(union, 1.0))
        vols.append(float(pr_in.sum()) / max(float(gt_in.sum()), 1.0))

        ext_mask = q_sdf > 0.03
        if ext_mask.any():
            ext_fps.append(float((pred_q_np[ext_mask] <= 0.0).mean()))

        # Bone containment
        pred_b, _, _ = model.decode_queries(b_pts, macro_grid, feat_grid, cond)
        b_conts.append(float((pred_b.squeeze(0).cpu().numpy() <= 0.005).mean()))

        # Marching cubes Chamfer Distance
        sdfs = []
        for i in range(0, grid_pts.shape[1], 16384):
            ps, _, _ = model.decode_queries(grid_pts[:, i : i + 16384, :], macro_grid, feat_grid, cond)
            sdfs.append(ps)
        vol = torch.cat(sdfs, dim=1).reshape(grid_res, grid_res, grid_res).cpu().numpy()
        if vol.min() < 0.0 < vol.max():
            verts, faces, _, _ = marching_cubes(vol, level=0.0, spacing=(voxel_spacing,) * 3)
            verts = verts - 1.2
            pred_mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
            pred_surf, _ = trimesh.sample.sample_surface(pred_mesh, 2048)
        else:
            pred_surf = b_pts.squeeze(0).cpu().numpy()[:2048]

        gt_surf_mask = np.abs(q_sdf) < 0.045
        gt_surf = d["query_points"][gt_surf_mask] if gt_surf_mask.sum() >= 64 else d["query_points"][np.argsort(np.abs(q_sdf))[:512]]
        sel = np.random.default_rng(42).choice(len(gt_surf), size=min(2048, len(gt_surf)), replace=len(gt_surf) < 2048)
        cd = chamfer_distance(
            torch.from_numpy(pred_surf.astype(np.float32)).unsqueeze(0).to(device),
            torch.from_numpy(gt_surf[sel].astype(np.float32)).unsqueeze(0).to(device),
        )
        cds.append(float(cd.item()))

    return {
        "val_chamfer": float(np.mean(cds)),
        "val_iou_3d": float(np.mean(ious)),
        "val_vol_ratio": float(np.mean(vols)),
        "val_ext_concav_fp": float(np.mean(ext_fps)) if ext_fps else 0.0,
        "val_bone_contain": float(np.mean(b_conts)),
        "n_val": len(val_files),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train DirectMacroSDFNet on synthetic quadrupeds + 75 real CT.")
    parser.add_argument("--real-repo", type=str, default="Danybol2/osteowrap-dataset-full")
    parser.add_argument("--syn-repo", type=str, default="Danybol2/osteowrap-synthetic-quadrupeds")
    parser.add_argument("--hf-model-repo", type=str, default="Danybol2/osteowrap-mvp")
    parser.add_argument("--ckpt-name", type=str, default="osteowrap-direct-sdf-p50.pt")
    parser.add_argument("--epochs-pretrain", type=int, default=25)
    parser.add_argument("--epochs-finetune", type=int, default=45)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--head-section-weight", type=float, default=0.35)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[phase50] device={device}")

    real_dir = Path(snapshot_download(repo_id=args.real_repo, repo_type="dataset"))
    syn_dir = Path(snapshot_download(repo_id=args.syn_repo, repo_type="dataset"))
    idx_data = json.loads((real_dir / "dataset_index.json").read_text())

    train_real, val_real = [], []
    for sp in idx_data["specimens"]:
        if not sp.get("in_hf_dataset"):
            continue
        p = real_dir / "extracted_512" / sp["id"] / f"{sp['id']}.npz"
        if not p.exists():
            continue
        if sp.get("hf_split") == "val":
            val_real.append(p)
        else:
            train_real.append(p)

    syn_files = sorted(syn_dir.glob("*.npz"))
    print(f"[phase50] real_train={len(train_real)}, real_val={len(val_real)}, synthetic={len(syn_files)}")
    if args.smoke:
        train_real = train_real[:12]
        val_real = val_real[:4]
        syn_files = syn_files[:12]
        args.epochs_pretrain = 2
        args.epochs_finetune = 2

    model = DirectMacroSDFNet(grid_res=48, base_ch=32, d_model=192, nhead=6, num_bottleneck_layers=3).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[phase50] DirectMacroSDFNet params={n_params:,}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    total_epochs = args.epochs_pretrain + args.epochs_finetune
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(total_epochs, 1), eta_min=1e-5)

    # Stage 1: Synthetic quadruped pretraining
    syn_ds = Phase50Dataset(syn_files, augment=True, crop_prob=0.0)
    syn_loader = DataLoader(syn_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)

    t0 = time.time()
    for ep in range(1, args.epochs_pretrain + 1):
        model.train()
        losses = []
        for batch in syn_loader:
            opt.zero_grad()
            loss, _ = compute_batch_loss(model, batch, device)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.item()))
        sched.step()
        if ep % 5 == 0 or ep == args.epochs_pretrain:
            print(f"[pretrain ep {ep}/{args.epochs_pretrain}] loss={np.mean(losses):.4f} ({time.time()-t0:.1f}s)")

    # Stage 2: Mixed calibration on 75 real CT + synthetic quadruped replay
    mixed_ds = Phase50Dataset(train_real + syn_files, augment=True, crop_prob=0.25, head_section_weight=args.head_section_weight)
    sampler = WeightedRandomSampler(mixed_ds.get_sample_weights(), num_samples=len(mixed_ds), replacement=True)
    mixed_loader = DataLoader(mixed_ds, batch_size=args.batch_size, sampler=sampler, drop_last=False)

    best_iou = -1.0
    best_metrics: dict[str, float] = {}
    ckpt_path = Path("outputs/phase50") / args.ckpt_name
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    for ep in range(1, args.epochs_finetune + 1):
        model.train()
        losses = []
        for batch in mixed_loader:
            opt.zero_grad()
            loss, _ = compute_batch_loss(model, batch, device)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.item()))
        sched.step()

        if ep % 5 == 0 or ep == args.epochs_finetune:
            val_m = evaluate_val_scorecard(model, val_real, device, grid_res=80)
            print(
                f"[finetune ep {ep}/{args.epochs_finetune}] train_loss={np.mean(losses):.4f} | "
                f"Val CD={val_m['val_chamfer']:.5f}, IoU={val_m['val_iou_3d']:.4f}, "
                f"Vol={val_m['val_vol_ratio']:.3f}x, ExtFP={val_m['val_ext_concav_fp']:.4f}, "
                f"Contain={val_m['val_bone_contain']:.3f}"
            )
            if val_m["val_iou_3d"] > best_iou:
                best_iou = val_m["val_iou_3d"]
                best_metrics = val_m
                torch.save(
                    {
                        "model_state": model.state_dict(),
                        "model_class": "DirectMacroSDFNet",
                        "model_kwargs": {
                            "grid_res": 48,
                            "base_ch": 32,
                            "d_model": 192,
                            "nhead": 6,
                            "num_bottleneck_layers": 3,
                        },
                        "metrics": val_m,
                    },
                    ckpt_path,
                )

    (ckpt_path.parent / "val_scorecard_p50.json").write_text(json.dumps(best_metrics, indent=2))
    print(f"[phase50] Best Val Metrics: {best_metrics}")

    token = os.environ.get("HF_TOKEN")
    if token:
        api = HfApi(token=token)
        api.upload_file(
            path_or_fileobj=str(ckpt_path),
            path_in_repo=args.ckpt_name,
            repo_id=args.hf_model_repo,
            repo_type="model",
        )
        api.upload_file(
            path_or_fileobj=str(ckpt_path.parent / "val_scorecard_p50.json"),
            path_in_repo="val_scorecard_p50.json",
            repo_id=args.hf_model_repo,
            repo_type="model",
        )
        print(f"[phase50] Uploaded {args.ckpt_name} to {args.hf_model_repo}")


if __name__ == "__main__":
    main()

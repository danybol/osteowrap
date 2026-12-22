# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "torch>=2.1",
#   "numpy>=1.24",
#   "scikit-image>=0.22",
#   "trimesh>=4.0",
#   "huggingface-hub>=0.24",
#   "pyyaml>=6.0",
# ]
# ///
"""Self-contained PEP 723 uv training script for Hugging Face Jobs (`hf jobs uv run`)."""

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
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


def knn_gather(query: torch.Tensor, ref: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    dists = torch.cdist(query, ref, p=2)
    return torch.topk(dists, k=min(k, ref.shape[1]), dim=-1, largest=False)


class BoneEncoder(nn.Module):
    def __init__(self, latent_dim: int = 128, k: int = 16, num_anchors: int = 512) -> None:
        super().__init__()
        self.k = k
        self.num_anchors = num_anchors
        self.point_mlp = nn.Sequential(
            nn.Linear(6, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.GELU(),
        )
        self.local_mlp = nn.Sequential(
            nn.Linear(latent_dim + 3, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, latent_dim),
        )
        self.global_mlp = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.GELU(),
        )

    def forward(self, bone_xyz_norm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, n, _ = bone_xyz_norm.shape
        xyz = bone_xyz_norm[..., :3]
        feat = self.point_mlp(bone_xyz_norm)
        m = min(self.num_anchors, n)
        if m < n:
            idx = torch.linspace(0, n - 1, steps=m, device=xyz.device).long()
            anchor_xyz = xyz[:, idx, :]
        else:
            anchor_xyz = xyz
        _, knn_idx = knn_gather(anchor_xyz, xyz, self.k)
        batch_idx = torch.arange(b, device=xyz.device)[:, None, None]
        nbr_xyz = xyz[batch_idx, knn_idx] - anchor_xyz.unsqueeze(2)
        nbr_feat = feat[batch_idx, knn_idx]
        local_feat = self.local_mlp(torch.cat([nbr_feat, nbr_xyz], dim=-1)).max(dim=2).values
        global_feat = self.global_mlp(local_feat.max(dim=1).values)
        return anchor_xyz, local_feat, global_feat


class OsteoWrapNet(nn.Module):
    def __init__(
        self,
        latent_dim: int = 128,
        local_k: int = 16,
        hidden_dim: int = 256,
        num_anchors: int = 512,
        num_freqs: int = 4,
    ) -> None:
        super().__init__()
        self.num_freqs = num_freqs
        self.encoder = BoneEncoder(latent_dim=latent_dim, k=local_k, num_anchors=num_anchors)
        pos_dim = 3 + 3 * 2 * num_freqs + 1
        self.fc_in = nn.Linear(pos_dim + latent_dim * 2, hidden_dim)
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(hidden_dim),
                    nn.GELU(),
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.GELU(),
                    nn.Linear(hidden_dim, hidden_dim),
                )
                for _ in range(3)
            ]
        )
        self.fc_out = nn.Sequential(nn.LayerNorm(hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 1))

    def _encode_pos(self, xyz: torch.Tensor) -> torch.Tensor:
        feats = [xyz]
        for i in range(self.num_freqs):
            freq = (2.0**i) * torch.pi * xyz
            feats.append(torch.sin(freq))
            feats.append(torch.cos(freq))
        return torch.cat(feats, dim=-1)

    def forward(self, bone_xyz_norm: torch.Tensor, query_xyz: torch.Tensor) -> torch.Tensor:
        anchor_xyz, local_feat, global_feat = self.encoder(bone_xyz_norm)
        b, q, _ = query_xyz.shape
        min_bone_dist, _ = knn_gather(query_xyz, bone_xyz_norm[..., :3], k=1)
        knn_d, knn_idx = knn_gather(query_xyz, anchor_xyz, k=8)
        weights = 1.0 / (knn_d + 1e-4)
        weights = weights / weights.sum(dim=-1, keepdim=True)
        batch_idx = torch.arange(b, device=query_xyz.device)[:, None, None]
        interp_local = (local_feat[batch_idx, knn_idx] * weights.unsqueeze(-1)).sum(dim=2)
        global_exp = global_feat.unsqueeze(1).expand(b, q, -1)
        pos_feat = self._encode_pos(query_xyz)
        h = self.fc_in(torch.cat([pos_feat, min_bone_dist, interp_local, global_exp], dim=-1))
        for blk in self.blocks:
            h = h + blk(h)
        thickness = F.softplus(self.fc_out(h).squeeze(-1))
        return min_bone_dist.squeeze(-1) - thickness


class CrossAttentionBlock(nn.Module):
    def __init__(self, d_model: int = 384, nhead: int = 8, dim_feedforward: int = 1536) -> None:
        super().__init__()
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, nhead, batch_first=True)
        self.norm_ff = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Linear(dim_feedforward, d_model),
        )

    def forward(self, q: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        attn_out, _ = self.attn(self.norm_q(q), self.norm_kv(kv), self.norm_kv(kv), need_weights=False)
        q = q + attn_out
        return q + self.ff(self.norm_ff(q))


CLADE_TO_ID = {
    "unknown": 0, "aves": 1, "crocodylia": 2, "squamata": 3,
    "amphibia": 4, "mammalia": 5, "testudines": 6,
}


def compute_bridged_sdf(
    bone_xyz: torch.Tensor,
    query_xyz: torch.Tensor,
    grid_res: int = 36,
    bound: float = 1.55,
    close_iters: int = 2,
) -> torch.Tensor:
    b, _, _ = bone_xyz.shape
    device = bone_xyz.device
    step = (2.0 * bound) / (grid_res - 1)
    idx = torch.clamp(torch.round((bone_xyz + bound) / step).long(), 0, grid_res - 1)
    flat_idx = idx[..., 0] * (grid_res * grid_res) + idx[..., 1] * grid_res + idx[..., 2]
    occ = torch.zeros((b, grid_res * grid_res * grid_res), device=device, dtype=torch.float32)
    occ.scatter_(1, flat_idx, 1.0)
    occ_3d = occ.view(b, 1, grid_res, grid_res, grid_res)

    k = 1 + 2 * close_iters
    dil = F.max_pool3d(occ_3d, kernel_size=k, stride=1, padding=close_iters)
    closed = -F.max_pool3d(-dil, kernel_size=k, stride=1, padding=close_iters)
    eroded_1 = -F.max_pool3d(-closed, kernel_size=3, stride=1, padding=1)
    surf_mask = (closed - eroded_1).squeeze(1) > 0.5

    lin = torch.linspace(-bound, bound, grid_res, device=device, dtype=torch.float32)
    gx, gy, gz = torch.meshgrid(lin, lin, lin, indexing="ij")
    grid_coords = torch.stack([gx, gy, gz], dim=-1)

    q_norm = (query_xyz / bound).view(b, 1, 1, -1, 3)[..., [2, 1, 0]]
    inside = F.grid_sample(closed, q_norm, mode="nearest", align_corners=True).view(b, -1) > 0.5

    dists_out = []
    for bi in range(b):
        surf_pts = grid_coords[surf_mask[bi]]
        if surf_pts.numel() == 0:
            surf_pts = bone_xyz[bi]
        dists_out.append(torch.cdist(query_xyz[bi], surf_pts, p=2).min(dim=-1).values)
    dist = torch.stack(dists_out, dim=0)
    return torch.where(inside, -dist, dist).unsqueeze(-1)


class CrossAttentionSDFTransformer(nn.Module):
    def __init__(
        self,
        d_model: int = 384,
        nhead: int = 8,
        num_encoder_layers: int = 4,
        num_decoder_layers: int = 2,
        dim_feedforward: int = 1536,
        num_tokens: int = 1024,
        num_freqs: int = 4,
        num_clades: int = 7,
        min_thickness: float | None = None,
        max_thickness: float | None = None,
        use_bridged_residual: bool = True,
    ) -> None:
        super().__init__()
        self.num_tokens = num_tokens
        self.num_freqs = num_freqs
        self.use_bridged_residual = use_bridged_residual
        self.min_thickness = (-0.20 if use_bridged_residual else 0.02) if min_thickness is None else min_thickness
        self.max_thickness = (0.35 if use_bridged_residual else 0.45) if max_thickness is None else max_thickness
        pos_dim = 3 + 3 * 2 * num_freqs
        q_extra = 2 if use_bridged_residual else 1
        self.clade_embed = nn.Embedding(num_clades, d_model)
        self.trait_embeds = nn.ModuleList([nn.Embedding(n, d_model) for n in (6, 4, 5, 5, 6)])
        self.bone_embed = nn.Sequential(nn.Linear(pos_dim + 3, d_model), nn.LayerNorm(d_model), nn.GELU())
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_encoder_layers)
        self.query_embed = nn.Sequential(nn.Linear(pos_dim + q_extra, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.decoder_blocks = nn.ModuleList(
            [CrossAttentionBlock(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward) for _ in range(num_decoder_layers)]
        )
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.GELU(), nn.Linear(d_model, 1))

    def _encode_pos(self, xyz: torch.Tensor) -> torch.Tensor:
        feats = [xyz]
        for i in range(self.num_freqs):
            freq = (2.0**i) * torch.pi * xyz
            feats.extend([torch.sin(freq), torch.cos(freq)])
        return torch.cat(feats, dim=-1)

    def forward(
        self,
        bone_xyz_norm: torch.Tensor,
        query_xyz: torch.Tensor,
        clade_ids: torch.Tensor | None = None,
        trait_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, n, _ = bone_xyz_norm.shape
        m = min(self.num_tokens, n)
        bone_sub = bone_xyz_norm[:, torch.linspace(0, n - 1, steps=m, device=bone_xyz_norm.device).long(), :] if m < n else bone_xyz_norm
        b_xyz, b_nrm = bone_sub[..., :3], bone_sub[..., 3:]
        b_tok = self.bone_embed(torch.cat([self._encode_pos(b_xyz), b_nrm], dim=-1))
        if clade_ids is None:
            clade_ids = torch.zeros(b, dtype=torch.long, device=bone_xyz_norm.device)
        c_tok = self.clade_embed(clade_ids).unsqueeze(1)
        if trait_ids is None:
            trait_ids = torch.zeros((b, len(self.trait_embeds)), dtype=torch.long, device=bone_xyz_norm.device)
        t_toks = [emb(trait_ids[:, i]).unsqueeze(1) for i, emb in enumerate(self.trait_embeds)]
        tokens = self.encoder(torch.cat([c_tok, *t_toks, b_tok], dim=1))
        min_bone_dist = torch.cdist(query_xyz, bone_xyz_norm[..., :3], p=2).min(dim=-1, keepdim=True).values
        if self.use_bridged_residual:
            bridged_sdf = compute_bridged_sdf(bone_xyz_norm[..., :3], query_xyz)
            q_in = torch.cat([self._encode_pos(query_xyz), min_bone_dist, bridged_sdf], dim=-1)
            base_sdf = bridged_sdf.squeeze(-1)
        else:
            q_in = torch.cat([self._encode_pos(query_xyz), min_bone_dist], dim=-1)
            base_sdf = min_bone_dist.squeeze(-1)
        q_tok = self.query_embed(q_in)
        for blk in self.decoder_blocks:
            q_tok = blk(q_tok, tokens)
        span = self.max_thickness - self.min_thickness
        thickness = self.min_thickness + span * torch.sigmoid(self.head(q_tok).squeeze(-1))
        return base_sdf - thickness


def clamped_sdf_loss(
    pred_sdf: torch.Tensor,
    target_sdf: torch.Tensor,
    clamp_val: float = 0.2,
    under_weight: float = 2.0,
) -> torch.Tensor:
    per_pt = F.smooth_l1_loss(pred_sdf, target_sdf, beta=0.05, reduction="none")
    weights = torch.where(target_sdf.abs() <= clamp_val, 1.0, 0.2)
    if under_weight != 1.0:
        under_mask = (target_sdf < 0.0) & (pred_sdf > target_sdf)
        weights = torch.where(under_mask, weights * under_weight, weights)
    return (per_pt * weights).mean()


from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler


def _is_full_body_pts(b_pts: np.ndarray) -> bool:
    centered = b_pts - b_pts.mean(axis=0)
    eigvals, eigvecs = np.linalg.eigh(np.cov(centered.T))
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    pca = centered @ eigvecs[:, order]
    radial = np.linalg.norm(pca[:, 1:], axis=1)
    r_p95 = float(np.percentile(radial, 95))
    r_p50 = max(float(np.percentile(radial, 50)), 1e-4)
    aspect_12 = float(np.sqrt(eigvals[0] / max(eigvals[1], 1e-8)))
    return (r_p95 / r_p50 > 1.85) or (aspect_12 > 2.2)


class SpecimenDataset(Dataset):
    def __init__(
        self,
        split_dir: Path,
        augment: bool = False,
        smoke_limit: int | None = None,
        interior_oversample: bool = False,
    ) -> None:
        self.files = sorted(split_dir.glob("*.npz"))
        if smoke_limit is not None:
            self.files = self.files[:smoke_limit]
        self.augment = augment
        self.interior_oversample = interior_oversample
        self.is_full_body: list[bool] = []
        for f in self.files:
            with np.load(f) as data:
                self.is_full_body.append(_is_full_body_pts(data["bone_points"].astype(np.float32)))

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        with np.load(self.files[idx]) as data:
            b_pts = data["bone_points"].astype(np.float32)
            b_nrm = data["bone_normals"].astype(np.float32)
            q_pts = data["query_points"].astype(np.float32)
            q_sdf = data["query_sdf"].astype(np.float32)
            clade_id = int(data["clade_id"]) if "clade_id" in data else 0
            trait_ids = data["trait_ids"].astype(np.int64) if "trait_ids" in data else np.zeros(5, dtype=np.int64)

        if self.interior_oversample and len(q_pts) >= 4096:
            # Upweight interior GT flesh points (especially cavities) during training
            probs = np.where(q_sdf < 0.0, 2.5, 1.0).astype(np.float64)
            probs /= probs.sum()
            sel = np.random.choice(len(q_pts), size=len(q_pts), replace=True, p=probs)
            q_pts = q_pts[sel]
            q_sdf = q_sdf[sel]

        if self.augment:
            theta = random.uniform(0, 2 * np.pi)
            c, s = np.cos(theta), np.sin(theta)
            rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float32)
            b_pts = b_pts @ rot.T
            b_nrm = b_nrm @ rot.T
            q_pts = q_pts @ rot.T

        bone_in = np.concatenate([b_pts, b_nrm], axis=-1)
        return (
            torch.from_numpy(bone_in),
            torch.from_numpy(q_pts),
            torch.from_numpy(q_sdf),
            torch.tensor(clade_id, dtype=torch.long),
            torch.from_numpy(trait_ids),
        )


def eval_constant_dilation_baseline(val_loader: DataLoader, dilation: float = 0.15, under_weight: float = 2.0) -> float:
    total = 0.0
    for bone_in, q_pts, q_sdf, _, _ in val_loader:
        dists = torch.cdist(q_pts, bone_in[..., :3], p=2).min(dim=-1).values
        pred_sdf = dists - dilation
        total += float(clamped_sdf_loss(pred_sdf, q_sdf, under_weight=under_weight).item())
    return total / max(1, len(val_loader))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", default="data/dataset")
    parser.add_argument("--hf-dataset", default=None, help="HF dataset repo ID (e.g. danybol/osteowrap-dataset)")
    parser.add_argument("--hf-repo", default="Danybol2/osteowrap-mvp")
    parser.add_argument("--arch", choices=["pointnet", "transformer"], default="pointnet")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--under-weight", type=float, default=2.0)
    parser.add_argument("--full-body-weight", type=float, default=2.5)
    parser.add_argument("--num-tokens", type=int, default=1024)
    parser.add_argument("--no-bridged-residual", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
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

    train_ds = SpecimenDataset(
        ds_dir / "train",
        augment=True,
        smoke_limit=2 if args.smoke_test else None,
        interior_oversample=True,
    )
    val_ds = SpecimenDataset(ds_dir / "val", augment=False, smoke_limit=1 if args.smoke_test else None)
    if len(train_ds) == 0 or len(val_ds) == 0:
        raise RuntimeError(f"Empty dataset split in {ds_dir}: train={len(train_ds)}, val={len(val_ds)}")

    weights = [args.full_body_weight if fb else 1.0 for fb in train_ds.is_full_body]
    sampler = WeightedRandomSampler(weights, num_samples=len(train_ds), replacement=True)
    n_fb = sum(train_ds.is_full_body)
    print(f"Train split: {len(train_ds)} specimens ({n_fb} full-body upweighted {args.full_body_weight}x, {len(train_ds)-n_fb} head/partial)")

    train_loader = DataLoader(train_ds, batch_size=min(args.batch_size, len(train_ds)), sampler=sampler)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False)

    baseline_val = eval_constant_dilation_baseline(val_loader, dilation=0.15, under_weight=args.under_weight)
    print(f"Naive constant-dilation baseline val_loss = {baseline_val:.5f}")

    model: nn.Module = (
        CrossAttentionSDFTransformer(
            num_tokens=args.num_tokens,
            use_bridged_residual=not args.no_bridged_residual,
        ).to(device)
        if args.arch == "transformer"
        else OsteoWrapNet().to(device)
    )
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Arch={args.arch} | Params={n_params:,} | bridged={not args.no_bridged_residual} | under_weight={args.under_weight}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    t_start = time.time()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    max_steps = 20 if args.smoke_test else None
    step = 0
    epochs = 20 if args.smoke_test else args.epochs
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    best_val = float("inf")
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for bone_in, q_pts, q_sdf, clade_id, trait_id in train_loader:
            bone_in = bone_in.to(device)
            q_pts = q_pts.to(device)
            q_sdf = q_sdf.to(device)
            clade_id = clade_id.to(device)
            trait_id = trait_id.to(device)
            if args.arch == "transformer":
                drop_mask = torch.rand_like(clade_id.float()) < 0.30
                clade_in = torch.where(drop_mask, torch.zeros_like(clade_id), clade_id)
                trait_drop = torch.rand_like(trait_id.float()) < 0.30
                trait_in = torch.where(trait_drop, torch.zeros_like(trait_id), trait_id)
                pred = model(bone_in, q_pts, clade_ids=clade_in, trait_ids=trait_in)
            else:
                pred = model(bone_in, q_pts)
            opt.zero_grad()
            loss = clamped_sdf_loss(pred, q_sdf, under_weight=args.under_weight)
            loss.backward()
            opt.step()
            total_loss += float(loss.item())
            step += 1
            if max_steps and step >= max_steps:
                break

        scheduler.step()
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for bone_in, q_pts, q_sdf, clade_id, trait_id in val_loader:
                bone_in = bone_in.to(device)
                q_pts = q_pts.to(device)
                q_sdf = q_sdf.to(device)
                if args.arch == "transformer":
                    pred = model(bone_in, q_pts, clade_ids=clade_id.to(device), trait_ids=trait_id.to(device))
                else:
                    pred = model(bone_in, q_pts)
                val_loss += float(clamped_sdf_loss(pred, q_sdf, under_weight=args.under_weight).item())
        val_loss /= max(1, len(val_loader))
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"Epoch {epoch:03d} | train={total_loss/max(1,len(train_loader)):.5f} | val={val_loss:.5f}")
        if max_steps and step >= max_steps:
            break

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    train_time_s = time.time() - t_start
    prefix = "osteowrap-transformer" if args.arch == "transformer" else "osteowrap"
    ckpt_name = f"{prefix}-smoke.pt" if args.smoke_test else f"{prefix}-mvp.pt"
    ckpt_path = out_dir / ckpt_name
    torch.save({"model_state_dict": model.state_dict()}, ckpt_path)
    print(f"Saved checkpoint to {ckpt_path} (best_val={best_val:.5f}, train_time_s={train_time_s:.1f}s)")

    # Evaluate Val Chamfer Distance & Cavity FN rate (model vs. constant-dilation baseline)
    model.eval()
    grid_res = 40
    g = np.linspace(-1.55, 1.55, grid_res, dtype=np.float32)
    xx, yy, zz = np.meshgrid(g, g, g, indexing="ij")
    grid_pts = np.stack([xx, yy, zz], axis=-1).reshape(-1, 3)
    step_sz = (g[-1] - g[0]) / (grid_res - 1)

    def _chamfer(a: torch.Tensor, b: torch.Tensor) -> float:
        d = torch.cdist(a, b, p=2)
        return float((d.min(dim=1).values.mean() + d.min(dim=0).values.mean()).item())

    model_cds, base_cds = [], []
    cav_fn: dict[str, list[float]] = {"near_bone": [], "mid_flesh": [], "deep_cavity": []}
    with torch.no_grad():
        for bone_in, q_pts, q_sdf, clade_id, trait_id in val_loader:
            b_in_dev = bone_in.to(device)
            c_dev = clade_id.to(device)
            t_dev = trait_id.to(device)
            q_dev = q_pts.to(device)

            # Cavity FN rate on GT inside points
            q_preds = []
            for i in range(0, q_dev.shape[1], 4096):
                q_c = q_dev[:, i : i + 4096]
                if args.arch == "transformer":
                    q_preds.append(model(b_in_dev, q_c, clade_ids=c_dev, trait_ids=t_dev).squeeze(0))
                else:
                    q_preds.append(model(b_in_dev, q_c).squeeze(0))
            q_pred_t = torch.cat(q_preds, dim=0)
            min_bd = torch.cdist(q_dev, b_in_dev[..., :3], p=2).min(dim=-1).values.squeeze(0)
            inside_gt = q_sdf.squeeze(0).to(device) < 0.0
            for b_name, lo, hi in [("near_bone", 0.0, 0.08), ("mid_flesh", 0.08, 0.20), ("deep_cavity", 0.20, 9.9)]:
                m = inside_gt & (min_bd >= lo) & (min_bd < hi)
                if m.sum() >= 10:
                    cav_fn[b_name].append(float((q_pred_t[m] > 0.0).float().mean().item()))

            gt_mask = q_sdf.squeeze(0).abs() < 0.04
            if gt_mask.sum() < 50:
                continue
            gt_surf = q_pts.squeeze(0)[gt_mask].to(device)

            # Model SDF grid
            preds = []
            for i in range(0, len(grid_pts), 4096):
                c = torch.from_numpy(grid_pts[i : i + 4096]).unsqueeze(0).to(device)
                if args.arch == "transformer":
                    preds.append(model(b_in_dev, c, clade_ids=c_dev, trait_ids=t_dev).squeeze(0).cpu().numpy())
                else:
                    preds.append(model(b_in_dev, c).squeeze(0).cpu().numpy())
            m_grid = np.concatenate(preds, axis=0).reshape(grid_res, grid_res, grid_res)
            if m_grid.min() < 0.0 < m_grid.max():
                mv, _, _, _ = marching_cubes(m_grid, level=0.0)
                mv_t = torch.from_numpy((mv * step_sz + g[0]).astype(np.float32)).to(device)
                model_cds.append(_chamfer(mv_t, gt_surf))

            # Baseline constant-dilation SDF grid (0.15)
            b_xyz = b_in_dev[0, :, :3]
            bdists = []
            for i in range(0, len(grid_pts), 16384):
                c = torch.from_numpy(grid_pts[i : i + 16384]).to(device)
                bdists.append((torch.cdist(c, b_xyz, p=2).min(dim=-1).values - 0.15).cpu().numpy())
            b_grid = np.concatenate(bdists, axis=0).reshape(grid_res, grid_res, grid_res)
            if b_grid.min() < 0.0 < b_grid.max():
                bv, _, _, _ = marching_cubes(b_grid, level=0.0)
                bv_t = torch.from_numpy((bv * step_sz + g[0]).astype(np.float32)).to(device)
                base_cds.append(_chamfer(bv_t, gt_surf))

    if model_cds and base_cds:
        print(
            f"Val Chamfer Distance | Model={np.mean(model_cds):.5f} (n={len(model_cds)}) "
            f"vs Baseline={np.mean(base_cds):.5f} (n={len(base_cds)})"
        )
    print("Val Cavity FN rate:", {k: round(float(np.mean(v)), 3) for k, v in cav_fn.items() if v})

    hf_token = os.environ.get("HF_TOKEN")
    if hf_token:
        api = HfApi(token=hf_token)
        api.create_repo(repo_id=args.hf_repo, private=True, exist_ok=True)
        api.upload_file(
            path_or_fileobj=str(ckpt_path),
            path_in_repo=ckpt_name,
            repo_id=args.hf_repo,
        )
        print(f"Pushed {ckpt_name} to hf://{args.hf_repo}")
    else:
        print("[warn] HF_TOKEN not set; skipping Hub upload.")


if __name__ == "__main__":
    main()

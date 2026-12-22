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

from huggingface_hub import HfApi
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
        knn_d, knn_idx = knn_gather(query_xyz, anchor_xyz, k=8)
        min_bone_dist = knn_d[..., :1]
        weights = 1.0 / (knn_d + 1e-4)
        weights = weights / weights.sum(dim=-1, keepdim=True)
        batch_idx = torch.arange(b, device=query_xyz.device)[:, None, None]
        interp_local = (local_feat[batch_idx, knn_idx] * weights.unsqueeze(-1)).sum(dim=2)
        global_exp = global_feat.unsqueeze(1).expand(b, q, -1)
        pos_feat = self._encode_pos(query_xyz)
        h = self.fc_in(torch.cat([pos_feat, min_bone_dist, interp_local, global_exp], dim=-1))
        for blk in self.blocks:
            h = h + blk(h)
        return self.fc_out(h).squeeze(-1)


class SpecimenDataset(Dataset):
    def __init__(self, split_dir: Path, augment: bool = False, smoke_limit: int | None = None) -> None:
        self.files = sorted(split_dir.glob("*.npz"))
        if smoke_limit is not None:
            self.files = self.files[:smoke_limit]
        self.augment = augment

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        data = np.load(self.files[idx])
        b_pts = data["bone_points"].astype(np.float32)
        b_nrm = data["bone_normals"].astype(np.float32)
        q_pts = data["query_points"].astype(np.float32)
        q_sdf = data["query_sdf"].astype(np.float32)

        if self.augment:
            theta = random.uniform(0, 2 * np.pi)
            c, s = np.cos(theta), np.sin(theta)
            rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float32)
            b_pts = b_pts @ rot.T
            b_nrm = b_nrm @ rot.T
            q_pts = q_pts @ rot.T

        bone_in = np.concatenate([b_pts, b_nrm], axis=-1)
        return torch.from_numpy(bone_in), torch.from_numpy(q_pts), torch.from_numpy(q_sdf)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", default="data/dataset")
    parser.add_argument("--hf-repo", default="danybol/osteowrap-mvp")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--out-dir", default="outputs/checkpoints")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds_dir = Path(args.dataset_dir)
    train_ds = SpecimenDataset(ds_dir / "train", augment=True, smoke_limit=2 if args.smoke_test else None)
    val_ds = SpecimenDataset(ds_dir / "val", augment=False, smoke_limit=1 if args.smoke_test else None)

    train_loader = DataLoader(train_ds, batch_size=min(args.batch_size, max(1, len(train_ds))), shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False)

    model = OsteoWrapNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    max_steps = 20 if args.smoke_test else None
    step = 0
    epochs = 20 if args.smoke_test else args.epochs

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for bone_in, q_pts, q_sdf in train_loader:
            bone_in, q_pts, q_sdf = bone_in.to(device), q_pts.to(device), q_sdf.to(device)
            opt.zero_grad()
            pred = model(bone_in, q_pts)
            loss = F.smooth_l1_loss(pred, torch.clamp(q_sdf, -0.2, 0.2), beta=0.05)
            loss.backward()
            opt.step()
            total_loss += float(loss.item())
            step += 1
            if max_steps and step >= max_steps:
                break

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for bone_in, q_pts, q_sdf in val_loader:
                bone_in, q_pts, q_sdf = bone_in.to(device), q_pts.to(device), q_sdf.to(device)
                pred = model(bone_in, q_pts)
                val_loss += float(
                    F.smooth_l1_loss(pred, torch.clamp(q_sdf, -0.2, 0.2), beta=0.05).item()
                )
        val_loss /= max(1, len(val_loader))
        print(f"Epoch {epoch:03d} | train={total_loss/max(1,len(train_loader)):.5f} | val={val_loss:.5f}")
        if max_steps and step >= max_steps:
            break

    ckpt_name = "osteowrap-smoke.pt" if args.smoke_test else "osteowrap-mvp.pt"
    ckpt_path = out_dir / ckpt_name
    torch.save({"model_state_dict": model.state_dict()}, ckpt_path)
    print(f"Saved checkpoint to {ckpt_path}")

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

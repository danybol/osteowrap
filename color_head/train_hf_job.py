# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "torch>=2.1",
#   "numpy>=1.24",
#   "huggingface-hub>=0.24",
# ]
# ///
"""Self-contained PEP 723 uv training script for Stage 2 Surface Colour Transformer (`hf jobs uv run`)."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import random
import time

from huggingface_hub import HfApi, snapshot_download
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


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
        qn = self.norm_q(q)
        kvn = self.norm_kv(kv)
        attn_out, _ = self.attn(qn, kvn, kvn, need_weights=False)
        q = q + attn_out
        q = q + self.ff(self.norm_ff(q))
        return q


class SurfaceColourTransformer(nn.Module):
    def __init__(
        self,
        d_model: int = 384,
        nhead: int = 8,
        num_encoder_layers: int = 4,
        num_decoder_layers: int = 2,
        dim_feedforward: int = 1536,
        num_tokens: int = 512,
        num_freqs: int = 4,
        num_clades: int = 7,
    ) -> None:
        super().__init__()
        self.num_tokens = num_tokens
        self.num_freqs = num_freqs
        pos_dim = 3 + 3 * 2 * num_freqs

        self.clade_embed = nn.Embedding(num_clades, d_model)
        self.trait_embeds = nn.ModuleList(
            [
                nn.Embedding(6, d_model),
                nn.Embedding(4, d_model),
                nn.Embedding(5, d_model),
                nn.Embedding(5, d_model),
                nn.Embedding(6, d_model),
            ]
        )
        self.surface_embed = nn.Sequential(
            nn.Linear(pos_dim + 3, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_encoder_layers)
        self.query_embed = nn.Sequential(
            nn.Linear(pos_dim + 3, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.decoder_blocks = nn.ModuleList(
            [
                CrossAttentionBlock(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward)
                for _ in range(num_decoder_layers)
            ]
        )
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, 3),
        )

    def _encode_pos(self, xyz: torch.Tensor) -> torch.Tensor:
        feats = [xyz]
        for i in range(self.num_freqs):
            freq = (2.0**i) * torch.pi * xyz
            feats.append(torch.sin(freq))
            feats.append(torch.cos(freq))
        return torch.cat(feats, dim=-1)

    def forward(
        self,
        surface_xyz_nrm: torch.Tensor,
        query_xyz_nrm: torch.Tensor,
        clade_ids: torch.Tensor | None = None,
        trait_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, n, _ = surface_xyz_nrm.shape
        m = min(self.num_tokens, n)
        if m < n:
            idx = torch.linspace(0, n - 1, steps=m, device=surface_xyz_nrm.device).long()
            surf_sub = surface_xyz_nrm[:, idx, :]
        else:
            surf_sub = surface_xyz_nrm

        s_tok = self.surface_embed(
            torch.cat([self._encode_pos(surf_sub[..., :3]), surf_sub[..., 3:6]], dim=-1)
        )
        if clade_ids is None:
            clade_ids = torch.zeros(b, dtype=torch.long, device=surface_xyz_nrm.device)
        c_tok = self.clade_embed(clade_ids).unsqueeze(1)
        if trait_ids is None:
            trait_ids = torch.zeros((b, 5), dtype=torch.long, device=surface_xyz_nrm.device)
        t_tok = torch.stack(
            [emb(trait_ids[:, i]) for i, emb in enumerate(self.trait_embeds)], dim=1
        )
        tokens = self.encoder(torch.cat([c_tok, t_tok, s_tok], dim=1))

        q_tok = self.query_embed(
            torch.cat([self._encode_pos(query_xyz_nrm[..., :3]), query_xyz_nrm[..., 3:6]], dim=-1)
        )
        for blk in self.decoder_blocks:
            q_tok = blk(q_tok, tokens)
        return torch.sigmoid(self.head(q_tok))


def albedo_loss(pred_rgb: torch.Tensor, target_rgb: torch.Tensor, cos_weight: float = 0.1) -> torch.Tensor:
    l1 = F.smooth_l1_loss(pred_rgb, target_rgb, beta=0.05)
    eps = 1e-4
    cos_sim = F.cosine_similarity(pred_rgb + eps, target_rgb + eps, dim=-1)
    return l1 + cos_weight * (1.0 - cos_sim).mean()


class AlbedoNPZDataset(Dataset):
    def __init__(self, split_dir: Path, augment: bool = False, n_query: int = 2048) -> None:
        self.files = sorted(split_dir.glob("*.npz"))
        self.augment = augment
        self.n_query = n_query

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        data = np.load(self.files[idx])
        pts = data["surface_points"].astype(np.float32)
        nrm = data["surface_normals"].astype(np.float32)
        alb = data["surface_albedo"].astype(np.float32)
        clade_id = int(data["clade_id"]) if "clade_id" in data else 0
        trait_ids = data["trait_ids"].astype(np.int64) if "trait_ids" in data else np.zeros(5, dtype=np.int64)

        if self.augment:
            theta = np.random.uniform(0.0, 2.0 * np.pi)
            c, s = np.cos(theta), np.sin(theta)
            rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
            pts = pts @ rot.T
            nrm = nrm @ rot.T

        n_pts = len(pts)
        q_idx = np.random.choice(n_pts, size=min(self.n_query, n_pts), replace=n_pts < self.n_query)
        surf_in = np.concatenate([pts, nrm], axis=-1)
        return {
            "surface_in": torch.from_numpy(surf_in),
            "query_in": torch.from_numpy(surf_in[q_idx]),
            "query_rgb": torch.from_numpy(alb[q_idx]),
            "clade_id": torch.tensor(clade_id, dtype=torch.long),
            "trait_ids": torch.from_numpy(trait_ids),
        }


def make_synthetic_smoke_dir(root: Path) -> None:
    """Create tiny countershaded synthetic .npz specimens for --smoke-test when no dataset repo exists."""
    for split, count in (("train", 4), ("val", 2)):
        d = root / split
        d.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(42 if split == "train" else 99)
        for i in range(count):
            phi = rng.uniform(0, 2 * np.pi, 1024)
            cos_t = rng.uniform(-1, 1, 1024)
            sin_t = np.sqrt(1 - cos_t**2)
            pts = np.stack([sin_t * np.cos(phi), sin_t * np.sin(phi), cos_t], axis=-1).astype(np.float32)
            nrm = pts.copy()
            # Countershading: darker dorsal (z > 0), lighter ventral (z < 0)
            t = (pts[:, 2:3] + 1.0) * 0.5
            alb = np.concatenate([0.75 - 0.45 * t, 0.70 - 0.35 * t, 0.55 - 0.30 * t], axis=-1).astype(np.float32)
            np.savez_compressed(
                d / f"synth_{i}.npz",
                surface_points=pts,
                surface_normals=nrm,
                surface_albedo=alb,
                clade_id=np.int64(2),
                trait_ids=np.array([3, 1, 1, 3, 4], dtype=np.int64),
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-repo", default="", help="HF dataset repo with train/*.npz and val/*.npz")
    parser.add_argument("--data-dir", default="", help="Local dataset dir with train/ and val/")
    parser.add_argument("--hf-repo", default="Danybol2/osteowrap-color")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--dropout-prob", type=float, default=0.3)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.data_dir:
        data_root = Path(args.data_dir)
    elif args.dataset_repo:
        data_root = Path(snapshot_download(repo_id=args.dataset_repo, repo_type="dataset"))
    elif args.smoke_test:
        data_root = Path("/tmp/osteowrap_color_smoke")
        make_synthetic_smoke_dir(data_root)
    else:
        raise ValueError("Provide --dataset-repo or --data-dir (or --smoke-test).")

    train_ds = AlbedoNPZDataset(data_root / "train", augment=True, n_query=1024 if args.smoke_test else 2048)
    val_ds = AlbedoNPZDataset(data_root / "val", augment=False, n_query=1024 if args.smoke_test else 2048)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False)

    model = SurfaceColourTransformer().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    out_dir = Path("outputs_color")
    out_dir.mkdir(exist_ok=True)
    best_val = float("inf")
    t0 = time.time()

    if args.smoke_test:
        model.train()
        it = iter(train_loader)
        for step in range(20):
            try:
                batch = next(it)
            except StopIteration:
                it = iter(train_loader)
                batch = next(it)
            opt.zero_grad()
            c_id = batch["clade_id"].to(device)
            t_id = batch["trait_ids"].to(device)
            pred = model(batch["surface_in"].to(device), batch["query_in"].to(device), c_id, t_id)
            loss = albedo_loss(pred, batch["query_rgb"].to(device))
            loss.backward()
            opt.step()
            if step % 5 == 0:
                print(f"[smoke step {step:02d}] loss={loss.item():.5f}")
        ckpt_path = out_dir / "osteowrap-color-smoke.pt"
        torch.save({"model_state_dict": model.state_dict()}, ckpt_path)
    else:
        for epoch in range(1, args.epochs + 1):
            model.train()
            tr_losses = []
            for batch in train_loader:
                opt.zero_grad()
                c_id = batch["clade_id"].to(device)
                t_id = batch["trait_ids"].to(device)
                c_mask = torch.rand(c_id.shape, device=device) < args.dropout_prob
                t_mask = torch.rand(t_id.shape, device=device) < args.dropout_prob
                c_id = torch.where(c_mask, torch.zeros_like(c_id), c_id)
                t_id = torch.where(t_mask, torch.zeros_like(t_id), t_id)
                pred = model(batch["surface_in"].to(device), batch["query_in"].to(device), c_id, t_id)
                loss = albedo_loss(pred, batch["query_rgb"].to(device))
                loss.backward()
                opt.step()
                tr_losses.append(float(loss.item()))

            model.eval()
            val_losses = []
            with torch.no_grad():
                for batch in val_loader:
                    pred = model(
                        batch["surface_in"].to(device),
                        batch["query_in"].to(device),
                        batch["clade_id"].to(device),
                        batch["trait_ids"].to(device),
                    )
                    val_losses.append(float(albedo_loss(pred, batch["query_rgb"].to(device)).item()))

            tr_m = float(np.mean(tr_losses)) if tr_losses else 0.0
            val_m = float(np.mean(val_losses)) if val_losses else tr_m
            if val_m < best_val:
                best_val = val_m
                ckpt_path = out_dir / "osteowrap-color-best.pt"
                torch.save({"model_state_dict": model.state_dict(), "val_loss": best_val}, ckpt_path)
            if epoch % 10 == 0 or epoch == 1:
                print(f"[epoch {epoch:03d}] train={tr_m:.5f} val={val_m:.5f} best={best_val:.5f}")

    token = os.environ.get("HF_TOKEN")
    if token and args.hf_repo:
        api = HfApi(token=token)
        api.create_repo(repo_id=args.hf_repo, private=True, exist_ok=True)
        for pt in out_dir.glob("*.pt"):
            api.upload_file(path_or_fileobj=str(pt), path_in_repo=pt.name, repo_id=args.hf_repo)
        print(f"Uploaded checkpoints to {args.hf_repo} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()

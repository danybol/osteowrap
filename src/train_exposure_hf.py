# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "torch>=2.1",
#   "numpy>=1.24",
#   "scipy>=1.11",
#   "scikit-image>=0.22",
#   "trimesh>=4.0",
#   "huggingface-hub>=0.24",
#   "osteowrap @ git+https://github.com/danybol/osteowrap.git@main",
# ]
# ///
"""OST-082 (Phase 32 Approach B): Train standalone decoupled bone-point is_exposed classifier."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

from huggingface_hub import HfApi, snapshot_download
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.data.traits import REGION_TO_ID
from src.eval.benchmark_is_exposed import evaluate_predictor_on_val
from src.model.exposure_baselines import StandaloneBoneExposureNet
from src.model.geometry import compute_bridged_sdf_rms, normalize_by_rms, precompute_bridged_volume_rms
from src.model.losses import exposure_ranking_loss, focal_bce_with_logits, soft_dice_loss_with_logits


class ExposureDataset(Dataset):
    def __init__(self, split_dir: Path, bridged_res: int = 64) -> None:
        self.files = sorted(split_dir.glob("*.npz"))
        self.items: list[dict[str, torch.Tensor]] = []
        for f in self.files:
            with np.load(f) as d:
                b_pts = torch.from_numpy(d["bone_points"].astype(np.float32))
                b_nrm = torch.from_numpy(d["bone_normals"].astype(np.float32))
                q_pts = torch.from_numpy(d["query_points"].astype(np.float32))
                q_exp = torch.from_numpy(d["query_is_exposed"].astype(np.float32))
                clade_id = int(d["clade_id"]) if "clade_id" in d else 0
                region_id = int(d["body_region_id"]) if "body_region_id" in d else REGION_TO_ID["full_body"]

            b_t = b_pts.unsqueeze(0)
            q_t = q_pts.unsqueeze(0)
            cent = b_t.mean(dim=1, keepdim=True)
            rms = torch.sqrt(((b_t - cent) ** 2).sum(dim=-1).mean(dim=1, keepdim=True)).unsqueeze(-1).clamp(min=1e-4)
            b_rms = normalize_by_rms(b_t, cent, rms)
            q_rms = normalize_by_rms(q_t, cent, rms)
            bvol = precompute_bridged_volume_rms(b_rms, grid_res=bridged_res, close_radius=0.33, flood_fill=True)
            bsdf = compute_bridged_sdf_rms(
                b_rms, q_rms, grid_res=bridged_res, close_radius=0.33, flood_fill=True, precomputed=bvol
            ).squeeze(0).squeeze(-1)

            self.items.append(
                {
                    "bone_pts": b_pts,
                    "bone_nrm": b_nrm,
                    "q_pts": q_pts,
                    "q_exp": q_exp,
                    "q_bsdf": bsdf,
                    "clade_id": torch.tensor(clade_id, dtype=torch.long),
                    "region_id": torch.tensor(region_id, dtype=torch.long),
                }
            )

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return self.items[idx]


def main() -> None:
    p = argparse.ArgumentParser(description="OST-082 Approach B: Standalone exposure classifier")
    p.add_argument("--dataset-repo", default="Danybol2/osteowrap-dataset-full")
    p.add_argument("--model-repo", default="Danybol2/osteowrap-mvp")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--n-query", type=int, default=4096)
    p.add_argument("--pos-weight", type=float, default=6.0)
    p.add_argument("--out-dir", type=Path, default=Path("outputs/approach_b"))
    args = p.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds_dir = Path(snapshot_download(args.dataset_repo, repo_type="dataset"))
    train_ds = ExposureDataset(ds_dir / "train", bridged_res=64)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)

    model = StandaloneBoneExposureNet(d_model=128).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = args.out_dir / "osteowrap-exposure-standalone.pt"
    best_pr = -1.0

    for ep in range(1, args.epochs + 1):
        model.train()
        ep_loss = 0.0
        for batch in train_loader:
            b_pts = batch["bone_pts"].to(device)
            b_nrm = batch["bone_nrm"].to(device)
            q_pts = batch["q_pts"].to(device)
            q_exp = batch["q_exp"].to(device)
            q_bsdf = batch["q_bsdf"].to(device)
            c_id = batch["clade_id"].to(device)
            r_id = batch["region_id"].to(device)

            # Random subset of queries per step
            idx = torch.randperm(q_pts.shape[1], device=device)[: args.n_query]
            q_sub = q_pts[:, idx]
            y_sub = q_exp[:, idx]
            bsdf_sub = q_bsdf[:, idx]

            opt.zero_grad(set_to_none=True)
            q_logits, _ = model.forward_queries(
                b_pts, b_nrm, q_sub, clade_ids=c_id, region_ids=r_id, bridged_sdf=bsdf_sub.unsqueeze(-1)
            )
            bd_sub = torch.cdist(q_sub, b_pts, p=2).min(dim=-1).values
            l_bce = focal_bce_with_logits(q_logits, y_sub, pos_weight=args.pos_weight, gamma=2.0)
            l_dice = soft_dice_loss_with_logits(q_logits, y_sub)
            l_rank = exposure_ranking_loss(q_logits, y_sub, hard_neg_mask=(bd_sub <= 0.05))
            loss = l_bce + 0.5 * l_dice + 0.25 * l_rank
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss += float(loss.item())

        sched.step()
        if ep % 10 == 0 or ep == args.epochs:
            model.eval()

            def _predict(d: dict[str, np.ndarray], _: str) -> np.ndarray:
                bp = torch.from_numpy(d["bone_points"].astype(np.float32)).unsqueeze(0).to(device)
                bn = torch.from_numpy(d["bone_normals"].astype(np.float32)).unsqueeze(0).to(device)
                qp = torch.from_numpy(d["query_points"].astype(np.float32)).unsqueeze(0).to(device)
                cid = torch.tensor([int(d["clade_id"]) if "clade_id" in d else 0], dtype=torch.long, device=device)
                rid = torch.tensor(
                    [int(d["body_region_id"]) if "body_region_id" in d else REGION_TO_ID["full_body"]],
                    dtype=torch.long,
                    device=device,
                )
                cent = bp.mean(dim=1, keepdim=True)
                rms = torch.sqrt(((bp - cent) ** 2).sum(dim=-1).mean(dim=1, keepdim=True)).unsqueeze(-1).clamp(min=1e-4)
                b_rms = normalize_by_rms(bp, cent, rms)
                q_rms = normalize_by_rms(qp, cent, rms)
                bvol = precompute_bridged_volume_rms(b_rms, grid_res=64, close_radius=0.33, flood_fill=True)
                bsdf = compute_bridged_sdf_rms(b_rms, q_rms, grid_res=64, close_radius=0.33, flood_fill=True, precomputed=bvol)
                with torch.no_grad():
                    ql, _ = model.forward_queries(bp, bn, qp, clade_ids=cid, region_ids=rid, bridged_sdf=bsdf)
                    return torch.sigmoid(ql).squeeze(0).cpu().numpy()

            res = evaluate_predictor_on_val(ds_dir / "val", _predict, name="approach_b_standalone")
            all_pr = res["all_queries"]["pr_auc"]
            surf_pr = res["bone_surface_0025"]["pr_auc"]
            surf_roc = res["bone_surface_0025"]["roc_auc"]
            print(
                f"Epoch {ep:02d}/{args.epochs} | loss={ep_loss/len(train_loader):.4f} | "
                f"val_all_PR={all_pr:.4f} | val_surf_PR={surf_pr:.4f} | val_surf_ROC={surf_roc:.4f}"
            )
            if all_pr > best_pr:
                best_pr = all_pr
                torch.save({"model_state_dict": model.state_dict(), "val_eval": res}, ckpt_path)
                (args.out_dir / "approach_b_eval.json").write_text(json.dumps(res, indent=2))

    token = os.environ.get("HF_TOKEN")
    if token:
        api = HfApi(token=token)
        api.upload_file(
            path_or_fileobj=str(ckpt_path),
            path_in_repo="osteowrap-exposure-standalone.pt",
            repo_id=args.model_repo,
            repo_type="model",
        )
        api.upload_file(
            path_or_fileobj=str(args.out_dir / "approach_b_eval.json"),
            path_in_repo="phase32_is_exposed/approach_b_eval.json",
            repo_id=args.model_repo,
            repo_type="model",
        )
    print(f"Done in {time.time() - t0:.1f}s | best_val_all_PR={best_pr:.4f}")


if __name__ == "__main__":
    main()

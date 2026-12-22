"""Render side-by-side visual comparison of Original PointNet SDF, Track A (CVAE+Eikonal), and Track B (Hull-Flow) on dinosaur skeletons."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
from skimage.measure import marching_cubes
import torch
import trimesh

from src.data.traits import encode_traits
from src.model.cvae_sdf import CVAEEikonalSDF
from src.model.hull_flow import HullToSkinFlowNet
from src.model.hybrid_sdf import HybridHullEikonalSDF
from src.model.network import OsteoWrapNet
from src.model.transformer import CLADE_TO_ID


def _normalize_bone(mesh: trimesh.Trimesh):
    centroid = mesh.vertices.mean(axis=0)
    radius = float(np.linalg.norm(mesh.vertices - centroid, axis=1).max())
    b_norm = mesh.copy()
    b_norm.vertices = (mesh.vertices - centroid) / radius
    b_pts, b_fidx = trimesh.sample.sample_surface(b_norm, 4096)
    b_nrm = np.nan_to_num(b_norm.face_normals[b_fidx], nan=0.0)
    bone_in = torch.from_numpy(np.concatenate([b_pts, b_nrm], axis=-1).astype(np.float32)).unsqueeze(0)
    return b_norm, bone_in, centroid, radius


def _mc_from_sdf(sdf_fn, grid_res: int = 52) -> trimesh.Trimesh | None:
    g = np.linspace(-1.45, 1.45, grid_res, dtype=np.float32)
    xx, yy, zz = np.meshgrid(g, g, g, indexing="ij")
    pts = np.stack([xx, yy, zz], axis=-1).reshape(-1, 3)
    step = (g[-1] - g[0]) / (grid_res - 1)
    preds = [sdf_fn(pts[i : i + 4096]) for i in range(0, len(pts), 4096)]
    grid = np.concatenate(preds, axis=0).reshape(grid_res, grid_res, grid_res)
    if not (grid.min() < 0.0 < grid.max()):
        return None
    verts, faces, _, _ = marching_cubes(grid, level=0.0)
    verts = verts * step + g[0]
    m = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
    # Decimate for fast matplotlib 3D rendering
    if len(m.faces) > 6000:
        m = m.simplify_quadric_decimation(face_count=6000) if hasattr(m, "simplify_quadric_decimation") else m
    return m


def _plot_mesh_ax(ax, bone_mesh: trimesh.Trimesh, skin_mesh: trimesh.Trimesh | None, title: str) -> None:
    # Align longest horizontal axis to X for clean side profile
    b_pts = bone_mesh.sample(3500)
    ax.scatter(b_pts[:, 0], b_pts[:, 1], b_pts[:, 2], s=0.6, c="#374151", alpha=0.55, depthshade=True)

    if skin_mesh is not None and len(skin_mesh.faces) > 0:
        faces = skin_mesh.faces
        if len(faces) > 5500:
            idx = np.linspace(0, len(faces) - 1, 5500, dtype=int)
            faces = faces[idx]
        tris = skin_mesh.vertices[faces]
        poly = Poly3DCollection(tris, alpha=0.38, linewidths=0.05, edgecolors="#1d4ed8")
        poly.set_facecolor("#60a5fa")
        ax.add_collection3d(poly)

    lim = 1.15
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_zlim(-lim, lim)
    ax.set_box_aspect([1, 1, 1])
    ax.view_init(elev=16, azim=-68)
    ax.set_axis_off()
    ax.set_title(title, fontsize=10, pad=4)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-png", required=True)
    parser.add_argument("--hf-dataset", default="Danybol2/osteowrap-dataset-full")
    parser.add_argument("--hf-repo", default="Danybol2/osteowrap-mvp")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds_dir = Path(snapshot_download(repo_id=args.hf_dataset, repo_type="dataset", token=os.environ.get("HF_TOKEN")))

    # Load models
    m_pn = OsteoWrapNet().to(device)
    m_pn.load_state_dict(torch.load(hf_hub_download(args.hf_repo, "osteowrap-mvp.pt", token=os.environ.get("HF_TOKEN")), map_location=device)["model_state_dict"])
    m_pn.eval()

    m_cvae = CVAEEikonalSDF().to(device)
    m_cvae.load_state_dict(torch.load(hf_hub_download(args.hf_repo, "osteowrap-cvae-sdf-mvp.pt", token=os.environ.get("HF_TOKEN")), map_location=device)["model_state_dict"])
    m_cvae.eval()

    m_flow = HullToSkinFlowNet().to(device)
    m_flow.load_state_dict(torch.load(hf_hub_download(args.hf_repo, "osteowrap-hull-flow-mvp.pt", token=os.environ.get("HF_TOKEN")), map_location=device)["model_state_dict"])
    m_flow.eval()

    m_hyb = HybridHullEikonalSDF().to(device)
    m_hyb.load_state_dict(torch.load(hf_hub_download(args.hf_repo, "osteowrap-hybrid-sdf-mvp.pt", token=os.environ.get("HF_TOKEN")), map_location=device)["model_state_dict"])
    m_hyb.eval()

    clade_id = torch.tensor([CLADE_TO_ID["crocodylia"]], dtype=torch.long, device=device)

    fossils = [
        ("T. rex (Smithsonian)", ds_dir / "fossils" / "smithsonian_trex.glb", "bipedal"),
        ("Brachyceratops (Smithsonian)", ds_dir / "fossils" / "smithsonian_brachyceratops.glb", "quadrupedal"),
    ]

    fig = plt.figure(figsize=(22, 9.5), facecolor="white")
    for r, (label, path, posture) in enumerate(fossils):
        raw_mesh = trimesh.load(path, force="mesh")
        b_norm, bone_in, _, _ = _normalize_bone(raw_mesh)
        bone_in = bone_in.to(device)
        t_ids = torch.tensor([encode_traits({"habitat": "terrestrial", "posture": posture})], dtype=torch.long, device=device)

        with torch.no_grad():
            pn_mesh = _mc_from_sdf(lambda p: m_pn(bone_in, torch.from_numpy(p).unsqueeze(0).to(device)).squeeze(0).cpu().numpy(), grid_res=48)

            ctx = m_cvae.encode_context(bone_in, clade_ids=clade_id, trait_ids=t_ids, sample_z=False)
            cvae_mesh = _mc_from_sdf(lambda p: m_cvae.decode_queries(ctx, torch.from_numpy(p).unsqueeze(0).to(device)).squeeze(0).cpu().numpy(), grid_res=52)

            flow_mesh = m_flow.deform_hull(bone_in, clade_ids=clade_id, trait_ids=t_ids, subdivisions=4, steps=16)[0]

            ctx_h = m_hyb.encode_context(bone_in, clade_ids=clade_id, trait_ids=t_ids, sample_z=False)
            hyb_mesh = _mc_from_sdf(lambda p: m_hyb.decode_queries(ctx_h, torch.from_numpy(p).unsqueeze(0).to(device)).squeeze(0).cpu().numpy(), grid_res=52)

        panels = [
            (None, f"{label}\nRaw Skeleton"),
            (pn_mesh, f"Original PointNet SDF\nvol={pn_mesh.volume:.2f} | wt={pn_mesh.is_watertight}" if pn_mesh else "Original PointNet SDF\n(failed)"),
            (cvae_mesh, f"Track A: CVAE + Eikonal\nvol={cvae_mesh.volume:.2f} | wt={cvae_mesh.is_watertight}" if cvae_mesh else "Track A (failed)"),
            (flow_mesh, f"Track B: Hull-to-Skin Flow\nvol={flow_mesh.volume:.2f} | wt={flow_mesh.is_watertight}"),
            (hyb_mesh, f"Track C: Hybrid Hull+Eikonal\nvol={hyb_mesh.volume:.2f} | wt={hyb_mesh.is_watertight}" if hyb_mesh else "Track C (failed)"),
        ]
        for c, (s_mesh, title) in enumerate(panels):
            ax = fig.add_subplot(2, 5, r * 5 + c + 1, projection="3d")
            _plot_mesh_ax(ax, b_norm, s_mesh, title)

    fig.suptitle("OsteoWrap Architecture Comparison on Smithsonian Dinosaur Skeletons (Normalized Space)", fontsize=14, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_p = Path(args.out_png)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_p, dpi=180)
    plt.close(fig)
    print(f"Saved {out_p}")


if __name__ == "__main__":
    main()

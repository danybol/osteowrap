"""Unit tests for Phase 20 fixes: extraction QC (OST-035..038), dual-split & dehydration (OST-044/031), protrusion mask, and CVAE clamp."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import trimesh

from src.data.build_dataset import resolve_split_indices, sample_specimen_npz
from src.data.extract_envelopes import audit_skin_mesh, extract_pair
from src.model.cvae_sdf import CVAEEikonalSDF
from src.model.hybrid_sdf import HybridHullEikonalSDF


def test_extract_anisotropic_watertight_and_qc() -> None:
    vol = np.zeros((32, 48, 48), dtype=np.float32)
    zz, yy, xx = np.ogrid[:32, :48, :48]
    # Body touching Z=0 boundary (tests padding) + inner dense bone
    body = (((yy - 24) ** 2 + (xx - 24) ** 2) <= 10**2) & (zz < 26)
    bone = (((yy - 24) ** 2 + (xx - 24) ** 2) <= 4**2) & (zz >= 4) & (zz < 22)
    vol[body] = 0.35
    vol[bone] = 0.95

    bone_mesh, skin_mesh = extract_pair(vol, spacing=(2.5, 1.0, 1.0), target_faces=4000)
    ok, reason = audit_skin_mesh(bone_mesh, skin_mesh)
    assert ok, f"Expected watertight skin mesh, got {reason}"
    assert skin_mesh.is_watertight

    # Open mesh must fail audit_skin_mesh
    open_skin = skin_mesh.copy()
    open_skin.update_faces(np.arange(len(open_skin.faces) - 5))
    ok_bad, reason_bad = audit_skin_mesh(bone_mesh, open_skin)
    assert not ok_bad
    assert reason_bad in {"open_boundary_holes", "non_watertight_skin"}


def test_dual_split_and_dehydration_tags(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    specs = []
    meta_rows = [
        ("s1", "Mammalia", "Canis lupus"),
        ("s2", "Aves", "Buteo jamaicensis"),
        ("s3", "Aves", "Buteo jamaicensis"),
        ("s4", "Crocodylia", "Crocodylus niloticus"),
        ("s5", "Crocodylia", "Alligator mississippiensis"),
    ]
    for sid, clade, taxon in meta_rows:
        d = raw_dir / sid
        d.mkdir(parents=True)
        (d / "metadata.json").write_text(json.dumps({"clade": clade, "taxon": taxon}))
        specs.append(Path(sid))

    rng = np.random.default_rng(42)
    val_clade, _ = resolve_split_indices(specs, raw_dir, "clade_holdout", 0.2, rng)
    assert val_clade == {1, 2, 3, 4}

    val_sp, weights = resolve_split_indices(specs, raw_dir, "species_holdout", 0.2, rng)
    assert val_sp == {3}  # Crocodylus niloticus held out; Alligator & Buteo in train
    # Over-represented Buteo jamaicensis (2 scans) should have lower weight than Alligator (1 scan)
    assert weights["s2"] < weights["s5"]

    bone = trimesh.creation.box(extents=[1.8, 0.08, 0.08])
    skin = trimesh.creation.box(extents=[1.82, 0.12, 0.12])
    npz = sample_specimen_npz(bone, skin, n_bone=512, n_query=1024, rng=rng)
    assert "gt_mean_thick" in npz and "is_dehydrated" in npz
    assert bool(npz["is_dehydrated"]) is True


def test_hybrid_protrusion_mask_and_cvae_clamp() -> None:
    model = HybridHullEikonalSDF(d_model=64, nhead=4, num_encoder_layers=1, num_decoder_layers=1, dim_feedforward=128, num_tokens=32)
    model.eval()
    bone = torch.randn(1, 64, 6)
    bone[..., 3:] = torch.nn.functional.normalize(bone[..., 3:], dim=-1)
    q = bone[:, :16, :3].clone()

    mask_none = torch.zeros(1, 64, dtype=torch.bool)
    mask_all = torch.ones(1, 64, dtype=torch.bool)
    with torch.no_grad():
        sdf_none = model(bone, q, protrusion_mask=mask_none)
        sdf_all = model(bone, q, protrusion_mask=mask_all)
    # Dropping min_thickness floor & alpha on protrusions increases SDF (less flesh inflation)
    assert float(sdf_all.mean()) >= float(sdf_none.mean()) - 1e-4

    cvae = CVAEEikonalSDF(d_model=64, nhead=4, num_encoder_layers=1, num_decoder_layers=1, dim_feedforward=128, num_tokens=32)
    mu = torch.zeros(100, 16)
    lv = torch.full((100, 16), -20.0)
    z = cvae._reparameterize(mu, lv, deterministic=False)
    assert float(z.std()) > 0.05

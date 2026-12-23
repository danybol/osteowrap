"""Unit tests for Phase 21 (OST-033 external CT provenance/restricted tracker) & Phase 22 (OST-034 partial-scan tokens & crop masking)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import trimesh

from src.data.build_dataset import compute_crop_boundary_mask, sample_specimen_npz, synthetic_crop_specimen
from src.data.fetch_external_cts import record_restricted_request, write_provenance_metadata
from src.data.traits import REGION_TO_ID
from src.model.hybrid_sdf import HybridHullEikonalSDF
from src.model.losses import clamped_sdf_loss, eikonal_loss


def test_external_ct_provenance_and_restricted_tracker(tmp_path: Path) -> None:
    meta_p = write_provenance_metadata(
        tmp_path / "zenodo_123",
        specimen_id="zenodo_123",
        source="zenodo",
        source_url="https://zenodo.org/records/123",
        clade="Crocodylia",
        taxon="Crocodylus niloticus",
        license_id="cc-by-4.0",
        preservation_state="fresh_live",
        body_region="head_neck",
    )
    meta = json.loads(meta_p.read_text())
    assert meta["val_holdout_species"] is True
    assert meta["body_region"] == "head_neck"

    tracker = tmp_path / "restricted_requests.json"
    rows = record_restricted_request(
        tracker,
        media_id="000999111",
        taxon="Struthio camelus",
        clade="Aves",
        justification="Need adult ratite CT",
    )
    assert len(rows) == 1
    assert rows[0]["media_id"] == "000999111"


def test_partial_scan_crop_masking_and_hybrid_tokens() -> None:
    bone = trimesh.creation.box(extents=[1.8, 0.2, 0.2])
    skin = trimesh.creation.box(extents=[1.9, 0.3, 0.3])
    rng = np.random.default_rng(7)
    npz = sample_specimen_npz(bone, skin, n_bone=512, n_query=1024, rng=rng, body_region="thorax_pelvis", scan_scale_prior=0.5)
    assert int(npz["body_region_id"]) == REGION_TO_ID["thorax_pelvis"]
    assert np.isclose(float(npz["scan_scale_prior"]), 0.5)
    assert npz["is_crop_boundary"].any()

    b_c, bn_c, q_c, sdf_c, bnd_c, reg_c, sc_c = synthetic_crop_specimen(
        npz["bone_points"], npz["bone_normals"], npz["query_points"], npz["query_sdf"], rng=rng
    )
    assert reg_c in REGION_TO_ID
    assert 0.0 < sc_c <= 1.0
    assert b_c.shape == npz["bone_points"].shape

    # Crop-boundary loss masking zeros out masked points
    pred = torch.tensor([[0.5, -0.2]], requires_grad=True)
    tgt = torch.tensor([[0.0, -0.2]])
    mask = torch.tensor([[False, True]])
    assert float(clamped_sdf_loss(pred, tgt, loss_mask=mask)) == 0.0

    q = torch.randn(1, 8, 3, requires_grad=True)
    model = HybridHullEikonalSDF(d_model=64, nhead=4, num_encoder_layers=1, num_decoder_layers=1, dim_feedforward=128, num_tokens=32)
    b_in = torch.from_numpy(np.concatenate([b_c[:64], bn_c[:64]], axis=-1)).unsqueeze(0)
    out = model(
        b_in,
        q,
        body_region_ids=torch.tensor([REGION_TO_ID[reg_c]]),
        scan_scale_prior=torch.tensor([sc_c]),
    )
    assert out.shape == (1, 8)
    l_eik = eikonal_loss(out, q, loss_mask=torch.ones(1, 8, dtype=torch.bool))
    assert torch.isfinite(l_eik)

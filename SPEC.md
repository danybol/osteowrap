# Bone-to-Envelope Soft-Tissue Predictor (`osteowrap`)

## Drive Artifact Hub
- **Drive Root Folder:** `Osteowrap` (`10BlvBVUT3oVajbbe1OKkLBRR4UzpXTBX`)
- **Subfolders:**
  - `data/`: `1Bje1c3hTebhg18y6hLjihgrPbYtkEPu1`
  - `qc/`: `1kiNsvonfw3Jgpe8h18zkCtXKzlGec9PB`
  - `checkpoints/`: `1pdHwZRph_htpGyr0P9Gt1kf2zagori_h`
  - `outputs/`: `1ZRwr4zq4kp6Qc5mnwNDbp2o-CwtQKI7i`

## Objective
Build and train a lightweight geometric deep-learning model (`<20M` params) that takes an articulated 3D skeleton mesh (or point cloud) and predicts the outer soft-tissue / skin envelope (via Signed Distance Field / occupancy field) using paired CT scans of living archosaurs (birds and crocodilians). Then run zero-shot inference on at least one open-access dinosaur skeleton mesh and export side-by-side renders + `.glb`/`.ply` outputs.

## Non-Goals (MVP)
- Do not generate textures, feathers, scales, or pigmentation.
- Do not attempt restricted MorphoSource downloads requiring institutional approval.
- Do not train on dino paleoart as ground truth.

## Phased Execution Plan & Verification Gates
| Phase | Deliverable | Gate / Acceptance Criteria |
| :--- | :--- | :--- |
| Phase 1: Data & QC | `fetch_morphosource.py`, `extract_envelopes.py`, `build_dataset.py` | At least 10 paired `bone.ply`/`skin.ply` specimens extracted; QC PNG overlays visually confirm bone sits cleanly inside closed skin mesh. |
| Phase 2: Local Overfit Test | `network.py`, `losses.py`, `tests/test_pipeline.py` | Unit tests pass; model overfits a single specimen on CPU/small GPU to near-zero loss and reconstructs a recognizable skin mesh via marching cubes. |
| Phase 3: HF Jobs Smoke Test | `train_hf_job.py` | `hf jobs uv run --flavor a10g-small --timeout 30m` completes end-to-end, logs loss, and pushes a `-smoke` checkpoint to HF Hub. |
| Phase 4: MVP Training Run | Full run on train/val split | Val Chamfer distance beats a naive baseline (constant-radius dilation around `bone.ply`). |
| Phase 5: Dinosaur Inference | `infer.py` + `outputs/` | Export `dino_envelope.ply` + rendered side-by-side PNGs from at least one fossil skeleton mesh. |

# Osteowrap — Software Factory Progress Log

- **GitHub Repo:** https://github.com/danybol/osteowrap
- **Drive Root Folder:** `Osteowrap` (`10BlvBVUT3oVajbbe1OKkLBRR4UzpXTBX`)
  - `data/`: `1Bje1c3hTebhg18y6hLjihgrPbYtkEPu1`
  - `qc/`: `1kiNsvonfw3Jgpe8h18zkCtXKzlGec9PB`
  - `checkpoints/`: `1pdHwZRph_htpGyr0P9Gt1kf2zagori_h`
  - `outputs/`: `1ZRwr4zq4kp6Qc5mnwNDbp2o-CwtQKI7i`

## Phase Status

| Task ID | Phase | Status | Gate / Notes |
| :--- | :--- | :--- | :--- |
| `OST-001` | Phase 1: Data & QC | **DONE** | 11 paired `bone.ply`/`skin.ply` archosaur specimens extracted (9 train, 2 val `.npz`); 11 QC PNGs uploaded to Drive `qc/`; `osteowrap_dataset.tar.gz` uploaded to Drive `data/`. |
| `OST-002` | Phase 2: Local Overfit Test | **DONE** | `pytest -v` passed (2/2): shape/normalization tests + single-specimen overfit + marching cubes reconstruction (<20M params). |
| `OST-003` | Phase 3: HF Jobs Smoke Test | **DONE** | HF Job `6b2a7447b24e6835cb5f81ad` (`a10g-small`) passed `--smoke-test` (`val_loss=0.04993` vs baseline `0.14243`) and pushed `osteowrap-smoke.pt` to `hf://Danybol2/osteowrap-mvp`. |
| `OST-004` | Phase 4: MVP Training Run | **IN_PROGRESS** | Launching full 120-epoch run on `a10g-small` with validation Chamfer distance vs. constant-dilation baseline. |
| `OST-005` | Phase 5: Dinosaur Inference | PENDING | Waiting on `OST-004` (2 Tyrannosaurus meshes already fetched). |

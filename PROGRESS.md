# Osteowrap — Software Factory Progress Log

- **GitHub Repo:** https://github.com/danybol/osteowrap
- **HF Model Repo:** https://huggingface.co/Danybol2/osteowrap-mvp
- **HF Dataset Repo:** https://huggingface.co/datasets/Danybol2/osteowrap-dataset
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
| `OST-004` | Phase 4: MVP Training Run | **DONE** | HF Job `6b2a7513b24e6835cb5f8344` (`a10g-small`, 120 epochs) achieved `best_val=0.01782` (vs `0.19157` baseline) and **Val Chamfer Distance `0.14883` vs `0.21456` baseline** (30.6% better). `osteowrap-mvp.pt` pushed to HF Hub & Drive `checkpoints/`. |
| `OST-005` | Phase 5: Dinosaur Inference | **DONE** | Zero-shot inference on *Tyrannosaurus rex* (`000509313` Scotty rib) exported `dino_envelope.ply` and `dino_side_by_side.png` to `outputs/` and Drive `outputs/`. |
| `OST-006` | Phase 6: Transformer Comparison (Option B) | **DONE** | HF Job `6b2a76bab24e6835cb5f864e` (`CrossAttentionSDFTransformer`, 10,674,049 params, `64.6s`): `best_val=0.01418`, **Val Chamfer `1.14887`** vs Option A `0.14883` vs baseline `0.21456` (global cross-attention overshot far-field thickness). |

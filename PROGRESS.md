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
| `OST-001` | Phase 1: Data & QC | **DONE** | 11 paired `bone.ply`/`skin.ply` archosaur specimens extracted (9 train, 2 val `.npz`); 11 QC PNGs uploaded to Drive `qc/`. |
| `OST-002` | Phase 2: Local Overfit Test | **DONE** | `pytest -v` passed (3/3): shape/normalization, single-specimen overfit + marching cubes, Transformer param budget. |
| `OST-003` | Phase 3: HF Jobs Smoke Test | **DONE** | HF Job `6b2a7447b24e6835cb5f81ad` (`a10g-small`) passed `--smoke-test` and pushed `osteowrap-smoke.pt`. |
| `OST-004` | Phase 4: MVP Training Run | **DONE** | HF Job `6b2a7513b24e6835cb5f8344` (`a10g-small`, 120 epochs) achieved `best_val=0.01782` and Val Chamfer `0.14883` vs `0.21456` baseline on 9/2 split. |
| `OST-005` | Phase 5: Dinosaur Inference | **DONE** | Zero-shot inference on *Tyrannosaurus rex* (`000509313` Scotty rib) exported `dino_envelope.ply` and `dino_side_by_side.png`. |
| `OST-006` | Phase 6: Transformer Comparison (Option B) | **DONE** | Initial unbounded `CrossAttentionSDFTransformer` (`10.67M` params, `64.6s`): `best_val=0.01418`, Val Chamfer `1.14887` (far-field overshoot). |
| `OST-007` | Phase 7: Dataset Expansion | **DONE** | Expanded to 19 paired archosaur specimens (15 train / 4 val) + 8 new QC PNGs synced to Drive & HF Hub. |
| `OST-008` | Phase 8: Bounded Cross-Attention Transformer | **DONE** | HF Job `6b2a7a50b24e6835cb5f8ae0` (`a10g-small`, `108.5s`, `10.67M` params): `0.45*sigmoid` bound dropped Val Chamfer to **`0.15818`** vs `0.18355` baseline & `0.83036` Option A (`6b2a7a4fb24e6835cb5f8adc`). |
| `OST-007-VIZ` | Phase 7: Friendly Dinosaur Visualization | **DONE** | `src/visualize.py` exported Taubin-smoothed `dino_showcase.png`, `dino_turntable.gif`, `dino_showcase.glb`, and `dino_viewer.html` to Drive `outputs/`. |

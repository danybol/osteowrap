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
| `OST-001` | Phase 1: Data & QC | **DONE** | 11 paired `bone.ply`/`skin.ply` archosaur specimens extracted (9 train, 2 val `.npz`). |
| `OST-002` | Phase 2: Local Overfit Test | **DONE** | `pytest -v` passed (3/3). |
| `OST-003` | Phase 3: HF Jobs Smoke Test | **DONE** | HF Job `6b2a7447b24e6835cb5f81ad` passed `--smoke-test`. |
| `OST-004` | Phase 4: MVP Training Run | **DONE** | HF Job `6b2a7513b24e6835cb5f8344`: Val Chamfer `0.14883` vs `0.21456` baseline (9/2 split). |
| `OST-005` | Phase 5: Dinosaur Inference | **DONE** | Zero-shot inference on *T. rex* rib + full Smithsonian *Triceratops* (`dino_showcase.png`, `.gif`, `.glb`, `.html`). |
| `OST-006` | Phase 6: Transformer Comparison | **DONE** | Initial unbounded Transformer (`10.67M` params): `best_val=0.01418`, Val Chamfer `1.14887`. |
| `OST-007` | Phase 7: Dataset Expansion | **DONE** | Expanded to 19 paired archosaur specimens (15/4 split). |
| `OST-008` | Phase 8: Bounded Transformer | **DONE** | HF Job `6b2a7a50b24e6835cb5f8ae0`: `0.45*sigmoid` bound dropped Val Chamfer to `0.15818` vs `0.18355` baseline. |
| `OST-007-VIZ` | Phase 7: Friendly Visualization | **DONE** | `src/visualize.py` + `--val-compare` standard sanity check. |
| `OST-009` | Phase 9: Clean CT & Jar Filter | **DONE** | Rejected 5 CT jar/container artifacts; built clean **31 train / 8 val** dataset (`Squamata`, `Amphibia`, `Aves`, `Crocodylia`). |
| `OST-010` | Phase 10: Clean Tetrapod Training | **IN_PROGRESS** | Detached HF Job `6b2a8996b24e6835cb5f9c89` running on `a10g-small` (`31/8` clean split). |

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
| `OST-001`..`OST-008` | Phases 1–8 | **DONE** | MVP pipeline, visualization, bounded Cross-Attention Transformer (`Val Chamfer 0.15818` on 15/4). |
| `OST-009` | Phase 9: Clean CT & Jar Filter | **DONE** | Rejected 5 CT jar/container artifacts; built clean **31 train / 8 val** dataset. |
| `OST-010` | Phase 10: Clean Tetrapod Training | **DONE** | HF Job `6b2a8996b24e6835cb5f9c89` (`222.1s`): **Val Chamfer `0.08462`** vs `0.19935` baseline (-57.6%). `--val-compare` sanity check uploaded to Drive `outputs/`. |
| `OST-011` | Phase 11: Broad Tetrapod Expansion | **IN_PROGRESS** | Expanding MorphoSource pool to 65 specimens (*Squamata*, *Amphibia*, *Testudines*, *Mammalia*) with strict *Aves*/*Crocodylia* val holdout. |

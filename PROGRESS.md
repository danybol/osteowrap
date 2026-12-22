# Osteowrap — Software Factory Progress Log

- **GitHub Repo:** https://github.com/danybol/osteowrap
- **HF Model Repo:** https://huggingface.co/Danybol2/osteowrap-mvp
- **HF Dataset Repo:** https://huggingface.co/datasets/Danybol2/osteowrap-dataset-full
- **Drive Root Folder:** `Osteowrap` (`10BlvBVUT3oVajbbe1OKkLBRR4UzpXTBX`)
  - `data/`: `1Bje1c3hTebhg18y6hLjihgrPbYtkEPu1`
  - `qc/`: `1kiNsvonfw3Jgpe8h18zkCtXKzlGec9PB`
  - `checkpoints/`: `1pdHwZRph_htpGyr0P9Gt1kf2zagori_h`
  - `outputs/`: `1ZRwr4zq4kp6Qc5mnwNDbp2o-CwtQKI7i`

## Phase Status

| Task ID | Phase | Status | Gate / Notes |
| :--- | :--- | :--- | :--- |
| `OST-001`..`OST-011` | Phases 1–11 | **DONE** | Full pipeline, 58 clean specimens (57 excluding partial MRI), visualization, jar filtering. |
| `OST-012` | Phase 12: Clade Conditioning & Flesh Floor | **DONE** | `clade_embed` (`unknown`, `aves`, `crocodylia`, `squamata`, `amphibia`, `mammalia`, `testudines`) with 30% `[UNKNOWN]` dropout + `0.02` min flesh floor (`d6fb2e4`). |
| `OST-013` | Phase 13: Full-Pool Training & 96^3 Triceratops | **DONE** | HF Job `6b2a96b5b24e6835cb5fac8e` (`354.8s`, 51/6 split): **Val Chamfer `0.10797`** vs `0.19124` baseline (**-43.5%**). Exported `--clade crocodylia` `96^3` *Triceratops* showcase & `--val-compare` sanity check to Drive. |
| `OST-016` | Phase 16: Triceratops Standing Rig & MJCF Physics Prep | **DONE** | Segmented *Triceratops* into 18 rigid bodies (`dino_rl/`), reposed to standing (`z = 0`), ran `osteowrap` (`--clade crocodylia`, `13,511.5 kg`, `14.31 m³`), built `triceratops.xml` (22 DOFs), and passed 5.0s MuJoCo CPU standing gate (`z: 2.050->2.052 m`, `max_roll=0.84°`, `max_pitch=3.52°`). |
| `OST-023` | Phase 18: Surface Colour & Albedo Prediction | **DONE** | Scaled to **368** filtered Objaverse LVIS animal meshes (237 train / 131 Aves+Crocodylia val) in `Danybol2/osteowrap-albedo-dataset`; retrained `SurfaceColourTransformer` on HF Jobs (`6b2ab91eb24e6835cb5fe5bf`, `426.5s`, `train=0.19341`, `best_val=0.22353`, no overfitting) → `Danybol2/osteowrap-color`; exported vertex-coloured *Triceratops* `.glb` & PNG to Drive. |

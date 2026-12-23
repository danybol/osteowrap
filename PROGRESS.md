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
| `OST-016` | Phase 16: Triceratops Standing Rig & MJCF Physics Prep | **DONE** | Smithsonian *Triceratops horridus* (`USNM PAL500000`) segmented into 18 rigid bodies (`dino_rl/`), reposed to standing (`z = 0`), wrapped with `80³` `osteowrap` (`--clade crocodylia`, `7,575.0 kg`, `8.02 m³`), exported `triceratops.xml` (22 DOFs), and passed 5.0s MuJoCo CPU standing gate (`z: 2.397->2.397 m`, `max_roll=0.76°`, `max_pitch=1.01°`, `Fz=74,311/74,311 N`). |
| `OST-017` | Phase 16: SkinTokens Auto-Rigging | **FAILED** | HF Job `6b2aaf7db24e6835cb5fd6b5` crashed in `tokenizer_part.py:341` (`ValueError: all input arrays must have the same shape`) on fossil geometry; triggered `OST-018` fallback. |
| `OST-018` | Phase 16: UniRig Auto-Rigging Fallback | **DONE** | HF Job `6b2ab1bc1ba84414f28ae8af` completed (52 joints / 29 used); `unirig_qc.png` confirmed broken fossil pivots (lumped tail+pelvis, hallucinated 5-finger hands) -> deterministic `segment_rig.py` retained. |
| `OST-019` | Multi-Species Skinning & Physics (Mammoth & *T. rex*) | **DONE** | **Mammoth** (`--clade mammalia`, `6,063.5 kg`, `6.51 m³`): **PASS** 5s MuJoCo (`z: 2.558->2.559 m`, `roll=0.01°`, `pitch=0.18°`, `Fz=59,484/59,483 N`). ***T. rex*** (`--clade crocodylia`, `16,994.3 kg`, `18.17 m³`): `80³` skinned + MJCF exported (`pitch=10.88°` bipedal static check). |
| `OST-024` | Phase 19: Track A (`CVAEEikonalSDF`) | **DONE** | `5.21M` params, intrinsic RMS bone-distance normalization + multi-scale local-frame cross-attention + Eikonal regularization (`src/model/cvae_sdf.py`). HF Job `6b2ac68b1ba84414f28b087a` (`106.8s`, `a10g-small`): **Val Chamfer `0.11342`**, `100%` watertight, `CoM shift=0.0427`, pushed `osteowrap-cvae-sdf-mvp.pt`. |
| `OST-025` | Phase 19: Track B (`HullToSkinFlowNet`) | **DONE** | `4.85M` params, Sinkhorn OT flow-matching from guaranteed genus-0 icosphere outer hull (`src/model/hull_flow.py`). HF Job `6b2ac68d1ba84414f28b087d` (`76.9s`, `a10g-small`): **Val Chamfer `0.18603`**, `100%` watertight (by construction), **Mid-Flesh FN `0.603`** & **Deep-Cavity FN `0.714`** (vs `0.931`/`1.000`), pushed `osteowrap-hull-flow-mvp.pt`. |
| `OST-026` | Phase 19: Head-to-Head Benchmark | **DONE** | Evaluated on `Danybol2/osteowrap-dataset-full` val split (`src/benchmark_phase19.py` -> `outputs/phase19_benchmark.{json,md}`). Track A wins CoM (`0.0427`); Track B wins cavity bridging (`0.603` mid-flesh FN, `0.787` rel vol err). |
| `OST-027` | Phase 19: Track C (`HybridHullEikonalSDF`) | **DONE** | `5.21M` params, learned per-point blend `α(q)` between `min_bone_dist` and GPU morphological `bridged_sdf` + Eikonal (`src/model/hybrid_sdf.py`). HF Job `6b2ac9d91ba84414f28b0dcc` (`117.9s`): **Best Val Chamfer `0.10661`**, `100%` watertight, pushed `osteowrap-hybrid-sdf-mvp.pt`. |
| `OST-028` | Phase 20: Track C Diagnostic & 360° Renders | **DONE** | HF Job `6b2b8f2e1ba84414f28c3ddb`: `hybrid_sdf` Val Chamfer `0.10728`, `100%` watertight, best **CoM shift `0.0466`**, `216.7ms`, `0.766x` distal limbs, `0.887` mid-flesh FN; exported `dino_arch_comparison.png` & Smithsonian 360° GIFs to Drive `outputs/`. |
| `OST-029`–`031` | Phase 20: Model Stabilization | **DONE** | Fixed CVAE KL annealing + `free_bits=0.10` + `logvar` clamp `[-4, 2]` (`OST-029`); upgraded Track B to `hull_subdiv=5` + endpoint Chamfer (`OST-030`); added `protrusion_mask` zeroing & `gt_mean_thick`/`is_dehydrated` tags (`OST-031`). |
| `OST-035`–`038` | Phase 20: Watertight Skin Extraction & QC | **DONE** | Audited non-watertight batch (`0` boundary edges, `63–486` non-manifold edges from decimation); added spacing-aware closing, 1-voxel MC boundary pad, watertightness-preserving decimation, and `audit_skin_mesh` `qc_reason` quarantine (`NNC5` & `000882986` now 100% watertight). |
| `OST-044` | Phase 20: Dual-Split Support | **DONE** | Added `--split-mode {clade_holdout,species_holdout,random}` and inverse-sqrt species weighting in `src/data/build_dataset.py` with zero species leakage across splits. |
| `OST-033` | Phase 21: Large-Animal Alternative Dataset Acquisition | **DONE** | Built `src/data/fetch_external_cts.py` (TCIA Veterinary, Zenodo/Cet.Ct-Bank, Figshare, MorphoSource restricted tracker) with provenance `metadata.json` and val-species holdout guard. |
| `OST-034` | Phase 22: Partial-Scan Training & Regional Conditioning | **DONE** | Added `BODY_REGIONS` + `scan_scale_prior` tokens (`HybridHullEikonalSDF`), `is_crop_boundary` loss masking, and synthetic PCA cropping; verified via `14/14` unit tests and HF Job `6b2b947bb24e6835cb61563d` (`7.9s`, `best_val=0.02489`). |
| `OST-032` | Phase 20: Upright Quadruped & Large-Biped Pool | **DONE** | Cataloged open-access veterinary/cetacean/ratite CT sources via `src/data/fetch_external_cts.py` (Zenodo/Cet.Ct-Bank, Figshare, TCIA) with `fresh_live` / `frozen_thawed` preservation provenance. |
| `OST-039` | Phase 23: Privileged CT-Intensity Density & Material Head | **DONE** | Added HU/quantile CT normalization (`extract_envelopes.py`), masked `has_density_gt` + geometric `is_exposed` supervision (`build_dataset.py`), and Density/Material/Exposure heads + exposure-modulated flesh floor (`hybrid_sdf.py`). |
| `OST-040`–`041` | Phase 24: Allometric Scale & Preservation Conditioning | **DONE** | Added `PRESERVATION_STATES` + `log_physical_scale` tokens (`HybridHullEikonalSDF`) with 30% `[UNKNOWN]` dropout; trained 60 epochs on HF Job `6b2b985db24e6835cb615a7b` (`135.6s`, `5.22M` params, `best_val=0.02041`, Val Chamfer `0.11387`). |
| `OST-042`–`043` | Phase 25: Manual Reconstruction Benchmark & Visual Suite | **DONE** | Built `src/eval/compare_manual.py` (4-view, cross-section slices, turntable GIF, HTML viewer) and `src/eval/benchmark_bates_mch.py` (Bates 2009 / Sellers 2012 MCH); `17/17` unit tests pass. |


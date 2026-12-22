"""Batched MorphoSource full-body CT expansion: fetch -> extract -> QC -> .npz -> checkpoint."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import zipfile
from pathlib import Path
from typing import Any

import morphosource
import morphosource.download as ms_dl
from morphosource.exceptions import RestrictedDownloadError
import numpy as np
import yaml

from src.data.build_dataset import normalize_pair, sample_specimen_npz
from src.data.extract_envelopes import downsample_volume, extract_pair, load_ct_volume, save_qc_snapshot
from src.data.fetch_morphosource import ARCHOSAUR_QUERIES, ARCHOSAUR_TAXA_KEYWORDS, EXCLUDE_TITLE_KEYWORDS, _score_ct_item
from src.data.traits import encode_traits, resolve_traits
from src.model.transformer import CLADE_TO_ID


def process_pending_raw(
    raw_dir: Path,
    meshes_dir: Path,
    qc_dir: Path,
    dataset_dir: Path,
    skipped_path: Path,
    max_dim: int = 256,
    target_faces: int = 30000,
    n_bone: int = 4096,
    n_query: int = 16384,
    cleanup_raw: bool = True,
    limit: int | None = None,
) -> tuple[int, int]:
    """Extract, QC, and convert any pending raw CT folders into dataset_dir/train/*.npz."""
    skipped_by_id: dict[str, dict[str, Any]] = {}
    if skipped_path.exists():
        for entry in json.loads(skipped_path.read_text()):
            if "id" in entry:
                skipped_by_id[str(entry["id"])] = entry

    existing_npz = {p.stem for sp in ("train", "val") for p in (dataset_dir / sp).glob("*.npz")}
    rng = np.random.default_rng(42)
    ok_count = 0
    skip_count = 0
    processed = 0

    for spec_dir in sorted(raw_dir.iterdir()):
        if not spec_dir.is_dir() or spec_dir.name.startswith("_"):
            continue
        if limit is not None and processed >= limit:
            break
        sid = spec_dir.name
        if sid in existing_npz or sid in skipped_by_id:
            continue
        processed += 1

        out_spec = meshes_dir / sid
        bone_out = out_spec / "bone.ply"
        skin_out = out_spec / "skin.ply"
        qc_out = qc_dir / f"{sid}_qc.png"
        meta_p = spec_dir / "metadata.json"
        meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
        clade = str(meta.get("clade", "unknown")).lower()
        taxon = str(meta.get("taxon", "") or meta.get("query", sid))

        try:
            if not (bone_out.exists() and skin_out.exists()):
                vol, spacing = load_ct_volume(spec_dir)
                vol_ds, spacing_ds = downsample_volume(vol, spacing, max_dim=max_dim)
                bone_mesh, skin_mesh = extract_pair(vol_ds, spacing_ds, target_faces=target_faces)
                out_spec.mkdir(parents=True, exist_ok=True)
                bone_mesh.export(bone_out)
                skin_mesh.export(skin_out)
                save_qc_snapshot(bone_mesh, skin_mesh, qc_out, title=f"{sid} ({clade})")
            else:
                import trimesh
                bone_mesh = trimesh.load(bone_out, force="mesh")
                skin_mesh = trimesh.load(skin_out, force="mesh")

            b_norm, s_norm, _, _ = normalize_pair(bone_mesh, skin_mesh)
            arrays = sample_specimen_npz(b_norm, s_norm, n_bone=n_bone, n_query=n_query, rng=rng)
            clade_id = np.int64(CLADE_TO_ID.get(clade, 0))
            trait_res = resolve_traits(taxon, clade)
            trait_ids = np.array(encode_traits(trait_res["traits"]), dtype=np.int64)

            out_npz = dataset_dir / "train" / f"{sid}.npz"
            out_npz.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(out_npz, **arrays, clade_id=clade_id, trait_ids=trait_ids)
            ok_count += 1
            print(f"[ok] {sid} ({clade} | {taxon[:30]}) -> {out_npz}", flush=True)

            if cleanup_raw and (spec_dir / "extracted").exists():
                shutil.rmtree(spec_dir / "extracted", ignore_errors=True)
        except Exception as exc:
            skip_count += 1
            print(f"[skip] {sid}: {exc}", flush=True)
            skipped_by_id[sid] = {"id": sid, "reason": f"extract:{type(exc).__name__}", "detail": str(exc)}
            skipped_path.write_text(json.dumps(list(skipped_by_id.values()), indent=2))
            if cleanup_raw and (spec_dir / "extracted").exists():
                shutil.rmtree(spec_dir / "extracted", ignore_errors=True)

    skipped_path.write_text(json.dumps(list(skipped_by_id.values()), indent=2))
    return ok_count, skip_count


def fetch_batch(
    raw_dir: Path,
    dataset_dir: Path,
    skipped_path: Path,
    batch_size: int = 35,
    min_score: int = 10,
    max_bytes: int = 600 * 1024 * 1024,
) -> int:
    api_key = os.environ.get("MORPHOSOURCE_API_KEY")
    if not api_key:
        raise RuntimeError("MORPHOSOURCE_API_KEY environment variable is required.")
    cfg = morphosource.DownloadConfig(
        api_key=api_key,
        use_statement="Academic/research geometric deep learning for bone-to-soft-tissue envelope prediction (osteowrap).",
        use_categories=["Research"],
    )

    skipped_ids: set[str] = set()
    if skipped_path.exists():
        for entry in json.loads(skipped_path.read_text()):
            if "id" in entry:
                skipped_ids.add(str(entry["id"]))
    existing_ids = {p.stem for sp in ("train", "val") for p in (dataset_dir / sp).glob("*.npz")}
    raw_ids = {p.name for p in raw_dir.iterdir() if p.is_dir()} if raw_dir.exists() else set()
    done_ids = skipped_ids | existing_ids | raw_ids

    import time
    candidates: dict[str, dict[str, Any]] = {}
    for query, clade in ARCHOSAUR_QUERIES:
        for attempt in range(2):
            try:
                time.sleep(0.6)
                res = morphosource.search_media(
                    query=query,
                    visibility=morphosource.DownloadVisibility.OPEN,
                    media_type="Volumetric Image Series",
                    per_page=25,
                )
                break
            except Exception as exc:
                if "429" in str(exc) and attempt == 0:
                    time.sleep(3.0)
                    continue
                print(f"[warn] Search failed for {query}: {exc}", flush=True)
                res = None
        if res is None:
            continue
        try:
            for item in res.items:
                mid = str(item.id)
                if mid in done_ids or mid in candidates:
                    continue
                data = getattr(item, "data", {}) or {}
                sz = int((data.get("file_size_all") or [0])[0] or 0)
                taxon = str((data.get("physical_object_taxonomy_name") or [""])[0] or "")
                title = str(getattr(item, "title", ""))
                blob = f"{taxon} {title}".lower()
                if not any(kw in blob for kw in ARCHOSAUR_TAXA_KEYWORDS):
                    continue
                if any(bad in title.lower() for bad in EXCLUDE_TITLE_KEYWORDS):
                    continue
                if sz <= 0 or sz > max_bytes:
                    continue
                sc = _score_ct_item(item)
                if sc < min_score:
                    continue
                candidates[mid] = {
                    "id": mid,
                    "title": title,
                    "taxon": taxon,
                    "query": query,
                    "clade": clade,
                    "file_size_bytes": sz,
                    "score": sc,
                }
        except Exception as exc:
            print(f"[warn] Search failed for {query}: {exc}", flush=True)

    sorted_cands = sorted(candidates.values(), key=lambda x: (-x["score"], x["file_size_bytes"]))
    print(f"Remaining eligible candidates (score>={min_score}): {len(sorted_cands)}", flush=True)

    skipped_list = json.loads(skipped_path.read_text()) if skipped_path.exists() else []
    downloaded = 0
    raw_dir.mkdir(parents=True, exist_ok=True)
    for cand in sorted_cands[:batch_size]:
        mid = cand["id"]
        spec_dir = raw_dir / mid
        zip_path = spec_dir / f"{mid}.zip"
        spec_dir.mkdir(parents=True, exist_ok=True)
        try:
            print(f"[dl {downloaded+1}/{min(batch_size, len(sorted_cands))}] {mid} ({cand['clade']} | {cand['title'][:50]})", flush=True)
            ms_dl.download_media_bundle(mid, str(zip_path), cfg)
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(spec_dir / "extracted")
            zip_path.unlink(missing_ok=True)
            (spec_dir / "metadata.json").write_text(json.dumps(cand, indent=2))
            downloaded += 1
        except RestrictedDownloadError as exc:
            print(f"[skip dl] Restricted {mid}: {exc}", flush=True)
            skipped_list.append({"id": mid, "reason": "RestrictedDownloadError", "detail": str(exc)})
            shutil.rmtree(spec_dir, ignore_errors=True)
        except Exception as exc:
            print(f"[skip dl] Failed {mid}: {exc}", flush=True)
            skipped_list.append({"id": mid, "reason": type(exc).__name__, "detail": str(exc)})
            shutil.rmtree(spec_dir, ignore_errors=True)

    skipped_path.write_text(json.dumps(skipped_list, indent=2))
    return downloaded


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/mvp.yaml")
    parser.add_argument("--dataset-dir", default="data/dataset_full")
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--min-score", type=int, default=10)
    parser.add_argument("--max-mb", type=int, default=2000)
    parser.add_argument("--limit", type=int, default=15, help="Max pending raw specimens to extract per run")
    parser.add_argument("--process-only", action="store_true", help="Only extract/convert already-downloaded data/raw")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())["data"]
    raw_dir = Path(cfg["raw_dir"])
    meshes_dir = Path(cfg["meshes_dir"])
    qc_dir = Path(cfg["qc_dir"])
    skipped_path = Path(cfg["skipped_log"])
    dataset_dir = Path(args.dataset_dir)

    if not args.process_only:
        dl = fetch_batch(
            raw_dir,
            dataset_dir,
            skipped_path,
            batch_size=args.batch_size,
            min_score=args.min_score,
            max_bytes=args.max_mb * 1024 * 1024,
        )
        print(f"Batch downloaded: {dl}", flush=True)

    ok, sk = process_pending_raw(
        raw_dir, meshes_dir, qc_dir, dataset_dir, skipped_path,
        max_dim=cfg["max_volume_dim"], target_faces=cfg["target_faces"],
        n_bone=cfg["bone_points"], n_query=cfg["query_points"],
        limit=args.limit,
    )
    n_train = len(list((dataset_dir / "train").glob("*.npz")))
    n_val = len(list((dataset_dir / "val").glob("*.npz")))
    print(f"Processed: {ok} ok, {sk} skipped | Total dataset_full: {n_train} train, {n_val} val", flush=True)


if __name__ == "__main__":
    main()

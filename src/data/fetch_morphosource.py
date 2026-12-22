"""Search and download open-access archosaur CT volumes and dinosaur skeleton meshes from MorphoSource."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import zipfile
from pathlib import Path
from typing import Any

import morphosource
import morphosource.download as ms_dl
from morphosource.exceptions import RestrictedDownloadError
import yaml


def _gdrive_bin() -> str | None:
    return shutil.which("gdrive")


def _list_drive_cache(folder_id: str | None) -> dict[str, str]:
    """Return {filename: file_id} for cached raw CT archives in Google Drive."""
    if not folder_id or not _gdrive_bin():
        return {}
    try:
        res = subprocess.run(
            ["gdrive", "readonly", "ls", folder_id, "--json"],
            capture_output=True,
            text=True,
            check=True,
        )
        items = json.loads(res.stdout or "[]")
        return {str(it["name"]): str(it["id"]) for it in items if "name" in it and "id" in it}
    except Exception as exc:
        print(f"[warn] Could not list Drive raw_cts cache ({folder_id}): {exc}")
        return {}


def _download_from_drive(file_id: str, out_path: Path) -> bool:
    if not _gdrive_bin():
        return False
    try:
        subprocess.run(
            ["gdrive", "readonly", "download", file_id, "--out", str(out_path)],
            check=True,
            capture_output=True,
            text=True,
        )
        return out_path.exists() and out_path.stat().st_size > 0
    except Exception as exc:
        print(f"[warn] Drive cache download failed ({file_id}): {exc}")
        return False


def _upload_to_drive(file_path: Path, folder_id: str | None) -> None:
    if not folder_id or not _gdrive_bin() or not file_path.exists():
        return
    try:
        subprocess.run(
            ["gdrive", "mutate", "upload", str(file_path), "--parent", folder_id],
            check=True,
            capture_output=True,
            text=True,
        )
        print(f"Cached {file_path.name} to Google Drive raw_cts ({folder_id})")
    except Exception as exc:
        print(f"[warn] Drive cache upload failed for {file_path.name}: {exc}")

ARCHOSAUR_QUERIES = [
    ("Alligator", "Crocodylia"),
    ("Crocodylus", "Crocodylia"),
    ("Caiman", "Crocodylia"),
    ("Osteolaemus", "Crocodylia"),
    ("Gavialis", "Crocodylia"),
    ("Gallus", "Aves"),
    ("Anas", "Aves"),
    ("Columba", "Aves"),
    ("Struthio", "Aves"),
    ("Dromaius", "Aves"),
    ("Buteo", "Aves"),
    ("Spheniscus", "Aves"),
    ("Ardea", "Aves"),
    ("Aves", "Aves"),
    ("Anolis", "Squamata"),
    ("Sceloporus", "Squamata"),
    ("Iguana", "Squamata"),
    ("Varanus", "Squamata"),
    ("Tupinambis", "Squamata"),
    ("Pogona", "Squamata"),
    ("Chamaeleo", "Squamata"),
    ("Tiliqua", "Squamata"),
    ("Heloderma", "Squamata"),
    ("Gekko", "Squamata"),
    ("Ambystoma", "Amphibia"),
    ("Xenopus", "Amphibia"),
    ("Rana", "Amphibia"),
    ("Plethodon", "Amphibia"),
    ("Chrysemys", "Testudines"),
    ("Terrapene", "Testudines"),
    ("Chelydra", "Testudines"),
    ("Trachemys", "Testudines"),
    ("Didelphis", "Mammalia"),
    ("Rattus", "Mammalia"),
    ("Felis", "Mammalia"),
    ("Canis", "Mammalia"),
    ("Mustela", "Mammalia"),
    ("Oryctolagus", "Mammalia"),
    ("Cavia", "Mammalia"),
    ("Erinaceus", "Mammalia"),
    ("Dasypus", "Mammalia"),
    ("Procyon", "Mammalia"),
    ("Vulpes", "Mammalia"),
    ("Sciurus", "Mammalia"),
    ("Tupaia", "Mammalia"),
]

DINO_QUERIES = [
    "Tyrannosaurus",
    "Allosaurus",
    "Velociraptor",
    "Triceratops",
    "Dinosauria",
]


ARCHOSAUR_TAXA_KEYWORDS = {
    "alligator", "crocodyl", "caiman", "gavialis", "osteolaemus", "tomistoma",
    "gallus", "anas", "anser", "columba", "struthio", "dromaius", "coturnix", "meleagris",
    "buteo", "spheniscus", "ardea", "phalacrocorax", "podiceps", "podilymbus",
    "dendragapus", "alectoris", "uria", "seiurus",
    "aves", "bird", "duck", "chicken", "pigeon", "ostrich", "emu", "quail", "crocodile",
    "anolis", "sceloporus", "iguana", "varanus", "tupinambis", "pogona", "chamaeleo",
    "tiliqua", "heloderma", "gekko", "squamata", "lizard",
    "ambystoma", "xenopus", "rana", "plethodon", "salamander", "amphibia",
    "chrysemys", "terrapene", "chelydra", "trachemys", "testudines", "turtle",
    "didelphis", "rattus", "felis", "canis", "mustela", "oryctolagus", "cavia",
    "erinaceus", "dasypus", "procyon", "vulpes", "sciurus", "tupaia", "mammalia",
}

EXCLUDE_TITLE_KEYWORDS = {
    "humerus", "femur", "tibia", "fibula", "ulna", "radius", "rib", "tooth", "teeth",
    "molar", "mandibular", "foot", "hand", "phalanges", "vertebra", "carpal", "tarsal",
    "clavicle", "scapula", "sesamoid", "fragment", "posterior part", "skeleton", "dry", "mri",
}


def _score_ct_item(item: Any) -> int:
    title = str(getattr(item, "title", "") or "").lower()
    score = 0
    if "full body" in title or "whole body" in title or "entire individual" in title or "postcranial" in title:
        score += 20
    if "head" in title or "skull" in title or "cranium" in title or "mandible" in title:
        score -= 8
    if "wet specimen" in title or "alcohol" in title or "ethanol" in title:
        score -= 3
    if "stained" in title or "dice" in title:
        score += 2
    if any(bad in title for bad in EXCLUDE_TITLE_KEYWORDS):
        score -= 20
    return score


def _save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2))


def fetch_archosaur_cts(
    raw_dir: Path,
    skipped_log: Path,
    target_count: int = 25,
    max_bytes: int = 2000 * 1024 * 1024,
    api_key: str | None = None,
    drive_cache_folder: str | None = None,
) -> list[dict[str, Any]]:
    api_key = api_key or os.environ.get("MORPHOSOURCE_API_KEY")
    if not api_key:
        raise RuntimeError("MORPHOSOURCE_API_KEY environment variable is required.")

    drive_cache = _list_drive_cache(drive_cache_folder)
    if drive_cache_folder and drive_cache:
        print(f"Found {len(drive_cache)} cached files in Drive raw_cts ({drive_cache_folder}).")

    cfg = morphosource.DownloadConfig(
        api_key=api_key,
        use_statement="Academic/research geometric deep learning for bone-to-soft-tissue envelope prediction (osteowrap).",
        use_categories=["Research"],
    )

    candidates: dict[str, dict[str, Any]] = {}
    for query, clade in ARCHOSAUR_QUERIES:
        try:
            res = morphosource.search_media(
                query=query,
                visibility=morphosource.DownloadVisibility.OPEN,
                media_type="Volumetric Image Series",
                per_page=25,
            )
            for item in res.items:
                mid = str(item.id)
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
                if mid not in candidates:
                    candidates[mid] = {
                        "id": mid,
                        "title": title,
                        "taxon": taxon,
                        "query": query,
                        "clade": clade,
                        "file_size_bytes": sz,
                        "score": _score_ct_item(item),
                    }
        except Exception as exc:
            print(f"[warn] Search failed for {query}: {exc}")

    sorted_candidates = sorted(
        candidates.values(), key=lambda x: (-x["score"], x["file_size_bytes"])
    )
    print(f"Found {len(sorted_candidates)} open-access archosaur CT candidates <= {max_bytes // (1024*1024)} MB.")

    downloaded: list[dict[str, Any]] = []
    skipped_by_id: dict[str, dict[str, Any]] = {}
    if skipped_log.exists():
        try:
            for entry in json.loads(skipped_log.read_text()):
                if "id" in entry:
                    skipped_by_id[str(entry["id"])] = entry
        except Exception:
            skipped_by_id = {}

    existing_ids: set[str] = set()
    for split_p in (Path("data/dataset_full/train"), Path("data/dataset_full/val")):
        if split_p.exists():
            existing_ids.update(p.stem for p in split_p.glob("*.npz"))

    raw_dir.mkdir(parents=True, exist_ok=True)
    for cand in sorted_candidates:
        if len(downloaded) >= target_count:
            break
        mid = cand["id"]
        if mid in skipped_by_id or mid in existing_ids:
            continue
        spec_dir = raw_dir / mid
        zip_path = spec_dir / f"{mid}.zip"
        meta_path = spec_dir / "metadata.json"

        has_vol = (
            any(spec_dir.glob("**/*.tif*"))
            or any(spec_dir.glob("**/*.dcm"))
            or any(spec_dir.glob("**/*.nii*"))
        )
        if meta_path.exists() and has_vol:
            downloaded.append(json.loads(meta_path.read_text()))
            continue

        spec_dir.mkdir(parents=True, exist_ok=True)
        try:
            cached_id = drive_cache.get(f"{mid}.zip")
            if cached_id and _download_from_drive(cached_id, zip_path):
                print(f"Restored CT {mid} from Google Drive cache ({cached_id}).")
            else:
                print(f"Downloading CT {mid} ({cand['clade']} | {cand['title'][:50]})...")
                ms_dl.download_media_bundle(mid, str(zip_path), cfg)
                _upload_to_drive(zip_path, drive_cache_folder)
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(spec_dir / "extracted")
            zip_path.unlink(missing_ok=True)
            _save_json(meta_path, cand)
            downloaded.append(cand)
        except RestrictedDownloadError as exc:
            print(f"[skip] RestrictedDownloadError for {mid}: {exc}")
            skipped_by_id[mid] = {"id": mid, "reason": "RestrictedDownloadError", "detail": str(exc)}
        except Exception as exc:
            print(f"[skip] Failed {mid}: {exc}")
            skipped_by_id[mid] = {"id": mid, "reason": type(exc).__name__, "detail": str(exc)}

    skipped = list(skipped_by_id.values())
    _save_json(skipped_log, skipped)
    print(f"Downloaded/cached {len(downloaded)} CT specimens; skipped {len(skipped)}.")
    return downloaded


def fetch_dinosaur_meshes(
    dino_dir: Path,
    target_count: int = 2,
    api_key: str | None = None,
) -> list[dict[str, Any]]:
    api_key = api_key or os.environ.get("MORPHOSOURCE_API_KEY")
    if not api_key:
        raise RuntimeError("MORPHOSOURCE_API_KEY environment variable is required.")

    cfg = morphosource.DownloadConfig(
        api_key=api_key,
        use_statement="Zero-shot dinosaur skeleton inference for osteowrap research project.",
        use_categories=["Research"],
    )

    dino_dir.mkdir(parents=True, exist_ok=True)
    downloaded: list[dict[str, Any]] = []
    seen: set[str] = set()

    for query in DINO_QUERIES:
        if len(downloaded) >= target_count:
            break
        try:
            res = morphosource.search_media(
                query=query,
                visibility=morphosource.DownloadVisibility.OPEN,
                media_type="Mesh",
                per_page=10,
            )
            for item in res.items:
                if len(downloaded) >= target_count:
                    break
                mid = str(item.id)
                title = str(getattr(item, "title", ""))
                if mid in seen:
                    continue
                seen.add(mid)
                spec_dir = dino_dir / mid
                meta_path = spec_dir / "metadata.json"
                if meta_path.exists():
                    downloaded.append(json.loads(meta_path.read_text()))
                    continue
                spec_dir.mkdir(parents=True, exist_ok=True)
                zip_path = spec_dir / f"{mid}.zip"
                try:
                    print(f"Downloading Dino Mesh {mid} ({query} | {title[:50]})...")
                    ms_dl.download_media_bundle(mid, str(zip_path), cfg)
                    with zipfile.ZipFile(zip_path, "r") as zf:
                        zf.extractall(spec_dir / "extracted")
                    zip_path.unlink(missing_ok=True)
                    meta = {"id": mid, "title": title, "query": query}
                    _save_json(meta_path, meta)
                    downloaded.append(meta)
                except Exception as exc:
                    print(f"[skip dino] {mid}: {exc}")
        except Exception as exc:
            print(f"[warn] Dino search failed for {query}: {exc}")

    return downloaded


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/mvp.yaml")
    parser.add_argument("--target", type=int, default=None)
    parser.add_argument("--dino-count", type=int, default=2)
    parser.add_argument("--max-mb", type=int, default=600, help="Max CT bundle size in MB")
    parser.add_argument("--drive-cache-folder", default=None, help="Override Drive raw_cts folder ID")
    parser.add_argument("--no-drive-cache", action="store_true", help="Disable Google Drive raw CT caching")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    data_cfg = cfg["data"]
    drive_folders = cfg.get("project", {}).get("drive_folders", {})
    drive_cache_folder = None if args.no_drive_cache else (args.drive_cache_folder or drive_folders.get("raw_cts"))
    target = args.target or data_cfg["target_specimens"]

    fetch_archosaur_cts(
        raw_dir=Path(data_cfg["raw_dir"]),
        skipped_log=Path(data_cfg["skipped_log"]),
        target_count=target,
        max_bytes=args.max_mb * 1024 * 1024,
        drive_cache_folder=drive_cache_folder,
    )
    fetch_dinosaur_meshes(
        dino_dir=Path(data_cfg["raw_dir"]) / "_dinos",
        target_count=args.dino_count,
    )


if __name__ == "__main__":
    main()

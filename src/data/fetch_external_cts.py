"""OST-033: Multi-source large-animal CT & mesh ingestion (TCIA, Zenodo/Cet.Ct-Bank, Figshare, MorphoMuseuM/Phenome10k) + MorphoSource restricted request tracker."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any
import zipfile

import requests

from src.data.build_dataset import DEFAULT_SPECIES_HOLDOUT


TCIA_BASE = "https://services.cancerimagingarchive.net/nbia-api/services/v1"
ZENODO_API = "https://zenodo.org/api/records"
FIGSHARE_API = "https://api.figshare.com/v2/articles/search"

DEFAULT_ZENODO_QUERIES = [
    ("Cet.Ct-Bank", "Mammalia", "cetacean", "thorax_pelvis"),
    ("veterinary CT canine feline", "Mammalia", "canine/feline", "unknown"),
    ("porcine OR ovine OR equine CT volume nifti", "Mammalia", "ungulate", "unknown"),
    ("Struthio OR Dromaius CT", "Aves", "ratite", "unknown"),
]

DEFAULT_FIGSHARE_QUERIES = [
    ("veterinary CT scan DICOM NIfTI", "Mammalia", "unknown"),
    ("ostrich OR emu CT skeleton", "Aves", "unknown"),
]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _is_val_holdout_taxon(taxon: str) -> bool:
    t = (taxon or "").strip().lower()
    return any(sp in t for sp in DEFAULT_SPECIES_HOLDOUT)


def write_provenance_metadata(
    out_dir: Path,
    *,
    specimen_id: str,
    source: str,
    source_url: str,
    clade: str,
    taxon: str,
    license_id: str = "unknown",
    preservation_state: str = "fresh_live",
    body_region: str = "unknown",
    extra: dict[str, Any] | None = None,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    meta: dict[str, Any] = {
        "id": specimen_id,
        "source": source,
        "source_url": source_url,
        "clade": clade,
        "taxon": taxon,
        "license": license_id,
        "preservation_state": preservation_state,
        "body_region": body_region,
        "val_holdout_species": _is_val_holdout_taxon(taxon),
        "retrieved_at": _utc_now(),
    }
    if extra:
        meta.update(extra)
    meta_path = out_dir / "metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2))
    return meta_path


def discover_tcia_veterinary(
    collections: list[str] | None = None,
    timeout: int = 20,
) -> list[dict[str, Any]]:
    """Query TCIA public API for veterinary / large-animal CT series."""
    results: list[dict[str, Any]] = []
    try:
        resp = requests.get(f"{TCIA_BASE}/getCollectionValues", timeout=timeout)
        resp.raise_for_status()
        all_cols = [c.get("Collection", "") for c in resp.json() if c.get("Collection")]
    except Exception as exc:
        print(f"[warn] TCIA collection query failed: {exc}")
        return results

    if collections:
        target_cols = [c for c in all_cols if c in set(collections)]
    else:
        vet_kw = ("canine", "feline", "vet", "dog", "cat", "porcine", "equine")
        target_cols = [c for c in all_cols if any(k in c.lower() for k in vet_kw)]

    for col in target_cols[:10]:
        try:
            s_resp = requests.get(
                f"{TCIA_BASE}/getSeries",
                params={"Collection": col, "Modality": "CT"},
                timeout=timeout,
            )
            s_resp.raise_for_status()
            for row in s_resp.json()[:10]:
                uid = row.get("SeriesInstanceUID", "")
                if not uid:
                    continue
                results.append(
                    {
                        "id": f"tcia_{uid[:16]}",
                        "source": "tcia",
                        "collection": col,
                        "series_uid": uid,
                        "body_part": row.get("BodyPartExamined", "unknown"),
                        "image_count": row.get("ImageCount", 0),
                        "clade": "Mammalia",
                        "taxon": col,
                        "preservation_state": "fresh_live",
                        "source_url": f"{TCIA_BASE}/getImage?SeriesInstanceUID={uid}",
                    }
                )
        except Exception as exc:
            print(f"[warn] TCIA series query failed for {col}: {exc}")
    return results


def download_tcia_series(series_uid: str, out_dir: Path, metadata: dict[str, Any], timeout: int = 120) -> Path | None:
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = out_dir / f"{series_uid[:16]}.zip"
    url = f"{TCIA_BASE}/getImage"
    try:
        with requests.get(url, params={"SeriesInstanceUID": series_uid}, stream=True, timeout=timeout) as r:
            r.raise_for_status()
            with zip_path.open("wb") as f:
                for chunk in r.iter_content(chunk_size=1024 * 256):
                    if chunk:
                        f.write(chunk)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(out_dir / "volume")
        write_provenance_metadata(
            out_dir,
            specimen_id=metadata.get("id", f"tcia_{series_uid[:16]}"),
            source="tcia",
            source_url=f"{url}?SeriesInstanceUID={series_uid}",
            clade=metadata.get("clade", "Mammalia"),
            taxon=metadata.get("taxon", metadata.get("collection", "canine")),
            license_id="TCIA-Open",
            preservation_state="fresh_live",
            body_region=str(metadata.get("body_part", "unknown")).lower(),
            extra={"series_uid": series_uid, "collection": metadata.get("collection")},
        )
        return out_dir
    except Exception as exc:
        print(f"[warn] TCIA download failed for {series_uid}: {exc}")
        return None


def discover_zenodo_cts(
    queries: list[tuple[str, str, str, str]] | None = None,
    size: int = 5,
    timeout: int = 20,
) -> list[dict[str, Any]]:
    """Query Zenodo REST API for open-access Cet.Ct-Bank and veterinary/agricultural CT volumes."""
    results: list[dict[str, Any]] = []
    seen_ids: set[int] = set()
    for q_str, clade, taxon_hint, body_region in (queries or DEFAULT_ZENODO_QUERIES):
        try:
            resp = requests.get(
                ZENODO_API,
                params={"q": q_str, "size": size, "access_right": "open"},
                timeout=timeout,
            )
            resp.raise_for_status()
            hits = resp.json().get("hits", {}).get("hits", [])
            for hit in hits:
                rid = int(hit["id"])
                if rid in seen_ids:
                    continue
                files = hit.get("files", [])
                ct_files = [
                    f for f in files
                    if any(f.get("key", "").lower().endswith(ext) for ext in (".nii", ".nii.gz", ".zip", ".dcm", ".tif", ".tiff", ".ply", ".stl"))
                ]
                if not ct_files:
                    continue
                seen_ids.add(rid)
                meta = hit.get("metadata", {})
                lic = meta.get("license", {}).get("id", "unknown") if isinstance(meta.get("license"), dict) else "unknown"
                results.append(
                    {
                        "id": f"zenodo_{rid}",
                        "source": "zenodo",
                        "record_id": rid,
                        "title": meta.get("title", ""),
                        "doi": hit.get("doi", ""),
                        "license": lic,
                        "clade": clade,
                        "taxon": taxon_hint,
                        "body_region": body_region,
                        "preservation_state": "frozen_thawed" if "cet" in q_str.lower() else "fresh_live",
                        "source_url": hit.get("links", {}).get("html", f"https://zenodo.org/records/{rid}"),
                        "files": [{"key": f["key"], "size": f.get("size", 0), "url": f["links"]["self"]} for f in ct_files[:5]],
                    }
                )
        except Exception as exc:
            print(f"[warn] Zenodo query failed ({q_str}): {exc}")
    return results


def discover_figshare_cts(
    queries: list[tuple[str, str, str]] | None = None,
    page_size: int = 5,
    timeout: int = 20,
) -> list[dict[str, Any]]:
    """Query Figshare v2 search API for open veterinary/agricultural CT volumes and meshes."""
    results: list[dict[str, Any]] = []
    seen_ids: set[int] = set()
    for q_str, clade, body_region in (queries or DEFAULT_FIGSHARE_QUERIES):
        try:
            resp = requests.post(
                FIGSHARE_API,
                json={"search_for": q_str, "page_size": page_size},
                timeout=timeout,
            )
            resp.raise_for_status()
            for art in resp.json():
                aid = int(art["id"])
                if aid in seen_ids:
                    continue
                seen_ids.add(aid)
                results.append(
                    {
                        "id": f"figshare_{aid}",
                        "source": "figshare",
                        "article_id": aid,
                        "title": art.get("title", ""),
                        "doi": art.get("doi", ""),
                        "clade": clade,
                        "taxon": art.get("title", "").split(":")[0][:60],
                        "body_region": body_region,
                        "preservation_state": "fresh_live",
                        "source_url": art.get("url_public_html", f"https://figshare.com/articles/{aid}"),
                    }
                )
        except Exception as exc:
            print(f"[warn] Figshare query failed ({q_str}): {exc}")
    return results


def record_restricted_request(
    tracker_path: Path,
    *,
    media_id: str,
    taxon: str,
    clade: str,
    justification: str,
    status: str = "pending",
) -> list[dict[str, Any]]:
    """Track MorphoSource restricted bulk download requests with research justification (OST-033)."""
    entries: list[dict[str, Any]] = []
    if tracker_path.exists():
        try:
            entries = json.loads(tracker_path.read_text())
        except Exception:
            entries = []
    by_id = {str(e.get("media_id")): e for e in entries if "media_id" in e}
    by_id[str(media_id)] = {
        "media_id": str(media_id),
        "taxon": taxon,
        "clade": clade,
        "justification": justification,
        "status": status,
        "updated_at": _utc_now(),
    }
    updated = list(by_id.values())
    tracker_path.parent.mkdir(parents=True, exist_ok=True)
    tracker_path.write_text(json.dumps(updated, indent=2))
    return updated


def main() -> None:
    parser = argparse.ArgumentParser(description="OST-033: Discover & ingest large-animal CT/mesh datasets")
    parser.add_argument("--out-catalog", default="data/external_ct_catalog.json")
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument("--discover-only", action="store_true", help="Only query APIs and save provenance catalog")
    parser.add_argument("--download-tcia", type=int, default=0, help="Number of TCIA veterinary series to download")
    parser.add_argument("--tcia-collection", action="append", default=None)
    parser.add_argument("--log-restricted", default=None, help="MorphoSource media_id to log in restricted_requests.json")
    parser.add_argument("--restricted-taxon", default="unknown")
    parser.add_argument("--restricted-clade", default="Mammalia")
    parser.add_argument("--restricted-reason", default="Academic comparative anatomy soft-tissue modeling (osteowrap)")
    args = parser.parse_args()

    if args.log_restricted:
        rows = record_restricted_request(
            Path("data/restricted_requests.json"),
            media_id=args.log_restricted,
            taxon=args.restricted_taxon,
            clade=args.restricted_clade,
            justification=args.restricted_reason,
        )
        print(f"Logged restricted request {args.log_restricted} (total={len(rows)})")
        return

    tcia = discover_tcia_veterinary(collections=args.tcia_collection)
    zenodo = discover_zenodo_cts()
    figshare = discover_figshare_cts()

    catalog = {
        "generated_at": _utc_now(),
        "counts": {"tcia": len(tcia), "zenodo": len(zenodo), "figshare": len(figshare)},
        "tcia": tcia,
        "zenodo": zenodo,
        "figshare": figshare,
    }
    out_p = Path(args.out_catalog)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(catalog, indent=2))
    print(f"Saved external CT catalog to {out_p}: TCIA={len(tcia)}, Zenodo={len(zenodo)}, Figshare={len(figshare)}")

    if not args.discover_only and args.download_tcia > 0:
        for item in tcia[: args.download_tcia]:
            if _is_val_holdout_taxon(item.get("taxon", "")):
                print(f"[skip-holdout] {item['id']} matches validation holdout species")
                continue
            download_tcia_series(item["series_uid"], Path(args.raw_dir) / item["id"], item)


if __name__ == "__main__":
    main()

"""Dinosaur-observable ecological/functional trait metadata enrichment with provenance caching (Spec v1.9)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

BODY_REGIONS = ("unknown", "full_body", "head_neck", "thorax_pelvis", "forelimb", "hindlimb", "tail")
REGION_TO_ID: dict[str, int] = {r: i for i, r in enumerate(BODY_REGIONS)}

PRESERVATION_STATES = ("unknown", "fresh_live", "frozen_thawed", "fluid_preserved")
PRESERVATION_TO_ID: dict[str, int] = {p: i for i, p in enumerate(PRESERVATION_STATES)}

MATERIAL_CLASSES = ("air", "soft_tissue", "bone", "enamel_ivory")
MATERIAL_TO_ID: dict[str, int] = {m: i for i, m in enumerate(MATERIAL_CLASSES)}

TRAIT_VOCAB: dict[str, dict[str, int]] = {
    "habitat": {
        "unknown": 0, "terrestrial": 1, "aquatic": 2,
        "semi_aquatic": 3, "arboreal": 4, "aerial": 5,
    },
    "climate": {
        "unknown": 0, "tropical": 1, "temperate": 2, "arid": 3,
    },
    "diet": {
        "unknown": 0, "carnivore": 1, "herbivore": 2,
        "omnivore": 3, "insectivore": 4,
    },
    "posture": {
        "unknown": 0, "quadruped": 1, "biped": 2,
        "sprawling": 3, "limbless": 4,
    },
    "size_tier": {
        "unknown": 0, "tiny": 1, "small": 2,
        "medium": 3, "large": 4, "giant": 5,
    },
}

TRAIT_KEYS = ("habitat", "climate", "diet", "posture", "size_tier")

# Curated, dinosaur-observable trait priors by genus/clade (with provenance)
GENUS_TRAIT_PRIORS: dict[str, dict[str, str]] = {
    "alligator": {"habitat": "semi_aquatic", "climate": "temperate", "diet": "carnivore", "posture": "sprawling", "size_tier": "large"},
    "crocodylus": {"habitat": "semi_aquatic", "climate": "tropical", "diet": "carnivore", "posture": "sprawling", "size_tier": "large"},
    "caiman": {"habitat": "semi_aquatic", "climate": "tropical", "diet": "carnivore", "posture": "sprawling", "size_tier": "medium"},
    "struthio": {"habitat": "terrestrial", "climate": "arid", "diet": "omnivore", "posture": "biped", "size_tier": "large"},
    "gallus": {"habitat": "terrestrial", "climate": "tropical", "diet": "omnivore", "posture": "biped", "size_tier": "small"},
    "anas": {"habitat": "semi_aquatic", "climate": "temperate", "diet": "omnivore", "posture": "biped", "size_tier": "small"},
    "columba": {"habitat": "aerial", "climate": "temperate", "diet": "herbivore", "posture": "biped", "size_tier": "tiny"},
    "coturnix": {"habitat": "terrestrial", "climate": "temperate", "diet": "omnivore", "posture": "biped", "size_tier": "tiny"},
    "anolis": {"habitat": "arboreal", "climate": "tropical", "diet": "insectivore", "posture": "sprawling", "size_tier": "tiny"},
    "sceloporus": {"habitat": "terrestrial", "climate": "arid", "diet": "insectivore", "posture": "sprawling", "size_tier": "tiny"},
    "iguana": {"habitat": "arboreal", "climate": "tropical", "diet": "herbivore", "posture": "sprawling", "size_tier": "medium"},
    "varanus": {"habitat": "terrestrial", "climate": "tropical", "diet": "carnivore", "posture": "sprawling", "size_tier": "medium"},
    "gekko": {"habitat": "arboreal", "climate": "tropical", "diet": "insectivore", "posture": "sprawling", "size_tier": "tiny"},
    "ambystoma": {"habitat": "semi_aquatic", "climate": "temperate", "diet": "carnivore", "posture": "sprawling", "size_tier": "tiny"},
    "xenopus": {"habitat": "aquatic", "climate": "tropical", "diet": "carnivore", "posture": "sprawling", "size_tier": "tiny"},
    "rana": {"habitat": "semi_aquatic", "climate": "temperate", "diet": "insectivore", "posture": "sprawling", "size_tier": "tiny"},
    "plethodon": {"habitat": "terrestrial", "climate": "temperate", "diet": "insectivore", "posture": "sprawling", "size_tier": "tiny"},
    "triceratops": {"habitat": "terrestrial", "climate": "temperate", "diet": "herbivore", "posture": "quadruped", "size_tier": "giant"},
    "tyrannosaurus": {"habitat": "terrestrial", "climate": "temperate", "diet": "carnivore", "posture": "biped", "size_tier": "giant"},
}

CLADE_TRAIT_FALLBACKS: dict[str, dict[str, str]] = {
    "aves": {"habitat": "aerial", "climate": "temperate", "diet": "omnivore", "posture": "biped", "size_tier": "small"},
    "crocodylia": {"habitat": "semi_aquatic", "climate": "tropical", "diet": "carnivore", "posture": "sprawling", "size_tier": "large"},
    "squamata": {"habitat": "terrestrial", "climate": "tropical", "diet": "insectivore", "posture": "sprawling", "size_tier": "tiny"},
    "amphibia": {"habitat": "semi_aquatic", "climate": "temperate", "diet": "insectivore", "posture": "sprawling", "size_tier": "tiny"},
    "mammalia": {"habitat": "terrestrial", "climate": "temperate", "diet": "omnivore", "posture": "quadruped", "size_tier": "small"},
    "testudines": {"habitat": "semi_aquatic", "climate": "temperate", "diet": "omnivore", "posture": "quadruped", "size_tier": "small"},
}


def resolve_traits(taxon: str, clade: str = "unknown") -> dict[str, Any]:
    """Resolve dinosaur-observable traits with provenance metadata."""
    t_low = (taxon or "").lower()
    for genus, vals in GENUS_TRAIT_PRIORS.items():
        if genus in t_low:
            return {"traits": dict(vals), "provenance": f"genus_prior:{genus}"}
    c_low = (clade or "unknown").lower()
    if c_low in CLADE_TRAIT_FALLBACKS:
        return {"traits": dict(CLADE_TRAIT_FALLBACKS[c_low]), "provenance": f"clade_fallback:{c_low}"}
    return {
        "traits": {k: "unknown" for k in TRAIT_KEYS},
        "provenance": "unknown_fallback",
    }


def encode_traits(traits: dict[str, str] | None) -> list[int]:
    if not traits:
        return [0] * len(TRAIT_KEYS)
    return [TRAIT_VOCAB[k].get(traits.get(k, "unknown").lower(), 0) for k in TRAIT_KEYS]


def build_traits_cache(raw_dir: Path, cache_path: Path) -> dict[str, Any]:
    cache: dict[str, Any] = {}
    if cache_path.exists():
        try:
            cache = json.loads(cache_path.read_text())
        except Exception:
            cache = {}

    for spec_dir in sorted(raw_dir.iterdir()):
        if not spec_dir.is_dir() or spec_dir.name.startswith("_"):
            continue
        if spec_dir.name in cache:
            continue
        meta_p = spec_dir / "metadata.json"
        if not meta_p.exists():
            continue
        meta = json.loads(meta_p.read_text())
        cache[spec_dir.name] = resolve_traits(meta.get("taxon", ""), meta.get("clade", "unknown"))

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(cache, indent=2))
    return cache

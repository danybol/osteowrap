"""OST-080: Fixed is_exposed benchmark & signal separability audit on Danybol2/osteowrap-dataset-full."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy.spatial import cKDTree


def compute_pr_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=bool)
    y_score = np.asarray(y_score, dtype=np.float64)
    if y_true.sum() == 0:
        return 0.0
    order = np.argsort(-y_score, kind="mergesort")
    y = y_true[order].astype(np.float64)
    tp = np.cumsum(y)
    prec = tp / (np.arange(len(y)) + 1.0)
    rec = tp / float(y.sum())
    drec = np.diff(np.concatenate([[0.0], rec]))
    return float(np.sum(prec * drec))


def compute_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=bool)
    y_score = np.asarray(y_score, dtype=np.float64)
    n_pos = int(y_true.sum())
    n_neg = int(len(y_true) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(y_score, kind="mergesort")
    y = y_true[order]
    ranks = np.arange(1, len(y) + 1, dtype=np.float64)
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def compute_slice_metrics(y_true: np.ndarray, y_score: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=bool)
    y_score = np.asarray(y_score, dtype=np.float64)
    n = int(len(y_true))
    n_pos = int(y_true.sum())
    if n == 0 or n_pos == 0 or n_pos == n:
        return {
            "n": n,
            "pos_frac": round(float(y_true.mean()) if n else 0.0, 5),
            "pr_auc": 0.0,
            "roc_auc": 0.5,
            "best_f1": 0.0,
            "best_thr": 0.5,
            "best_prec": 0.0,
            "best_rec": 0.0,
            "f1_at_05": 0.0,
            "prec_at_05": 0.0,
            "rec_at_05": 0.0,
            "pos_mean": float(y_score[y_true].mean()) if n_pos else 0.0,
            "neg_mean": float(y_score[~y_true].mean()) if (n - n_pos) else 0.0,
            "separation": 0.0,
        }

    pr = compute_pr_auc(y_true, y_score)
    roc = compute_roc_auc(y_true, y_score)
    pos_m = float(y_score[y_true].mean())
    neg_m = float(y_score[~y_true].mean())

    best_f1, best_thr, best_p, best_r = 0.0, 0.5, 0.0, 0.0
    qs = np.unique(np.quantile(y_score, np.linspace(0.05, 0.995, 50)))
    for thr in np.unique(np.concatenate([qs, np.array([0.1, 0.25, 0.5, 0.75])])):
        pred = y_score >= thr
        tp = float(np.sum(pred & y_true))
        fp = float(np.sum(pred & (~y_true)))
        fn = float(np.sum((~pred) & y_true))
        p = tp / max(tp + fp, 1.0)
        r = tp / max(tp + fn, 1.0)
        f1 = 2.0 * p * r / max(p + r, 1e-8)
        if f1 > best_f1:
            best_f1, best_thr, best_p, best_r = f1, float(thr), p, r

    pred05 = y_score >= 0.5
    tp05 = float(np.sum(pred05 & y_true))
    fp05 = float(np.sum(pred05 & (~y_true)))
    fn05 = float(np.sum((~pred05) & y_true))
    p05 = tp05 / max(tp05 + fp05, 1.0)
    r05 = tp05 / max(tp05 + fn05, 1.0)
    f105 = 2.0 * p05 * r05 / max(p05 + r05, 1e-8)

    return {
        "n": n,
        "pos_frac": round(n_pos / n, 5),
        "pr_auc": round(pr, 4),
        "roc_auc": round(roc, 4),
        "best_f1": round(best_f1, 4),
        "best_thr": round(best_thr, 4),
        "best_prec": round(best_p, 4),
        "best_rec": round(best_r, 4),
        "f1_at_05": round(f105, 4),
        "prec_at_05": round(p05, 4),
        "rec_at_05": round(r05, 4),
        "pos_mean": round(pos_m, 4),
        "neg_mean": round(neg_m, 4),
        "separation": round(pos_m - neg_m, 4),
    }


def evaluate_predictor_on_val(
    val_dir: Path,
    predict_fn: Callable[[dict[str, np.ndarray], str], np.ndarray],
    name: str = "predictor",
) -> dict[str, Any]:
    """Run standardized 3-slice evaluation across all val/*.npz specimens."""
    val_files = sorted(val_dir.glob("*.npz"))
    if not val_files:
        raise FileNotFoundError(f"No .npz files found in {val_dir}")

    all_y, all_s, all_bd = [], [], []
    per_spec: dict[str, dict[str, float]] = {}

    for f in val_files:
        with np.load(f) as d:
            data = {k: d[k] for k in d.files}
        scores = np.asarray(predict_fn(data, f.stem), dtype=np.float64).reshape(-1)
        y = data["query_is_exposed"].astype(bool).reshape(-1)
        bd = cKDTree(data["bone_points"]).query(data["query_points"], k=1)[0]

        all_y.append(y)
        all_s.append(scores)
        all_bd.append(bd)

        m_spec = compute_slice_metrics(y, scores)
        per_spec[f.stem] = {
            "pos_frac": m_spec["pos_frac"],
            "pr_auc": m_spec["pr_auc"],
            "roc_auc": m_spec["roc_auc"],
            "best_f1": m_spec["best_f1"],
            "separation": m_spec["separation"],
        }

    y_cat = np.concatenate(all_y)
    s_cat = np.concatenate(all_s)
    bd_cat = np.concatenate(all_bd)

    near_mask = bd_cat <= 0.12
    surf_mask = bd_cat <= 0.025

    mean_spec_pr = round(float(np.mean([v["pr_auc"] for v in per_spec.values()])), 4)
    mean_spec_roc = round(float(np.mean([v["roc_auc"] for v in per_spec.values()])), 4)

    return {
        "name": name,
        "num_val_specimens": len(val_files),
        "all_queries": compute_slice_metrics(y_cat, s_cat),
        "near_bone_012": compute_slice_metrics(y_cat[near_mask], s_cat[near_mask]),
        "bone_surface_0025": compute_slice_metrics(y_cat[surf_mask], s_cat[surf_mask]),
        "per_specimen_mean_pr_auc": mean_spec_pr,
        "per_specimen_mean_roc_auc": mean_spec_roc,
        "per_specimen": per_spec,
    }


def run_signal_separability_audit(ds_dir: Path, out_dir: Path) -> dict[str, Any]:
    """Audit raw geometric signals and dataset label properties on val/."""
    val_dir = ds_dir / "val"
    out_dir.mkdir(parents=True, exist_ok=True)

    def _neg_bd(d: dict[str, np.ndarray], _: str) -> np.ndarray:
        bd = cKDTree(d["bone_points"]).query(d["query_points"], k=1)[0]
        return np.exp(-((bd / 0.025) ** 2))

    def _knn_dense(d: dict[str, np.ndarray], _: str) -> np.ndarray:
        b_pts = d["bone_points"]
        bt = cKDTree(b_pts)
        dists_b, _ = bt.query(b_pts, k=24)
        knn_r = dists_b[:, -1]
        bd, nn = bt.query(d["query_points"], k=1)
        # Higher when near dense bone
        r_norm = knn_r[nn] / max(float(np.median(knn_r)), 1e-4)
        return np.exp(-((bd / 0.025) ** 2)) * (1.0 / (1.0 + r_norm))

    def _protrusion_normal(d: dict[str, np.ndarray], _: str) -> np.ndarray:
        b_pts = d["bone_points"]
        b_nrm = d["bone_normals"]
        q_pts = d["query_points"]
        bt = cKDTree(b_pts)
        bd, nn = bt.query(q_pts, k=1)
        q_vec = q_pts - b_pts[nn]
        q_dir = q_vec / np.clip(np.linalg.norm(q_vec, axis=-1, keepdims=True), 1e-6, None)
        out_align = np.clip(np.sum(q_dir * b_nrm[nn], axis=-1), 0.0, 1.0)
        return np.exp(-((bd / 0.025) ** 2)) * (0.5 + 0.5 * out_align)

    results = [
        evaluate_predictor_on_val(val_dir, _neg_bd, name="signal_neg_bone_dist_rbf"),
        evaluate_predictor_on_val(val_dir, _knn_dense, name="signal_dense_bone_rbf"),
        evaluate_predictor_on_val(val_dir, _protrusion_normal, name="signal_outward_normal_rbf"),
    ]

    summary = {"benchmark": "OST-080_is_exposed_val19", "signals": results}
    (out_dir / "is_exposed_audit.json").write_text(json.dumps(summary, indent=2))

    md = [
        "# OST-080 Fixed `is_exposed` Benchmark & Signal Separability Audit",
        f"Dataset: `{ds_dir}` | Val specimens: `{results[0]['num_val_specimens']}`",
        "",
        "| Signal / Method | All PR-AUC | All ROC-AUC | All Best-F1 | Near(<=0.12) PR-AUC | Surf(<=0.025) PR-AUC | Surf ROC-AUC | Spec-Mean PR-AUC |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in results:
        a = r["all_queries"]
        n = r["near_bone_012"]
        s = r["bone_surface_0025"]
        md.append(
            f"| `{r['name']}` | {a['pr_auc']} | {a['roc_auc']} | {a['best_f1']} | "
            f"{n['pr_auc']} | {s['pr_auc']} | {s['roc_auc']} | {r['per_specimen_mean_pr_auc']} |"
        )
    (out_dir / "is_exposed_audit.md").write_text("\n".join(md) + "\n")
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="OST-080 is_exposed benchmark & audit")
    p.add_argument("--ds-dir", type=Path, default=Path("/tmp/osteowrap_ds"))
    p.add_argument("--out-dir", type=Path, default=Path("outputs/phase32_is_exposed"))
    args = p.parse_args()
    res = run_signal_separability_audit(args.ds_dir, args.out_dir)
    print(Path(args.out_dir / "is_exposed_audit.md").read_text())


if __name__ == "__main__":
    main()

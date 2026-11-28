"""
Builds the lightweight artifacts used by the web demo (demo/artifacts/).

It reuses the from-scratch implementations in src/ unchanged (KMeans, KNN, get_colors,
read_dataset, remove_overlap, the accuracy and retrieval functions) and:

  1. loads the dataset exactly like the original pipeline (read_dataset + remove_overlap),
  2. re-runs the deterministic KNN benchmark (raw features, 3 metrics, K = 2..10) and aborts if any
     accuracy differs from results/knn_test-imgs.json,
  3. re-runs the deterministic K-Means colour benchmark ('first' init) and aborts if it differs from
     results/kmeans_test-imgs.json (--kmeans-check full | quick | skip),
  4. labels the test set (the demo catalogue) with the retrieval pipeline of the repository
     (global K from find_bestK / WCD, per-image K-Means, KNN shape votes),
  5. writes compact matrices, WebP thumbnails and JSON metadata.

Usage (from the repository root):
    python demo/export_artifacts.py --data-root ../LABELING/images
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import platform
import shutil
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # my_labeling / utils_data import pyplot; no window is ever opened

import numpy as np
from PIL import Image

# The original helpers print emoji; keep them printable on Windows consoles (cp1252)
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
RESULTS_DIR = REPO_ROOT / "results"
sys.path.insert(0, str(SRC_DIR))

from KNN import KNN  # noqa: E402
from Kmeans import KMeans, get_colors  # noqa: E402
from my_labeling import (  # noqa: E402
    PROTOCOL,
    get_color_accuracy,
    get_shape_accuracy,
    remove_overlap,
    retrieval_by_color,
    retrieval_by_shape,
)
from utils_data import read_dataset, read_one_img  # noqa: E402
import utils  # noqa: E402

# Demo defaults (see benchmarks.json -> "defaults" for the rationale)
DEFAULT_KNN_METRIC = "manhattan"
DEFAULT_KNN_K = 7
DEFAULT_KM_INIT = "first"
WCD_THRESHOLD = 20
MAX_K = 10
KNN_K_VALUES = list(range(2, 11))
KNN_METRICS = ["euclidean", "manhattan", "cosine"]
N_SAMPLES = 8
THUMB_QUALITY = 82

COLOR_ORDER = [str(c) for c in utils.colors]
SAMPLE_NOUN = {"Dresses": "dress", "Flip Flops": "flip-flops", "Handbags": "handbag", "Heels": "heels", "Jeans": "jeans",
               "Sandals": "sandals", "Shirts": "shirt", "Shorts": "shorts", "Socks": "socks"}


def log(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def md5(img: np.ndarray) -> str:
    return hashlib.md5(np.ascontiguousarray(img).tobytes()).hexdigest()


def load_result(name: str) -> dict:
    with open(RESULTS_DIR / f"{name}.json", "r", encoding="utf-8") as f:
        payload = json.load(f)
    if payload.get("protocol") != PROTOCOL:
        raise SystemExit(f"results/{name}.json has protocol {payload.get('protocol')!r}, expected {PROTOCOL!r}")
    return payload["data"]


# ----------------------------------------------------------------------------------------------
# 1. Dataset
# ----------------------------------------------------------------------------------------------
def shuffled_ids(gt: dict) -> tuple[np.ndarray, np.ndarray]:
    """Reproduces the permutation applied by utils_data.read_dataset to recover the image ids."""
    train_ids = np.array(list(gt["train"].keys()))
    test_ids = np.array(list(gt["test"].keys()))
    np.random.seed(42)
    idx = np.arange(len(train_ids))
    np.random.shuffle(idx)
    train_ids = train_ids[idx]
    idx = np.arange(len(test_ids))
    np.random.shuffle(idx)
    return train_ids, test_ids[idx]


def load_dataset(data_root: Path) -> dict:
    gt_path = data_root / "gt.json"
    if not gt_path.exists():
        raise SystemExit(f"{gt_path} not found. Pass --data-root pointing to the folder with train/, test/ and gt.json")
    log(f"Loading dataset from {data_root}")
    root = str(data_root) + os.sep
    tr, tr_shape, tr_color, te, te_shape, te_color = read_dataset(root_folder=root, gt_json=str(gt_path))
    gt = json.loads(gt_path.read_text(encoding="utf-8"))
    tr_ids, te_ids = shuffled_ids(gt)

    # Verify the recovered ids against the pixels returned by read_dataset
    for ids, imgs, split in ((tr_ids, tr, "train"), (te_ids, te, "test")):
        for i, img_id in enumerate(ids):
            ref = read_one_img(os.path.join(root, split, img_id) + ".jpg", 60, 80, True)
            if not np.array_equal(ref, imgs[i]):
                raise SystemExit(f"Id recovery failed for {split}/{img_id}")

    # Same overlap removal as the original pipeline (protocol v2)
    tr_clean, tr_shape_clean, n_removed = remove_overlap(tr, tr_shape, te, "test_imgs")
    test_hashes = {md5(im) for im in te}
    keep = np.array([md5(im) not in test_hashes for im in tr])
    assert np.array_equal(tr[keep], tr_clean) and np.array_equal(tr_shape[keep], tr_shape_clean)
    # Some ids exist in both gt['train'] and gt['test'] (same picture); they are part of the removed overlap,
    # so after removal every id is unique and can name its thumbnail.
    shared = set(tr_ids[keep]) & set(te_ids)
    if shared:
        raise SystemExit(f"{len(shared)} ids are still shared between train and test after overlap removal")
    n_shared_ids = len(set(tr_ids) & set(te_ids))

    log(f"train {len(tr)} -> {len(tr_clean)} after removing {n_removed} test duplicates, test {len(te)}")
    return {
        "train_imgs": tr_clean,
        "train_shapes": np.asarray(tr_shape_clean).astype(str),
        "train_ids": tr_ids[keep],
        "train_colors": [list(map(str, c)) for c in np.asarray(tr_color, dtype=object)[keep]],
        "test_imgs": te,
        "test_shapes": np.asarray(te_shape).astype(str),
        "test_ids": te_ids,
        "test_colors": [list(map(str, c)) for c in te_color],
        "n_train_total": int(len(tr)),
        "n_overlap_removed": int(n_removed),
        "n_shared_ids": n_shared_ids,
    }


# ----------------------------------------------------------------------------------------------
# 2. KNN benchmark (deterministic) + integrity check
# ----------------------------------------------------------------------------------------------
def per_class_report(preds: np.ndarray, gts: np.ndarray, classes: list[str]) -> dict:
    rows, f1s = [], []
    for c in classes:
        tp = int(np.sum((preds == c) & (gts == c)))
        fp = int(np.sum((preds == c) & (gts != c)))
        fn = int(np.sum((preds != c) & (gts == c)))
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        f1s.append(f1)
        rows.append({"shape": c, "precision": p, "recall": r, "f1": f1, "support": int(np.sum(gts == c))})
    return {"macro_f1": float(np.mean(f1s)), "per_class": rows}


def knn_benchmark(data: dict) -> dict:
    saved = load_result("knn_test-imgs")
    saved_acc = {(r["metric"], r["k"]): r for r in saved["runs"] if r["features"] == "raw"}
    classes = sorted(set(data["train_shapes"]))
    gts = data["test_shapes"]
    runs, mismatches = [], []
    default_preds = None
    for metric in KNN_METRICS:
        for k in KNN_K_VALUES:
            knn = KNN(data["train_imgs"], data["train_shapes"])
            knn.distance = metric
            knn.feature_type = "raw"
            t0 = time.perf_counter()
            preds = knn.predict(data["test_imgs"], k=k)
            elapsed = time.perf_counter() - t0
            acc = get_shape_accuracy(preds, gts)
            ref = saved_acc[(metric, k)]["accuracy"]
            if abs(acc - ref) > 1e-9:
                mismatches.append(f"{metric} K={k}: {acc} != saved {ref}")
            report = per_class_report(np.asarray(preds), gts, classes)
            runs.append({
                "metric": metric, "k": k, "accuracy": acc, "macro_f1": report["macro_f1"],
                "saved_time_s": saved_acc[(metric, k)]["time"], "export_time_s": elapsed,
            })
            if metric == DEFAULT_KNN_METRIC and k == DEFAULT_KNN_K:
                default_preds = np.asarray(preds)
            log(f"KNN {metric:9s} K={k:2d}  acc={acc:.4f}%  macroF1={report['macro_f1']:.4f}")
    if mismatches:
        raise SystemExit("KNN integrity check FAILED:\n  " + "\n  ".join(mismatches))
    log("KNN integrity check passed: 27/27 runs match results/knn_test-imgs.json")

    confusion = [[int(np.sum((gts == a) & (default_preds == b))) for b in classes] for a in classes]
    return {
        "runs": runs,
        "classes": classes,
        "default_report": per_class_report(default_preds, gts, classes),
        "default_confusion": {"labels": classes, "matrix": confusion},
        "integrity": {"source": "results/knn_test-imgs.json", "runs_checked": len(runs), "status": "match"},
    }


# ----------------------------------------------------------------------------------------------
# 3. K-Means colour benchmark ('first' init is deterministic) + integrity check
# ----------------------------------------------------------------------------------------------
def kmeans_check(data: dict, mode: str) -> dict:
    saved = load_result("kmeans_test-imgs")
    if mode == "skip":
        return {"source": "results/kmeans_test-imgs.json", "status": "skipped", "k_checked": []}
    ks = saved["K_values"] if mode == "full" else saved["K_values"][:2]
    mismatches, per_image_ms = [], {}
    for K in ks:
        preds, t0 = [], time.perf_counter()
        for img in data["test_imgs"]:
            km = KMeans(img, K, options={"km_init": "first", "fitting": "wcd"})
            km.fit()
            preds.append(get_colors(km.centroids))
        per_image_ms[K] = (time.perf_counter() - t0) * 1000 / len(data["test_imgs"])
        acc = get_color_accuracy(preds, data["test_colors"])
        ref = saved["accuracy"]["first_WCD"][saved["K_values"].index(K)]
        status = "ok" if abs(acc - ref) <= 1e-9 else "MISMATCH"
        log(f"K-Means first K={K:2d}  colourF1={acc:.4f}% (saved {ref:.4f}%) {status}  {per_image_ms[K]:.1f} ms/img")
        if status != "ok":
            mismatches.append(f"K={K}: {acc} != saved {ref}")
    if mismatches:
        raise SystemExit("K-Means integrity check FAILED:\n  " + "\n  ".join(mismatches))
    return {"source": "results/kmeans_test-imgs.json", "status": "match", "init": "first", "k_checked": ks,
            "export_ms_per_image": {str(k): v for k, v in per_image_ms.items()}}


# ----------------------------------------------------------------------------------------------
# 4. Catalogue labelling (same pipeline as my_labeling._retrieval_examples)
# ----------------------------------------------------------------------------------------------
def rgb_hex(rgb) -> str:
    r, g, b = (int(v) for v in np.clip(np.rint(rgb), 0, 255))
    return f"#{r:02x}{g:02x}{b:02x}"


def label_catalog(data: dict) -> dict:
    imgs = data["test_imgs"]
    log("Global K for the catalogue: find_bestK(max_K=10, 'WCD', threshold=20) on all test pixels")
    X = np.vstack([img.reshape(-1, 3) for img in imgs]).astype(np.float32)
    t0 = time.perf_counter()
    km_global = KMeans(X, options={"km_init": "first"})
    km_global.find_bestK(max_K=MAX_K, method="WCD", threshold=WCD_THRESHOLD)
    global_k = int(km_global.K)
    log(f"Global K = {global_k} ({time.perf_counter() - t0:.1f}s)")
    del X, km_global

    color_preds, color_pcts, palettes, km_ms = [], [], [], []
    for img in imgs:
        t0 = time.perf_counter()
        km = KMeans(img, K=global_k, options={"km_init": "first", "fitting": "wcd"})
        km.fit()
        labels = get_colors(km.centroids)
        km_ms.append((time.perf_counter() - t0) * 1000)
        counts = np.bincount(km.labels, minlength=global_k)
        pcts = counts / counts.sum()
        color_preds.append([str(c) for c in labels])
        color_pcts.append(pcts.tolist())
        palettes.append([rgb_hex(c) for c in km.centroids])

    knn = KNN(data["train_imgs"], data["train_shapes"])
    knn.distance = DEFAULT_KNN_METRIC
    knn.feature_type = "raw"
    shape_preds = [str(s) for s in knn.predict(imgs, k=DEFAULT_KNN_K)]
    shape_votes = [list(knn.neighbors[i]).count(shape_preds[i]) / len(knn.neighbors[i]) for i in range(len(imgs))]

    # Single-query latency of the from-scratch KNN (what the API does per request)
    q_ms = []
    for i in range(0, len(imgs), 17):
        t0 = time.perf_counter()
        knn.predict(imgs[i:i + 1], k=DEFAULT_KNN_K)
        q_ms.append((time.perf_counter() - t0) * 1000)

    color_f1 = get_color_accuracy(color_preds, data["test_colors"])
    shape_acc = get_shape_accuracy(shape_preds, data["test_shapes"])
    log(f"Catalogue: colour F1 {color_f1:.4f}% (K={global_k}), shape accuracy {shape_acc:.4f}%")
    return {
        "global_k": global_k, "color_preds": color_preds, "color_pcts": color_pcts, "palettes": palettes,
        "shape_preds": shape_preds, "shape_votes": shape_votes, "color_f1": color_f1, "shape_accuracy": shape_acc,
        "kmeans_ms_per_image": float(np.mean(km_ms)), "knn_ms_per_query": float(np.mean(q_ms)),
    }


def retrieval_metrics(data: dict, cat: dict) -> dict:
    ids = list(data["test_ids"])
    gt_colors = {i: set(c) for i, c in zip(ids, data["test_colors"])}
    gt_shape = dict(zip(ids, data["test_shapes"]))

    def summarise(retrieved: list[str], relevant: set[str]) -> dict:
        hits = [r in relevant for r in retrieved]
        return {
            "retrieved": len(retrieved), "relevant": len(relevant),
            "precision": float(np.mean(hits)) if hits else None,
            "recall": (sum(hits) / len(relevant)) if relevant else None,
            "precision_at_10": float(np.mean(hits[:10])) if len(hits) >= 10 else None,
            "precision_at_20": float(np.mean(hits[:20])) if len(hits) >= 20 else None,
        }

    by_color = []
    for c in COLOR_ORDER:
        res = retrieval_by_color(ids, cat["color_preds"], [c], cat["color_pcts"], return_scores=True)
        rel = {i for i in ids if c in gt_colors[i]}
        by_color.append({"query": c, **summarise([r for r, _ in res], rel)})
    by_shape = []
    for s in sorted(set(data["test_shapes"])):
        res = retrieval_by_shape(ids, cat["shape_preds"], s, cat["shape_votes"], return_scores=True)
        rel = {i for i in ids if gt_shape[i] == s}
        by_shape.append({"query": s, **summarise([r for r, _ in res], rel)})

    def macro(rows, key):
        vals = [r[key] for r in rows if r[key] is not None]
        return float(np.mean(vals)) if vals else None

    return {
        "catalog": "test_imgs", "n_images": len(ids),
        "by_color": by_color, "by_shape": by_shape,
        "macro": {
            "color_precision": macro(by_color, "precision"), "color_recall": macro(by_color, "recall"),
            "color_precision_at_10": macro(by_color, "precision_at_10"),
            "shape_precision": macro(by_shape, "precision"), "shape_recall": macro(by_shape, "recall"),
            "shape_precision_at_10": macro(by_shape, "precision_at_10"),
        },
        "note": "Computed by demo/export_artifacts.py with retrieval_by_color / retrieval_by_shape from "
                "src/my_labeling.py. A result is relevant when its ground-truth labels contain the query.",
    }


# ----------------------------------------------------------------------------------------------
# 5. Samples, thumbnails, files
# ----------------------------------------------------------------------------------------------
def pick_samples(data: dict, cat: dict) -> list[dict]:
    """Deterministic, varied picks: one per shape, correct shape, best colour F1, new dominant colour."""
    ids, shapes, gtc = data["test_ids"], data["test_shapes"], data["test_colors"]

    def f1(pred, gt):
        pred, gt = set(pred), set(gt)
        tp = len(pred & gt)
        return 0.0 if tp == 0 else 2 * tp / (len(pred) + len(gt))

    used_colors, picks = set(), []
    for shape in sorted(set(shapes)):
        cands = []
        for i in np.where(shapes == shape)[0]:
            if cat["shape_preds"][i] != shape:
                continue
            main = [c for c in gtc[i] if c not in ("White",)] or gtc[i]
            novelty = 0 if main[0] in used_colors else 1
            cands.append((novelty, f1(cat["color_preds"][i], gtc[i]), cat["shape_votes"][i], -int(ids[i]), i))
        if not cands:
            continue
        _, _, _, _, i = max(cands)
        main = [c for c in gtc[i] if c != "White"] or gtc[i]
        used_colors.add(main[0])
        picks.append({"id": str(ids[i]), "name": f"{main[0]} {SAMPLE_NOUN.get(shape, shape.lower())}",
                      "shape": shape, "colors": gtc[i]})
    # keep N_SAMPLES, preferring colour variety
    return picks[:N_SAMPLES]


def to_webp(img: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="WEBP", quality=THUMB_QUALITY, method=6)
    return buf.getvalue()


def dir_size(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", type=Path, default=Path(os.environ.get("DATA_ROOT", REPO_ROOT / "images")),
                    help="folder with train/, test/ and gt.json (default: ./images or $DATA_ROOT)")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "demo" / "artifacts")
    ap.add_argument("--kmeans-check", choices=["full", "quick", "skip"], default="full",
                    help="re-run the K-Means colour benchmark ('first' init) against results/ (full ~6-10 min)")
    args = ap.parse_args()
    t_start = time.perf_counter()

    data = load_dataset(args.data_root.resolve())
    knn_bench = knn_benchmark(data)
    km_integrity = kmeans_check(data, args.kmeans_check)
    cat = label_catalog(data)
    retrieval = retrieval_metrics(data, cat)
    samples = pick_samples(data, cat)

    out = args.out
    thumbs = out / "thumbs"
    if thumbs.exists():
        shutil.rmtree(thumbs)
    thumbs.mkdir(parents=True)
    for img_id, img in zip(list(data["train_ids"]) + list(data["test_ids"]),
                           list(data["train_imgs"]) + list(data["test_imgs"])):
        (thumbs / f"{img_id}.webp").write_bytes(to_webp(img))

    np.savez_compressed(out / "knn_index.npz", images=data["train_imgs"].astype(np.uint8),
                        labels=data["train_shapes"], ids=data["train_ids"].astype(str))
    np.savez_compressed(out / "catalog.npz", images=data["test_imgs"].astype(np.uint8),
                        ids=data["test_ids"].astype(str))

    items = []
    for i, img_id in enumerate(data["test_ids"]):
        order = np.argsort(cat["color_pcts"][i])[::-1]
        items.append({
            "id": str(img_id),
            "thumbnail": f"/images/{img_id}",
            "gt_shape": str(data["test_shapes"][i]),
            "gt_colors": data["test_colors"][i],
            "pred_shape": cat["shape_preds"][i],
            "shape_vote": cat["shape_votes"][i],
            "pred_colors": cat["color_preds"][i],
            "color_percentages": cat["color_pcts"][i],
            "palette": [{"hex": cat["palettes"][i][j], "label": cat["color_preds"][i][j],
                         "percentage": cat["color_pcts"][i][j]} for j in order],
        })
    catalog_index = {
        "split": "test_imgs",
        "n_items": len(items),
        "kmeans": {"k": cat["global_k"], "init": "first", "k_selection": f"find_bestK(max_K={MAX_K}, method='WCD', threshold={WCD_THRESHOLD}) on all catalogue pixels"},
        "knn": {"metric": DEFAULT_KNN_METRIC, "k": DEFAULT_KNN_K, "features": "raw", "train_size": int(len(data["train_ids"]))},
        "items": items,
    }

    km_saved = {name: load_result(f"kmeans_{name}") for name in ("test-imgs", "imgs-cropped", "imgs")}
    bestk_saved = {name: load_result(f"find-bestk_{name}") for name in ("imgs", "imgs-cropped")}
    crossval = load_result("knn_crossval_imgs")
    summary = json.loads((RESULTS_DIR / "summary.json").read_text(encoding="utf-8"))

    default_run = next(r for r in knn_bench["runs"] if r["metric"] == DEFAULT_KNN_METRIC and r["k"] == DEFAULT_KNN_K)
    benchmarks = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "protocol": PROTOCOL,
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "machine": platform.machine()},
        "dataset": {
            "name": "Fashion Product Images (Small), course subset",
            "image_size": {"width": 60, "height": 80},
            "train_total": data["n_train_total"],
            "train_used": int(len(data["train_ids"])),
            "train_overlap_removed": data["n_overlap_removed"],
            "ids_in_both_gt_splits": data["n_shared_ids"],
            "test": int(len(data["test_ids"])),
            "shapes": knn_bench["classes"],
            "colors": COLOR_ORDER,
        },
        "defaults": {
            "knn_metric": DEFAULT_KNN_METRIC, "knn_k": DEFAULT_KNN_K, "km_init": DEFAULT_KM_INIT,
            "kmeans_k": "auto", "wcd_threshold": WCD_THRESHOLD,
            "knn_accuracy": default_run["accuracy"], "knn_macro_f1": default_run["macro_f1"],
            "note": "KNN default = best saved raw-feature run on test_imgs (selected on the test set, so slightly "
                    "optimistic). With K=2 and ties broken by order, KNN behaves like 1-NN.",
        },
        "knn": {
            "split": "test_imgs", "features": "raw", "train_size": int(len(data["train_ids"])),
            "runs": knn_bench["runs"],
            "default_report": knn_bench["default_report"],
            "default_confusion": knn_bench["default_confusion"],
            "crossval_full_vs_cropped": {
                "n_images": crossval["n_images"], "n_folds": crossval["n_folds"],
                "summary_raw": [s for s in crossval["summary"] if s["features"] == "raw"],
            },
        },
        "kmeans": {
            "metric": "mean per-image F1 between predicted and ground-truth colour sets (get_color_accuracy)",
            "datasets": {
                name: {"K_values": d["K_values"], "f1": d["accuracy"], "iterations": d["iterations"],
                       "global_time_s": d["time"], "averages_by_init": d["averages_by_init"]}
                for name, d in km_saved.items()
            },
            "find_bestK": {name: {h: {"best_K": v["best_K"], "f1": v["accuracy"], "time_s": v["time"]}
                                  for h, v in d.items()} for name, d in bestk_saved.items()},
        },
        "catalog": {
            "split": "test_imgs", "global_k": cat["global_k"],
            "color_f1": cat["color_f1"], "shape_accuracy": cat["shape_accuracy"],
        },
        "retrieval": retrieval,
        "timing_ms": {
            "kmeans_fit_per_image": cat["kmeans_ms_per_image"],
            "knn_single_query": cat["knn_ms_per_query"],
            "note": "Measured by the export script on the machine that generated the artifacts.",
        },
        "integrity": {"knn": knn_bench["integrity"], "kmeans": km_integrity,
                      "results_generated": summary.get("finished_at")},
    }

    (out / "catalog_index.json").write_text(json.dumps(catalog_index, separators=(",", ":")), encoding="utf-8")
    (out / "samples.json").write_text(json.dumps({"samples": samples}, indent=2), encoding="utf-8")
    (out / "benchmarks.json").write_text(json.dumps(benchmarks, indent=2), encoding="utf-8")

    total = dir_size(out)
    log(f"Samples: {[s['name'] for s in samples]}")
    log(f"Artifacts in {out}: {total / 2**20:.2f} MB total "
        f"(thumbs {dir_size(thumbs) / 2**20:.2f} MB, {len(list(thumbs.iterdir()))} files)")
    log(f"Done in {(time.perf_counter() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()

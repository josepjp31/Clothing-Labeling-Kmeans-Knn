"""Inference engine: wraps the from-scratch K-Means and KNN of src/ for the API."""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .algorithms import COLOR_NAMES, KMeans, NeighbourKNN, get_colors, utils
from .imaging import png_base64
from .retrieval import retrieval_by_color, retrieval_by_shape, retrieval_combined

log = logging.getLogger("engine")

MAX_K = 10                 # find_bestK(max_K=10) as in the repository
WCD_THRESHOLD = 20         # find_bestK(method='WCD', threshold=20) as in the repository
SEEDED_INITS = {"random", "kmeans++"}  # the only stochastic initialisations; seeded for reproducible demos
RANDOM_SEED = 0
KM_INITS = ("first", "random", "custom", "kmeans++", "pca")
KNN_METRICS = ("euclidean", "manhattan", "cosine")
GRAY_CHUNK = 256

# Display swatches for the 11 colour names of src/utils.py (UI only, not used by the model)
COLOR_SWATCHES = {
    "Red": "#d32f2f", "Orange": "#f57c00", "Brown": "#795548", "Yellow": "#fbc02d", "Green": "#388e3c",
    "Blue": "#1976d2", "Purple": "#7b1fa2", "Pink": "#ec407a", "Black": "#212121", "Grey": "#9e9e9e",
    "White": "#ffffff",
}


def resolve_artifacts_dir() -> Path:
    candidates = []
    if os.environ.get("ARTIFACTS_DIR"):
        candidates.append(Path(os.environ["ARTIFACTS_DIR"]))
    candidates.append(Path(__file__).resolve().parents[2] / "artifacts")
    for path in candidates:
        if (path / "knn_index.npz").is_file():
            return path
    raise RuntimeError(f"Artifacts not found in: {', '.join(map(str, candidates))}. Run demo/export_artifacts.py")


def rgb_hex(rgb) -> str:
    r, g, b = (int(v) for v in np.clip(np.rint(rgb), 0, 255))
    return f"#{r:02x}{g:02x}{b:02x}"


def thumbnail_url(image_id: str) -> str:
    return f"/images/{image_id}"


def _options(init: str) -> dict:
    # A new dict per model: KMeans._init_options mutates the dict it receives
    return {"km_init": init, "fitting": "wcd"}


@dataclass
class InferenceEngine:
    artifacts_dir: Path
    knn: NeighbourKNN
    train_ids: np.ndarray
    catalog_images: np.ndarray
    catalog_rows: dict[str, int]
    catalog: dict
    samples: list[dict]
    benchmarks: dict
    startup_ms: float = 0.0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    # ------------------------------------------------------------------------------------------ loading
    @classmethod
    def load(cls, artifacts_dir: Path | None = None, warm_up: bool = True) -> "InferenceEngine":
        t0 = time.perf_counter()
        root = artifacts_dir or resolve_artifacts_dir()
        with np.load(root / "knn_index.npz") as idx:
            rgb = idx["images"]
            labels = idx["labels"].astype(str)
            train_ids = idx["ids"].astype(str)
        # Same conversion KNN._init_train applies (utils.rgb2gray), done in chunks: converting the whole
        # uint8 index at once creates a ~240 MB float64 temporary. A 3-D array is taken as grayscale by KNN.
        gray = np.empty(rgb.shape[:3], dtype=np.float64)
        for start in range(0, len(rgb), GRAY_CHUNK):
            gray[start:start + GRAY_CHUNK] = utils.rgb2gray(rgb[start:start + GRAY_CHUNK])
        del rgb
        knn = NeighbourKNN(gray, labels)
        del gray
        knn.feature_type = "raw"
        with np.load(root / "catalog.npz") as cat:
            catalog_images = cat["images"]
            catalog_ids = cat["ids"].astype(str)
        catalog = json.loads((root / "catalog_index.json").read_text(encoding="utf-8"))
        if [it["id"] for it in catalog["items"]] != list(catalog_ids):
            raise RuntimeError("catalog.npz and catalog_index.json are out of sync")
        engine = cls(
            artifacts_dir=root,
            knn=knn,
            train_ids=train_ids,
            catalog_images=catalog_images,
            catalog_rows={cid: i for i, cid in enumerate(catalog_ids)},
            catalog=catalog,
            samples=json.loads((root / "samples.json").read_text(encoding="utf-8"))["samples"],
            benchmarks=json.loads((root / "benchmarks.json").read_text(encoding="utf-8")),
        )
        if warm_up:
            engine.analyze(engine.catalog_image(engine.samples[0]["id"]), kmeans_k="auto", km_init="first",
                           knn_k=engine.defaults["knn_k"], knn_metric=engine.defaults["knn_metric"])
        engine.startup_ms = round((time.perf_counter() - t0) * 1000, 1)
        log.info("Engine ready in %.0f ms: %d training images, %d catalogue items",
                 engine.startup_ms, len(train_ids), len(catalog_ids))
        return engine

    # ------------------------------------------------------------------------------------------ accessors
    @property
    def defaults(self) -> dict:
        return self.benchmarks["defaults"]

    @property
    def shapes(self) -> list[str]:
        return list(self.benchmarks["dataset"]["shapes"])

    @property
    def index_size(self) -> int:
        return int(self.knn.train_data.shape[0])

    @property
    def catalog_size(self) -> int:
        return len(self.catalog_rows)

    def has_image(self, image_id: str) -> bool:
        return (self.artifacts_dir / "thumbs" / f"{image_id}.webp").is_file()

    def thumbnail_path(self, image_id: str) -> Path:
        return self.artifacts_dir / "thumbs" / f"{image_id}.webp"

    def catalog_image(self, image_id: str) -> np.ndarray:
        return self.catalog_images[self.catalog_rows[image_id]]

    def catalog_item(self, image_id: str) -> dict:
        return self.catalog["items"][self.catalog_rows[image_id]]

    # ------------------------------------------------------------------------------------------ analysis
    def analyze(self, img: np.ndarray, *, kmeans_k: int | str, km_init: str, knn_k: int, knn_metric: str) -> dict:
        if img.shape != (80, 60, 3) or img.dtype != np.uint8:
            raise ValueError("Expected a uint8 (80, 60, 3) image")
        with self._lock:  # numpy RNG state and the shared KNN instance are not thread-safe
            km = self._kmeans(img, kmeans_k, km_init)
            knn = self._knn(img, knn_k, knn_metric)
        return {"original_image_b64": png_base64(img), "segmented_image_b64": km.pop("_segmented"),
                "kmeans": km, "knn": knn}

    def _seed(self, init: str) -> None:
        if init in SEEDED_INITS:
            np.random.seed(RANDOM_SEED)

    def _kmeans(self, img: np.ndarray, kmeans_k: int | str, init: str) -> dict:
        n_unique = int(np.unique(img.reshape(-1, 3), axis=0).shape[0])
        k_cap = min(MAX_K, n_unique)
        auto = kmeans_k == "auto"
        curve = None
        notes: list[str] = []

        model = None
        t0 = time.perf_counter()
        if auto:
            if k_cap < 2:
                k = 1
                notes.append("The image has a single colour, so K = 1.")
            else:
                k, curve, models = self._wcd_search(img, init, k_cap)
                model = models[k]
                if k_cap < MAX_K:
                    notes.append(f"K search limited to {k_cap}: the image only has {n_unique} distinct colours.")
        else:
            k = int(kmeans_k)
            if k > n_unique:
                notes.append(f"K reduced from {k} to {n_unique}: the image only has {n_unique} distinct colours.")
                k = n_unique

        if model is None:
            self._seed(init)
            model = KMeans(img, k, options=_options(init))
            model.fit()
        fit_ms = (time.perf_counter() - t0) * 1000
        labels = [str(c) for c in get_colors(model.centroids)]
        counts = np.bincount(model.labels, minlength=k)
        pcts = counts / counts.sum()

        clusters = [
            {"rgb": [int(v) for v in np.clip(np.rint(model.centroids[j]), 0, 255)], "hex": rgb_hex(model.centroids[j]),
             "percentage": float(pcts[j]), "pixels": int(counts[j]), "color_label": labels[j]}
            for j in range(k)
        ]
        clusters.sort(key=lambda c: c["percentage"], reverse=True)

        by_label: dict[str, float] = {}
        for lab, p in zip(labels, pcts):
            by_label[lab] = by_label.get(lab, 0.0) + float(p)
        predicted = [{"color": c, "percentage": p} for c, p in sorted(by_label.items(), key=lambda kv: -kv[1])]

        segmented = np.clip(model.centroids[model.labels], 0, 255).astype(np.uint8).reshape(img.shape)
        return {
            "k_used": k,
            "k_mode": "auto" if auto else "manual",
            "init": init,
            "seed": RANDOM_SEED if init in SEEDED_INITS else None,
            "iterations": int(model.num_iter),
            "wcd": float(model.withinClassDistance()),
            "fit_ms": round(fit_ms, 2),
            "clusters": clusters,
            "cluster_labels": labels,                       # per-cluster, model order (used by retrieval)
            "cluster_percentages": [float(p) for p in pcts],
            "predicted_colors": predicted,
            "wcd_by_k": curve,
            "wcd_threshold": WCD_THRESHOLD if auto else None,
            "distinct_colors": n_unique,
            "notes": notes,
            "_segmented": png_base64(segmented),
        }

    def _wcd_search(self, img: np.ndarray, init: str, max_k: int) -> tuple[int, list[dict], dict[int, KMeans]]:
        """
        Same stopping rule as ``KMeans.find_bestK(max_K, method='WCD', threshold=20)``: fit K = 2, 3, ... and
        stop at the first K whose WCD drop is below the threshold, selecting K - 1 (K = 2 if it never
        stops). It keeps the fitted models so the curve and the selected model cost no extra fits.
        tests/test_api.py checks the selected K against the original ``find_bestK`` for the deterministic
        initialisations. Stochastic ones are re-seeded for every K, so they are reproducible but their
        random draws differ from a single ``find_bestK`` call.
        """
        curve: list[dict] = []
        models: dict[int, KMeans] = {}
        best_k = 2
        for K in range(2, max_k + 1):
            self._seed(init)
            m = KMeans(img, K, options=_options(init))
            m.fit()
            models[K] = m
            wcd = float(m.withinClassDistance())
            drop = 100 * (curve[-1]["wcd"] - wcd) / curve[-1]["wcd"] if curve else None
            curve.append({"k": K, "wcd": wcd, "drop_pct": drop})
            if drop is not None and drop < WCD_THRESHOLD:
                best_k = K - 1
                break
        return best_k, curve, models

    def _knn(self, img: np.ndarray, k: int, metric: str) -> dict:
        k = min(k, self.index_size)
        self.knn.distance = metric
        t0 = time.perf_counter()
        predicted = str(self.knn.predict(img[np.newaxis], k)[0])
        predict_ms = (time.perf_counter() - t0) * 1000
        idx = self.knn.neighbor_indices[0]
        dist = self.knn.neighbor_distances[0]
        labels = [str(x) for x in self.knn.neighbors[0]]

        counts = Counter(labels)
        first_seen = {lab: labels.index(lab) for lab in counts}
        votes = [{"shape": s, "count": c, "share": c / k}
                 for s, c in sorted(counts.items(), key=lambda kv: (-kv[1], first_seen[kv[0]]))]
        neighbors = [
            {"rank": r + 1, "image_id": str(self.train_ids[i]), "label": labels[r], "distance": float(d),
             "thumbnail_url": thumbnail_url(str(self.train_ids[i]))}
            for r, (i, d) in enumerate(zip(idx, dist))
        ]
        return {"k_used": k, "metric": metric, "features": "raw", "predicted_shape": predicted,
                "confidence": counts[predicted] / k, "votes": votes, "neighbors": neighbors,
                "predict_ms": round(predict_ms, 2), "index_size": self.index_size}

    # ------------------------------------------------------------------------------------------ search
    def search(self, *, colors: list[str], shape: str | None, limit: int) -> dict:
        items = self.catalog["items"]
        ids = [it["id"] for it in items]
        color_preds = [it["pred_colors"] for it in items]
        color_pcts = [it["color_percentages"] for it in items]
        shape_preds = [it["pred_shape"] for it in items]
        shape_votes = [it["shape_vote"] for it in items]

        if colors and shape:
            mode = "combined"
            ranked = retrieval_combined(ids, shape_preds, color_preds, shape, colors, shape_votes, color_pcts, True)
        elif colors:
            mode = "color"
            ranked = retrieval_by_color(ids, color_preds, colors, color_pcts, True)
        elif shape:
            mode = "shape"
            ranked = retrieval_by_shape(ids, shape_preds, shape, shape_votes, True)
        else:
            mode = "browse"
            ranked = [(i, None) for i in ids]

        query_colors = set(colors)

        def correct(item: dict) -> dict[str, bool | None]:
            shape_ok = (item["gt_shape"] == shape) if shape else None
            color_ok = bool(query_colors & set(item["gt_colors"])) if colors else None
            return {"shape_correct": shape_ok, "color_correct": color_ok}

        def relevant(item: dict) -> bool:
            flags = correct(item)
            return all(v for v in flags.values() if v is not None)

        matched = [self.catalog_item(i) for i, _ in ranked]
        precision = (sum(relevant(it) for it in matched) / len(matched)) if (matched and mode != "browse") else None
        results = []
        for (image_id, score), item in zip(ranked[:limit], matched[:limit]):
            results.append({
                "id": image_id,
                "thumbnail_url": item["thumbnail"],
                "score": None if score is None else float(score),
                "pred_shape": item["pred_shape"],
                "shape_vote": item["shape_vote"],
                "pred_colors": self._dominant(item),
                "palette": item["palette"],
                "gt_shape": item["gt_shape"],
                "gt_colors": item["gt_colors"],
                **correct(item),
            })
        return {"mode": mode, "query": {"colors": colors, "shape": shape}, "total_matches": len(ranked),
                "precision": precision, "results": results}

    @staticmethod
    def _dominant(item: dict) -> list[str]:
        share: dict[str, float] = {}
        for lab, p in zip(item["pred_colors"], item["color_percentages"]):
            share[lab] = share.get(lab, 0.0) + p
        return [c for c, _ in sorted(share.items(), key=lambda kv: -kv[1])]

    # ------------------------------------------------------------------------------------------ metadata
    def metadata(self) -> dict[str, Any]:
        samples = []
        for s in self.samples:
            item = self.catalog_item(s["id"])
            samples.append({**s, "thumbnail_url": thumbnail_url(s["id"]),
                            "gt_shape": item["gt_shape"], "gt_colors": item["gt_colors"]})
        return {
            "engine": "NumPy from-scratch",
            "samples": samples,
            "colors": [{"name": c, "swatch": COLOR_SWATCHES[c]} for c in COLOR_NAMES],
            "shapes": self.shapes,
            "parameters": {
                "kmeans_k": {"min": 2, "max": MAX_K, "default": "auto", "auto_method": "WCD",
                             "wcd_threshold": WCD_THRESHOLD},
                "km_init": {"options": list(KM_INITS), "default": self.defaults["km_init"]},
                "knn_k": {"min": 1, "max": 15, "default": self.defaults["knn_k"]},
                "knn_metric": {"options": list(KNN_METRICS), "default": self.defaults["knn_metric"]},
                "upload": {"max_bytes": 8 * 1024 * 1024, "formats": ["image/jpeg", "image/png", "image/webp"],
                           "model_input": {"width": 60, "height": 80}},
            },
            "catalog": {"split": self.catalog["split"], "size": self.catalog_size, "kmeans": self.catalog["kmeans"],
                        "knn": self.catalog["knn"]},
            "benchmarks": self.benchmarks,
        }

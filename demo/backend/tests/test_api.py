"""API tests: run from demo/backend with ``pytest``."""
from __future__ import annotations

import base64
import importlib
import io
import sys

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import main as main_module
from app.algorithms import ALGORITHMS_DIR, KNN, NeighbourKNN
from app.engine import InferenceEngine
from app.imaging import MAX_UPLOAD_BYTES, to_model_input
from app.main import app
from app.retrieval import retrieval_by_color, retrieval_by_shape, retrieval_combined

ORIGIN = "http://localhost:5173"


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:  # the context manager runs the lifespan (artifact loading + warm-up)
        yield c


@pytest.fixture(scope="module")
def engine(client) -> InferenceEngine:
    return client.app.state.engine


@pytest.fixture(scope="module")
def metadata(client):
    response = client.get("/metadata")
    assert response.status_code == 200
    return response.json()


def png_bytes(img: Image.Image, fmt: str = "PNG") -> bytes:
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def decode_b64(b64: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(b64)))


def analyze(client, expected: int = 200, files=None, **fields):
    data = {k: str(v) for k, v in fields.items()}
    response = client.post("/analyze", data=data, files=files)
    assert response.status_code == expected, response.text
    return response.json()


# ----------------------------------------------------------------------------------------- / and /health
def test_root(client):
    body = client.get("/").json()
    assert body["engine"] == "NumPy from-scratch"
    assert body["health"] == "/health"


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["startup_ms"] > 0
    assert body["catalog_size"] == 851
    assert body["index_size"] == 2105
    assert body["engine"] == "NumPy from-scratch"


def test_algorithms_come_from_repository_src():
    assert (ALGORITHMS_DIR / "Kmeans.py").is_file() and (ALGORITHMS_DIR / "KNN.py").is_file()
    assert issubclass(NeighbourKNN, KNN)


# ----------------------------------------------------------------------------------------- /metadata
def test_metadata_structure(metadata):
    assert metadata["engine"] == "NumPy from-scratch"
    assert 6 <= len(metadata["samples"]) <= 8
    assert len({s["shape"] for s in metadata["samples"]}) == len(metadata["samples"]), "samples should vary in shape"
    assert [c["name"] for c in metadata["colors"]] == [
        "Red", "Orange", "Brown", "Yellow", "Green", "Blue", "Purple", "Pink", "Black", "Grey", "White"]
    assert len(metadata["shapes"]) == 9
    p = metadata["parameters"]
    assert p["kmeans_k"]["default"] == "auto" and (p["kmeans_k"]["min"], p["kmeans_k"]["max"]) == (2, 10)
    assert p["knn_metric"]["default"] == "manhattan" and p["knn_k"]["default"] == 7
    assert metadata["catalog"]["size"] == 851


def test_metadata_benchmarks_match_repository_results(metadata):
    """benchmarks.json values for the saved runs must equal results/*.json (no rounding)."""
    import json
    from pathlib import Path

    results = Path(__file__).resolve().parents[3] / "results"
    if not results.is_dir():
        pytest.skip("results/ not available")
    saved = json.loads((results / "knn_test-imgs.json").read_text(encoding="utf-8"))["data"]["runs"]
    saved = {(r["metric"], r["k"]): r["accuracy"] for r in saved if r["features"] == "raw"}
    runs = metadata["benchmarks"]["knn"]["runs"]
    assert len(runs) == 27
    for r in runs:
        assert r["accuracy"] == saved[(r["metric"], r["k"])]
    km = json.loads((results / "kmeans_test-imgs.json").read_text(encoding="utf-8"))["data"]
    assert metadata["benchmarks"]["kmeans"]["datasets"]["test-imgs"]["f1"] == km["accuracy"]
    assert metadata["benchmarks"]["integrity"]["knn"]["status"] == "match"


# ----------------------------------------------------------------------------------------- /images
def test_images_served_with_cache_headers(client, metadata):
    sample_id = metadata["samples"][0]["id"]
    response = client.get(f"/images/{sample_id}")
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/webp"
    assert "max-age" in response.headers["cache-control"]
    assert Image.open(io.BytesIO(response.content)).size == (60, 80)


@pytest.mark.parametrize("image_id", ["999999", "abc", "..%2Fbenchmarks.json", "1234567"])
def test_images_unknown_or_invalid(client, image_id):
    assert client.get(f"/images/{image_id}").status_code == 404


# ----------------------------------------------------------------------------------------- /analyze
def test_analyze_sample_structure(client, metadata):
    sample = metadata["samples"][0]
    body = analyze(client, sample_id=sample["id"])
    assert body["input"]["source"] == "sample"
    assert body["ground_truth"]["shape"] == sample["gt_shape"]
    assert decode_b64(body["original_image_b64"]).size == (60, 80)
    assert decode_b64(body["segmented_image_b64"]).size == (60, 80)

    km = body["kmeans"]
    assert km["k_mode"] == "auto" and 1 <= km["k_used"] <= 10
    assert len(km["clusters"]) == km["k_used"]
    assert sum(c["percentage"] for c in km["clusters"]) == pytest.approx(1.0)
    assert [c["percentage"] for c in km["clusters"]] == sorted((c["percentage"] for c in km["clusters"]), reverse=True)
    assert all(c["hex"].startswith("#") and len(c["hex"]) == 7 for c in km["clusters"])
    assert km["wcd_by_k"] and km["wcd_by_k"][0]["k"] == 2
    assert {p["color"] for p in km["predicted_colors"]} == set(km["cluster_labels"])

    knn = body["knn"]
    assert knn["k_used"] == 7 and knn["metric"] == "manhattan"
    assert len(knn["neighbors"]) == 7
    assert sum(v["count"] for v in knn["votes"]) == 7
    assert knn["predicted_shape"] == knn["votes"][0]["shape"]
    distances = [n["distance"] for n in knn["neighbors"]]
    assert distances == sorted(distances)
    assert all(n["thumbnail_url"] == f"/images/{n['image_id']}" for n in knn["neighbors"])
    assert body["latency_ms"] > 0


def test_analyze_json_body_equals_multipart(client, metadata):
    sid = metadata["samples"][1]["id"]
    a = client.post("/analyze", json={"sample_id": sid, "kmeans_k": 4, "knn_k": 3}).json()
    b = analyze(client, sample_id=sid, kmeans_k=4, knn_k=3)
    assert a["kmeans"]["clusters"] == b["kmeans"]["clusters"]
    assert a["knn"]["neighbors"] == b["knn"]["neighbors"]


def test_analyze_reproduces_catalogue_labels(client, engine, metadata):
    """Same K / init / KNN config as the export -> the API returns exactly the exported labels."""
    k = engine.catalog["kmeans"]["k"]
    for sample in metadata["samples"]:
        item = engine.catalog_item(sample["id"])
        body = analyze(client, sample_id=sample["id"], kmeans_k=k, km_init="first", knn_k=7, knn_metric="manhattan")
        assert body["kmeans"]["cluster_labels"] == item["pred_colors"]
        assert body["kmeans"]["cluster_percentages"] == pytest.approx(item["color_percentages"], abs=1e-12)
        assert body["knn"]["predicted_shape"] == item["pred_shape"]
        assert body["knn"]["confidence"] == pytest.approx(item["shape_vote"])


@pytest.mark.parametrize("metric", ["euclidean", "manhattan", "cosine"])
def test_neighbour_knn_matches_original_knn(engine, metric):
    rows = list(range(0, engine.catalog_size, 40))
    batch = engine.catalog_images[rows]
    original = KNN(engine.knn.train_data_raw, engine.knn.labels)
    original.distance = metric
    engine.knn.distance = metric
    for k in (1, 2, 7):
        assert list(original.predict(batch, k)) == list(engine.knn.predict(batch, k))
        assert (original.neighbors == engine.knn.neighbors).all()


def test_chunked_grayscale_index_equals_original_conversion(engine):
    """The engine converts the index to grayscale in chunks; it must equal KNN's own whole-array conversion."""
    with np.load(engine.artifacts_dir / "knn_index.npz") as idx:
        rgb = idx["images"]
    reference = KNN(rgb, np.zeros(len(rgb)))
    assert reference.train_data.dtype == engine.knn.train_data.dtype == np.float64
    assert np.array_equal(reference.train_data, engine.knn.train_data)


@pytest.mark.parametrize("init", ["first", "custom", "pca"])
def test_auto_k_matches_original_find_bestK(engine, metadata, init):
    from app.algorithms import KMeans

    for sample in metadata["samples"]:
        img = engine.catalog_image(sample["id"])
        expected = KMeans(img, options={"km_init": init, "fitting": "wcd"}).find_bestK(max_K=10, method="WCD", threshold=20)
        k, curve, models = engine._wcd_search(img, init, 10)
        assert k == expected, sample["id"]
        assert curve[0]["k"] == 2 and curve[0]["drop_pct"] is None
        assert models[k].K == k


@pytest.mark.parametrize("init", ["first", "random", "custom", "kmeans++", "pca"])
def test_analyze_all_inits_are_reproducible(client, metadata, init):
    sid = metadata["samples"][2]["id"]
    a = analyze(client, sample_id=sid, kmeans_k=5, km_init=init)
    b = analyze(client, sample_id=sid, kmeans_k=5, km_init=init)
    assert a["kmeans"]["clusters"] == b["kmeans"]["clusters"]
    assert a["kmeans"]["init"] == init
    assert (a["kmeans"]["seed"] is not None) == (init in {"random", "kmeans++"})


def test_analyze_upload_keeps_aspect_ratio(client):
    img = Image.new("RGB", (600, 200), (255, 255, 255))
    img.paste(Image.new("RGB", (500, 150), (30, 60, 200)), (50, 25))
    body = analyze(client, files={"file": ("wide.png", png_bytes(img), "image/png")}, kmeans_k=3)
    assert body["input"] == {"source": "upload", "sample_id": None, "filename": "wide.png",
                             "original_size": [600, 200], "model_input_size": [60, 80]}
    assert body["ground_truth"] is None
    assert "Blue" in {p["color"] for p in body["kmeans"]["predicted_colors"]}
    assert body["knn"]["predicted_shape"]


def test_analyze_upload_jpeg_and_transparent_png(client):
    jpeg = png_bytes(Image.new("RGB", (120, 160), (200, 30, 30)), fmt="JPEG")
    assert analyze(client, files={"file": ("a.jpg", jpeg, "image/jpeg")})["input"]["source"] == "upload"
    rgba = Image.new("RGBA", (80, 80), (0, 0, 0, 0))
    rgba.paste(Image.new("RGBA", (40, 40), (20, 160, 60, 255)), (20, 20))
    body = analyze(client, files={"file": ("t.png", png_bytes(rgba), "image/png")}, kmeans_k=2)
    assert {"White", "Green"} <= {p["color"] for p in body["kmeans"]["predicted_colors"]}


def test_analyze_large_photos(client):
    jpeg = png_bytes(Image.new("RGB", (4000, 3000), (30, 90, 40)), fmt="JPEG")  # decoded in draft mode
    body = analyze(client, files={"file": ("phone.jpg", jpeg, "image/jpeg")}, kmeans_k=2)
    assert body["input"]["original_size"] == [4000, 3000]
    huge_png = png_bytes(Image.new("RGB", (4100, 4000), (255, 255, 255)))  # 16.4 MP > PNG limit
    assert client.post("/analyze", files={"file": ("huge.png", huge_png, "image/png")}).status_code == 413


def test_analyze_single_colour_image(client):
    flat = png_bytes(Image.new("RGB", (60, 80), (255, 255, 255)))
    auto = analyze(client, files={"file": ("w.png", flat, "image/png")})
    assert auto["kmeans"]["k_used"] == 1 and auto["kmeans"]["notes"]
    manual = analyze(client, files={"file": ("w.png", flat, "image/png")}, kmeans_k=6)
    assert manual["kmeans"]["k_used"] == 1 and manual["kmeans"]["notes"]


def test_to_model_input_pads_with_white():
    tall = Image.new("RGB", (100, 400), (0, 0, 0))
    arr = to_model_input(tall)
    assert arr.shape == (80, 60, 3) and arr.dtype == np.uint8
    assert (arr[:, :20] == 255).all() and (arr[:, -20:] == 255).all()  # 20 px content centred, white padding
    assert (arr[:, 21:39] == 0).all()


@pytest.mark.parametrize("fields", [
    {"kmeans_k": 11}, {"kmeans_k": 1}, {"kmeans_k": "abc"}, {"knn_k": 0}, {"knn_k": 16},
    {"knn_metric": "chebyshev"}, {"km_init": "kmeans"}, {"unexpected": "x"},
])
def test_analyze_validation_422(client, metadata, fields):
    response = client.post("/analyze", data={"sample_id": metadata["samples"][0]["id"], **fields})
    assert response.status_code == 422, response.text


def test_analyze_requires_exactly_one_input(client, metadata):
    assert client.post("/analyze", data={"kmeans_k": "3"}).status_code == 422
    files = {"file": ("x.png", png_bytes(Image.new("RGB", (10, 10))), "image/png")}
    both = client.post("/analyze", data={"sample_id": metadata["samples"][0]["id"]}, files=files)
    assert both.status_code == 422


def test_analyze_bad_inputs(client):
    assert client.post("/analyze", data={"sample_id": "999999"}).status_code == 404
    assert client.post("/analyze", data={"sample_id": "../x"}).status_code == 422
    not_image = client.post("/analyze", files={"file": ("a.txt", b"hello world", "text/plain")})
    assert not_image.status_code == 415
    gif = png_bytes(Image.new("RGB", (10, 10)), fmt="GIF")
    assert client.post("/analyze", files={"file": ("a.gif", gif, "image/gif")}).status_code == 415
    big = client.post("/analyze", files={"file": ("big.png", b"\0" * (MAX_UPLOAD_BYTES + 10), "image/png")})
    assert big.status_code == 413
    assert client.post("/analyze", content=b"x", headers={"content-type": "text/plain"}).status_code == 415


# ----------------------------------------------------------------------------------------- /search
def search(client, expected=200, **body):
    response = client.post("/search", json=body)
    assert response.status_code == expected, response.text
    return response.json()


def test_search_by_color(client):
    body = search(client, colors=["Blue"], limit=10)
    assert body["mode"] == "color" and body["total_matches"] > 10 and len(body["results"]) == 10
    scores = [r["score"] for r in body["results"]]
    assert scores == sorted(scores, reverse=True)
    assert all("Blue" in r["pred_colors"] for r in body["results"])
    assert 0 <= body["precision"] <= 1
    assert all(isinstance(r["color_correct"], bool) and r["shape_correct"] is None for r in body["results"])


def test_search_by_shape_and_combined(client):
    shape = search(client, shape="Jeans")
    assert shape["mode"] == "shape" and all(r["pred_shape"] == "Jeans" for r in shape["results"])
    both = search(client, shape="Jeans", colors=["Blue"], limit=100)
    assert both["mode"] == "combined" and both["total_matches"] <= shape["total_matches"]
    assert all(r["pred_shape"] == "Jeans" and "Blue" in r["pred_colors"] for r in both["results"])


def test_search_browse(client):
    body = search(client, limit=5)
    assert body["mode"] == "browse" and body["total_matches"] == 851 and body["precision"] is None


@pytest.mark.parametrize("body", [{"colors": ["Teal"]}, {"shape": "Hats"}, {"limit": 0}, {"limit": 101},
                                  {"colors": "Blue"}, {"extra": 1}])
def test_search_validation_422(client, body):
    assert client.post("/search", json=body).status_code == 422


def test_ported_retrieval_matches_original(engine):
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    sys.path.insert(0, str(ALGORITHMS_DIR))
    try:
        original = importlib.import_module("my_labeling")
    except ModuleNotFoundError:
        pytest.skip("src/my_labeling.py not available (Docker image)")
    items = engine.catalog["items"]
    ids = [it["id"] for it in items]
    cp = [it["pred_colors"] for it in items]
    pct = [it["color_percentages"] for it in items]
    sp = [it["pred_shape"] for it in items]
    sv = [it["shape_vote"] for it in items]
    for color in (["Blue"], ["Black", "White"], ["Pink"]):
        assert retrieval_by_color(ids, cp, color, pct, True) == original.retrieval_by_color(ids, cp, color, pct, True)
    for shape in ("Jeans", "Heels"):
        assert retrieval_by_shape(ids, sp, shape, sv, True) == original.retrieval_by_shape(ids, sp, shape, sv, True)
        assert (retrieval_combined(ids, sp, cp, shape, ["Blue"], sv, pct, True)
                == original.retrieval_combined(ids, sp, cp, shape, ["Blue"], sv, pct, True))


# ----------------------------------------------------------------------------------------- CORS
def test_cors_allows_configured_origin(client):
    response = client.options("/analyze", headers={"Origin": ORIGIN, "Access-Control-Request-Method": "POST"})
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == ORIGIN
    assert client.get("/health", headers={"Origin": ORIGIN}).headers["access-control-allow-origin"] == ORIGIN


def test_cors_rejects_unknown_origin(client):
    response = client.get("/health", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in response.headers


def test_allowed_origins_env(monkeypatch):
    monkeypatch.setenv("ALLOWED_ORIGINS", " https://a.vercel.app/ , http://localhost:5173 ,")
    assert main_module.allowed_origins() == ["https://a.vercel.app", "http://localhost:5173"]

# Clothing Labeling API

FastAPI service for the interactive demo. Colours come from K-Means and shapes from KNN, using the
from-scratch NumPy implementations in `src/Kmeans.py` and `src/KNN.py`. The API imports them unchanged;
in the Docker image they are copied byte-for-byte.

| Endpoint | Description |
|----------|-------------|
| `GET /health` | Status, `startup_ms`, catalogue and KNN-index sizes, engine |
| `GET /metadata` | Example garments, colours, shapes, parameter ranges and `benchmarks.json` |
| `GET /images/{id}` | 60 × 80 WebP thumbnail (cached for a week) |
| `POST /analyze` | `multipart/form-data` with `sample_id` **or** `file`, plus `kmeans_k` (`auto` or 2–10), `km_init`, `knn_k` (1–15), `knn_metric`. Returns the original and K-Means-quantised images (base64 PNG), clusters, colour labels, WCD curve (auto mode), KNN votes and neighbours. A JSON body is also accepted for catalogue samples. |
| `POST /search` | `{"colors": [...], "shape": "...", "limit": 24}`: label-based retrieval over the 851 test images, with ground truth for every result |

Interactive docs: `/docs`.

## Run

```bash
pip install -r requirements-dev.txt
pytest
uvicorn app.main:app --reload --port 7860
```

Configuration (environment variables):

| Variable | Default | Purpose |
|----------|---------|---------|
| `PORT` | `7860` | Port in the Docker image (Render sets it automatically) |
| `ALLOWED_ORIGINS` | `http://localhost:5173,http://localhost:4173` | Comma-separated CORS origins |
| `ALLOWED_ORIGIN_REGEX` | – | Optional regex, e.g. `https://.*\.vercel\.app` for preview deployments |
| `ARTIFACTS_DIR` | `demo/artifacts` | Folder with the exported artifacts |
| `ALGORITHMS_DIR` | `<repo>/src` | Folder with `Kmeans.py`, `KNN.py` and `utils.py` |

## Notes

* `NeighbourKNN` subclasses the original `KNN`. It repeats the `raw`-feature branch of `get_k_neighbours`
  so it can also keep the neighbours' indices and distances. Predictions are identical to the original
  class, and the tests check this for all three metrics.
* `random` and `kmeans++` initialisations are seeded, so the same input gives the same result.
  Requests are serialised with a lock because the NumPy random state is global.
* Uploads are checked: up to 8 MB, JPEG / PNG / WebP only, with a decompression-bomb guard. They are then
  EXIF-rotated, flattened onto white, resized to fit 60 × 80 keeping the aspect ratio, and padded with
  white, which matches the dataset background.

# Deploying the Clothing Labeling demo

The demo has two independent services:

| Part | Folder | Stack | Hosting (free tier) |
|------|--------|-------|---------------------|
| Inference API | `demo/backend/` + `demo/artifacts/` + `src/` (Kmeans.py, KNN.py, utils.py) | FastAPI · NumPy · SciPy · Pillow · Docker | Render (free web service) |
| Web interface | `demo/frontend/` | Vite · React · TypeScript · Tailwind · Recharts | Vercel |

Run commands from the **repository root** unless stated otherwise. Where Windows (PowerShell) and
Linux/macOS commands differ, both are shown.

---

## 0. Prerequisites

* Python **3.11**
* Node.js **20+** and npm
* Docker (optional, only to test the container locally)
* Accounts on [Render](https://render.com) and [Vercel](https://vercel.com), both of which can sign in
  with GitHub, and the repository on GitHub
* To regenerate the artifacts, the dataset folder with `train/`, `test/` and `gt.json`. It is not part of
  the repository.

---

## 1. Python environment and artifacts

The artifacts in `demo/artifacts/` are committed (about 16 MB), so you only need this step to regenerate
them.

```powershell
# Windows
py -3.11 -m venv demo/.venv
demo/.venv/Scripts/python -m pip install -r demo/requirements-export.txt -r demo/backend/requirements-dev.txt
demo/.venv/Scripts/python demo/export_artifacts.py --data-root path/to/images
```

```bash
# Linux / macOS
python3.11 -m venv demo/.venv
demo/.venv/bin/python -m pip install -r demo/requirements-export.txt -r demo/backend/requirements-dev.txt
demo/.venv/bin/python demo/export_artifacts.py --data-root path/to/images
```

`--data-root` defaults to `./images` (or `$DATA_ROOT`). A full run takes about 11 minutes and does the
following:

1. Loads the dataset with `utils_data.read_dataset`, recovers each image id, and removes the 223 training
   images duplicated in the test set (`remove_overlap`, protocol v2). That leaves 2,105 training images.
2. Re-runs the 27 KNN runs (raw features; Euclidean, Manhattan, Cosine; K = 2–10) and **aborts unless
   every accuracy equals `results/knn_test-imgs.json`**.
3. Re-runs K-Means colour labelling with the deterministic `first` initialisation for K = 2–10 and
   **aborts unless every F1 equals `results/kmeans_test-imgs.json`**. Use `--kmeans-check quick` (K = 2, 3)
   or `--kmeans-check skip` to shorten it.
4. Labels the 851 test images (the search catalogue), following the retrieval pipeline of
   `my_labeling.py`:
   * the global K comes from `find_bestK(10, 'WCD', 20)`; the result is K = 4;
   * K-Means runs on every image;
   * KNN (Manhattan, K = 7) gives each image a shape.
5. Writes these files:

   | File | Contents |
   |------|----------|
   | `knn_index.npz` | Training images (uint8) with labels and ids |
   | `catalog.npz` | Test images (uint8) with ids |
   | `thumbs/*.webp` | 2,956 thumbnails at native 60 × 80 px, about 2 MB |
   | `catalog_index.json` | Predicted and ground-truth labels and palettes per catalogue item |
   | `samples.json` | 8 example garments, one per shape |
   | `benchmarks.json` | Every metric shown in the UI |

> `numpy`, `scipy` and `Pillow` are pinned to the same versions in `demo/requirements-export.txt` and
> `demo/backend/requirements.txt`. Keep them in sync.

---

## 2. Run locally

### 2.1 Backend (port 7860)

```powershell
cd demo/backend
../.venv/Scripts/python -m pytest                       # 53 tests
../.venv/Scripts/python -m uvicorn app.main:app --reload --port 7860
```

On Linux/macOS, replace `../.venv/Scripts/python` with `../.venv/bin/python`.

To check that it works, open <http://localhost:7860/health> and the interactive docs at
<http://localhost:7860/docs>. When run from a checkout, the API imports `src/Kmeans.py` and `src/KNN.py`
directly.

By default CORS allows `http://localhost:5173` (`npm run dev`) and `http://localhost:4173`
(`npm run preview`). To change the list:

```powershell
$env:ALLOWED_ORIGINS = "http://localhost:5173,http://localhost:3000"   # PowerShell
```
```bash
export ALLOWED_ORIGINS="http://localhost:5173,http://localhost:3000"   # bash
```

### 2.2 Backend in Docker (optional)

The build context is the **repository root**, so the image can copy the three original modules from
`src/`:

```bash
docker build -f demo/backend/Dockerfile -t clothing-labeling-api .
docker run --rm -p 7860:7860 -e ALLOWED_ORIGINS=http://localhost:5173 clothing-labeling-api
```

`demo/backend/Dockerfile.dockerignore` limits what BuildKit sends to the builder.

### 2.3 Frontend (port 5173)

```bash
cd demo/frontend
npm install
cp .env.example .env.local        # PowerShell: Copy-Item .env.example .env.local
npm run dev                       # http://localhost:5173
npm run build                     # type-check + production build into dist/
```

If `VITE_API_URL` is not set, it defaults to `http://localhost:7860`.

---

## 3. Deploy the API to Render (free Docker web service)

Render builds `demo/backend/Dockerfile` straight from GitHub and redeploys on every push, with no tokens
or deploy workflow. The workflow `.github/workflows/backend-ci.yml` runs the tests and builds and
smoke-tests the image. Render can wait for it to pass before deploying.

1. Sign in at <https://dashboard.render.com> with GitHub, then choose **New → Web Service** and select
   the `Clothing-Labeling-Kmeans-Knn` repository. Grant Render access to it if asked.
2. Fill in the form:

   | Setting | Value |
   |---------|-------|
   | Name | `clothing-labeling-api` (becomes part of the URL) |
   | Language | **Docker** |
   | Branch | `main` |
   | Region | The one closest to your users (e.g. Frankfurt) |
   | Root Directory | *(leave empty)* |
   | Instance Type | **Free** |

3. Under **Advanced**:

   | Setting | Value |
   |---------|-------|
   | Dockerfile Path | `demo/backend/Dockerfile` |
   | Docker Build Context Directory | `.` (repository root) |
   | Health Check Path | `/health` |
   | Environment variable | `ALLOWED_ORIGINS` = `http://localhost:5173` for now; you add the Vercel URL in step 5 |
   | Auto-Deploy | **After CI Checks Pass** (or *On Commit*) |
   | Build Filters → Included Paths | `demo/backend/**`, `demo/artifacts/**`, `src/Kmeans.py`, `src/KNN.py`, `src/utils.py` |

   Render injects `PORT` automatically. The container listens on it, or on 7860 when run locally.

4. Click **Deploy Web Service**. The first build takes about 3–5 minutes. When the log shows
   `Engine ready`, the API is live at:

   ```
   https://clothing-labeling-api.onrender.com/health
   ```

   Render adds a random suffix if the name is taken, so copy the exact URL from the top of the service
   page.

### Free-tier behaviour

* **Sleep:** the service spins down after 15 minutes without traffic. The next request wakes it up in
  about 30–60 s. Meanwhile the frontend shows a *"Waking up the inference engine…"* banner and waits up
  to 90 s.
* **Resources:** 512 MB of RAM and a fraction of a CPU. Measured locally with one worker, the API uses:
  * about 175 MB at rest, of which the KNN index is 77 MB (2,105 × 4,800 float64, as `KNN` builds it);
  * about 235 MB at the startup peak.

  It converts the index to grayscale in chunks, and decodes JPEG uploads at reduced scale, so large
  photos do not spike memory.
* **Latency:** an analysis takes about 0.25–0.45 s locally, including the automatic K search. Expect
  several times that on the shared free CPU.
* **Hours:** 750 free instance-hours per month, shared by all free services on the account.

---

## 4. Deploy the frontend to Vercel

1. Go to <https://vercel.com/new> and **Import** the GitHub repository.
2. Configure the project:

   | Setting | Value |
   |---------|-------|
   | Root Directory | `demo/frontend` |
   | Framework Preset | Vite (auto-detected; `vercel.json` also sets it) |
   | Build Command | `npm run build` |
   | Output Directory | `dist` |
   | Environment variable | `VITE_API_URL` = `https://clothing-labeling-api.onrender.com` (your Render URL, no trailing slash) |

   Create `VITE_API_URL` as a normal environment variable, **not as a Secret** / *Sensitive* variable.
   The value ends up in the public JavaScript bundle anyway. Sensitive variables cannot be read at build
   time, and a Secret reference fails with `references Secret ... which does not exist`.

3. Click **Deploy**. Every push to `main` redeploys automatically.
4. Copy the production URL (e.g. `https://clothing-labeling.vercel.app`).

`VITE_*` variables are baked in **at build time**. After changing `VITE_API_URL`, redeploy
(*Deployments → ⋯ → Redeploy*).

Optionally, to skip rebuilding the frontend when only the backend changes, set
*Settings → Git → Ignored Build Step* to:

```bash
git diff --quiet HEAD^ HEAD -- .
```

Vercel runs this from the Root Directory, so the build is skipped unless `demo/frontend` changed.

---

## 5. Connect both services (CORS)

In Render, open the service → **Environment** and edit `ALLOWED_ORIGINS`:

```
https://clothing-labeling.vercel.app,http://localhost:5173
```

Each origin must match exactly: scheme and host, with no path and no trailing slash. Save, and Render
redeploys with the new value.

Every Vercel deployment also gets its own URL, such as
`https://clothing-labeling-git-feature-x-user.vercel.app` or `https://clothing-labeling-abc123.vercel.app`.
To accept these preview deployments without listing each one, add a regular expression:

| Variable | Example value |
|----------|---------------|
| `ALLOWED_ORIGIN_REGEX` | `https://clothing-labeling(-[a-z0-9-]+)?\.vercel\.app` |

The regex must match the whole origin. Keep it tied to your project name: `https://.*\.vercel\.app`
would let any Vercel site call the API.

---

## 6. Post-deployment checklist

```bash
API=https://clothing-labeling-api.onrender.com
curl -s $API/health
curl -s $API/metadata | head -c 300
curl -s -X POST -F sample_id=33505 -F kmeans_k=auto $API/analyze | head -c 300
curl -s -X POST $API/search -H "Content-Type: application/json" -d '{"colors":["Blue"],"shape":"Jeans","limit":5}' | head -c 300
```

* The Vercel site loads and the header shows *NumPy from-scratch · 2,105-image KNN index*.
* The first example garment is analysed automatically, with no click.
* `#search` opens the Catalog Search tab directly.
* If the browser console shows `blocked by CORS policy`, the Vercel origin is missing from
  `ALLOWED_ORIGINS`, or it does not match `ALLOWED_ORIGIN_REGEX`.

## Troubleshooting

| Symptom | Cause / fix |
|---------|-------------|
| Render build fails on `COPY src/Kmeans.py ...` or `COPY demo/...` | The build context must be the repository root: set Docker Build Context Directory to `.` and Dockerfile Path to `demo/backend/Dockerfile`. |
| `RuntimeError: Could not find Kmeans.py, KNN.py, utils.py` | `ALGORITHMS_DIR` points to the wrong folder, or the three files were not copied into the image. |
| `RuntimeError: Artifacts not found` | `demo/artifacts/*` was not committed, or `ARTIFACTS_DIR` points to the wrong folder. |
| `export_artifacts.py` aborts with *integrity check FAILED* | The dataset or the code differs from the run that produced `results/*.json`. Check `--data-root` and that `src/` is unchanged. |
| `UnicodeEncodeError` when exporting on Windows | Run the script as shown. It forces UTF-8 output because the original helpers print emoji. |
| Upload rejected with 413 / 415 | The limits are 8 MB; JPEG, PNG or WebP only; and at most 16 MP for PNG / WebP. |
| Frontend stuck on the "Waking up" banner | Check the Render service page: a failed deploy or a suspended service never answers. |
| Vercel shows 404 / "Failed to fetch" | Check that `VITE_API_URL` is exactly the Render URL, then redeploy so the new value is built in. |
| Render deploy never starts with *After CI Checks Pass* | The *Backend CI* workflow failed or did not run for that commit; check the *Actions* tab. |

"""FastAPI application: clothing colour (K-Means) and shape (KNN) labelling with from-scratch NumPy models."""
from __future__ import annotations

import logging
import os
import re
import time
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import ValidationError
from starlette.datastructures import UploadFile

from .engine import InferenceEngine
from .imaging import MAX_UPLOAD_BYTES, ImageError, decode_upload, to_model_input
from .schemas import (
    AnalyzeParams,
    AnalyzeResponse,
    HealthResponse,
    MetadataResponse,
    SearchRequest,
    SearchResponse,
)

logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"),
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s")

DEFAULT_ORIGINS = "http://localhost:5173,http://localhost:4173"
IMAGE_ID = re.compile(r"^\d{1,6}$")
THUMB_CACHE = "public, max-age=604800, immutable"


def allowed_origins() -> list[str]:
    raw = os.environ.get("ALLOWED_ORIGINS", DEFAULT_ORIGINS)
    return [o.strip().rstrip("/") for o in raw.split(",") if o.strip()]


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.engine = InferenceEngine.load()
    yield
    app.state.engine = None


app = FastAPI(
    title="Clothing Labeling API",
    description="Colour labelling with K-Means and shape classification with KNN, both implemented from "
                "scratch in NumPy, plus label-based image retrieval over a catalogue of 851 test images.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins(),
    # Optional, e.g. "https://.*\.vercel\.app" to accept Vercel preview deployments.
    allow_origin_regex=os.environ.get("ALLOWED_ORIGIN_REGEX") or None,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
    max_age=3600,
)


@app.exception_handler(ImageError)
async def image_error_handler(_: Request, exc: ImageError) -> JSONResponse:
    return JSONResponse(status_code=exc.status_code, content={"detail": str(exc)})


def get_engine(request: Request) -> InferenceEngine:
    engine = getattr(request.app.state, "engine", None)
    if engine is None:
        raise HTTPException(status_code=503, detail="Models are not loaded yet")
    return engine


def validation_error(exc: ValidationError, prefix: str = "body") -> RequestValidationError:
    errors = exc.errors(include_url=False, include_context=False)
    for e in errors:
        e["loc"] = (prefix, *e["loc"])
    return RequestValidationError(errors)


@app.get("/", include_in_schema=False)
def root() -> dict:
    return {"service": "clothing-labeling-api", "engine": "NumPy from-scratch", "docs": "/docs", "health": "/health"}


@app.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    engine = getattr(request.app.state, "engine", None)
    if engine is None:
        return HealthResponse(status="loading", model_loaded=False, startup_ms=None, catalog_size=None, index_size=None)
    return HealthResponse(status="ok", model_loaded=True, startup_ms=engine.startup_ms,
                          catalog_size=engine.catalog_size, index_size=engine.index_size)


@app.get("/metadata", response_model=MetadataResponse)
def metadata(engine: InferenceEngine = Depends(get_engine)) -> dict:
    return engine.metadata()


@app.get("/images/{image_id}", include_in_schema=False)
def image(image_id: str, engine: InferenceEngine = Depends(get_engine)) -> FileResponse:
    if not IMAGE_ID.match(image_id) or not engine.has_image(image_id):
        raise HTTPException(status_code=404, detail="Image not found")
    return FileResponse(engine.thumbnail_path(image_id), media_type="image/webp",
                        headers={"Cache-Control": THUMB_CACHE})


@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze(request: Request, engine: InferenceEngine = Depends(get_engine)) -> dict:
    """
    Analyse a catalogue sample (``sample_id``) or an uploaded image (``file``), as multipart/form-data.
    A JSON body with the same fields (without ``file``) is also accepted for catalogue samples.
    """
    start = time.perf_counter()
    content_type = request.headers.get("content-type", "")
    upload: UploadFile | None = None
    if content_type.startswith("application/json"):
        try:
            fields = await request.json()
        except ValueError:
            raise HTTPException(status_code=400, detail="Malformed JSON body") from None
        if not isinstance(fields, dict):
            raise HTTPException(status_code=422, detail="Expected a JSON object")
    elif content_type.startswith(("multipart/form-data", "application/x-www-form-urlencoded")):
        form = await request.form(max_files=1, max_fields=10)
        fields = {}
        for key, value in form.multi_items():
            if key == "file":
                if not isinstance(value, UploadFile):
                    raise HTTPException(status_code=422, detail="'file' must be an uploaded file")
                upload = value
            elif key in fields:
                raise HTTPException(status_code=422, detail=f"Duplicated field '{key}'")
            else:
                fields[key] = value
    else:
        raise HTTPException(status_code=415, detail="Use multipart/form-data or application/json")

    try:
        params = AnalyzeParams.model_validate(fields)
    except ValidationError as exc:
        raise validation_error(exc) from None

    if (params.sample_id is None) == (upload is None):
        raise HTTPException(status_code=422, detail="Provide exactly one of 'sample_id' or 'file'")

    ground_truth = None
    if upload is not None:
        data = await upload.read(MAX_UPLOAD_BYTES + 1)
        pil, _ = decode_upload(data)
        original_size = list(pil.info.get("original_size", pil.size))
        img = to_model_input(pil)
        input_info = {"source": "upload", "filename": upload.filename, "original_size": original_size}
    else:
        if params.sample_id not in engine.catalog_rows:
            raise HTTPException(status_code=404, detail="Unknown sample_id (must be a catalogue image)")
        img = engine.catalog_image(params.sample_id)
        item = engine.catalog_item(params.sample_id)
        ground_truth = {"shape": item["gt_shape"], "colors": item["gt_colors"]}
        input_info = {"source": "sample", "sample_id": params.sample_id, "original_size": [60, 80]}

    result = await run_in_threadpool(engine.analyze, img, kmeans_k=params.kmeans_k, km_init=params.km_init,
                                     knn_k=params.knn_k, knn_metric=params.knn_metric)
    result.update(input=input_info, ground_truth=ground_truth,
                  latency_ms=round((time.perf_counter() - start) * 1000, 2))
    return result


@app.post("/search", response_model=SearchResponse)
def search(body: SearchRequest, engine: InferenceEngine = Depends(get_engine)) -> dict:
    start = time.perf_counter()
    result = engine.search(colors=list(body.colors), shape=body.shape, limit=body.limit)
    result["latency_ms"] = round((time.perf_counter() - start) * 1000, 2)
    return result

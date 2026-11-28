"""Request and response models (Pydantic v2)."""
from __future__ import annotations

from typing import Annotated, Any, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator

ColorName = Literal["Red", "Orange", "Brown", "Yellow", "Green", "Blue", "Purple", "Pink", "Black", "Grey", "White"]
ShapeName = Literal["Dresses", "Flip Flops", "Handbags", "Heels", "Jeans", "Sandals", "Shirts", "Shorts", "Socks"]
KmInit = Literal["first", "random", "custom", "kmeans++", "pca"]
KnnMetric = Literal["euclidean", "manhattan", "cosine"]
ImageId = Annotated[str, Field(pattern=r"^\d{1,6}$")]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# --------------------------------------------------------------------------------------------- requests
class AnalyzeParams(Strict):
    """Form fields of POST /analyze (multipart/form-data) or its JSON body. The image goes in ``file``."""

    sample_id: Optional[ImageId] = None
    kmeans_k: Union[Literal["auto"], Annotated[int, Field(ge=2, le=10)]] = "auto"
    km_init: KmInit = "first"
    knn_k: Annotated[int, Field(ge=1, le=15)] = 7
    knn_metric: KnnMetric = "manhattan"


class SearchRequest(Strict):
    colors: Annotated[list[ColorName], Field(max_length=11)] = []
    shape: Optional[ShapeName] = None
    limit: Annotated[int, Field(ge=1, le=100)] = 24

    @field_validator("colors")
    @classmethod
    def unique_colors(cls, v: list[str]) -> list[str]:
        return list(dict.fromkeys(v))


# --------------------------------------------------------------------------------------------- responses
class HealthResponse(BaseModel):
    status: Literal["ok", "loading"]
    model_loaded: bool
    startup_ms: Optional[float]
    catalog_size: Optional[int]
    index_size: Optional[int]
    engine: str = "NumPy from-scratch"


class Cluster(BaseModel):
    rgb: list[int]
    hex: str
    percentage: float
    pixels: int
    color_label: str


class ColorShare(BaseModel):
    color: str
    percentage: float


class WcdPoint(BaseModel):
    k: int
    wcd: float
    drop_pct: Optional[float]


class KMeansResult(BaseModel):
    k_used: int
    k_mode: Literal["auto", "manual"]
    init: str
    seed: Optional[int]
    iterations: int
    wcd: float
    fit_ms: float
    clusters: list[Cluster]
    cluster_labels: list[str]
    cluster_percentages: list[float]
    predicted_colors: list[ColorShare]
    wcd_by_k: Optional[list[WcdPoint]]
    wcd_threshold: Optional[float]
    distinct_colors: int
    notes: list[str]


class Vote(BaseModel):
    shape: str
    count: int
    share: float


class Neighbor(BaseModel):
    rank: int
    image_id: str
    label: str
    distance: float
    thumbnail_url: str


class KnnResult(BaseModel):
    k_used: int
    metric: str
    features: str
    predicted_shape: str
    confidence: float
    votes: list[Vote]
    neighbors: list[Neighbor]
    predict_ms: float
    index_size: int


class InputInfo(BaseModel):
    source: Literal["sample", "upload"]
    sample_id: Optional[str] = None
    filename: Optional[str] = None
    original_size: Optional[list[int]] = None
    model_input_size: list[int] = [60, 80]


class GroundTruth(BaseModel):
    shape: str
    colors: list[str]


class AnalyzeResponse(BaseModel):
    input: InputInfo
    ground_truth: Optional[GroundTruth]
    original_image_b64: str
    segmented_image_b64: str
    image_mime: str = "image/png"
    kmeans: KMeansResult
    knn: KnnResult
    latency_ms: float


class PaletteEntry(BaseModel):
    hex: str
    label: str
    percentage: float


class SearchResult(BaseModel):
    id: str
    thumbnail_url: str
    score: Optional[float]
    pred_shape: str
    shape_vote: float
    pred_colors: list[str]
    palette: list[PaletteEntry]
    gt_shape: str
    gt_colors: list[str]
    shape_correct: Optional[bool]
    color_correct: Optional[bool]


class SearchResponse(BaseModel):
    mode: Literal["combined", "color", "shape", "browse"]
    query: dict[str, Any]
    total_matches: int
    precision: Optional[float]
    results: list[SearchResult]
    latency_ms: float


class MetadataResponse(BaseModel):
    engine: str
    samples: list[dict[str, Any]]
    colors: list[dict[str, str]]
    shapes: list[str]
    parameters: dict[str, Any]
    catalog: dict[str, Any]
    benchmarks: dict[str, Any]

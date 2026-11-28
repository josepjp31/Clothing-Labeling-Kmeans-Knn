export type KmInit = "first" | "random" | "custom" | "kmeans++" | "pca";
export type KnnMetric = "euclidean" | "manhattan" | "cosine";
export type KMeansK = "auto" | number;

export interface Health {
  status: "ok" | "loading";
  model_loaded: boolean;
  startup_ms: number | null;
  catalog_size: number | null;
  index_size: number | null;
  engine: string;
}

export interface Sample {
  id: string;
  name: string;
  shape: string;
  colors: string[];
  thumbnail_url: string;
  gt_shape: string;
  gt_colors: string[];
}

export interface ColorOption {
  name: string;
  swatch: string;
}

export interface KnnRun {
  metric: KnnMetric;
  k: number;
  accuracy: number;
  macro_f1: number;
  saved_time_s: number;
  export_time_s: number;
}

export interface RetrievalRow {
  query: string;
  retrieved: number;
  relevant: number;
  precision: number | null;
  recall: number | null;
  precision_at_10: number | null;
  precision_at_20: number | null;
}

export interface KMeansDataset {
  K_values: number[];
  f1: Record<string, number[]>;
  iterations: Record<string, number[]>;
  global_time_s: Record<string, number[]>;
  averages_by_init: Record<string, { mean_time_s: number; mean_accuracy: number }>;
}

export interface Benchmarks {
  generated_at: string;
  protocol: string;
  dataset: {
    name: string;
    image_size: { width: number; height: number };
    train_total: number;
    train_used: number;
    train_overlap_removed: number;
    test: number;
    shapes: string[];
    colors: string[];
  };
  defaults: {
    knn_metric: KnnMetric;
    knn_k: number;
    km_init: KmInit;
    kmeans_k: "auto";
    wcd_threshold: number;
    knn_accuracy: number;
    knn_macro_f1: number;
    note: string;
  };
  knn: {
    split: string;
    features: string;
    train_size: number;
    runs: KnnRun[];
    default_report: {
      macro_f1: number;
      per_class: { shape: string; precision: number; recall: number; f1: number; support: number }[];
    };
    default_confusion: { labels: string[]; matrix: number[][] };
    crossval_full_vs_cropped: {
      n_images: number;
      n_folds: number;
      summary_raw: { condition: string; metric: string; features: string; mean_accuracy: number }[];
    };
  };
  kmeans: {
    metric: string;
    datasets: Record<string, KMeansDataset>;
    find_bestK: Record<string, Record<string, { best_K: number; f1: number; time_s: number }>>;
  };
  catalog: { split: string; global_k: number; color_f1: number; shape_accuracy: number };
  retrieval: {
    n_images: number;
    by_color: RetrievalRow[];
    by_shape: RetrievalRow[];
    macro: Record<string, number | null>;
    note: string;
  };
  timing_ms: { kmeans_fit_per_image: number; knn_single_query: number; note: string };
  integrity: {
    knn: { source: string; runs_checked: number; status: string };
    kmeans: { source: string; status: string; k_checked: number[] };
  };
}

export interface Metadata {
  engine: string;
  samples: Sample[];
  colors: ColorOption[];
  shapes: string[];
  parameters: {
    kmeans_k: { min: number; max: number; default: "auto"; auto_method: string; wcd_threshold: number };
    km_init: { options: KmInit[]; default: KmInit };
    knn_k: { min: number; max: number; default: number };
    knn_metric: { options: KnnMetric[]; default: KnnMetric };
    upload: { max_bytes: number; formats: string[]; model_input: { width: number; height: number } };
  };
  catalog: {
    split: string;
    size: number;
    kmeans: { k: number; init: string; k_selection: string };
    knn: { metric: string; k: number; features: string; train_size: number };
  };
  benchmarks: Benchmarks;
}

export interface Cluster {
  rgb: number[];
  hex: string;
  percentage: number;
  pixels: number;
  color_label: string;
}

export interface Analysis {
  input: {
    source: "sample" | "upload";
    sample_id: string | null;
    filename: string | null;
    original_size: number[] | null;
    model_input_size: number[];
  };
  ground_truth: { shape: string; colors: string[] } | null;
  original_image_b64: string;
  segmented_image_b64: string;
  image_mime: string;
  kmeans: {
    k_used: number;
    k_mode: "auto" | "manual";
    init: KmInit;
    seed: number | null;
    iterations: number;
    wcd: number;
    fit_ms: number;
    clusters: Cluster[];
    cluster_labels: string[];
    cluster_percentages: number[];
    predicted_colors: { color: string; percentage: number }[];
    wcd_by_k: { k: number; wcd: number; drop_pct: number | null }[] | null;
    wcd_threshold: number | null;
    distinct_colors: number;
    notes: string[];
  };
  knn: {
    k_used: number;
    metric: KnnMetric;
    features: string;
    predicted_shape: string;
    confidence: number;
    votes: { shape: string; count: number; share: number }[];
    neighbors: { rank: number; image_id: string; label: string; distance: number; thumbnail_url: string }[];
    predict_ms: number;
    index_size: number;
  };
  latency_ms: number;
}

export interface AnalyzeParams {
  kmeans_k: KMeansK;
  km_init: KmInit;
  knn_k: number;
  knn_metric: KnnMetric;
}

export type AnalyzeInput = { kind: "sample"; id: string } | { kind: "upload"; file: File; previewUrl: string };

export interface SearchQuery {
  colors: string[];
  shape: string | null;
  limit?: number;
}

export interface SearchResult {
  id: string;
  thumbnail_url: string;
  score: number | null;
  pred_shape: string;
  shape_vote: number;
  pred_colors: string[];
  palette: { hex: string; label: string; percentage: number }[];
  gt_shape: string;
  gt_colors: string[];
  shape_correct: boolean | null;
  color_correct: boolean | null;
}

export interface SearchResponse {
  mode: "combined" | "color" | "shape" | "browse";
  query: { colors: string[]; shape: string | null };
  total_matches: number;
  precision: number | null;
  results: SearchResult[];
  latency_ms: number;
}

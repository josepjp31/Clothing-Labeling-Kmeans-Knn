import type { AnalyzeInput, AnalyzeParams, Analysis, Health, Metadata, SearchQuery, SearchResponse } from "./types";

export const API_URL = (import.meta.env.VITE_API_URL || "http://localhost:7860").replace(/\/+$/, "");

export class ApiError extends Error {
  constructor(message: string, readonly status?: number) {
    super(message);
    this.name = "ApiError";
  }
}

async function request<T>(path: string, init: RequestInit = {}, timeoutMs = 90_000): Promise<T> {
  // A free Render instance can take ~30-60 s to wake up from sleep, hence the generous timeout.
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(new DOMException("Timeout", "TimeoutError")), timeoutMs);
  const onAbort = () => controller.abort(init.signal?.reason);
  init.signal?.addEventListener("abort", onAbort, { once: true });

  // JSON bodies get a Content-Type; FormData lets the browser set the multipart boundary.
  const headers = typeof init.body === "string" ? { "Content-Type": "application/json", ...init.headers } : init.headers;

  try {
    const response = await fetch(`${API_URL}${path}`, { ...init, headers, signal: controller.signal });
    if (!response.ok) {
      let detail = response.statusText;
      try {
        const body = await response.json();
        if (typeof body.detail === "string") detail = body.detail;
        else if (Array.isArray(body.detail)) detail = body.detail.map((d: { msg?: string }) => d.msg).join("; ");
      } catch {
        /* non-JSON error body */
      }
      throw new ApiError(detail || `HTTP ${response.status}`, response.status);
    }
    return (await response.json()) as T;
  } finally {
    window.clearTimeout(timer);
    init.signal?.removeEventListener("abort", onAbort);
  }
}

function analyzeForm(input: AnalyzeInput, params: AnalyzeParams): FormData {
  const form = new FormData();
  if (input.kind === "sample") form.append("sample_id", input.id);
  else form.append("file", input.file, input.file.name);
  form.append("kmeans_k", String(params.kmeans_k));
  form.append("km_init", params.km_init);
  form.append("knn_k", String(params.knn_k));
  form.append("knn_metric", params.knn_metric);
  return form;
}

export const api = {
  health: () => request<Health>("/health"),
  metadata: () => request<Metadata>("/metadata"),
  analyze: (input: AnalyzeInput, params: AnalyzeParams, signal?: AbortSignal) =>
    request<Analysis>("/analyze", { method: "POST", body: analyzeForm(input, params), signal }),
  search: (query: SearchQuery, signal?: AbortSignal) =>
    request<SearchResponse>("/search", { method: "POST", body: JSON.stringify(query), signal }),
};

/** Absolute URL for a path returned by the API (thumbnails). */
export const assetUrl = (path: string) => `${API_URL}${path}`;

export function isAbort(error: unknown): boolean {
  return error instanceof DOMException && error.name === "AbortError";
}

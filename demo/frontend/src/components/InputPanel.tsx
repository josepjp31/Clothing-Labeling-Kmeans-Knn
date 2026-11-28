import { useRef, useState } from "react";
import { assetUrl } from "../api";
import type { AnalyzeInput, Metadata } from "../types";

interface Props {
  meta: Metadata | null;
  input: AnalyzeInput | null;
  onSelect: (input: AnalyzeInput) => void;
  analyzing: boolean;
}

const ACCEPT = ["image/jpeg", "image/png", "image/webp"];

export default function InputPanel({ meta, input, onSelect, analyzing }: Props) {
  const fileRef = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const maxBytes = meta?.parameters.upload.max_bytes ?? 8 * 1024 * 1024;

  const takeFile = (file: File | undefined) => {
    if (!file) return;
    if (!ACCEPT.includes(file.type)) {
      setUploadError("Use a JPEG, PNG or WebP image.");
      return;
    }
    if (file.size > maxBytes) {
      setUploadError(`The image is larger than ${Math.round(maxBytes / 1024 / 1024)} MB.`);
      return;
    }
    setUploadError(null);
    onSelect({ kind: "upload", file, previewUrl: URL.createObjectURL(file) });
  };

  return (
    <section aria-label="Garment input" className="card min-w-0">
      <div className="flex items-center justify-between border-b border-line px-5 py-3.5">
        <div>
          <p className="eyebrow">Garment</p>
          <p className="mt-0.5 text-xs text-ink-3">Pick a test-set garment or upload your own photo.</p>
        </div>
        <span className="flex items-center gap-1.5 text-xs text-ink-3" aria-live="polite">
          {analyzing ? (
            <>
              <span className="h-3 w-3 animate-spin rounded-full border-2 border-brand-600 border-t-transparent" aria-hidden="true" />
              Analysing
            </>
          ) : input ? (
            <>
              <span className="h-1.5 w-1.5 rounded-full bg-ok" aria-hidden="true" />
              Live
            </>
          ) : null}
        </span>
      </div>

      {/* Samples */}
      <div className="strip flex gap-2 overflow-x-auto px-5 py-4" role="list" aria-label="Example garments">
        {meta
          ? meta.samples.map((s) => {
              const active = input?.kind === "sample" && input.id === s.id;
              return (
                <button
                  key={s.id}
                  role="listitem"
                  type="button"
                  aria-pressed={active}
                  onClick={() => onSelect({ kind: "sample", id: s.id })}
                  title={`${s.name} · ground truth: ${s.gt_shape}, ${s.gt_colors.join(", ")}`}
                  className={`flex w-[76px] shrink-0 flex-col items-center gap-1.5 rounded-lg border p-1.5 transition-colors ${
                    active ? "border-brand-600 bg-brand-50" : "border-line bg-white hover:border-ink-4"
                  }`}
                >
                  <img src={assetUrl(s.thumbnail_url)} alt="" width={60} height={80} className="h-20 w-[60px] rounded" loading="lazy" />
                  <span className="line-clamp-2 text-center text-[11px] leading-tight text-ink-2">{s.name}</span>
                </button>
              );
            })
          : Array.from({ length: 6 }, (_, i) => <div key={i} className="h-[118px] w-[76px] shrink-0 animate-pulse rounded-lg bg-slate-100" />)}
      </div>

      {/* Upload */}
      <div className="px-5 pb-5">
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragging(false);
            takeFile(e.dataTransfer.files?.[0]);
          }}
          className={`flex items-center gap-3 rounded-lg border border-dashed px-4 py-3 transition-colors ${
            dragging ? "border-brand-600 bg-brand-50" : "border-ink-4/60 bg-canvas"
          }`}
        >
          {input?.kind === "upload" ? (
            <img src={input.previewUrl} alt="Uploaded garment" className="h-12 w-9 shrink-0 rounded border border-line object-contain bg-white" />
          ) : (
            <svg viewBox="0 0 24 24" className="h-8 w-8 shrink-0 text-ink-4" fill="none" stroke="currentColor" strokeWidth="1.6" aria-hidden="true">
              <path d="M12 16V4m0 0l-4 4m4-4l4 4M4 16v2a2 2 0 002 2h12a2 2 0 002-2v-2" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
          )}
          <div className="min-w-0 flex-1 text-xs">
            <p className="text-ink-2">
              <button type="button" onClick={() => fileRef.current?.click()} className="font-medium text-brand-600 hover:underline">
                Upload a photo
              </button>{" "}
              or drop it here
              {input?.kind === "upload" && <span className="block truncate text-ink-3">{input.file.name}</span>}
            </p>
            <p className="mt-0.5 text-ink-3">Works best with clean, uniform backgrounds. JPEG, PNG or WebP up to {Math.round(maxBytes / 1024 / 1024)} MB.</p>
          </div>
          <input
            ref={fileRef}
            type="file"
            accept={ACCEPT.join(",")}
            className="sr-only"
            onChange={(e) => {
              takeFile(e.target.files?.[0]);
              e.target.value = "";
            }}
          />
        </div>
        {uploadError && (
          <p role="alert" className="mt-2 text-xs text-bad">
            {uploadError}
          </p>
        )}
        <p className="mt-2 text-[11px] leading-relaxed text-ink-4">
          Uploads are resized to the dataset format (60 × 80 px) keeping the aspect ratio, padded with white, and not stored.
        </p>
      </div>
    </section>
  );
}

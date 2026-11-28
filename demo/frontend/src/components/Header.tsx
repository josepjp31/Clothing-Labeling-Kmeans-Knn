import type { Health } from "../types";

export default function Header({ health }: { health: Health | null }) {
  const online = health?.model_loaded;
  return (
    <header className="border-b border-line bg-white">
      <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-3 px-4 py-4 sm:px-6 lg:px-8">
        <div className="flex items-center gap-3">
          <svg viewBox="0 0 32 32" className="h-8 w-8 shrink-0" aria-hidden="true">
            <rect width="32" height="32" rx="7" fill="var(--color-brand)" />
            <circle cx="11" cy="12" r="3" fill="#F2C14E" />
            <circle cx="21" cy="12" r="3" fill="#5FA8D3" />
            <circle cx="11" cy="21" r="3" fill="#E07A5F" />
            <circle cx="21" cy="21" r="3" fill="#FFFFFF" />
          </svg>
          <div>
            <h1 className="text-[15px] font-semibold leading-tight text-ink">Clothing Labeler</h1>
            <p className="text-xs text-ink-3">Colour labelling with K-Means and shape classification with KNN · implemented from scratch in NumPy</p>
          </div>
        </div>

        <div className="flex items-center gap-2 rounded-full border border-line px-3 py-1 text-xs text-ink-2" role="status">
          <span className={`h-2 w-2 rounded-full ${online ? "bg-ok" : "animate-pulse bg-ink-4"}`} aria-hidden="true" />
          {online ? (
            <span className="num">
              {health?.engine} · {health?.index_size?.toLocaleString("en-US")}-image KNN index · ready in{" "}
              {Math.round(health?.startup_ms ?? 0)} ms
            </span>
          ) : (
            <span>Connecting to inference engine</span>
          )}
        </div>
      </div>
    </header>
  );
}

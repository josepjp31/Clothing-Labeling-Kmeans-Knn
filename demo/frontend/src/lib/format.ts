/** Percentage from a 0-1 share. */
export const pct = (share: number, digits = 1) => `${(share * 100).toFixed(digits)}%`;

/** Percentage from a value already in 0-100 (as stored by the repository results). */
export const pct100 = (value: number, digits = 2) => `${value.toFixed(digits)}%`;

export const ms = (value: number) => (value < 10 ? `${value.toFixed(1)} ms` : `${Math.round(value)} ms`);

export const int = (value: number) => value.toLocaleString("en-US");

/** Compact WCD values (they reach the millions). */
export function compact(value: number): string {
  return new Intl.NumberFormat("en-US", { notation: "compact", maximumFractionDigits: 2 }).format(value);
}

export const METRIC_LABEL: Record<string, string> = { euclidean: "Euclidean", manhattan: "Manhattan", cosine: "Cosine" };

export const INIT_LABEL: Record<string, string> = {
  first: "First",
  random: "Random",
  custom: "Custom (diagonal)",
  "kmeans++": "k-means++",
  pca: "PCA",
};

/** Readable text colour on top of an arbitrary swatch. */
export function textOn(hex: string): string {
  const n = parseInt(hex.slice(1), 16);
  const [r, g, b] = [(n >> 16) & 255, (n >> 8) & 255, n & 255];
  return 0.299 * r + 0.587 * g + 0.114 * b > 150 ? "#0f172a" : "#ffffff";
}

const REPO_URL = "https://github.com/josepjp31/Clothing-Labeling-Kmeans-Knn";
const DATASET_URL = "https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small";

export default function Footer() {
  return (
    <footer className="border-t border-line bg-white">
      <div className="mx-auto flex max-w-7xl flex-col gap-3 px-4 py-6 text-xs text-ink-3 sm:px-6 md:flex-row md:items-start md:justify-between lg:px-8">
        <p className="max-w-3xl leading-relaxed">
          Images: subset of{" "}
          <a href={DATASET_URL} target="_blank" rel="noreferrer" className="font-medium text-ink-2 underline-offset-2 hover:underline">
            Fashion Product Images (Small)
          </a>{" "}
          by Param Aggarwal (MIT License), at their native 60 × 80 px. Shape and colour ground-truth labels come from the
          Artificial Intelligence course (Universitat Autònoma de Barcelona). Colour names follow the 11-colour model
          provided by the course. Group 74 course project.
        </p>
        <a
          href={REPO_URL}
          target="_blank"
          rel="noreferrer"
          className="inline-flex shrink-0 items-center gap-1.5 font-medium text-ink-2 hover:text-ink"
        >
          <svg viewBox="0 0 16 16" className="h-4 w-4" fill="currentColor" aria-hidden="true">
            <path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z" />
          </svg>
          Source code on GitHub
        </a>
      </div>
    </footer>
  );
}

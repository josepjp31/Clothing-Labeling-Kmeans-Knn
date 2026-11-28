"""
Imports the from-scratch implementations of the repository (src/Kmeans.py, src/KNN.py, src/utils.py)
without copying them.

Search order for the directory that contains them:
  1. $ALGORITHMS_DIR (set in the Docker image, where the three files are copied unchanged)
  2. <repo>/src when running from a checkout (local development, CI)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

_REQUIRED = ("Kmeans.py", "KNN.py", "utils.py")


def resolve_algorithms_dir() -> Path:
    candidates = []
    if os.environ.get("ALGORITHMS_DIR"):
        candidates.append(Path(os.environ["ALGORITHMS_DIR"]))
    candidates.append(Path(__file__).resolve().parents[3] / "src")
    for path in candidates:
        if all((path / f).is_file() for f in _REQUIRED):
            return path
    raise RuntimeError(f"Could not find {', '.join(_REQUIRED)} in: {', '.join(map(str, candidates))}")


ALGORITHMS_DIR = resolve_algorithms_dir()
if str(ALGORITHMS_DIR) not in sys.path:
    sys.path.insert(0, str(ALGORITHMS_DIR))

import utils  # noqa: E402  (src/utils.py: rgb2gray, get_color_prob, colors)
from KNN import KNN  # noqa: E402
from Kmeans import KMeans, get_colors  # noqa: E402
from scipy.spatial.distance import cdist  # noqa: E402

COLOR_NAMES: list[str] = [str(c) for c in utils.colors]

_CDIST_METRIC = {"euclidean": "euclidean", "manhattan": "cityblock", "cosine": "cosine"}


class NeighbourKNN(KNN):
    """
    The original KNN with one addition: it also keeps the indices and distances of the neighbours,
    which the original only uses internally (``self.neighbors`` holds their labels).

    ``get_k_neighbours`` reproduces the ``feature_type == 'raw'`` branch of ``KNN.get_k_neighbours``
    line by line (same grayscale conversion, same ``cdist`` metric, same ``np.argsort``), so the labels
    and therefore ``get_class()`` / ``predict()`` are identical to the original class.
    """

    def get_k_neighbours(self, test_data, k):
        if self.feature_type != "raw":
            raise ValueError("The demo only serves the 'raw' feature type")
        if test_data.ndim == 4 and test_data.shape[-1] == 3:
            test_gray = utils.rgb2gray(test_data)
        elif test_data.ndim == 3:
            test_gray = test_data
        else:
            raise ValueError("test_data must be (N, 80, 60, 3) or (N, 80, 60)")
        test_gray = test_gray.astype(float)
        flat = test_gray.reshape(test_gray.shape[0], -1)

        distances_all = cdist(flat, self.train_data, metric=_CDIST_METRIC[self.distance])
        nearest = np.argsort(distances_all, axis=1)[:, :k]
        self.neighbor_indices = nearest
        self.neighbor_distances = np.take_along_axis(distances_all, nearest, axis=1)
        self.neighbors = self.labels[nearest]


__all__ = ["ALGORITHMS_DIR", "COLOR_NAMES", "KMeans", "KNN", "NeighbourKNN", "get_colors", "utils"]

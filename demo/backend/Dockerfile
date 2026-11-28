# Clothing Labeling API - Render (free Docker web service) or any container host.
#
# The build context is the REPOSITORY ROOT, so the image can copy the original from-scratch
# implementations (src/Kmeans.py, src/KNN.py, src/utils.py) unchanged next to the API:
#   local:   docker build -f demo/backend/Dockerfile -t clothing-labeling-api .
#   Render:  Dockerfile Path = demo/backend/Dockerfile, Docker Build Context Directory = . (root)
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Run as an unprivileged user
RUN useradd --create-home --uid 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    ARTIFACTS_DIR=/home/user/app/artifacts \
    ALGORITHMS_DIR=/home/user/app/algorithms \
    PORT=7860
WORKDIR /home/user/app

COPY --chown=user demo/backend/requirements.txt ./requirements.txt
RUN pip install --user -r requirements.txt

# The three modules the API needs, byte-for-byte from src/ (no matplotlib, no interactive menu)
COPY --chown=user src/Kmeans.py src/KNN.py src/utils.py ./algorithms/
COPY --chown=user demo/artifacts/knn_index.npz demo/artifacts/catalog.npz demo/artifacts/catalog_index.json \
     demo/artifacts/samples.json demo/artifacts/benchmarks.json ./artifacts/
COPY --chown=user demo/artifacts/thumbs ./artifacts/thumbs
COPY --chown=user demo/backend/app ./app

# Render injects $PORT at runtime; 7860 is the local default.
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import os, urllib.request as u; u.urlopen('http://127.0.0.1:%s/health' % os.environ.get('PORT', '7860'), timeout=4)"

# Shell form so $PORT is expanded; exec keeps uvicorn as PID 1 to receive signals.
# One worker: the KNN index (2105 x 4800 float64, ~77 MB) is loaded once.
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860} --workers 1 --proxy-headers --forwarded-allow-ips '*'"]

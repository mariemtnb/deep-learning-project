# Deux cibles : `api` (légère, sans PyTorch) et `trainer` (réentraînement, PyTorch CPU).
FROM node:22-alpine AS web
WORKDIR /web
COPY app/web/package.json app/web/package-lock.json ./
RUN npm ci
COPY app/web/ ./
RUN npm run build

FROM python:3.13-slim AS deps
RUN python -m venv /venv
ENV PATH=/venv/bin:$PATH PIP_NO_CACHE_DIR=1
COPY requirements-app.txt .
# mlflow-skinny : client seul, le serveur MLflow tourne dans son propre conteneur.
RUN pip install -r requirements-app.txt mlflow-skinny==3.12.0

FROM deps AS deps-train
COPY requirements-dl.txt .
RUN pip install torch==2.14.1 torchvision --index-url https://download.pytorch.org/whl/cpu \
 && pip install -r requirements-dl.txt scikit-learn==1.8.0

FROM python:3.13-slim AS base
RUN useradd --create-home --uid 10001 app
WORKDIR /app
ENV PATH=/venv/bin:$PATH PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HOME=/home/app
COPY configs configs
COPY src src
COPY service service
COPY docs/MODEL_CARD.md docs/MODEL_CARD.md
COPY deploy/champion deploy/champion
RUN mkdir -p data/service data/model_cache data_store logs reports outputs models \
 && chown -R app:app /app
USER app

FROM base AS trainer
COPY --from=deps-train /venv /venv
COPY --chown=app:app deploy/stream.npz deploy/stream.npz
CMD ["python", "-m", "src.retrain", "worker"]

FROM base AS api
COPY --from=deps /venv /venv
COPY outputs/dashboard.html outputs/results.html outputs/evaluation.html outputs/
COPY --from=web /web/dist app/web/dist
ENV TRAINER=worker
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=60s --retries=5 \
  CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/health', timeout=4)"]
CMD ["uvicorn", "service.main:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]

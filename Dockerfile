FROM node:20-alpine AS frontend-build
WORKDIR /web
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=7860 \
    PUBLIC_DEMO=true \
    CHROMA_PATH=/data/chroma \
    UPLOAD_DIR=/data/uploads \
    EMBEDDING_CACHE_DIR=/data/huggingface \
    MLFLOW_TRACKING_URI=sqlite:////data/mlflow.db
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*
COPY backend/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt
COPY backend/app ./app
COPY backend/scripts ./scripts
COPY backend/evaluation ./evaluation
COPY --from=frontend-build /web/dist ./frontend_dist
RUN mkdir -p /data/uploads /data/chroma /data/huggingface
EXPOSE 7860
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]

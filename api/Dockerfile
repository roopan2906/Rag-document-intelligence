# ============================================================
#  FastAPI backend — RAG Document Intelligence
#  Build from the repository root:
#      docker build -f api/Dockerfile -t rag-api .
# ============================================================
FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/app/.cache/huggingface \
    SENTENCE_TRANSFORMERS_HOME=/app/.cache/sentence-transformers \
    VECTOR_STORE_DIR=/app/data/vector_store \
    SAMPLE_DOCS_DIR=/app/data/sample_docs \
    UPLOAD_DIR=/app/data/uploads

WORKDIR /app

# libgomp1 is required by faiss-cpu and torch
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# CPU-only torch keeps the image ~6 GB smaller than the CUDA default.
# Falls back to the PyPI wheel when the CPU index is unreachable.
RUN pip install --no-cache-dir torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu \
    || pip install --no-cache-dir torch==2.16.0

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY api ./api
COPY scripts ./scripts
COPY data/sample_docs ./data/sample_docs

# Bake the demo index into the image so the container answers on first boot;
# the named volume in docker-compose.yml shadows this once it has content.
RUN python src/ingest.py --docs data/sample_docs --save data/vector_store

RUN mkdir -p data/vector_store data/uploads data

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3).status == 200 else 1)"

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]

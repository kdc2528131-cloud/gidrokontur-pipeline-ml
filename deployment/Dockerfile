FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --upgrade pip && pip install --index-url https://download.pytorch.org/whl/cpu torch==2.12.0 && pip install -r requirements.txt

COPY src ./src
COPY api ./api
COPY streaming ./streaming
COPY sql ./sql
COPY data/samples ./data/samples
COPY models/artifacts ./models/artifacts
COPY scripts ./scripts

RUN mkdir -p /app/var /app/data/processed \
    && useradd --create-home --shell /bin/bash gidrokontur \
    && chown -R gidrokontur:gidrokontur /app

USER gidrokontur

EXPOSE 8000

HEALTHCHECK --interval=20s --timeout=5s --start-period=25s --retries=4 \
    CMD curl -fsS http://127.0.0.1:8000/healthz || exit 1

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]

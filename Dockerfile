# AASHAY application image (CPU). Models are not baked in: mount them as described in MODELS.md.
#   docker build -t aashay .  &&  docker run -p 8000:8000 -e AAC_REDIS_URL=redis://<redis-host>:6379/0 aashay
# (docker compose up --build starts the application together with Redis)
FROM python:3.10-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    AAC_DEVICE=cpu \
    AAC_TTS_DEVICE=cpu \
    PORT=8000

RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential ffmpeg libsndfile1 curl \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt ./
# the CPU build of PyTorch first (the default wheel pulls in the CUDA libraries), then everything else
RUN pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.7.1" \
 && pip install -r requirements.txt

COPY . .
RUN useradd --create-home --uid 1000 aashay && mkdir -p /app/.runtime /app/audio_datastore && chown -R aashay:aashay /app
USER aashay

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=180s --retries=3 \
  CMD curl -fsS "http://127.0.0.1:${PORT}/api/health" || exit 1

WORKDIR /app/indic-generative-aac/backend
CMD ["python", "app.py"]

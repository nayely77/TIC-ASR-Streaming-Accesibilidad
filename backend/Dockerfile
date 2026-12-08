# Backend ASR (Flask + Whisper + Wav2Vec2) — imagen CPU
#
# Construir (desde la carpeta asr-backend-mvc):
#     docker build -t asr-backend:mvc .
# O con el docker-compose de ../asr-docker.
#
# Los modelos NO van dentro de la imagen: se montan como volumen
# (models/modelo y models/modelo_wav2vec2, ver models/LEEME.txt).

FROM python:3.11-slim

LABEL description="Backend ASR REST + WebSocket (Whisper + Wav2Vec2 refinados)"

# ffmpeg (formatos exóticos vía subprocess), libsndfile1 (soundfile),
# libgomp1 (OpenMP de torch en imágenes slim)
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg libsndfile1 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# 1) torch/torchaudio desde el índice oficial CPU (mucho más ligeros que
#    las ruedas de PyPI, que arrastran ~2 GB de librerías CUDA)
RUN pip install --no-cache-dir \
      --index-url https://download.pytorch.org/whl/cpu \
      torch torchaudio

# 2) resto de dependencias (transformers, flask, flask-sock, ...)
COPY requirements-docker.txt .
RUN pip install --no-cache-dir -r requirements-docker.txt

# 3) código de la aplicación (evaluar_modelos.py e informe_evaluacion.py
#    se quedan fuera: son herramientas locales de evaluación)
COPY app ./app
COPY run.py cliente_prueba.py ./

# modelos y secrets se montan (docker-compose); carpetas vacías por defecto
RUN mkdir -p models secrets

# logs en tiempo real (docker compose logs muestra el banner con la API key)
# y sin red hacia HuggingFace: los modelos se cargan SIEMPRE desde carpeta local
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    ASR_HOST=0.0.0.0 \
    ASR_PORT=8000

EXPOSE 8000

# healthcheck: /api/health responde sin clave si ASR_PUBLIC_HEALTH=1
# (así lo configura el docker-compose)
HEALTHCHECK --interval=30s --timeout=10s --retries=3 --start-period=180s \
    CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/api/health', timeout=5)"]

CMD ["python", "run.py"]

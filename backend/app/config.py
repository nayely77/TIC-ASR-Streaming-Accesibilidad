#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Configuración del backend ASR.

Todos los valores se pueden sobreescribir con variables de entorno ASR_*
(p. ej. ASR_API_KEY, ASR_DEVICE, ASR_BATCH_SIZE) o inyectándolos en
create_app(config={...}) (así lo hacen los tests y run.py).
"""

import os
import secrets as _secrets
from pathlib import Path

# Raíz del proyecto (carpeta que contiene app/, models/, run.py, ...)
BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"      # carpeta para SUBIR los modelos entrenados
SECRETS_DIR = BASE_DIR / "secrets"    # aquí se guarda la API key autogenerada

DEFAULTS = {
    "WHISPER_DIR": str(MODELS_DIR / "modelo"),            # slot whisper
    "WAV2VEC2_DIR": str(MODELS_DIR / "modelo_wav2vec2"),  # slot wav2vec2
    "MODELS_ROOT": str(MODELS_DIR),                       # raíz de modelos subidos
    "DEVICE": None,             # None -> automático (cuda si hay GPU)
    "LANGUAGE": "es",           # idioma forzado en Whisper ("" para no forzar)
    "MAX_AUDIO_MB": 100,        # límite por petición de transcripción
    "MAX_MODEL_MB": 2500,       # límite al subir un ZIP de modelo
    "LAZY": False,              # True: cargar cada modelo en su 1ª petición
    "PUBLIC_HEALTH": False,     # True: /api/health sin API key (monitorización)
    # --- audios largos (segmentación VAD + lotes) ---
    "BATCH_SIZE": 4,            # segmentos por lote en GPU (1 = secuencial)
    "SEGMENT_TARGET_S": 12.0,   # duración objetivo de cada segmento (s)
    "SEGMENT_MAX_S": 20.0,      # duración máxima de segmento (s)
    "SEGMENT_GAP_S": 0.6,       # pausa (s) que separa dos segmentos
    "VAD": "auto",              # auto | silero | energy (auto usa silero-vad si está)
    # --- anti-alucinaciones (capa de calidad) ---
    "MIN_VOICED": 0.05,         # descarta segmentos con menos voz real que esta (0 = off)
    "CTC_MIN_CONF": 0.5,        # wav2vec2: confianza CTC mínima para aceptar texto (0 = off)
    "TEXT_FILTERS": True,       # filtra bucles, frases de subtítulos y basura corta
    # --- WebSocket /api/ws/transcribe (streaming en vivo) ---
    "PARTIAL_EVERY_S": 1.5,     # parcial cada N segundos de audio NUEVO
    "PARTIAL_WINDOW_S": 15.0,   # ventana móvil que se transcribe en parciales
    "MIN_AUDIO_S": 0.6,         # mínimo de audio acumulado antes del 1er parcial
    "IDLE_TIMEOUT_S": 600.0,    # cierre de la conexión WS por inactividad
}


def _resolver_api_key() -> str:
    """API key final: variable de entorno > archivo secrets/api_key.txt.

    Si no existe ninguna, genera una aleatoria segura y la guarda en
    secrets/api_key.txt para que sobreviva a reinicios del servidor.
    """
    k = os.environ.get("ASR_API_KEY")
    if k and k.strip():
        return k.strip()

    SECRETS_DIR.mkdir(parents=True, exist_ok=True)
    archivo = SECRETS_DIR / "api_key.txt"
    if archivo.is_file():
        k = archivo.read_text(encoding="utf-8").strip()
        if k:
            return k

    k = _secrets.token_urlsafe(24)
    archivo.write_text(k + "\n", encoding="utf-8")
    try:
        os.chmod(archivo, 0o600)
    except OSError:
        pass
    return k


def load_config(overrides=None) -> dict:
    """Combina defaults + variables de entorno ASR_* + overrides inyectados."""
    cfg = dict(DEFAULTS)
    for clave, defecto in DEFAULTS.items():
        v = os.environ.get("ASR_" + clave)
        if v is None or v == "":
            continue
        try:
            if isinstance(defecto, bool):
                cfg[clave] = v.lower() in ("1", "true", "yes", "on")
            elif isinstance(defecto, int):
                cfg[clave] = int(v)
            elif isinstance(defecto, float):
                cfg[clave] = float(v)
            else:
                cfg[clave] = v
        except ValueError:
            raise SystemExit(f"[config] ASR_{clave}={v!r} no es un valor válido "
                             f"(se esperaba tipo {type(defecto).__name__})")

    cfg["API_KEY"] = _resolver_api_key()

    if overrides:
        cfg.update({k: v for k, v in overrides.items() if v is not None})
    return cfg

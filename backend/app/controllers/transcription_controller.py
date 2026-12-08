#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Controlador (MVC) de transcripción: POST /api/transcribe.

Recibe multipart/form-data:
    file  -> archivo de audio (wav/flac/ogg/mp3/webm/m4a...)
    model -> "whisper" | "wav2vec2" (default: whisper)

La lógica pesada (decodificar audio, segmentar por silencios, inferencia)
vive en la capa modelo; este controlador solo valida la petición y elige
la vista.
"""

from flask import Blueprint, current_app, request

from ..models.asr_manager import MODELOS_SOPORTADOS
from ..models.audio import TARGET_SR, load_audio_bytes
from ..views import error, ok

bp = Blueprint("transcription", __name__)


@bp.post("/transcribe")
def transcribe():
    cfg = current_app.config["ASR"]
    manager = current_app.extensions["asr_manager"]

    modelo = (request.form.get("model") or "whisper").strip().lower()
    if modelo not in MODELOS_SOPORTADOS:
        return error(f"modelo inválido: {modelo!r}; usa uno de "
                     f"{list(MODELOS_SOPORTADOS)}", 400, code="invalid_model")

    archivo = request.files.get("file")
    if archivo is None:
        return error("falta el campo 'file' (multipart/form-data)", 400,
                     code="missing_file")
    data = archivo.read()
    if not data:
        return error("el archivo está vacío", 400, code="empty_file")
    if len(data) > cfg["MAX_AUDIO_MB"] * 1024 * 1024:
        return error(f"audio demasiado grande (máx {cfg['MAX_AUDIO_MB']} MB)",
                     413, code="too_large")

    try:
        audio = load_audio_bytes(data)  # -> float32 mono 16 kHz
    except Exception as e:  # noqa: BLE001
        return error(f"no se pudo decodificar el audio: {e} "
                     "(¿wav/flac/ogg/mp3/webm? ¿ffmpeg instalado?)",
                     400, code="bad_audio")

    try:
        res = manager.transcribe(modelo, audio, sr=TARGET_SR,
                                 language=cfg["LANGUAGE"] or None)
    except FileNotFoundError as e:
        return error(str(e), 500, code="model_missing")
    except Exception as e:  # noqa: BLE001
        return error(f"fallo en la inferencia: {e}", 500, code="inference_failed")

    return ok({"model": modelo, **res})

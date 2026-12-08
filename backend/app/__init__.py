#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Fábrica de la aplicación Flask (backend ASR, patrón MVC + REST + WS).

    app/models/        -> capa MODELO   (datos + negocio: audio, ModelManager)
    app/views/         -> capa VISTA    (respuestas JSON unificadas)
    app/controllers/   -> capa CONTROLADOR (REST + WebSocket /api/ws/transcribe)
    app/middleware/    -> API key para TODOS los endpoints /api/*

`create_app` admite `config` (overrides) y `model_manager` inyectado
(los tests lo usan para probar el servidor completo sin torch).
"""

import threading

from flask import Flask, jsonify, request
from werkzeug.exceptions import HTTPException

from .config import load_config
from .middleware import api_key_error
from .views import error


def create_app(config=None, model_manager=None):
    cfg = load_config(config)

    app = Flask(__name__, static_folder="static", static_url_path="/static")
    app.config["ASR"] = cfg
    app.config["MAX_CONTENT_LENGTH"] = cfg["MAX_MODEL_MB"] * 1024 * 1024

    # ------------------------------------------------------------- modelos
    if model_manager is None:
        from .models.asr_manager import ModelManager

        model_manager = ModelManager(
            whisper_dir=cfg["WHISPER_DIR"],
            wav2vec2_dir=cfg["WAV2VEC2_DIR"],
            device=cfg["DEVICE"],
            models_root=cfg["MODELS_ROOT"],
            batch_size=cfg["BATCH_SIZE"],
            segment_target_s=cfg["SEGMENT_TARGET_S"],
            segment_max_s=cfg["SEGMENT_MAX_S"],
            segment_gap_s=cfg["SEGMENT_GAP_S"],
            vad=cfg["VAD"],
            min_voiced=cfg["MIN_VOICED"],
            ctc_min_conf=cfg["CTC_MIN_CONF"],
            text_filters=cfg["TEXT_FILTERS"],
        )
        if not cfg["LAZY"]:
            threading.Thread(target=model_manager.preload_all,
                             daemon=True).start()
    app.extensions["asr_manager"] = model_manager

    # ------------------------------------------------- WebSocket (streaming)
    # /api/ws/transcribe: protegido igual que el REST por el middleware de
    # API key de arriba (con ?api_key= como excepción para navegadores).
    # flask-sock es opcional: sin él el REST sigue funcionando.
    try:
        from flask_sock import Sock

        from .controllers.ws_controller import register_ws

        sock = Sock(app)
        register_ws(app, sock)
        cfg["WS_ENABLED"] = True
    except ImportError:
        cfg["WS_ENABLED"] = False
        print("[ws] flask-sock no instalado: WebSocket desactivado "
              "(pip install flask-sock simple-websocket)", flush=True)

    # ---------------------------------------------------- middleware API key
    @app.before_request
    def _guard_api_key():
        """Protege TODOS los endpoints /api/* con la API key."""
        if not request.path.startswith("/api"):
            return None
        if request.method == "OPTIONS":       # preflight CORS
            return None
        if request.path.rstrip("/") == "/api/health" and cfg["PUBLIC_HEALTH"]:
            return None                        # health público opcional
        return api_key_error()

    @app.after_request
    def _cors(resp):
        # abierto para que otro frontend/proyecto pueda llamar a la API;
        # restringe el origen en producción si lo necesitas
        resp.headers["Access-Control-Allow-Origin"] = "*"
        resp.headers["Access-Control-Allow-Headers"] = "Content-Type, X-API-Key, Authorization"
        resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
        return resp

    # -------------------------------------------------------- manejadores
    @app.errorhandler(413)
    def _demasiado_grande(e):
        return error(f"archivo demasiado grande (límites: audio "
                     f"{cfg['MAX_AUDIO_MB']} MB, modelo {cfg['MAX_MODEL_MB']} MB)",
                     413, code="too_large")

    @app.errorhandler(Exception)
    def _fallback(e):  # noqa: BLE001
        if isinstance(e, HTTPException):
            return error(e.description or e.name, e.code or 500,
                         code=f"http_{e.code or 500}")
        app.logger.exception("error interno no controlado")
        return error(f"error interno: {e}", 500, code="internal_error")

    # ---------------------------------------------------------- controladores
    from .controllers import register_controllers

    register_controllers(app)

    # ------------------------------------------------------------- demo web
    @app.get("/")
    def index():
        return app.send_static_file("index.html")

    @app.get("/favicon.ico")
    def favicon():
        return "", 204

    return app

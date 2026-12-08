#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Middleware de autenticación por API key.

Todas las rutas /api/* están protegidas (ver create_app). El cliente puede
enviar la key de dos formas:

    X-API-Key: <clave>                  (recomendado)
    Authorization: Bearer <clave>
    ?api_key=<clave>                    (SOLO en /api/ws/*: los navegadores
                                         no pueden poner headers al abrir
                                         un WebSocket)
"""

import hmac

from flask import current_app, request


def extraer_api_key():
    """Devuelve la API key de la petición (o None si no viene)."""
    k = request.headers.get("X-API-Key")
    if k and k.strip():
        return k.strip()
    auth = request.headers.get("Authorization", "")
    if auth[:7].lower() == "bearer " and auth[7:].strip():
        return auth[7:].strip()
    # WebSocket desde navegador: excepción solo para /api/ws/*
    if request.path.startswith("/api/ws"):
        k = (request.args.get("api_key") or "").strip()
        if k:
            return k
    return None


def api_key_error():
    """None si la petición está autenticada; si no, respuesta 401.

    La comparación es en tiempo constante (hmac.compare_digest).
    """
    from ..views import error

    esperada = current_app.config["ASR"]["API_KEY"]
    recibida = extraer_api_key()
    if recibida and hmac.compare_digest(recibida, esperada):
        return None
    return error("API key ausente o inválida "
                 "(envíala en el header X-API-Key o como Authorization: Bearer)",
                 401, code="unauthorized")

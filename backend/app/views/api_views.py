#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Capa VISTA (MVC): TODAS las respuestas JSON del API salen de aquí.

Formato unificado de respuesta:

    éxito  -> {"success": true,  "data": {...}}            (HTTP 2xx)
    error  -> {"success": false, "error": {"code": "...", "message": "..."}}
"""

from flask import jsonify


def ok(data=None, status=200):
    """Respuesta de éxito con envoltorio estándar."""
    return jsonify({"success": True, "data": data if data is not None else {}}), status


def error(message, status=400, code="error"):
    """Respuesta de error con envoltorio estándar."""
    return (
        jsonify({"success": False,
                 "error": {"code": code, "message": message}}),
        status,
    )

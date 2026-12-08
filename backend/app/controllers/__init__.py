#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Capa CONTROLADOR (MVC): registro de blueprints."""

from .health_controller import bp as health_bp
from .model_controller import bp as models_bp
from .transcription_controller import bp as transcription_bp


def register_controllers(app):
    """Registra todos los controladores (blueprints) en la app Flask."""
    app.register_blueprint(health_bp, url_prefix="/api")
    app.register_blueprint(transcription_bp, url_prefix="/api")
    app.register_blueprint(models_bp, url_prefix="/api/models")

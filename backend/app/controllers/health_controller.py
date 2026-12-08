#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Controlador (MVC) de salud del servicio: GET /api/health."""

from flask import Blueprint, current_app

from ..views import ok

bp = Blueprint("health", __name__)


@bp.get("/health")
def health():
    cfg = current_app.config["ASR"]
    manager = current_app.extensions["asr_manager"]
    return ok({
        "status": "ok",
        "device": str(manager.device),
        "models": manager.status(),
        "language": cfg["LANGUAGE"],
    })

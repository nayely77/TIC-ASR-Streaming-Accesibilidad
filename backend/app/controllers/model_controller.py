#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Controlador (MVC) de gestión de modelos (la carpeta models/):

    GET  /api/models          -> estado de los slots + carpetas disponibles
    POST /api/models/upload   -> subir un ZIP con un modelo entrenado
    POST /api/models/load     -> apuntar un slot (whisper/wav2vec2) a una
                                 carpeta y cargarlo en memoria
    POST /api/models/unload   -> liberar un modelo de memoria (VRAM)

El ZIP subido se extrae de forma segura (sin rutas absolutas ni "..") en
models/<nombre>/ y después se activa con /api/models/load.
"""

import io
import os
import posixpath
import re
import shutil
import zipfile

from flask import Blueprint, current_app, request

from ..models.asr_manager import MODELOS_SOPORTADOS
from ..views import error, ok

bp = Blueprint("models", __name__)

_NOMBRE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]*$")


def _manager():
    return current_app.extensions["asr_manager"]


def _ruta_segura(miembro: str) -> bool:
    """True si la entrada del ZIP es segura (relativa, sin '..')."""
    fn = miembro.replace("\\", "/")
    if fn.startswith("/") or (len(fn) > 1 and fn[1] == ":"):
        return False
    return ".." not in fn.split("/")


@bp.get("")
@bp.get("/")
def listar():
    m = _manager()
    return ok({
        "device": str(m.device),
        "models": m.status(),
        "uploaded": m.available(),
        "models_root": m.models_root,
    })


@bp.post("/upload")
def upload():
    cfg = current_app.config["ASR"]

    archivo = request.files.get("file")
    if archivo is None:
        return error("falta el campo 'file' (multipart/form-data con el ZIP)",
                     400, code="missing_file")
    data = archivo.read()
    if not data:
        return error("el archivo está vacío", 400, code="empty_file")
    if len(data) > cfg["MAX_MODEL_MB"] * 1024 * 1024:
        return error(f"ZIP demasiado grande (máx {cfg['MAX_MODEL_MB']} MB)",
                     413, code="too_large")

    nombre = (request.form.get("name") or "").strip()
    reemplazar = (request.form.get("replace") or "").lower() in ("1", "true", "yes", "on")

    # ------------------------------------------------ validar y abrir el ZIP
    try:
        zf = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile:
        return error("el archivo no es un ZIP válido", 400, code="not_zip")

    with zf:
        infos = [i for i in zf.infolist() if not i.is_dir()]
        if not infos:
            return error("el ZIP no contiene archivos", 400, code="empty_zip")
        for i in infos:
            if not _ruta_segura(i.filename):
                return error(f"entrada insegura en el ZIP: {i.filename!r}",
                             400, code="unsafe_zip")

        # el config.json más superficial define la raíz del modelo
        configs = [i.filename.replace("\\", "/") for i in infos
                   if i.filename.replace("\\", "/").split("/")[-1] == "config.json"]
        if not configs:
            return error("el ZIP no contiene un config.json "
                         "(¿es realmente un modelo de Hugging Face?)",
                         400, code="no_config")
        raiz = posixpath.dirname(min(configs, key=lambda s: s.count("/")))

        if not nombre:
            nombre = raiz.split("/")[-1] if raiz else ""
            if not nombre:
                return error("el ZIP no tiene carpeta raíz: indica el nombre "
                             "con el campo 'name'", 400, code="name_required")
        if not _NOMBRE_RE.match(nombre):
            return error(f"nombre inválido: {nombre!r} "
                         "(usa letras, números, '.', '-' o '_')",
                         400, code="bad_name")

        destino = os.path.join(cfg["MODELS_ROOT"], nombre)
        if os.path.exists(destino):
            if not reemplazar:
                return error(f"ya existe models/{nombre}: usa replace=true "
                             "para sobreescribirlo", 400, code="exists")
            shutil.rmtree(destino)

        # ------------------------------------------------------ extraer
        os.makedirs(destino, exist_ok=True)
        limite = os.path.realpath(destino)
        extraidos = 0
        for i in infos:
            fn = i.filename.replace("\\", "/")
            rel = posixpath.relpath(fn, raiz) if raiz else fn
            if rel.startswith(".."):
                continue  # archivo fuera de la raíz elegida: se ignora
            ruta_dest = os.path.realpath(os.path.join(destino, rel))
            if not (ruta_dest == limite or ruta_dest.startswith(limite + os.sep)):
                return error(f"entrada insegura en el ZIP: {i.filename!r}",
                             400, code="unsafe_zip")
            os.makedirs(os.path.dirname(ruta_dest), exist_ok=True)
            with zf.open(i) as src, open(ruta_dest, "wb") as out:
                shutil.copyfileobj(src, out)
            extraidos += 1

    tiene_pesos = any(os.path.isfile(os.path.join(destino, w))
                      for w in ("model.safetensors", "pytorch_model.bin"))
    data_resp = {
        "folder": nombre,
        "path": destino,
        "files": extraidos,
        "has_config": True,
        "has_weights": tiene_pesos,
    }
    if not tiene_pesos:
        data_resp["warning"] = ("no se encontró model.safetensors ni "
                                "pytorch_model.bin en la raíz del modelo")
    data_resp["hint"] = (f"actívalo con: POST /api/models/load "
                         f'{{"model": "whisper"|"wav2vec2", "dir": "{nombre}"}}')
    return ok(data_resp)


@bp.post("/load")
def load():
    m = _manager()
    payload = request.get_json(silent=True) or {}

    modelo = (payload.get("model") or "").strip().lower()
    if modelo not in MODELOS_SOPORTADOS:
        return error(f"modelo inválido: {modelo!r}; usa uno de "
                     f"{list(MODELOS_SOPORTADOS)}", 400, code="invalid_model")

    try:
        m.set_dir(modelo, payload.get("dir") or "")  # "" -> recarga el actual
        m.get(modelo)                                 # carga en memoria
    except FileNotFoundError as e:
        return error(str(e), 400, code="dir_not_found")
    except Exception as e:  # noqa: BLE001
        return error(f"no se pudo cargar el modelo: {e}", 500, code="load_failed")

    return ok({"model": modelo, **m.status()[modelo]})


@bp.post("/unload")
def unload():
    m = _manager()
    payload = request.get_json(silent=True) or {}

    modelo = (payload.get("model") or "").strip().lower()
    if modelo not in MODELOS_SOPORTADOS:
        return error(f"modelo inválido: {modelo!r}; usa uno de "
                     f"{list(MODELOS_SOPORTADOS)}", 400, code="invalid_model")

    try:
        m.unload(modelo)
    except Exception as e:  # noqa: BLE001
        return error(f"no se pudo descargar el modelo: {e}", 500,
                     code="unload_failed")
    return ok({"model": modelo, **m.status()[modelo]})

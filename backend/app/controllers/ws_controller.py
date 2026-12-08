#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Controlador (MVC) de streaming: WebSocket /api/ws/transcribe.

Igual de protegido que el REST (pasa por el middleware de API key):
- clientes Python / curl : header X-API-Key o Authorization: Bearer en el
  handshake;
- navegadores            : NO pueden poner headers al abrir un WebSocket,
  así que se admite también `?api_key=...` en la URL (SOLO en /api/ws/*).

Streaming en vivo: el cliente envía trozos BINARIOS de PCM mono (a la tasa
que declare en `sample_rate`; el servidor remuestrea a 16 kHz) y mensajes
de texto JSON de control. El servidor hace pseudo-streaming: parcial de la
ventana móvil cada N segundos y final con TODO el buffer (segmentación VAD,
lotes en GPU, marcas de tiempo y diagnóstico incluidos).
"""

import json
import time

import numpy as np
from flask import request


def register_ws(app, sock):
    """Registra la ruta WebSocket en la app (llamado desde create_app)."""
    cfg = app.config["ASR"]
    manager = app.extensions["asr_manager"]
    language = cfg["LANGUAGE"] or None
    target_sr = 16000

    partial_each = int(float(cfg["PARTIAL_EVERY_S"]) * target_sr)
    window_samples = int(float(cfg["PARTIAL_WINDOW_S"]) * target_sr)
    min_samples = int(float(cfg["MIN_AUDIO_S"]) * target_sr)
    idle_timeout = float(cfg["IDLE_TIMEOUT_S"])

    @sock.route("/api/ws/transcribe")
    def ws_transcribe(ws):
        """Streaming de audio en vivo (see módulo docstring).

        Query params:
          model=whisper|wav2vec2   (default whisper)
          sample_rate=16000        (Hz del audio entrante; se remuestrea)
          format=pcm16|float32     (formato binario de los trozos)
          api_key=...              (SOLO para navegadores; en clientes
                                    Python usa el header X-API-Key)

        Cliente -> servidor:
          - frames BINARIOS con trozos PCM little-endian mono
          - texto JSON: {"type":"end"} (transcribir todo) | {"type":"reset"}

        Servidor -> cliente (text frames JSON):
          ready | partial | final | info | error
        """
        args = request.args  # contexto de la petición de handshake del WS
        modelo = (args.get("model") or "whisper").strip().lower()
        try:
            sr_entrada = int(args.get("sample_rate", target_sr))
        except ValueError:
            sr_entrada = -1
        fmt = (args.get("format") or "pcm16").strip().lower()

        def send(obj):
            ws.send(json.dumps(obj, ensure_ascii=False))

        if modelo not in ("whisper", "wav2vec2"):
            send({"type": "error",
                  "message": f"modelo inválido: {modelo!r}; usa ['whisper', 'wav2vec2']"})
            return
        if sr_entrada <= 0:
            send({"type": "error", "message": "sample_rate debe ser un entero > 0"})
            return
        if fmt not in ("pcm16", "float32"):
            send({"type": "error", "message": "format debe ser pcm16 o float32"})
            return

        send({"type": "ready", "model": modelo, "format": fmt,
              "sample_rate_entrada": sr_entrada, "sample_rate_salida": target_sr,
              "nota": "envía PCM mono a sample_rate_entrada; el servidor "
                      "lo remuestrea a 16 kHz automáticamente"})
        print(f"[ws] conexión abierta (modelo={modelo}, sr={sr_entrada}, "
              f"fmt={fmt})", flush=True)

        # buffer como lista de trozos (evita copias O(n^2) en conexiones largas)
        from ..models.audio import pcm16_to_float32, resample

        chunks, total, parcial_hasta = [], 0, 0
        ultima_actividad = time.time()

        try:
            while True:
                try:
                    msg = ws.receive(timeout=5.0)
                except Exception:  # noqa: BLE001  -> conexión cerrada
                    break
                if msg is None:  # timeout de recepción: mirar inactividad
                    if time.time() - ultima_actividad > idle_timeout:
                        send({"type": "info",
                              "message": "conexión cerrada por inactividad"})
                        break
                    continue
                ultima_actividad = time.time()

                # ------------------------------------------------ audio binario
                if isinstance(msg, (bytes, bytearray)):
                    try:
                        if fmt == "float32":
                            trozo = np.frombuffer(bytes(msg),
                                                  dtype="<f4").astype(np.float32)
                        else:
                            trozo = pcm16_to_float32(bytes(msg))
                        trozo = resample(trozo, sr_entrada, target_sr)
                    except Exception as e:  # noqa: BLE001
                        send({"type": "error", "message": f"audio ilegible: {e}"})
                        continue
                    if trozo.size == 0:
                        continue
                    chunks.append(trozo)
                    total += trozo.size

                    # parcial no bloqueante: si la GPU está ocupada, se salta
                    if (total - parcial_hasta >= partial_each
                            and total >= min_samples):
                        ventana = np.concatenate(chunks)[-window_samples:]
                        res = manager.transcribe(modelo, ventana, sr=target_sr,
                                                 language=language, block=False)
                        if res:
                            parcial_hasta = total
                            send({"type": "partial", "model": modelo,
                                  "text": res["text"],
                                  "buffer_s": round(total / target_sr, 2)})
                    continue

                # ---------------------------------------------- control (texto)
                try:
                    cmd = json.loads(msg)
                except Exception:  # noqa: BLE001
                    send({"type": "error",
                          "message": "los mensajes de texto deben ser JSON"})
                    continue
                tipo = (cmd or {}).get("type")

                if tipo == "end":
                    buffer = (np.concatenate(chunks) if chunks
                              else np.zeros(0, np.float32))
                    if buffer.size == 0:
                        send({"type": "final", "model": modelo, "text": "",
                              "duration_s": 0.0, "elapsed_s": 0.0,
                              "segments": [], "vad": {}})
                    else:
                        # el final SÍ bloquea: transcribe TODO el audio
                        # acumulado (segmentación VAD + lotes + marcas de tiempo)
                        res = manager.transcribe(modelo, buffer, sr=target_sr,
                                                 language=language)
                        send({"type": "final", "model": modelo, **res})
                    chunks, total, parcial_hasta = [], 0, 0  # lista para otra frase
                elif tipo == "reset":
                    chunks, total, parcial_hasta = [], 0, 0
                    send({"type": "info", "message": "buffer reiniciado"})
                else:
                    send({"type": "error",
                          "message": f"tipo de mensaje desconocido: {tipo!r}"})
        except Exception as e:  # noqa: BLE001
            try:
                send({"type": "error", "message": f"error interno: {e}"})
            except Exception:  # noqa: BLE001
                pass
        finally:
            print(f"[ws] conexión cerrada (modelo={modelo})", flush=True)

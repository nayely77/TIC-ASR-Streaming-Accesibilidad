#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Cliente de prueba del backend ASR (REST y WebSocket, con API key).

Ejemplos:
    python cliente_prueba.py --audio prueba.wav                          # REST, whisper
    python cliente_prueba.py --audio entrevista.mp3 --model wav2vec2     # REST, archivo largo
    python cliente_prueba.py --audio prueba.wav --ws                     # WebSocket (streaming)
    python cliente_prueba.py --audio a.wav --url http://192.168.1.10:8000 --ws

La API key se pasa con --api_key o con la variable de entorno ASR_API_KEY.
En WebSocket se envía como header X-API-Key en el handshake.
"""

import argparse
import json
import os
import sys

import numpy as np

SR = 16000


def parse_args():
    p = argparse.ArgumentParser(
        description="Prueba el backend ASR por REST o WebSocket (API key).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--audio", required=True, help="archivo de audio de prueba")
    p.add_argument("--model", default="whisper", choices=["whisper", "wav2vec2"])
    p.add_argument("--ws", action="store_true",
                   help="probar por WebSocket (streaming) en vez de REST")
    p.add_argument("--segmentos", action="store_true",
                   help="imprimir también el texto de cada segmento con su tiempo")
    p.add_argument("--api_key", default=os.environ.get("ASR_API_KEY"),
                   help="API key del backend (o variable ASR_API_KEY)")
    return p.parse_args()


def cargar_audio_16k(ruta):
    """Lee el archivo y lo convierte a float32 mono 16 kHz."""
    import soundfile as sf

    from app.models.audio import resample

    arr, sr = sf.read(ruta, dtype="float32", always_2d=True)
    return resample(arr.mean(axis=1), sr, SR)


def float_a_pcm16(arr) -> bytes:
    arr = np.clip(np.round(np.asarray(arr, np.float32) * 32768.0),
                  -32768, 32767)
    return arr.astype("<i2").tobytes()


def probar_rest(base, modelo, ruta_audio, api_key, segmentos=False):
    import requests

    headers = {"X-API-Key": api_key}

    r = requests.get(f"{base}/api/health", headers=headers, timeout=30)
    if r.status_code != 200:
        sys.exit(f"[ERROR {r.status_code}] {r.text}")
    salud = r.json()["data"]
    print(f"[salud] device={salud['device']} | " + " | ".join(
        f"{n}: {'cargado' if m['loaded'] else 'no cargado'}"
        for n, m in salud["models"].items()))

    with open(ruta_audio, "rb") as f:
        r = requests.post(f"{base}/api/transcribe", headers=headers,
                          files={"file": f}, data={"model": modelo},
                          timeout=3600)
    cuerpo = r.json()
    if not cuerpo.get("success"):
        sys.exit(f"[ERROR {r.status_code}] {cuerpo.get('error')}")

    d = cuerpo["data"]
    segs = d.get("segments") or []
    print(f"[REST | {d['model']}] audio={d['duration_s']}s "
          f"inferencia={d['elapsed_s']}s | {len(segs)} segmento(s)")
    print(f"  texto: {d['text']}")
    _imprimir_segmentos(segs, segmentos)


def probar_ws(base, modelo, ruta_audio, api_key, segmentos=False):
    import websocket  # pip install websocket-client

    ws_url = (base.replace("https://", "wss://").replace("http://", "ws://")
              + f"/api/ws/transcribe?model={modelo}&sample_rate={SR}&format=pcm16")
    print(f"[WS] conectando a {ws_url}")
    ws = websocket.create_connection(
        ws_url, timeout=1800, header=[f"X-API-Key: {api_key}"])

    audio = cargar_audio_16k(ruta_audio)
    bloque = SR  # 1 s de audio por mensaje
    for i in range(0, audio.size, bloque):
        ws.send_binary(float_a_pcm16(audio[i: i + bloque]))
    print(f"[WS] enviados {audio.size / SR:.1f} s de audio; pidiendo final...")
    ws.send(json.dumps({"type": "end"}))

    segs = []
    while True:
        m = json.loads(ws.recv())
        if m["type"] == "ready":
            print(f"[WS] servidor listo (model={m['model']})")
        elif m["type"] == "partial":
            print(f"  [parcial {m['buffer_s']}s] {m['text']}")
        elif m["type"] == "final":
            segs = m.get("segments") or []
            print(f"[WS | {m['model']}] audio={m['duration_s']}s "
                  f"inferencia={m['elapsed_s']}s | {len(segs)} segmento(s)")
            print(f"  texto: {m['text']}")
            break
        elif m["type"] == "error":
            print(f"  [error] {m['message']}")
            sys.exit(1)
    ws.close()
    _imprimir_segmentos(segs, segmentos)


def _imprimir_segmentos(segs, activo):
    if activo and len(segs) > 1:
        print("\n  --- segmentos (VAD por silencios) ---")
        for s in segs:
            ini = f"{int(s['start'] // 60):02d}:{int(s['start'] % 60):02d}"
            fin = f"{int(s['end'] // 60):02d}:{int(s['end'] % 60):02d}"
            print(f"  [{ini} -> {fin}] {s['text']}")


if __name__ == "__main__":
    args = parse_args()
    if not args.api_key:
        sys.exit("[ERROR] Falta la API key: usa --api_key XXX o exporta ASR_API_KEY.\n"
                 "         La clave se imprime al arrancar run.py "
                 "(o está en secrets/api_key.txt).")
    if not os.path.isfile(args.audio):
        sys.exit(f"[ERROR] No existe el archivo: {args.audio}")
    base = args.url.rstrip("/")
    if args.ws:
        probar_ws(base, args.model, args.audio, args.api_key, args.segmentos)
    else:
        probar_rest(base, args.model, args.audio, args.api_key, args.segmentos)

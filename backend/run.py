#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Punto de arranque del backend ASR (MVC + REST).

    python run.py                                  # defaults
    python run.py --port 8080 --device cuda:0
    python run.py --api_key miclave --lazy

Producción (1 solo worker: los modelos viven dentro del proceso):

    gunicorn --workers 1 --threads 16 --timeout 0 -b 0.0.0.0:8000 "app:create_app()"
"""

import argparse
import os

from app import create_app


def parse_args():
    p = argparse.ArgumentParser(
        description="Backend ASR REST (MVC) - Whisper + Wav2Vec2 refinados.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--host", default=os.environ.get("ASR_HOST", "0.0.0.0"))
    p.add_argument("--port", type=int,
                   default=int(os.environ.get("ASR_PORT", 8000)))
    p.add_argument("--whisper_dir",
                   default=os.environ.get("ASR_WHISPER_DIR"),
                   help="carpeta del modelo Whisper refinado")
    p.add_argument("--wav2vec2_dir",
                   default=os.environ.get("ASR_WAV2VEC2_DIR"),
                   help="carpeta del modelo Wav2Vec2 refinado")
    p.add_argument("--models_root",
                   default=os.environ.get("ASR_MODELS_ROOT"),
                   help="carpeta donde se suben/alojan los modelos (default: ./models)")
    p.add_argument("--device", default=os.environ.get("ASR_DEVICE"),
                   help="cuda | cpu | cuda:0 (default: automático)")
    p.add_argument("--language", default=os.environ.get("ASR_LANGUAGE"),
                   help="idioma forzado en Whisper ('' para no forzar)")
    p.add_argument("--api_key", default=os.environ.get("ASR_API_KEY"),
                   help="API key para los endpoints (si no, se genera/guarda en secrets/)")
    p.add_argument("--batch_size", type=int,
                   default=int(os.environ.get("ASR_BATCH_SIZE", 4)),
                   help="segmentos por lote en GPU para audios largos")
    p.add_argument("--segment_max_s", type=float,
                   default=float(os.environ.get("ASR_SEGMENT_MAX_S", 20.0)),
                   help="duración máxima de segmento al trocear audios largos")
    p.add_argument("--vad", default=os.environ.get("ASR_VAD", "auto"),
                   choices=["auto", "silero", "energy"],
                   help="detector de voz: auto usa silero-vad si está instalado")
    p.add_argument("--min_voiced", type=float,
                   default=float(os.environ.get("ASR_MIN_VOICED", 0.05)),
                   help="anti-alucinación: descarta segmentos con menos fracción "
                        "de voz real (0 desactiva)")
    p.add_argument("--ctc_min_conf", type=float,
                   default=float(os.environ.get("ASR_CTC_MIN_CONF", 0.5)),
                   help="anti-alucinación: confianza CTC mínima de wav2vec2 "
                        "para aceptar texto (0 desactiva)")
    p.add_argument("--no_text_filters", action="store_true",
                   help="anti-alucinación: desactiva los filtros de texto "
                        "(bucles, frases de subtítulos, basura corta)")
    p.add_argument("--partial_every_s", type=float,
                   default=float(os.environ.get("ASR_PARTIAL_EVERY_S", 1.5)),
                   help="WS: parcial cada N segundos de audio nuevo")
    p.add_argument("--partial_window_s", type=float,
                   default=float(os.environ.get("ASR_PARTIAL_WINDOW_S", 15.0)),
                   help="WS: ventana móvil transcrita en los parciales")
    p.add_argument("--lazy", action="store_true",
                   help="no precargar los modelos al arrancar")
    return p.parse_args()


def main():
    args = parse_args()
    app = create_app(config={
        "HOST": args.host, "PORT": args.port,
        "WHISPER_DIR": args.whisper_dir,
        "WAV2VEC2_DIR": args.wav2vec2_dir,
        "MODELS_ROOT": args.models_root,
        "DEVICE": args.device,
        "LANGUAGE": args.language,
        "API_KEY": args.api_key,
        "BATCH_SIZE": args.batch_size,
        "SEGMENT_MAX_S": args.segment_max_s,
        "VAD": args.vad,
        "MIN_VOICED": args.min_voiced,
        "CTC_MIN_CONF": args.ctc_min_conf,
        "TEXT_FILTERS": not args.no_text_filters,
        "PARTIAL_EVERY_S": args.partial_every_s,
        "PARTIAL_WINDOW_S": args.partial_window_s,
        "LAZY": args.lazy,
    })
    cfg = app.config["ASR"]

    print("=" * 78)
    print(" Backend ASR - REST + MVC (Whisper + Wav2Vec2 refinados)")
    print(f"   Demo web      : http://{args.host}:{args.port}/")
    print(f"   Consola React : http://{args.host}:{args.port}/static/asr-react.html"
          "  (Whisper + Wav2Vec2 en vivo, cada uno con su WebSocket)")
    print(f"   Salud         : GET  http://{args.host}:{args.port}/api/health")
    print(f"   Transcribir   : POST http://{args.host}:{args.port}/api/transcribe")
    if cfg.get("WS_ENABLED"):
        print(f"   Streaming     : WS   ws://{args.host}:{args.port}/api/ws/transcribe?model=whisper&api_key=...")
    print(f"   Modelos       : GET  http://{args.host}:{args.port}/api/models")
    print(f"   Subir modelo  : POST http://{args.host}:{args.port}/api/models/upload")
    print(f"   Cargar modelo : POST http://{args.host}:{args.port}/api/models/load")
    print(f"   Carpeta models: {cfg['MODELS_ROOT']}")
    print(f"   Whisper dir   : {cfg['WHISPER_DIR']}")
    print(f"   Wav2Vec2 dir  : {cfg['WAV2VEC2_DIR']}")
    print(f"   Audios largos : VAD {cfg['VAD']} (silero si está instalada), "
          f"segmentos <= {cfg['SEGMENT_MAX_S']} s, lotes de {cfg['BATCH_SIZE']}")
    print(f"   Calidad       : min_voiced {cfg['MIN_VOICED']} | ctc_min_conf "
          f"{cfg['CTC_MIN_CONF']} | filtros de texto {'sí' if cfg['TEXT_FILTERS'] else 'NO'}")
    print(f"   WebSocket     : {'activo en /api/ws/transcribe' if cfg.get('WS_ENABLED') else 'NO (instala flask-sock simple-websocket)'}"
          f" | parcial cada {cfg['PARTIAL_EVERY_S']} s, ventana {cfg['PARTIAL_WINDOW_S']} s")
    print("-" * 78)
    print(f"   API KEY       : {cfg['API_KEY']}")
    print("   (guárdala: TODOS los endpoints /api/* la exigen)")
    print("-" * 78)
    print(' Ejemplo rápido:')
    print(f'   curl -H "X-API-Key: {cfg["API_KEY"]}" \\')
    print(f'        -F "file=@prueba.wav" -F "model=whisper" \\')
    print(f'        http://{args.host}:{args.port}/api/transcribe')
    print("=" * 78)

    app.run(host=args.host, port=args.port, threaded=True, debug=False)


if __name__ == "__main__":
    main()

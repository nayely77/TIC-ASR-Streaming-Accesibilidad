#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Capa MODELO (MVC): gestión de los modelos ASR refinados.

ModelManager carga UNA sola vez cada modelo (Whisper y Wav2Vec2), permite
recargarlos/apuntarlos a otras carpetas (modelos subidos por API) y sirve
la inferencia de forma thread-safe: en GPU solo se ejecuta UNA inferencia
a la vez (lock global); el resto de peticiones esperan su turno.

AUDIOS LARGOS (> 1 min): el audio se normaliza (DC + pico) y se segmenta
por silencios reales (VAD: Silero-VAD si está instalada, si no energía en
banda de voz 80-3800 Hz; ver audio.speech_segments) ANTES de inferir.
Así ningún trozo corta palabras por la mitad, los trozos se mantienen
cortos (~12 s, que es lo que ambos modelos vieron en Common Voice) y las
pausas largas no se transcriben (menos alucinaciones tipo "obeebeeeeaueeee",
típicas de Wav2Vec2 cuando traga silencio/ruido o medias palabras).
Cada segmento se transcribe entero y la respuesta incluye marcas de tiempo
por segmento y diagnóstico (VAD usada, % de voz detectada, saturación).
En GPU, los segmentos se procesan EN LOTES (batch_size) para acelerar.

Detalles de precisión:
- Whisper se carga en fp16 (rápido y estable en GPU).
- Wav2Vec2 se deja en fp32 y se infiere con autocast fp16: sus capas de
  normalización producen NaN si se cargan directamente en fp16.
"""

import os
import threading
import time

import numpy as np

from .audio import (clipping_fraction, fraccion_voz, normalize_audio,
                    pad_to_min, speech_segments)
from .quality import arma_segmentos

MODELOS_SOPORTADOS = ("whisper", "wav2vec2")


class ModelManager:
    """Carga, recarga y sirve los dos modelos refinados (thread-safe)."""

    def __init__(self, whisper_dir, wav2vec2_dir, device=None, models_root="./models",
                 batch_size=1, segment_target_s=12.0, segment_max_s=20.0,
                 segment_gap_s=0.6, vad="auto", min_voiced=0.05,
                 ctc_min_conf=0.5, text_filters=True):
        self.dirs = {"whisper": os.path.abspath(whisper_dir),
                     "wav2vec2": os.path.abspath(wav2vec2_dir)}
        self.models_root = os.path.abspath(models_root)
        self.device = self._resolver_device(device)
        self.batch_size = max(1, int(batch_size))
        self.segment_target_s = float(segment_target_s)
        self.segment_max_s = float(segment_max_s)
        self.segment_gap_s = float(segment_gap_s)
        self.vad = (vad or "auto").strip().lower()
        if self.vad not in ("auto", "silero", "energy"):
            self.vad = "auto"
        # --- capa anti-alucinaciones ---
        self.min_voiced = float(min_voiced)      # 0 desactiva la puerta de voz
        self.ctc_min_conf = float(ctc_min_conf)  # 0 desactiva la confianza CTC
        self.text_filters = bool(text_filters)   # bucles/subtítulos/basura
        self._pipes = {}
        self._carga_locks = {m: threading.Lock() for m in MODELOS_SOPORTADOS}
        self._infer_lock = threading.Lock()
        self._gen_validos = {}  # params generate() válidos por modelo (cache)

    # ------------------------------------------------------------ arranque --
    @staticmethod
    def _resolver_device(device):
        if device:
            return device
        try:
            import torch
            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"

    def preload_all(self):
        """Carga ambos modelos (llamar en un hilo al arrancar el servidor)."""
        for nombre in MODELOS_SOPORTADOS:
            try:
                self.get(nombre)
            except Exception as e:  # noqa: BLE001
                print(f"[modelos] ERROR cargando '{nombre}': {e}", flush=True)

    def status(self):
        """Estado de los dos 'slots' de modelo (para GET /api/models)."""
        return {
            m: {"loaded": m in self._pipes,
                "path": self.dirs[m],
                "exists": os.path.isdir(self.dirs[m])}
            for m in MODELOS_SOPORTADOS
        }

    def available(self):
        """Carpetas de modelo disponibles en la raíz de modelos subidos."""
        salida = []
        if os.path.isdir(self.models_root):
            for nombre in sorted(os.listdir(self.models_root)):
                ruta = os.path.join(self.models_root, nombre)
                if not os.path.isdir(ruta):
                    continue
                salida.append({
                    "name": nombre,
                    "path": ruta,
                    "has_config": os.path.isfile(os.path.join(ruta, "config.json")),
                    "has_weights": any(
                        os.path.isfile(os.path.join(ruta, w))
                        for w in ("model.safetensors", "pytorch_model.bin")
                    ),
                })
        return salida

    # -------------------------------------------------------------- gestión --
    def get(self, nombre):
        """Devuelve el pipeline del modelo, cargándolo la primera vez."""
        if nombre not in MODELOS_SOPORTADOS:
            raise ValueError(
                f"modelo no soportado: {nombre!r} (usa {MODELOS_SOPORTADOS})"
            )
        if nombre in self._pipes:
            return self._pipes[nombre]
        with self._carga_locks[nombre]:
            if nombre in self._pipes:  # otro hilo lo cargó mientras esperábamos
                return self._pipes[nombre]
            ruta = self.dirs[nombre]
            if not os.path.isdir(ruta):
                raise FileNotFoundError(
                    f"No encuentro la carpeta del modelo '{nombre}': {ruta}\n"
                    "Sube el modelo con POST /api/models/upload o copia la carpeta "
                    "a la carpeta 'models/' del proyecto."
                )
            import torch
            from transformers import pipeline

            print(f"[modelos] Cargando '{nombre}' desde {ruta} ...", flush=True)
            t0 = time.time()
            kwargs = {"model": ruta, "device": self.device}
            if nombre == "whisper" and str(self.device).startswith("cuda"):
                kwargs["torch_dtype"] = torch.float16
            self._pipes[nombre] = pipeline("automatic-speech-recognition", **kwargs)
            print(f"[modelos] '{nombre}' listo en {time.time() - t0:.1f} s "
                  f"(device={self.device})", flush=True)
        return self._pipes[nombre]

    def unload(self, nombre):
        """Libera un modelo de memoria (VRAM)."""
        if nombre not in MODELOS_SOPORTADOS:
            raise ValueError(
                f"modelo no soportado: {nombre!r} (usa {MODELOS_SOPORTADOS})"
            )
        with self._infer_lock:  # espera a que termine cualquier inferencia
            self._pipes.pop(nombre, None)
            self._gen_validos.pop(nombre, None)

    def set_dir(self, nombre, ruta):
        """Apunta un slot a otra carpeta de modelo y lo descarga de memoria.

        `ruta` puede ser absoluta o relativa a la raíz de modelos (models/).
        Lanza FileNotFoundError si la carpeta no existe.
        """
        if nombre not in MODELOS_SOPORTADOS:
            raise ValueError(
                f"modelo no soportado: {nombre!r} (usa {MODELOS_SOPORTADOS})"
            )
        ruta = (ruta or "").strip()
        candidatas = [ruta, os.path.join(self.models_root, ruta)]
        resuelta = next((os.path.abspath(c) for c in candidatas
                         if c and os.path.isdir(c)), None)
        if resuelta is None:
            raise FileNotFoundError(
                f"no existe la carpeta del modelo: {ruta!r} "
                f"(se buscó tal cual y dentro de {self.models_root})"
            )
        self.unload(nombre)
        self.dirs[nombre] = resuelta

    # ----------------------------------------------------------- inferencia --
    def _inferir(self, nombre, pipe, trozos, kwargs):
        """Transcribe una lista de trozos; agrupa en lotes si es seguro.

        Wav2Vec2 solo se agrupa si su feature_extractor tiene
        return_attention_mask=True (sin él, el padding del lote corrompería
        la salida silenciosamente); si el lote falla, cae a secuencial.
        """
        import torch
        cuda = str(self.device).startswith("cuda")
        autocast = nombre == "wav2vec2" and cuda
        bs = self.batch_size if (cuda and len(trozos) > 1) else 1

        if nombre == "wav2vec2" and bs > 1:
            fe = getattr(pipe, "feature_extractor", None)
            if not getattr(fe, "return_attention_mask", False):
                bs = 1  # sin attention_mask el padding por lotes no es seguro

        if bs > 1:
            try:
                if autocast:
                    with torch.autocast("cuda", dtype=torch.float16):
                        outs = pipe(trozos, batch_size=bs, **kwargs)
                else:
                    outs = pipe(trozos, batch_size=bs, **kwargs)
                return [(o["text"] or "") for o in outs]
            except Exception as e:  # noqa: BLE001
                print(f"[modelos] lote falló ({e}); sigo secuencial", flush=True)

        textos = []
        for t in trozos:
            if autocast:
                with torch.autocast("cuda", dtype=torch.float16):
                    out = pipe(t, **kwargs)
            else:
                out = pipe(t, **kwargs)
            textos.append(out["text"] or "")
        return textos

    # ------------------------------------------ anti-alucinaciones (Whisper) --
    def _gen_kwargs_whisper(self, pipe, language=None):
        """generate_kwargs anti-bucle para Whisper, filtrados por versión.

        - temperature (escalera): si la decodificación a 0.0 falla los
          umbrales (bucle, baja probabilidad), reintenta más caliente.
        - compression_ratio_threshold: detecta texto repetido en bucle.
        - logprob_threshold + no_speech_threshold: si el modelo cree que el
          trozo es silencio/no-habla, lo deja VACÍO en vez de inventar texto.
        - condition_on_prev_tokens=False: no arrastra el contexto anterior
          (fuente clásica de alucinaciones encadenadas).

        Los parámetros que la versión de transformers instalada no soporte
        se eliminan automáticamente (inspeccionando la firma de generate()),
        así no hay TypeError en ejecución.
        """
        gen = {
            "task": "transcribe",
            "temperature": (0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
            "compression_ratio_threshold": 2.4,
            "logprob_threshold": -1.0,
            "no_speech_threshold": 0.6,
            "condition_on_prev_tokens": False,
        }
        if language:
            gen["language"] = language
        if "whisper" not in self._gen_validos:
            import inspect

            try:
                validos = set(inspect.signature(
                    pipe.model.generate).parameters)
            except (TypeError, ValueError):
                validos = set(gen)  # no se pudo inspeccionar: no filtrar
            self._gen_validos["whisper"] = validos
        return {k: v for k, v in gen.items() if k in self._gen_validos["whisper"]}

    # ------------------------------------- anti-alucinaciones (Wav2Vec2 CTC) --
    def _inferir_wav2vec2(self, pipe, trozos):
        """Inferencia CTC directa que TAMBIÉN devuelve una confianza 0-1.

        La confianza es la probabilidad media del token más probable por
        frame (CTC): voz clara ~0.8-0.95, audio fuera de dominio o ruido
        ~0.2-0.5. Con ella el manager puede CALLARSE en vez de emitir el
        "obeebeeeeaueeee" de siempre.

        Devuelve [(texto, confianza)] en el MISMO orden que `trozos`.
        Si algo falla, transcribe() cae al pipeline clásico (conf=None).
        """
        import torch

        fe, tok = pipe.feature_extractor, pipe.tokenizer
        usar_mask = bool(getattr(fe, "return_attention_mask", False))
        cuda = str(self.device).startswith("cuda")
        bs = self.batch_size if (cuda and len(trozos) > 1) else 1

        salida = []
        for i in range(0, len(trozos), bs):
            lote = trozos[i:i + bs]
            if usar_mask:
                enc = fe(lote, sampling_rate=16000, padding="longest",
                         return_attention_mask=True, return_tensors="pt")
            else:
                enc = fe(lote, sampling_rate=16000, padding="longest",
                         return_tensors="pt")
            enc = {k: v.to(self.device) for k, v in enc.items()}
            with torch.no_grad():
                if cuda:
                    with torch.autocast("cuda", dtype=torch.float16):
                        logits = pipe.model(**enc).logits
                else:
                    logits = pipe.model(**enc).logits
            probs = logits.float().softmax(dim=-1)
            conf_f, ids = probs.max(dim=-1)          # (B, T)
            mask = enc.get("attention_mask")
            ids_lote, confs = [], []
            for b in range(len(lote)):
                if mask is not None:
                    m = mask[b].bool()
                    conf = (float(conf_f[b][m].mean()) if bool(m.any())
                            else 0.0)
                    seq = ids[b][m].tolist()
                else:
                    conf = float(conf_f[b].mean())
                    seq = ids[b].tolist()
                ids_lote.append(seq)
                confs.append(conf)
            textos = tok.batch_decode(ids_lote, skip_special_tokens=True)
            salida.extend(zip(textos, confs))
        return salida

    def transcribe(self, nombre, audio, sr=16000, language=None, block=True):
        """Transcribe `audio` (np.float32 mono a `sr` Hz), largo que sea.

        Devuelve {"text", "duration_s", "elapsed_s", "segments", "vad",
        "quality"} donde segments es [{"start", "end", "text", "conf"?,
        "nota"?}] y quality resume los descartes anti-alucinación
        (sin voz / confianza baja / texto filtrado).
        Con block=False y la GPU ocupada devuelve None (parciales del
        WebSocket: mejor saltárselo que bloquear el stream).
        """
        audio = np.asarray(audio, dtype=np.float32)
        if audio.size == 0:
            return {"text": "", "duration_s": 0.0, "elapsed_s": 0.0,
                    "segments": [], "vad": {}}
        dur_s = audio.size / sr
        pipe = self.get(nombre)  # la 1ª llamada espera la carga del modelo

        # diagnóstico de entrada + limpieza (DC, ganancia consistente)
        clip_frac = clipping_fraction(audio)
        audio = normalize_audio(audio)

        if not self._infer_lock.acquire(blocking=block):
            return None  # GPU ocupada y bloqueo no pedido: parcial omitido
        try:
            t0 = time.time()
            stats = {"voiced_skip": 0, "low_conf": 0, "text_filtered": 0}

            # 1) segmentar por silencios reales (la clave para > 1 min)
            segs, vad_info = speech_segments(
                audio, sr,
                target_s=self.segment_target_s,
                max_s=self.segment_max_s,
                gap_s=self.segment_gap_s,
                vad=self.vad,
                return_info=True,
            )
            if clip_frac > 0.01:
                print(f"[modelos] AVISO: audio saturado ({clip_frac * 100:.1f}% "
                      "de muestras clipeadas); la calidad puede bajar", flush=True)
            if dur_s > 20 or len(segs) > 1:
                print(f"[modelos] {dur_s:.1f} s | voz {vad_info['speech_ratio'] * 100:.0f}% "
                      f"| VAD {vad_info['vad']} | {len(segs)} segmentos", flush=True)

            # 2) puerta de voz por segmento: música/hum/ruido NO se infieren
            #    (eso es justo lo que genera alucinaciones; mejor callarse)
            utiles = [True] * len(segs)
            if self.min_voiced > 0:
                for i, (a, b) in enumerate(segs):
                    if fraccion_voz(audio[a:b], sr) < self.min_voiced:
                        utiles[i] = False
                        stats["voiced_skip"] += 1
            trozos = [audio[a:b] for (a, b), u in zip(segs, utiles) if u]

            # 3) inferir solo los segmentos con voz real (lotes en GPU)
            textos, confs = [], []
            if trozos:
                if nombre == "whisper":
                    kwargs = {"chunk_length_s": 30,
                              "generate_kwargs": self._gen_kwargs_whisper(
                                  pipe, language)}
                    textos = self._inferir(nombre, pipe, trozos, kwargs)
                    confs = [None] * len(textos)
                else:
                    trozos = [pad_to_min(t, sr, min_s=0.5) for t in trozos]
                    try:
                        pares = self._inferir_wav2vec2(pipe, trozos)
                    except Exception as e:  # noqa: BLE001 -> ruta clásica
                        print(f"[modelos] inferencia directa falló ({e}); "
                              "uso pipeline sin confianza", flush=True)
                        pares = [(t.lower(), None) for t in
                                 self._inferir(nombre, pipe, trozos, {})]
                    textos = [t.lower() for t, _ in pares]
                    confs = [c for _, c in pares]

            # repartir resultados a la longitud completa de la VAD
            textos_full = [""] * len(segs)
            confs_full = [None] * len(segs)
            j = 0
            for i, u in enumerate(utiles):
                if u:
                    textos_full[i] = textos[j]
                    confs_full[i] = confs[j]
                    j += 1

            # 4) filtros de texto + ensamblado con notas y diagnóstico
            segments, texto = arma_segmentos(
                segs, textos_full, confs_full, utiles, sr,
                text_filters=self.text_filters,
                ctc_min_conf=self.ctc_min_conf,
                stats=stats,
            )
            if stats["voiced_skip"] or stats["low_conf"] or stats["text_filtered"]:
                print(f"[calidad] descartados: sin voz {stats['voiced_skip']}"
                      f" | baja conf {stats['low_conf']}"
                      f" | texto {stats['text_filtered']}", flush=True)
            return {
                "text": texto,
                "duration_s": round(dur_s, 3),
                "elapsed_s": round(time.time() - t0, 3),
                "segments": segments,
                "vad": {
                    "method": vad_info["vad"],
                    "speech_ratio": round(vad_info["speech_ratio"], 3),
                    "num_segments": len(segs),
                    "clipped_fraction": round(clip_frac, 4),
                },
                "quality": stats,
            }
        finally:
            self._infer_lock.release()

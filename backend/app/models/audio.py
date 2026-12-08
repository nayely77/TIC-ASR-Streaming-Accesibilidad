#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Utilidades de audio del backend ASR.

Todo el pipeline interno trabaja con numpy float32 mono a 16 kHz
(TARGET_SR), que es lo que esperan Whisper y Wav2Vec2.

Incluye:

- normalización de entrada (quitar DC + pico consistente): imprescindible
  para que el VAD y el CTC de Wav2Vec2 se comporten igual con audios
  grabados bajos, fuertes o con offset;
- segmentación por silencios (VAD) para transcribir archivos largos
  (> 1 min) sin cortar palabras a la mitad.

La VAD tiene dos motores:

1. "silero": red neuronal Silero-VAD (MUY recomendable, detecta voz y
   ignora música/ruido). Opcional:  pip install silero-vad
2. "energy" : energía (RMS) medida SOLO en la banda de voz 80-3800 Hz
   con umbral adaptativo por percentiles y limpieza morfológica. Es el
   fallback automático si silero-vad no está instalado.

Con "auto" se usa silero si está disponible y energía si no.
"""

import io
import os
import shutil
import subprocess
import tempfile

import numpy as np

TARGET_SR = 16000

# Banda de frecuencia donde vive la voz humana (Hz). Fuera de ella: hum de
# red, ventiladores, chasquidos... que confunden a una VAD de energía.
VOZ_LO_HZ = 80.0
VOZ_HI_HZ = 3800.0


# ------------------------------------------------------------- PCM en WS --
def pcm16_to_float32(data: bytes) -> np.ndarray:
    """bytes PCM 16-bit little-endian -> float32 en [-1, 1]."""
    if not data:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0


def float32_to_pcm16(arr) -> bytes:
    """float32 -> bytes PCM 16-bit little-endian (para clientes de prueba)."""
    arr = np.clip(np.round(np.asarray(arr, dtype=np.float32) * 32768.0),
                  -32768, 32767)
    return arr.astype("<i2").tobytes()


# ------------------------------------------------------------- remuestreo --
def resample(arr, sr_in: int, sr_out: int = TARGET_SR) -> np.ndarray:
    """Remuestrea audio mono. Usa torchaudio si está disponible; si no,
    interpolación lineal (suficiente para voz)."""
    arr = np.asarray(arr, dtype=np.float32)
    if arr.size == 0 or int(sr_in) == int(sr_out):
        return arr
    try:
        import torch
        import torchaudio

        t = torch.from_numpy(np.ascontiguousarray(arr))
        out = torchaudio.functional.resample(t, int(sr_in), int(sr_out))
        return out.numpy().astype(np.float32, copy=False)
    except Exception:  # sin torch/torchaudio -> fallback numpy
        n_out = max(1, int(round(arr.size * sr_out / sr_in)))
        xp = np.arange(arr.size, dtype=np.float64)
        x = np.linspace(0.0, arr.size - 1, n_out)
        return np.interp(x, xp, arr.astype(np.float64)).astype(np.float32)


# ------------------------------------------------------------ normalizar --
def normalize_audio(arr, target_peak: float = 0.95) -> np.ndarray:
    """Limpieza básica ANTES de segmentar/inferir.

    1) Quita el offset DC (algunos grabadores dejan la onda desplazada).
    2) Normaliza el pico a ~0.95: audios grabados muy bajos (pico 0.05)
       producen segmentaciones VAD pobres y salidas CTC degradadas; los
       modelos (Whisper y Wav2Vec2) normalizan después por su cuenta, así
       que esto es seguro y solo mejora la consistencia.

    No comprime ni cambia el contenido: es una ganancia constante.
    """
    arr = np.asarray(arr, dtype=np.float32)
    if arr.size == 0:
        return arr
    arr = arr - float(arr.mean())
    pico = float(np.max(np.abs(arr)))
    if pico > 1e-6:
        arr = arr * (float(target_peak) / pico)
    return arr


def clipping_fraction(arr) -> float:
    """Fracción de muestras saturadas (|x| > 0.99): audio dañado de origen."""
    arr = np.asarray(arr, dtype=np.float32)
    if arr.size == 0:
        return 0.0
    return float(np.mean(np.abs(arr) > 0.99))


# -------------------------------------------------------- carga de archivos --
def load_audio_bytes(data: bytes, sr: int = TARGET_SR) -> np.ndarray:
    """Decodifica los bytes de un archivo de audio (wav/flac/ogg/mp3/webm/m4a)
    a float32 mono 16 kHz.

    Estrategia: soundfile primero (wav/flac/ogg/mp3 con libsndfile >= 1.1);
    si falla, ffmpeg por subprocess (webm, m4a, contenedores raros).
    Lanza ValueError/Exception si no se puede decodificar.
    """
    import soundfile as sf

    # 1) soundfile directo desde memoria
    try:
        arr, sr_in = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
        return resample(arr.mean(axis=1), sr_in, sr)
    except Exception:
        pass

    # 2) ffmpeg -> wav mono 16 kHz por stdout
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise ValueError(
            "formato no soportado por soundfile y ffmpeg no está instalado "
            "(instálalo o sube el audio como WAV/FLAC 16 kHz mono)"
        )
    tmp_in = None
    try:
        with tempfile.NamedTemporaryFile(prefix="asr_", suffix=".bin",
                                         delete=False) as f:
            f.write(data)
            tmp_in = f.name
        proc = subprocess.run(
            [ffmpeg, "-v", "error", "-y", "-i", tmp_in,
             "-ac", "1", "-ar", str(sr), "-f", "wav", "pipe:1"],
            capture_output=True, timeout=180,
        )
        if proc.returncode != 0 or not proc.stdout:
            raise ValueError("ffmpeg no pudo decodificar el audio (¿formato soportado?)")
        arr, _ = sf.read(io.BytesIO(proc.stdout), dtype="float32", always_2d=True)
        return arr.mean(axis=1)
    finally:
        if tmp_in and os.path.exists(tmp_in):
            os.unlink(tmp_in)


# ------------------------------------------------ segmentación por silencios --
def pad_to_min(arr, sr: int, min_s: float = 0.5) -> np.ndarray:
    """Rellena con silencio hasta `min_s` (Wav2Vec2 necesita >= ~0.4 s)."""
    faltan = int(min_s * sr) - arr.size
    if faltan > 0:
        return np.concatenate([np.asarray(arr, np.float32),
                               np.zeros(faltan, np.float32)])
    return np.asarray(arr, np.float32)


def _frame_rms(arr: np.ndarray, win: int, hop: int) -> np.ndarray:
    """RMS por ventanas usando cumsum en float64 (barato y estable)."""
    n = int(arr.size)
    nf = 1 + max(0, (n - win) // hop)
    if nf <= 0:
        return np.zeros(0, dtype=np.float64)
    cs = np.concatenate(([0.0], np.cumsum(arr.astype(np.float64) ** 2)))
    ini = np.arange(nf) * hop
    energia = (cs[ini + win] - cs[ini]) / win
    return np.sqrt(np.maximum(energia, 0.0))


def _bandpass(arr: np.ndarray, sr: int,
              lo: float = VOZ_LO_HZ, hi: float = VOZ_HI_HZ) -> np.ndarray:
    """Filtro pasa-banda por FFT: conserva solo la banda de voz.

    Elimina el hum de red (50/60 Hz), ventiladores y siseos agudos ANTES
    de medir energía para la VAD. Coste O(n log n): ~1 s por cada 10 min
    de audio; el audio original que va al modelo NO se filtra.
    """
    n = int(arr.size)
    if n < 32:
        return arr.astype(np.float64)
    X = np.fft.rfft(arr)
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    X[(freqs < lo) | (freqs > hi)] = 0.0
    return np.fft.irfft(X, n)


def _runs(mask: np.ndarray):
    """[(ini, fin)] de tramos True consecutivos (índices de frame)."""
    pasos = np.diff(np.concatenate(([0], mask.astype(np.int8), [0])))
    sube = np.flatnonzero(pasos == 1)
    baja = np.flatnonzero(pasos == -1)
    return [(int(a), int(b)) for a, b in zip(sube, baja)]


# --- Silero-VAD (opcional, MUY superior a la energía) ----------------------
def silero_disponible() -> bool:
    """True si el paquete 'silero-vad' está instalado (pip install silero-vad)."""
    try:
        import silero_vad  # noqa: F401
        return True
    except Exception:
        return False


_SILERO_CACHE = {"model": None}


def _silero_speech(arr: np.ndarray, sr: int):
    """Tramos de voz [(a, b) en MUESTRAS] según Silero-VAD."""
    import torch
    from silero_vad import load_silero_vad, get_speech_timestamps

    if _SILERO_CACHE["model"] is None:
        _SILERO_CACHE["model"] = load_silero_vad()
    modelo = _SILERO_CACHE["model"]
    wav = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32))
    ts = get_speech_timestamps(wav, modelo, sampling_rate=int(sr))
    return [(int(t["start"]), int(t["end"])) for t in ts]


def _voz_por_energia(rms: np.ndarray):
    """Máscara de frames con voz a partir del RMS en banda de voz.

    Umbral adaptativo por percentiles (funciona con grabaciones bajitas o
    con ruido de fondo) + apertura morfológica (elimina picos de ruido
    aislados sin encoger los bordes de las palabras).
    """
    if rms.size == 0:
        return np.zeros(0, dtype=bool)
    p20 = float(np.percentile(rms, 20))
    p95 = float(np.percentile(rms, 95))
    if p95 <= 1e-7:  # silencio total
        return np.zeros(rms.size, dtype=bool)
    # voz = al menos -16 dB respecto al pico de banda de voz y > 2.5x el piso
    umbral = max(p20 * 2.5, p95 * 10.0 ** (-16.0 / 20.0), 1e-6)
    umbral = min(umbral, p95 * 0.5)  # nunca por encima de -6 dB del pico
    habla = rms > umbral
    # apertura morfológica: erosión (>=2 de 3 vecinos) + dilatación (>=1 de 5)
    habla = np.convolve(habla.astype(np.int16), np.ones(3, np.int16),
                        "same") >= 2
    habla = np.convolve(habla.astype(np.int16), np.ones(5, np.int16),
                        "same") >= 1
    return habla.astype(bool)


def fraccion_voz(arr: np.ndarray, sr: int) -> float:
    """Fracción de frames con energía de VOZ REAL (banda 80-3800 Hz).

    Puerta de calidad POR SEGMENTO: la VAD ya eligió tramos de voz, pero
    con música, hum de red o ruido constante a veces se cuela un segmento
    "sonoro" sin voz humana. Inferir eso es lo que produce alucinaciones.
    Mide el RMS por frames de la banda de voz y cuenta qué fracción pasa
    un umbral adaptativo (como _voz_por_energia, pero dentro del segmento).

    Devuelve ~0.0 en silencio/hum, ~0.2-0.7 en voz real. Si el trozo es
    demasiado corto para decidir devuelve 1.0 (no filtrar: la VAD ya lo
    fusionó con el vecino).
    """
    arr = np.asarray(arr, dtype=np.float32)
    n = int(arr.size)
    if n < int(0.12 * (sr or TARGET_SR)):
        return 1.0
    banda = _bandpass(arr, sr)
    win = max(1, int(0.03 * sr))
    hop = max(1, int(0.01 * sr))
    rms = _frame_rms(banda, win, hop)
    if rms.size == 0:
        return 1.0
    p20 = float(np.percentile(rms, 20))
    p95 = float(np.percentile(rms, 95))
    if p95 <= 1e-5:
        return 0.0  # banda de voz vacía: silencio, hum filtrado, ...
    umbral = max(p20 * 2.5, p95 * 0.12, 1e-5)
    return float(np.mean(rms > umbral))


def speech_segments(arr, sr: int, target_s: float = 12.0, max_s: float = 20.0,
                    min_s: float = 1.0, gap_s: float = 0.6, margin_s: float = 0.25,
                    win_s: float = 0.03, hop_s: float = 0.01, vad: str = "auto",
                    return_info: bool = False):
    """Segmenta audio PARA TRANSCRIPCIÓN DE CALIDAD en archivos largos.

    Por qué: trocear a ciegas (ventanas fijas de 25-30 s) corta palabras por
    la mitad en cada frontera y degrada muchísimo el CTC de Wav2Vec2 (salidas
    tipo "obeebeeeeaueeee"). Aquí:

      1) Se detectan los tramos de VOZ real:
         - Silero-VAD si está instalado (recomendado; distingue voz de
           música/ruido/mejor que cualquier filtro), o
         - energía RMS medida solo en la banda 80-3800 Hz con umbral
           adaptativo por percentiles y limpieza morfológica.
      2) Las pausas >= gap_s separan segmentos (las pausas largas NO se
         transcriben: menos alucinaciones y menos cómputo).
      3) Cada tramo lleva un margen de contexto (margin_s) a los lados.
      4) Los tramos más largos que max_s se cortan en su punto de MENOR
         energía de la zona [target_s*0.6 ... max_s] (siempre en un valle,
         nunca a ciegas).
      5) Si no se detecta voz (silencio total) se hace corte fijo: nunca
         se pierde audio.

    `vad`: "auto" (silero si está, si no energía) | "silero" | "energy".

    Devuelve [(inicio, fin)] en MUESTRAS (para usar arr[ini:fin]).
    Con return_info=True devuelve (segmentos, info) donde info trae
    {"vad", "speech_ratio", "num_segments"} para diagnóstico.
    """
    arr = np.asarray(arr, dtype=np.float32)
    n = int(arr.size)
    dur = n / float(sr or TARGET_SR)
    info = {"vad": "energy", "speech_ratio": 0.0, "num_segments": 0}
    if n == 0:
        return ([], info) if return_info else []

    max_len = int(max_s * sr)
    min_len = int(min_s * sr)
    win = max(1, int(win_s * sr))
    hop = max(1, int(hop_s * sr))

    # --- RMS por frames SOLO de la banda de voz (para umbral y valles) ----
    banda = _bandpass(arr, sr)
    rms = _frame_rms(banda, win, hop)
    nf = int(rms.size)

    # --- 1) tramos de voz --------------------------------------------------
    modo = (vad or "auto").strip().lower()
    tramos = None
    if modo in ("auto", "silero") and silero_disponible():
        try:
            tramos = _silero_speech(arr, sr)
            info["vad"] = "silero"
        except Exception as e:  # silero falló -> energía
            print(f"[vad] silero falló ({e}); uso energía", flush=True)
            tramos = None
    if tramos is None:
        habla = _voz_por_energia(rms)
        info["vad"] = "energy"
        # frames -> muestras
        tramos = [(s * hop, min(n, e * hop + win)) for s, e in _runs(habla)]

    if tramos:
        voz_total = sum(b - a for a, b in tramos)
        info["speech_ratio"] = float(voz_total) / n
    if not tramos or info["speech_ratio"] < 0.03:
        # sin voz detectada (silencio/ruido total): corte fijo, sin perder audio
        info["vad"] = "fixed"
        segs = [(i, min(i + max_len, n)) for i in range(0, n, max_len)]
        info["num_segments"] = len(segs)
        return (segs, info) if return_info else segs

    # --- 2) fusionar tramos separados por pausas cortas (< gap_s) ----------
    gap_len = int(gap_s * sr)
    fusionados = [list(tramos[0])]
    for a, b in tramos[1:]:
        if a - fusionados[-1][1] < gap_len:
            fusionados[-1][1] = max(fusionados[-1][1], b)
        else:
            fusionados.append([a, b])

    # --- 3) margen de contexto a ambos lados -------------------------------
    margen = int(margin_s * sr)
    segmentos = []
    for a, b in fusionados:
        a2 = max(0, a - margen)
        b2 = min(n, b + margen)
        if b2 > a2:
            segmentos.append([a2, b2])

    # --- 4) fusionar segmentos demasiado cortos con el vecino más cercano --
    i = 0
    while i < len(segmentos) and len(segmentos) > 1:
        if segmentos[i][1] - segmentos[i][0] >= min_len:
            i += 1
            continue
        if i > 0 and (i + 1 < len(segmentos)):
            if (segmentos[i][0] - segmentos[i - 1][1]
                    <= segmentos[i + 1][0] - segmentos[i][1]):
                segmentos[i - 1][1] = max(segmentos[i - 1][1], segmentos[i][1])
            else:
                segmentos[i + 1][0] = segmentos[i][0]
            segmentos.pop(i)
        elif i > 0:
            segmentos[i - 1][1] = max(segmentos[i - 1][1], segmentos[i][1])
            segmentos.pop(i)
        elif i + 1 < len(segmentos):
            segmentos[i + 1][0] = segmentos[i][0]
            segmentos.pop(i)
        else:
            break

    # --- 5) trocear los que siguen pasando de max_s, cortando en el VALLE
    #        de energía (menor RMS de banda de voz) de la zona final ---------
    finales = []
    for a, b in segmentos:
        while b - a > max_len:
            z0 = a + int(max_len * 0.6)
            z1 = a + max_len
            f0, f1 = max(0, z0 // hop), min(nf, z1 // hop)
            if f1 <= f0:
                corte = z1
            else:
                j = int(np.argmin(rms[f0:f1])) + f0
                corte = min(max(j * hop + win // 2, a + min_len), z1)
            finales.append((a, min(corte, b)))
            a = corte
        if b > a:
            finales.append((a, b))

    finales.sort()
    info["num_segments"] = len(finales)
    if return_info:
        return finales, info
    return finales

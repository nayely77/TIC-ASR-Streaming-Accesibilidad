#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Utilidades de audio del backend ASR.

Todo el pipeline interno trabaja con numpy float32 mono a 16 kHz
(TARGET_SR), que es lo que esperan Whisper y Wav2Vec2.
"""

import io
import os
import subprocess
import tempfile

import numpy as np

TARGET_SR = 16000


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
    tmp_in = None
    try:
        with tempfile.NamedTemporaryFile(prefix="asr_", suffix=".bin", delete=False) as f:
            f.write(data)
            tmp_in = f.name
        proc = subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-i", tmp_in,
             "-ac", "1", "-ar", str(sr), "-f", "wav", "pipe:1"],
            capture_output=True, timeout=120,
        )
        if proc.returncode != 0 or not proc.stdout:
            raise ValueError("ffmpeg no pudo decodificar el audio (¿formato soportado?)")
        arr, _ = sf.read(io.BytesIO(proc.stdout), dtype="float32", always_2d=True)
        return arr.mean(axis=1)
    finally:
        if tmp_in and os.path.exists(tmp_in):
            os.unlink(tmp_in)


# ---------------------------------------------------- recorte para Wav2Vec2 --
def pad_to_min(arr, sr: int, min_s: float = 0.5) -> np.ndarray:
    """Rellena con silencio hasta `min_s` (Wav2Vec2 necesita >= ~0.4 s)."""
    faltan = int(min_s * sr) - arr.size
    if faltan > 0:
        return np.concatenate([np.asarray(arr, np.float32), np.zeros(faltan, np.float32)])
    return np.asarray(arr, np.float32)


def split_long_audio(arr, sr: int, max_s: float = 25.0, search_s: float = 4.0,
                     min_s: float = 1.0):
    """Divide audio largo en trozos de <= max_s cortando en silencios.

    Wav2Vec2 (CTC) degrada con clips muy largos: se buscan ventanas de
    30 ms con energía baja (RMS) cerca del límite de cada trozo y se corta
    ahí; si no hay silencio, se corta en firme. Devuelve [arr] si no hace
    falta dividir.
    """
    arr = np.asarray(arr, np.float32)
    max_len = int(max_s * sr)
    if arr.size <= max_len:
        return [arr]

    win = max(1, int(0.03 * sr))  # ventanas de 30 ms
    n_win = arr.size // win
    if n_win < 2:
        return _split_fijo(arr, max_len)

    rms = np.sqrt(np.mean(arr[: n_win * win].reshape(n_win, win) ** 2, axis=1))
    umbral = max(float(rms.mean()) * 0.15, 1e-4)
    # posiciones (muestras) del centro de cada ventana silenciosa, ordenadas
    silencios = (np.flatnonzero(rms <= umbral) + 0.5) * win

    trozos, inicio = [], 0
    while arr.size - inicio > max_len:
        limite = inicio + max_len
        a = np.searchsorted(silencios, limite - search_s * sr)
        b = np.searchsorted(silencios, limite)
        corte = int(silencios[b - 1]) if b > a else limite  # silencio más tardío posible
        corte = min(max(corte, inicio + int(min_s * sr)), limite)
        trozos.append(arr[inicio:corte])
        inicio = corte
    trozos.append(arr[inicio:])
    return [t for t in trozos if t.size > 0]


def _split_fijo(arr, max_len):
    return [arr[i: i + max_len] for i in range(0, arr.size, max_len)] or [arr]

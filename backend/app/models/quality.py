#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Filtros de SALIDA contra alucinaciones (capa de calidad).

Por qué existe este módulo: Whisper y Wav2Vec2 "sueñan". Cuando el audio
entra en silencio, ruido, música o está fuera del dominio del fine-tuning,
suelen EMITIR texto inventado en vez de callarse:

- Whisper repite frases de sus datos de preentrenamiento (subtítulos de
  YouTube): "Gracias por ver el vídeo", "Thank you for watching", o entra
  en bucles: "vamos a ver vamos a ver vamos a ver ...".
- Wav2Vec2 (CTC) escupe sílabas sin sentido ("obeebeeeeaueeee") y a veces
  la misma palabra una y otra vez.

Este módulo no toca el audio: limpia lo que los modelos EMITIERON y decide
si un segmento merece aparecer en la respuesta:

1. colapsar_repeticiones(): detecta bucles (n-gramas consecutivos) y los
   deja en UNA sola aparición.
2. limpiar_transcripcion(): quita frases típicas de subtítulos, basura de
   1-2 caracteres y texto solo-vocales.
3. arma_segmentos(): juntra todo: confianza CTC, motivos de descarte y
   diagnóstico por segmento.

Todo es puro Python/numpy SIN torch: se puede unit-testear sin modelos.
"""

import re
import unicodedata

# ---------------------------------------------------------------------------
# Frases que Whisper "sueña" (subtítulos de YouTube, cierres de canal, etc.).
# Se comparan EXACTAS contra el texto normalizado (minúsculas, sin acentos,
# sin puntuación). Solo se descarta si el SEGMENTO COMPLETO es la frase:
# nunca se borra de dentro de una transcripción real.
ALUCINACIONES = {
    # español (subtítulos / YouTube)
    "gracias por ver el video", "gracias por ver este video",
    "gracias por ver el video y suscribete", "gracias por ver",
    "gracias por mirar el video", "gracias por mirar",
    "suscribete al canal", "suscribete y dale like", "dale like y suscribete",
    "suscribete y activa las notificaciones", "activa las notificaciones",
    "no olvides suscribirte", "no olvides suscribirte al canal",
    "comenta y comparte", "comparte y suscribete", "dame like y suscribete",
    # inglés (Whisper alucina en inglés con silencio/ruido)
    "thank you for watching", "thanks for watching", "thank you so much",
    "please subscribe", "please subscribe to the channel",
    "subtitles by the amara org community", "amara org community",
    "amara org", "hello and welcome", "welcome back to my channel",
}

# Palabras reales de 1-3 letras que NO deben descartarse por el filtro de
# basura aunque sean solo vocales ("oí", "ay", "oh"...).
EXCEPCIONES_CORTAS = {"oh", "ah", "ay", "eh", "oy", "ui", "hmm", "aha", "hey"}

# --------------------------------------------------------------- utilidades --
def _normalizar(texto: str) -> str:
    """Minúsculas + sin acentos + sin puntuación + espacios colapsados."""
    t = unicodedata.normalize("NFD", (texto or "").lower())
    t = "".join(c for c in t if unicodedata.category(c) != "Mn")
    t = re.sub(r"[^\w\s]+", " ", t, flags=re.UNICODE)
    return re.sub(r"\s+", " ", t).strip()


def colapsar_repeticiones(texto: str, max_rep: int = 4,
                          max_rep_una: int = 8) -> str:
    """Rompe BUCLES: la misma secuencia repetida en cadena.

    - n-gramas (2-6 palabras) repetidos >= max_rep veces seguidas -> UNA vez.
      Ej.: "vamos a ver vamos a ver vamos a ver vamos a ver" -> "vamos a ver".
    - una sola palabra repetida >= max_rep_una veces seguidas -> UNA vez
      (umbral más alto: los tartamudeos reales son de 2-3 repeticiones).

    Se revisan PRIMERO las palabras sueltas (umbral alto) y después los
    n-gramas de 2-6 palabras (de largo a corto): así "hola" x8 colapsa a
    "hola" y las frases en bucle ("vamos a ver ...") quedan en 1 copia.
    """
    palabras = (texto or "").split()
    if len(palabras) < 2:
        return texto or ""
    salida = palabras
    for n in [1] + list(range(6, 1, -1)):
        limite = max_rep_una if n == 1 else max_rep
        nueva, i = [], 0
        while i < len(salida):
            bloque = salida[i:i + n]
            if len(bloque) < n:
                nueva.extend(bloque)
                break
            k = 1
            while (i + (k + 1) * n <= len(salida)
                   and salida[i + k * n: i + (k + 1) * n] == bloque):
                k += 1
            if k >= limite:
                nueva.extend(bloque)          # deja UNA aparición
            else:
                nueva.extend(salida[i: i + k * n])
            i += k * n
        salida = nueva  # siguiente pasada con n-gramas más cortos
    texto2 = " ".join(salida)
    # puntuación repetida tipo "... !!!" o "??? ??" también es bucle
    texto2 = re.sub(r"([.!?])\1{2,}", r"\1", texto2)
    return texto2


def limpiar_transcripcion(texto: str):
    """Filtra el texto de UN segmento. Devuelve (texto_final, motivo).

    motivo: "" (se queda tal cual), "repeticion" (se colapsó un bucle),
    "alucinacion" (frase típica de subtítulos) o "basura" (1-2 caracteres,
    solo vocales, ...). Con alucinacion/basura el texto vuelve vacío.
    """
    t = (texto or "").strip()
    if not t:
        return "", ""
    t2 = colapsar_repeticiones(t)
    motivo = "repeticion" if t2 != t else ""
    norm = _normalizar(t2)
    if not norm:
        return "", "basura"
    if norm in ALUCINACIONES:
        return "", "alucinacion"
    if len(norm) < 2:
        return "", "basura"
    solo_vocales = not re.search(r"[bcdfghjklmnpqrstvwxyz0-9]", norm)
    if solo_vocales and len(norm) <= 8 and norm not in EXCEPCIONES_CORTAS:
        return "", "basura"
    return t2, motivo


# ------------------------------------------------------------- ensamblado --
def arma_segmentos(segs, textos, confs, utiles, sr: float,
                   text_filters: bool = True, ctc_min_conf: float = 0.5,
                   stats: dict = None):
    """Construye la lista final de segmentos + texto completo + diagnóstico.

    segs   : [(a, b) en muestras]        (los de la VAD, TODOS)
    textos : texto emitido por el modelo ("" si el segmento se descartó)
    confs  : confianza CTC o None        (solo wav2vec2)
    utiles : [bool] False = segmento descartado por no tener voz
    stats  : dict de diagnóstico que se va rellenando (opcional)

    Cada segmento puede llevar "conf" (0-1) y "nota" con el motivo de que
    su texto esté vacío: "sin voz" | "confianza baja" | "bucle colapsado"
    | "alucinación filtrada" | "basura filtrada".
    """
    stats = stats if stats is not None else {}
    segments, partes = [], []
    for i, ((a, b), texto) in enumerate(zip(segs, textos)):
        item = {"start": round(a / sr, 2), "end": round(b / sr, 2)}
        conf = confs[i] if confs is not None and i < len(confs) else None
        if not utiles[i]:
            item.update(text="", nota="sin voz")
            segments.append(item)
            continue
        if conf is not None:
            item["conf"] = round(float(conf), 3)
        texto = (texto or "").strip()
        # 1) puerta de confianza CTC: mejor callarse que inventar
        if conf is not None and ctc_min_conf > 0 and float(conf) < ctc_min_conf:
            item.update(text="", nota="confianza baja")
            stats["low_conf"] = stats.get("low_conf", 0) + 1
            segments.append(item)
            continue
        # 2) filtros de texto (bucles, frases de subtítulos, basura)
        if text_filters:
            texto, motivo = limpiar_transcripcion(texto)
            if motivo:
                stats["text_filtered"] = stats.get("text_filtered", 0) + 1
                item["nota"] = {"repeticion": "bucle colapsado",
                                "alucinacion": "alucinación filtrada",
                                "basura": "basura filtrada"}.get(motivo, motivo)
        item["text"] = texto
        segments.append(item)
        if texto:
            partes.append(texto)
    return segments, " ".join(partes)

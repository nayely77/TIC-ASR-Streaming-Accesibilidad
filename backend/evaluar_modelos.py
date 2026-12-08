#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Evaluación de los modelos ASR: WER, CER y eficiencia temporal (CPU).

Recorre un conjunto de audios CON transcripción de referencia y pasa cada
uno por el MISMO pipeline de producción del backend (VAD + capa
anti-alucinación), midiendo por modelo:

- WER: tasa de error de palabra (S+D+I)/N en % — corpus y por clip
- CER: tasa de error de carácter — más sensible a ortografía/acentos
- Eficiencia temporal: tiempo por clip, RTF (transcurrido/duración;
  < 1 = más rápido que tiempo real) y velocidad (N× tiempo real)

Formatos de datos (--datos):
- CARPETA con índice: los audios y UN .xlsx/.xls/.tsv/.csv con las
  columnas de audio y de referencia (se detecta solo).
  Ej.: audio_test/ con 50 mp3 + seleccion_recomendada_50_audios_es.xlsx
- CARPETA de pares: audios + un .txt con el MISMO nombre que contiene
  la referencia.  Ej.: entrevista.wav + entrevista.txt
- Archivo .xlsx/.tsv/.csv directo: columnas path+sentence (o equivalentes);
  las rutas relativas se resuelven junto al archivo o en <raíz>/clips/.
  Para .xlsx hace falta: pip install openpyxl

Ejemplos:
    # ambos modelos, CPU (default del script):
    python evaluar_modelos.py --datos eval_data/

    # solo whisper, 20 clips para probar rápido:
    python evaluar_modelos.py --datos eval_data/ --modelos whisper --limite 20

    # TSV de Common Voice (validation.tsv) con clips en clips/:
    python evaluar_modelos.py --datos cv/validation.tsv

    # modelo PURO, sin la capa anti-alucinación (para comparar impacto):
    python evaluar_modelos.py --datos eval_data/ --sin_filtros

Salidas (en --salida, default eval/): JSON completo + CSV por clip +
informe Markdown, con fecha y hora. Los tiempos EXCLUYEN la carga del
modelo y el calentamiento (--calentamiento, default 1 clip sin cronometrar).
"""

import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime

AQUI = os.path.dirname(os.path.abspath(__file__))
if AQUI not in sys.path:
    sys.path.insert(0, AQUI)

EXT_AUDIO = {".wav", ".flac", ".ogg", ".mp3", ".webm", ".m4a", ".opus"}

# ------------------------------------------------------------------ métricas


def normalizar_texto(texto):
    """minúsculas + sin puntuación + espacios colapsados (acentos intactos).

    El fine-tuning de Whisper suele PONER puntuación y Wav2Vec2 no, así que
    la comparación se hace en texto plano: "¡Hola, Mundo!" == "hola mundo".
    """
    t = (texto or "").lower().strip()
    t = "".join(c for c in t if c.isalnum() or c.isspace())
    return " ".join(t.split())


def _ops_levenshtein(ref, hip):
    """(sustituciones, borrados, inserciones) entre dos listas de tokens.

    DP con matriz completa + backtracking para separar los 3 tipos de
    error (WER corpus los suma, pero el CSV los desglosa).
    """
    n, m = len(ref), len(hip)
    if n == 0:
        return 0, 0, m
    if m == 0:
        return 0, n, 0
    if n * m > 25_000_000:  # ~250k palabras: clip de horas; no debería pasar
        raise ValueError("referencia demasiado larga para alinear")
    d = [list(range(m + 1))]
    for i in range(1, n + 1):
        fila = [i] + [0] * m
        ri = ref[i - 1]
        for j in range(1, m + 1):
            costo = 0 if ri == hip[j - 1] else 1
            fila[j] = min(d[i - 1][j] + 1,          # borrado (falta en la hip)
                          fila[j - 1] + 1,           # inserción (sobra)
                          d[i - 1][j - 1] + costo)  # match / sustitución
        d.append(fila)
    # backtracking: cuenta cada tipo de operación
    s = dele = ins = 0
    i, j = n, m
    while i > 0 or j > 0:
        if (i > 0 and j > 0
                and d[i][j] == d[i - 1][j - 1] + (0 if ref[i - 1] == hip[j - 1] else 1)):
            if ref[i - 1] != hip[j - 1]:
                s += 1
            i, j = i - 1, j - 1
        elif i > 0 and d[i][j] == d[i - 1][j] + 1:
            dele += 1
            i -= 1
        else:
            ins += 1
            j -= 1
    return s, dele, ins


def wer(ref, hip):
    """WER en [0, 1]: (S+D+I)/N sobre palabras normalizadas."""
    r, h = normalizar_texto(ref).split(), normalizar_texto(hip).split()
    if not r:
        return 0.0 if not h else 1.0
    s, d_, i_ = _ops_levenshtein(r, h)
    return (s + d_ + i_) / len(r)


def cer(ref, hip):
    """CER en [0, 1]: (S+D+I)/N sobre CARACTERES normalizados (espacios incluidos)."""
    r, h = list(normalizar_texto(ref)), list(normalizar_texto(hip))
    if not r:
        return 0.0 if not h else 1.0
    s, d_, i_ = _ops_levenshtein(r, h)
    return (s + d_ + i_) / len(r)


def percentil(datos, q):
    """Percentil q (0-100) por interpolación lineal; 0.0 si la lista está vacía."""
    xs = sorted(x for x in datos if x is not None)
    if not xs:
        return 0.0
    if len(xs) == 1:
        return float(xs[0])
    k = (len(xs) - 1) * q / 100.0
    f = int(k)
    c = min(f + 1, len(xs) - 1)
    return float(xs[f] + (xs[c] - xs[f]) * (k - f))


# --------------------------------------------------------------- carga datos


def cargar_pares(ruta, audio_root=None, hoja=None, col_audio=None, col_ref=None):
    """Devuelve [(ruta_audio, referencia), ...].

    Formatos:
    - CARPETA con índice: si dentro hay UN .xlsx/.xls/.tsv/.csv se usa como
      manifiesto de los audios de esa misma carpeta (audio_root = la carpeta).
    - CARPETA de pares: audio + .txt con el mismo nombre.
    - Archivo .xlsx/.xls/.tsv/.csv directo (manifiesto explícito).
    """
    ruta = os.path.abspath(ruta)
    if os.path.isdir(ruta):
        manifiestos = sorted(f for f in os.listdir(ruta)
                             if f.lower().endswith((".xlsx", ".xls", ".tsv", ".csv")))
        if len(manifiestos) > 1:
            raise SystemExit(
                f"[eval] hay varios índices en {ruta} ({', '.join(manifiestos)}); "
                f"pasa --datos con el que quieras usar")
        if manifiestos:
            print(f"[eval] índice detectado: {manifiestos[0]}")
            return _pares_manifiesto(os.path.join(ruta, manifiestos[0]),
                                     audio_root or ruta, hoja, col_audio, col_ref)
        return _pares_carpeta(ruta)
    if ruta.lower().endswith((".xlsx", ".xls", ".tsv", ".csv")):
        return _pares_manifiesto(ruta, audio_root, hoja, col_audio, col_ref)
    raise SystemExit(f"[eval] --datos debe ser una carpeta, .xlsx/.xls o "
                     f".tsv/.csv: {ruta}")


def _pares_carpeta(dir_):
    pares = []
    for f in sorted(os.listdir(dir_)):
        base, ext = os.path.splitext(f)
        if ext.lower() not in EXT_AUDIO:
            continue
        txt = os.path.join(dir_, base + ".txt")
        if not os.path.exists(txt):
            print(f"[eval] sin referencia ({base}.txt), ignorado")
            continue
        with open(txt, encoding="utf-8") as fh:
            ref = fh.read().strip()
        if not ref:
            print(f"[eval] referencia vacía, ignorado: {base}.txt")
            continue
        pares.append((os.path.join(dir_, f), ref))
    if not pares:
        raise SystemExit(f"[eval] no encontré pares audio+.txt en {dir_}")
    return pares


# columnas habituales del manifiesto (minúsculas)
COL_AUDIO = ["path", "filename", "audio", "file", "clip", "archivo"]
COL_REF = ["sentence", "text", "transcripcion", "transcription", "ref",
           "referencia", "frase"]


def _celda(c):
    """Celda de Excel a texto limpio (números sin el .0 de los floats)."""
    if c is None:
        return ""
    if isinstance(c, float) and c.is_integer():
        return str(int(c))
    return str(c).strip()


def _leer_filas(ruta, hoja=None):
    """[(c0, c1, ...), ...] desde .xlsx/.xls/.tsv/.csv (texto en cada celda)."""
    if ruta.lower().endswith((".xlsx", ".xls")):
        try:
            from openpyxl import load_workbook
        except ImportError:
            raise SystemExit("[eval] falta openpyxl para leer el Excel: "
                             "pip install openpyxl")
        wb = load_workbook(ruta, read_only=True, data_only=True)
        try:
            try:
                ws = wb[hoja] if hoja else wb.active
            except KeyError:
                raise SystemExit(f"[eval] el Excel no tiene la hoja: {hoja}")
            filas = [[_celda(c) for c in fila]
                     for fila in ws.iter_rows(values_only=True)]
        finally:
            wb.close()
        return [f for f in filas if f and any(f)]
    delim = "," if ruta.lower().endswith(".csv") else "\t"
    with open(ruta, encoding="utf-8") as fh:
        return [f for f in csv.reader(fh, delimiter=delim)
                if f and any(c.strip() for c in f)]


def _detectar_col(cab, nombres):
    """Auto-detecta el índice de columna en la cabecera (minúsculas).

    3 niveles: exacto ('path'), prefijo ('archivo_mp3' empieza por
    'archivo') o contiene ('transcripcion_referencia' contiene
    'transcripcion'). Los nombres se prueban en orden de prioridad y las
    columnas de izquierda a derecha (la 1ª coincidencia gana).
    """
    for coincide in (lambda c, n: c == n,
                     lambda c, n: c.startswith(n),
                     lambda c, n: n in c):
        for n in nombres:
            for k, c in enumerate(cab):
                if coincide(c, n):
                    return k
    return None


def _resolver_col(override, cab, nombres, defecto):
    """Índice de columna: override por nombre (o número 0-based) o
    auto-detección (ver _detectar_col)."""
    if override is None:
        idx = _detectar_col(cab, nombres)
        return defecto if idx is None else idx
    v = str(override).strip()
    if v.isdigit() and int(v) < len(cab):
        return int(v)
    if v.lower() in cab:
        return cab.index(v.lower())
    raise SystemExit(f"[eval] la columna '{override}' no está en el índice "
                     f"(cabecera: {cab})")


def _resolver_audio(valor, raiz):
    """Celda de audio -> archivo real, o None si no se encuentra.

    Acepta rutas absolutas; relativas a `raiz`; la carpeta clips/ de
    Common Voice; rutas CV completas (se queda con el basename); e IDs
    sin extensión o con la extensión cambiada (dice .mp3, hay .wav).
    """
    valor = str(valor).strip()
    if os.path.isabs(valor) and os.path.exists(valor):
        return valor
    base = os.path.basename(valor.replace("\\", "/"))  # Windows: clips\\x.mp3
    sin_ext, ext = os.path.splitext(base)
    exts = ([ext.lower()] if ext else []) + \
           sorted(e for e in EXT_AUDIO if e != ext.lower())
    candidatos = [valor, base] + [sin_ext + e for e in exts]
    for cand in candidatos:
        for sub in ("", "clips"):
            p = os.path.join(raiz, sub, cand)
            if os.path.isfile(p) and os.path.splitext(p)[1].lower() in EXT_AUDIO:
                return os.path.abspath(p)
    return None


def _pares_manifiesto(ruta, audio_root=None, hoja=None, col_audio=None,
                      col_ref=None):
    """Pares desde un índice Excel/TSV/CSV (columna de audio + de referencia)."""
    raiz = os.path.abspath(audio_root or os.path.dirname(ruta))
    filas = _leer_filas(ruta, hoja)
    if not filas:
        raise SystemExit(f"[eval] índice vacío: {ruta}")

    cab = [c.strip().lower() for c in filas[0]]
    tiene_cab = (_detectar_col(cab, COL_AUDIO) is not None
                 and _detectar_col(cab, COL_REF) is not None)
    c_audio = _resolver_col(col_audio, cab, COL_AUDIO, 0)
    c_ref = _resolver_col(col_ref, cab, COL_REF, 1)
    cuerpo = filas[1:] if tiene_cab else filas  # sin cabecera: col0, col1
    if tiene_cab:
        print(f"[eval] columnas del índice: audio='{filas[0][c_audio]}' "
              f"| referencia='{filas[0][c_ref]}'")

    pares = []
    for fila in cuerpo:
        if len(fila) <= max(c_audio, c_ref):
            continue
        valor, ref = fila[c_audio].strip(), fila[c_ref].strip()
        if not valor or not ref:
            continue
        ruta_audio = _resolver_audio(valor, raiz)
        if not ruta_audio:
            print(f"[eval] audio no encontrado, ignorado: {valor}")
            continue
        pares.append((ruta_audio, ref))
    if not pares:
        raise SystemExit(f"[eval] índice sin pares utilizables: {ruta}")
    return pares


# -------------------------------------------------------------- evaluación


def evaluar_modelo(nombre, manager, pares, calentamiento=1, language=None,
                   verboso=False):
    """Evalúa UN modelo sobre los pares (audio, referencia).

    `manager` solo necesita `get(nombre)` y `transcribe(nombre, audio, sr,
    language=..., block=True)` — el mismo contrato del backend, que además
    permite los tests con un modelo falso.

    Los primeros `calentamiento` clips SÍ cuentan para WER/CER pero su
    tiempo NO entra en el RTF (la 1ª inferencia arrastra compilación de
    kernels y caches; medirla infla el RTF).
    """
    from app.models.audio import load_audio_bytes

    t0 = time.time()
    manager.get(nombre)  # carga explícita: se mide aparte de la inferencia
    carga_s = time.time() - t0

    clips, errores = [], []
    tot = {"s": 0, "d": 0, "i": 0, "n": 0, "cs": 0, "cd": 0, "ci": 0, "cn": 0}
    rtf_lista, dur_ok, ela_ok = [], 0.0, 0.0
    q = {"voiced_skip": 0, "low_conf": 0, "text_filtered": 0}
    hip_vacias = 0

    for idx, (ruta, ref) in enumerate(pares):
        nombre_arch = os.path.basename(ruta)
        try:
            with open(ruta, "rb") as fh:
                audio = load_audio_bytes(fh.read())
        except Exception as e:  # decodificación rota: error de infra, no de ASR
            errores.append({"archivo": nombre_arch, "motivo": str(e)})
            print(f"[eval] ERROR decodificando {nombre_arch}: {e}", flush=True)
            continue

        r = manager.transcribe(nombre, audio, 16000, language=language)
        if r is None:  # block=True nunca devuelve None, pero por si acaso
            errores.append({"archivo": nombre_arch, "motivo": "transcribe devolvió None"})
            continue

        dur, ela = float(r.get("duration_s") or 0.0), float(r.get("elapsed_s") or 0.0)
        hip = r.get("text") or ""
        es_calent = idx < calentamiento

        rn, hn = normalizar_texto(ref).split(), normalizar_texto(hip).split()
        s, d_, i_ = _ops_levenshtein(rn, hn) if rn else (0, 0, len(hn))
        w = (s + d_ + i_) / len(rn) if rn else 0.0
        rc, hc = list(normalizar_texto(ref)), list(normalizar_texto(hip))
        cs, cd, ci = _ops_levenshtein(rc, hc) if rc else (0, 0, len(hc))
        c = (cs + cd + ci) / len(rc) if rc else 0.0

        for k, v in (("s", s), ("d", d_), ("i", i_), ("n", len(rn)),
                     ("cs", cs), ("cd", cd), ("ci", ci), ("cn", len(rc))):
            tot[k] += v
        if not hn:
            hip_vacias += 1
        if not es_calent:
            rtf_lista.append(ela / dur if dur > 0 else 0.0)
            dur_ok += dur
            ela_ok += ela
        for k in q:
            q[k] += int((r.get("quality") or {}).get(k, 0))

        clips.append({
            "archivo": nombre_arch, "referencia": ref, "hipotesis": hip,
            "duracion_s": round(dur, 3), "transcurrido_s": round(ela, 3),
            "rtf": round(ela / dur, 3) if dur > 0 and not es_calent else None,
            "wer": round(w, 4), "cer": round(c, 4),
            "palabras_ref": len(rn), "errores": {"s": s, "d": d_, "i": i_},
            "calentamiento": es_calent,
        })
        marca = " (calentamiento)" if es_calent else ""
        print(f"[{idx + 1}/{len(pares)}] {nombre_arch} | {dur:.1f}s | "
              f"{ela:.1f}s | WER {100 * w:.1f}%{marca}", flush=True)
        if verboso:
            print(f"    ref: {ref}\n    hip: {hip or '(vacío)'}", flush=True)

    wers = [c["wer"] for c in clips]
    cers = [c["cer"] for c in clips]
    rtf_corpus = (ela_ok / dur_ok) if dur_ok > 0 else 0.0
    agg = {
        "wer_corpus": (tot["s"] + tot["d"] + tot["i"]) / tot["n"] if tot["n"] else 0.0,
        "cer_corpus": (tot["cs"] + tot["cd"] + tot["ci"]) / tot["cn"] if tot["cn"] else 0.0,
        "ops_palabras": {k: tot[k] for k in ("s", "d", "i", "n")},
        "ops_caracteres": {"s": tot["cs"], "d": tot["cd"], "i": tot["ci"], "n": tot["cn"]},
        "wer_media": sum(wers) / len(wers) if wers else 0.0,
        "wer_p50": percentil(wers, 50), "wer_p95": percentil(wers, 95),
        "cer_media": sum(cers) / len(cers) if cers else 0.0,
        "rtf_corpus": rtf_corpus, "velocidad_x": (1.0 / rtf_corpus) if rtf_corpus else 0.0,
        "rtf_media": sum(rtf_lista) / len(rtf_lista) if rtf_lista else 0.0,
        "audio_total_s": round(dur_ok, 3), "infer_total_s": round(ela_ok, 3),
        "clips_ok": len(clips), "hip_vacias": hip_vacias,
        **q,
    }
    return {"modelo": nombre, "carga_s": round(carga_s, 3), "clips": clips,
            "errores": errores, "agg": agg}


# ----------------------------------------------------------------- salidas


def _pct(x):
    return f"{100 * x:.2f}%"


def guardar_salidas(resultados, meta, salida, fecha=None):
    """Escribe JSON + CSV + Markdown en `salida`; devuelve las 3 rutas."""
    os.makedirs(salida, exist_ok=True)
    fecha = fecha or datetime.now().strftime("%Y%m%d_%H%M%S")
    p_json = os.path.join(salida, f"evaluacion_{fecha}.json")
    p_csv = os.path.join(salida, f"evaluacion_{fecha}.csv")
    p_md = os.path.join(salida, f"evaluacion_{fecha}.md")

    with open(p_json, "w", encoding="utf-8") as fh:
        json.dump({"meta": meta, "resultados": resultados}, fh,
                  ensure_ascii=False, indent=2)

    with open(p_csv, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["modelo", "archivo", "calentamiento", "duracion_s",
                    "transcurrido_s", "rtf", "velocidad_x", "wer", "cer",
                    "palabras_ref", "sustituciones", "borrados", "inserciones",
                    "referencia", "hipotesis"])
        for r in resultados:
            for c in r["clips"]:
                v = c["duracion_s"] / c["transcurrido_s"] if c["transcurrido_s"] else ""
                w.writerow([r["modelo"], c["archivo"], c["calentamiento"],
                            c["duracion_s"], c["transcurrido_s"],
                            "" if c["rtf"] is None else c["rtf"],
                            round(v, 2) if v != "" else "", c["wer"], c["cer"],
                            c["palabras_ref"],
                            c["errores"]["s"], c["errores"]["d"], c["errores"]["i"],
                            c["referencia"], c["hipotesis"]])

    with open(p_md, "w", encoding="utf-8") as fh:
        fh.write(_informe_markdown(resultados, meta))
    return {"json": p_json, "csv": p_csv, "md": p_md}


def _informe_markdown(resultados, meta):
    L = [f"# Evaluación ASR — {meta.get('fecha', '')}", "",
         f"**Dispositivo:** {meta.get('device', '?')} | "
         f"**Filtros anti-alucinación:** {'ON' if meta.get('filtros') else 'OFF'} | "
         f"**Idioma:** {meta.get('language', 'es')}", "",
         f"**Datos:** {meta.get('datos', '?')} — {meta.get('num_clips', 0)} clips, "
         f"{meta.get('duracion_total_s', 0.0):.1f} s de audio "
         f"(calentamiento: {meta.get('calentamiento', 0)} clip(s) sin cronometrar)", "",
         "## Resumen comparativo", "",
         "| Modelo | WER | CER | RTF | Velocidad | Clips |",
         "|---|---|---|---|---|---|"]
    for r in resultados:
        a = r["agg"]
        L.append(f"| {r['modelo']} | {_pct(a['wer_corpus'])} | "
                 f"{_pct(a['cer_corpus'])} | {a['rtf_corpus']:.2f} | "
                 f"{a['velocidad_x']:.2f}× | {a['clips_ok']}/{meta.get('num_clips', 0)} |")
    L += ["", "## Detalle por modelo", ""]
    for r in resultados:
        a = r["agg"]
        ops = a["ops_palabras"]
        L += [f"### {r['modelo']}", "",
              f"- **WER (corpus):** {_pct(a['wer_corpus'])} — "
              f"S {ops['s']} / D {ops['d']} / I {ops['i']} sobre "
              f"{ops['n']} palabras",
              f"- **WER por clip:** media {_pct(a['wer_media'])}, "
              f"p50 {_pct(a['wer_p50'])}, p95 {_pct(a['wer_p95'])}",
              f"- **CER (corpus):** {_pct(a['cer_corpus'])} "
              f"(media {_pct(a['cer_media'])})",
              f"- **RTF:** {a['rtf_corpus']:.2f} "
              f"({'más rápido' if a['rtf_corpus'] < 1 else 'más lento'} que tiempo real, "
              f"{a['velocidad_x']:.2f}×) — media por clip {a['rtf_media']:.2f}",
              f"- **Tiempos:** {a['infer_total_s']:.1f} s para transcribir "
              f"{a['audio_total_s']:.1f} s de audio (carga del modelo: "
              f"{r['carga_s']:.1f} s aparte)",
              f"- **Anti-alucinación:** sin voz {a['voiced_skip']} | "
              f"baja confianza {a['low_conf']} | texto filtrado {a['text_filtered']} "
              f"| hipótesis vacías: {a['hip_vacias']}",
              f"- **Errores de decodificación:** {len(r['errores'])}", ""]
        if r["clips"]:
            L += ["| Clip | Dur (s) | T (s) | RTF | WER | CER |",
                  "|---|---|---|---|---|---|"]
            for c in r["clips"]:
                L.append(f"| {c['archivo']} | {c['duracion_s']:.1f} | "
                         f"{c['transcurrido_s']:.1f} | "
                         f"{c['rtf'] if c['rtf'] is not None else '—'} | "
                         f"{_pct(c['wer'])} | {_pct(c['cer'])} |")
            peores = sorted(r["clips"], key=lambda c: -c["wer"])[:5]
            if peores and peores[0]["wer"] > 0:
                L += ["", "**Peores clips (por WER):**", "",
                      "| Clip | WER | Referencia | Hipótesis |",
                      "|---|---|---|---|"]
                for c in peores:
                    if c["wer"] <= 0:
                        continue
                    L.append(f"| {c['archivo']} | {_pct(c['wer'])} | "
                              f"{c['referencia']} | {c['hipotesis'] or '(vacío)'} |")
        L += ["", _interpretacion(r), ""]
    return "\n".join(L)


def _interpretacion(r):
    a = r["agg"]
    wer = a["wer_corpus"] * 100
    rtf = a["rtf_corpus"]
    if wer < 5:
        w = "WER < 5%: nivel excelente (frase leída limpia, dominio del fine-tuning)"
    elif wer < 15:
        w = "WER 5-15%: rango típico para Common Voice es de test"
    elif wer < 30:
        w = "WER 15-30%: mejorable — revisa los peores clips (¿ruido, dominio, codec?)"
    else:
        w = "WER > 30%: el audio está fuera de dominio del fine-tuning (mira la sección Calidad del README)"
    if rtf < 1:
        t = f"RTF {rtf:.2f}: transcribe MÁS RÁPIDO que tiempo real ({a['velocidad_x']:.2f}×)"
    elif rtf < 3:
        t = f"RTF {rtf:.2f}: {a['velocidad_x']:.2f}× tiempo real — normal en CPU"
    else:
        t = f"RTF {rtf:.2f}: {a['velocidad_x']:.2f}× tiempo real — lento en CPU: prueba --segment_max_s 12 o GPU"
    return f"> {w}. {t}."


def imprimir_resumen(resultados, meta):
    print("\n" + "=" * 66)
    print(f"  EVALUACIÓN ASR — {meta.get('device', '?').upper()} "
          f"| filtros {'ON' if meta.get('filtros') else 'OFF'}")
    print("=" * 66)
    print(f"  {'Modelo':<10} {'WER':>8} {'CER':>8} {'RTF':>6} "
          f"{'Velocidad':>10} {'Clips':>8}")
    print("-" * 66)
    for r in resultados:
        a = r["agg"]
        print(f"  {r['modelo']:<10} {_pct(a['wer_corpus']):>8} "
              f"{_pct(a['cer_corpus']):>8} {a['rtf_corpus']:>6.2f} "
              f"{a['velocidad_x']:>9.2f}x {a['clips_ok']:>8}")
    print("-" * 66)
    print("  RTF < 1 = más rápido que tiempo real | WER corpus = (S+D+I)/N palabras")
    for r in resultados:
        print(f"\n  {r['modelo']}: {_interpretacion(r)[2:]}")


# --------------------------------------------------------------------- main


def main(argv=None):
    p = argparse.ArgumentParser(
        description="WER/CER/eficiencia temporal de los modelos ASR (CPU default)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("Ejemplos:")[1] if __doc__ else None)
    p.add_argument("--datos", required=True,
                   help="carpeta con audio+.txt, o TSV/CSV estilo Common Voice")
    p.add_argument("--audio_root", default=None,
                   help="índice: raíz donde resolver las rutas relativas de audio "
                        "(default: la carpeta del índice)")
    p.add_argument("--hoja", default=None,
                   help="xlsx: nombre de la hoja (default: la primera)")
    p.add_argument("--col_audio", default=None,
                   help="índice: columna del audio por nombre (o número 0-based); "
                        "default: path/filename/audio/file/clip")
    p.add_argument("--col_ref", default=None,
                   help="índice: columna de la referencia por nombre (o número); "
                        "default: sentence/text/transcripcion/ref")
    p.add_argument("--modelos", default="whisper,wav2vec2",
                   help="lista separada por comas (default: ambos)")
    p.add_argument("--whisper_dir", default=os.environ.get("ASR_WHISPER_DIR", "models/modelo"))
    p.add_argument("--wav2vec2_dir", default=os.environ.get("ASR_WAV2VEC2_DIR", "models/modelo_wav2vec2"))
    p.add_argument("--device", default=os.environ.get("ASR_DEVICE", "cpu"),
                   help="default: cpu (pasa --device cuda si tienes GPU)")
    p.add_argument("--language", default=os.environ.get("ASR_LANGUAGE", "es"),
                   help="idioma forzado en Whisper ('' = no forzar)")
    p.add_argument("--batch_size", type=int, default=1,
                   help="en CPU casi no ayuda; 1 es lo seguro")
    p.add_argument("--segment_max_s", type=float, default=20.0)
    p.add_argument("--vad", default="auto", choices=["auto", "silero", "energy"])
    p.add_argument("--sin_filtros", action="store_true",
                   help="desactiva la capa anti-alucinación (modelo puro)")
    p.add_argument("--min_voiced", type=float, default=0.05)
    p.add_argument("--ctc_min_conf", type=float, default=0.5)
    p.add_argument("--calentamiento", type=int, default=1,
                   help="clips iniciales sin cronometrar (default 1; 0 = medir todos)")
    p.add_argument("--limite", type=int, default=0,
                   help="evaluar solo los primeros N clips (0 = todos)")
    p.add_argument("--salida", default="eval", help="carpeta de resultados (default eval/)")
    p.add_argument("--verboso", action="store_true",
                   help="muestra referencia vs hipótesis de cada clip")
    args = p.parse_args(argv)

    nombres = [m.strip() for m in args.modelos.split(",") if m.strip()]
    for m in nombres:
        if m not in ("whisper", "wav2vec2"):
            raise SystemExit(f"[eval] modelo desconocido: {m} (whisper | wav2vec2)")

    filtros = not args.sin_filtros
    from app.models.asr_manager import ModelManager
    mm = ModelManager(
        whisper_dir=args.whisper_dir, wav2vec2_dir=args.wav2vec2_dir,
        device=args.device, batch_size=args.batch_size,
        segment_max_s=args.segment_max_s, vad=args.vad,
        min_voiced=args.min_voiced if filtros else 0.0,
        ctc_min_conf=args.ctc_min_conf if filtros else 0.0,
        text_filters=filtros,
    )

    pares = cargar_pares(args.datos, args.audio_root, hoja=args.hoja,
                         col_audio=args.col_audio, col_ref=args.col_ref)
    if args.limite > 0:
        pares = pares[:args.limite]
    print(f"[eval] {len(pares)} clips | dispositivo: {args.device} | "
          f"filtros anti-alucinación: {'ON' if filtros else 'OFF'}\n")

    meta = {"fecha": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "device": args.device, "filtros": filtros,
            "language": args.language, "datos": os.path.abspath(args.datos),
            "num_clips": len(pares), "duracion_total_s": 0.0,
            "calentamiento": args.calentamiento,
            "dirs": {"whisper": mm.dirs["whisper"], "wav2vec2": mm.dirs["wav2vec2"]}}

    resultados = []
    for nombre in nombres:
        print(f"\n--- {nombre} ({mm.dirs[nombre]}) ---")
        r = evaluar_modelo(nombre, mm, pares, calentamiento=args.calentamiento,
                           language=args.language or None, verboso=args.verboso)
        resultados.append(r)
    if pares and resultados:
        # duración total la toma del primer modelo (los datos son los mismos)
        meta["duracion_total_s"] = round(
            sum(c["duracion_s"] for c in resultados[0]["clips"]), 3)

    rutas = guardar_salidas(resultados, meta, args.salida)
    imprimir_resumen(resultados, meta)
    print(f"\n[eval] resultados en: {os.path.abspath(args.salida)}/")
    for k, v in rutas.items():
        print(f"  - {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

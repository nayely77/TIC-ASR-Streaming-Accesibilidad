#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Informe de evaluación ASR: gráficas por modelo + comparativa + Word.

Lee el JSON que produce evaluar_modelos.py (eval/evaluacion_*.json) y
genera en --salida (default informes/):

  1. Gráficas PNG POR MODELO en <salida>/graficos/:
     wer_<modelo>.png, cer_<modelo>.png, rtf_<modelo>.png
     (barras por clip ordenadas de mayor a menor error + percentiles)
  2. Gráficas COMPARATIVAS (solo si hay 2+ modelos):
     comparativa_wer_cer.png (cajas), comparativa_rtf.png (cajas + tiempo
     real), comparativa_metricas.png (métricas globales por barras)
  3. informe_evaluacion_<fecha>.docx: tablas, gráficas embebidas y el
     VEREDICTO de qué modelo es mejor según WER / CER / RTF, con
     recomendación por caso de uso (streaming vs offline).

Dependencias (solo para este script):
    pip install matplotlib python-docx

Ejemplos:
    python informe_evaluacion.py                       # JSON más reciente de eval/
    python informe_evaluacion.py --json eval/evaluacion_20261207_120000.json
    python informe_evaluacion.py --salida informes
    python informe_evaluacion.py --ejemplo              # datos sintéticos, sin evaluar
"""

import argparse
import glob
import json
import os
import re
import sys
from datetime import datetime

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker
    import numpy as np
except ImportError:
    raise SystemExit("[informe] falta matplotlib: pip install matplotlib")

try:
    from docx import Document
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Cm, Pt, RGBColor
except ImportError:
    raise SystemExit("[informe] falta python-docx: pip install python-docx")

# ------------------------------------------------------------------ estilo

# Paul Tol (daltónico): azul para whisper, naranja para wav2vec2
CB_SAFE = ["#0077BB", "#EE7733", "#009988", "#CC3311", "#33BBEE", "#EE3377"]
G900, G700, G500, G400, G300, G200 = ("#111827", "#374151", "#6B7280",
                                      "#9CA3AF", "#D1D5DB", "#E5E7EB")


def _estilo_matplotlib():
    plt.rcParams.update({
        "font.sans-serif": ["DejaVu Sans"],
        "axes.unicode_minus": False,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "axes.edgecolor": G200,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.labelsize": 10,
        "axes.titlesize": 14,
        "axes.titleweight": "bold",
        "axes.titlepad": 14,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "figure.dpi": 200,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "savefig.facecolor": "#FFFFFF",
        "savefig.pad_inches": 0.3,
    })


def _color_modelo(nombre, idx):
    """Color fijo por modelo (whisper=azul, wav2vec2=naranja) o del ciclo CB_SAFE."""
    fijos = {"whisper": CB_SAFE[0], "wav2vec2": CB_SAFE[1]}
    return fijos.get(nombre, CB_SAFE[idx % len(CB_SAFE)])


def _pct(x):
    return f"{100 * x:.2f}%"


def _guardar(fig, ruta):
    fig.savefig(ruta, dpi=200, facecolor="white")
    plt.close(fig)
    print(f"  - grafico: {os.path.basename(ruta)}")


# ------------------------------------------------------- gráficas por modelo


def grafico_por_clips(res, metrica, ruta):
    """Barras de WER/CER/RTF por clip (orden descendente) con referencia.

    WER/CER: líneas de media y p95 del propio modelo.
    RTF: línea roja en 1.0 (tiempo real) + media.
    """
    modelo, agg = res["modelo"], res["agg"]
    color = _color_modelo(modelo, 0)
    es_rtf = metrica == "rtf"
    if es_rtf:
        datos = sorted((c["rtf"] for c in res["clips"]
                        if c["rtf"] is not None), reverse=True)
        titulo = (f"RTF por clip — {modelo} "
                  f"(corpus {agg['rtf_corpus']:.2f}, "
                  f"{agg['velocidad_x']:.2f}× tiempo real)")
        etiqueta = "RTF (transcurrido ÷ duración)"
    else:
        datos = sorted((c[metrica] for c in res["clips"]), reverse=True)
        nombre = {"wer": "WER", "cer": "CER"}[metrica]
        valor = {"wer": agg["wer_corpus"], "cer": agg["cer_corpus"]}[metrica]
        titulo = f"{nombre} por clip — {modelo} (corpus {_pct(valor)})"
        etiqueta = f"{nombre} por clip"

    if not datos:
        return None
    n = len(datos)
    fig, ax = plt.subplots(figsize=(12, 5), constrained_layout=True)
    ax.bar(range(1, n + 1), datos, color=color, width=0.8, zorder=3,
           edgecolor="white", linewidth=0.4)
    if es_rtf:
        ax.axhline(1.0, color="#CC3311", linestyle="--", linewidth=1.4,
                   zorder=4)
        ax.text(n + 0.5, 1.0, "tiempo real (RTF=1)", color="#CC3311",
                fontsize=9, va="center", ha="left")
        media = sum(datos) / n
        ax.axhline(media, color=G500, linestyle=":", linewidth=1.4, zorder=4)
        ax.text(n + 0.5, media, f"media {media:.2f}", color=G500,
                fontsize=9, va="center", ha="left")
        # margen para las etiquetas laterales
        ax.set_xlim(0.2, n + max(4, n * 0.16))
    else:
        media = sum(datos) / n
        p95 = sorted(datos)[int(0.95 * (n - 1))]
        ax.axhline(media, color=G500, linestyle=":", linewidth=1.4, zorder=4)
        ax.axhline(p95, color=G400, linestyle="--", linewidth=1.2, zorder=4)
        ax.text(n + 0.5, media, f"media {_pct(media)}", color=G500,
                fontsize=9, va="center", ha="left")
        ax.text(n + 0.5, p95, f"p95 {_pct(p95)}", color=G400,
                fontsize=9, va="center", ha="left")
        ax.set_xlim(0.2, n + max(4, n * 0.16))
        ax.yaxis.set_major_formatter(
            mticker.PercentFormatter(xmax=1, decimals=0))
        ax.set_ylim(0, max(datos) * 1.18)
    ax.set_title(titulo, loc="left")
    ax.set_xlabel("clips (ordenados de mayor a menor error)" if not es_rtf
                  else "clips (ordenados de más lento a más rápido)")
    ax.set_ylabel(etiqueta)
    ax.set_xticks(range(0, n + 1, max(1, n // 10)))
    ax.yaxis.grid(True, alpha=0.08, color=G300)
    ax.set_axisbelow(True)
    _guardar(fig, ruta)
    return ruta


# ------------------------------------------------------- gráficas comparativas


def grafico_comparativa_cajas(resultados, ruta):
    """Cajas WER (izq) y CER (der) por modelo, con los clips como puntos."""
    fig, ejes = plt.subplots(1, 2, figsize=(11, 5), constrained_layout=True)
    rng = np.random.default_rng(42)
    for ax, (metrica, nombre) in zip(ejes, (("wer", "WER por clip"),
                                           ("cer", "CER por clip"))):
        series = [[c[metrica] for c in r["clips"]] for r in resultados]
        nombres = [r["modelo"] for r in resultados]
        bp = ax.boxplot(series, patch_artist=True, widths=0.5,
                        showfliers=False, zorder=3)
        # etiquetas aparte: boxplot(labels=) se eliminó en matplotlib 3.11
        ax.set_xticks(range(1, len(nombres) + 1))
        ax.set_xticklabels(nombres)
        for caja, res in zip(bp["boxes"], resultados):
            c = _color_modelo(res["modelo"], resultados.index(res))
            caja.set_facecolor(c + "33")  # relleno muy suave
            caja.set_edgecolor(c)
            caja.set_linewidth(1.6)
        for med, res in zip(bp["medians"], resultados):
            med.set_color(_color_modelo(res["modelo"], 0))
            med.set_linewidth(2.2)
        for i, (serie, res) in enumerate(zip(series, resultados), start=1):
            c = _color_modelo(res["modelo"], 0)
            x = rng.normal(i, 0.05, size=len(serie))
            ax.scatter(x, serie, s=18, color=c, alpha=0.55, zorder=4,
                       edgecolors="white", linewidths=0.4)
        ganador = min(resultados,
                      key=lambda r: r["agg"][f"{metrica}_corpus"])
        ax.set_title(f"{nombre} — gana {ganador['modelo']} "
                    f"({_pct(ganador['agg'][f'{metrica}_corpus'])})",
                     loc="left", fontsize=12)
        ax.yaxis.set_major_formatter(
            mticker.PercentFormatter(xmax=1, decimals=0))
        ax.yaxis.grid(True, alpha=0.08, color=G300)
        ax.set_axisbelow(True)
    fig.suptitle("Comparativa de precisión por clip", fontsize=14,
                 fontweight="bold")
    _guardar(fig, ruta)
    return ruta


def grafico_comparativa_rtf(resultados, ruta):
    """Cajas RTF por modelo + línea de tiempo real."""
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    rng = np.random.default_rng(42)
    series = [[c["rtf"] for c in r["clips"] if c["rtf"] is not None]
              for r in resultados]
    nombres = [r["modelo"] for r in resultados]
    bp = ax.boxplot(series, patch_artist=True, widths=0.5,
                    showfliers=False, zorder=3)
    # etiquetas aparte: boxplot(labels=) se eliminó en matplotlib 3.11
    ax.set_xticks(range(1, len(nombres) + 1))
    ax.set_xticklabels(nombres)
    for caja, res in zip(bp["boxes"], resultados):
        c = _color_modelo(res["modelo"], 0)
        caja.set_facecolor(c + "33")
        caja.set_edgecolor(c)
        caja.set_linewidth(1.6)
    for med, res in zip(bp["medians"], resultados):
        med.set_color(_color_modelo(res["modelo"], 0))
        med.set_linewidth(2.2)
    for i, (serie, res) in enumerate(zip(series, resultados), start=1):
        c = _color_modelo(res["modelo"], 0)
        x = rng.normal(i, 0.05, size=len(serie))
        ax.scatter(x, serie, s=18, color=c, alpha=0.55, zorder=4,
                   edgecolors="white", linewidths=0.4)
    ax.axhline(1.0, color="#CC3311", linestyle="--", linewidth=1.4, zorder=4)
    ax.text(len(nombres) + 0.45, 1.0, "tiempo real (RTF=1)", color="#CC3311",
            fontsize=9, va="center", ha="left")
    ganador = min(resultados, key=lambda r: r["agg"]["rtf_corpus"])
    ax.set_title(f"RTF por clip — gana {ganador['modelo']} "
                 f"({ganador['agg']['rtf_corpus']:.2f}, "
                 f"{ganador['agg']['velocidad_x']:.2f}× tiempo real)",
                 loc="left", fontsize=12)
    ax.set_ylabel("RTF (transcurrido ÷ duración)")
    ax.set_xlim(0.5, len(nombres) + max(1.5, len(nombres) * 0.35))
    ax.yaxis.grid(True, alpha=0.08, color=G300)
    ax.set_axisbelow(True)
    _guardar(fig, ruta)
    return ruta


def grafico_metricas_globales(resultados, ruta):
    """Panel resumen: barras de WER/CER corpus (izq) y RTF (der) por modelo."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.5),
                                 constrained_layout=True)
    nombres = [r["modelo"] for r in resultados]
    x = np.arange(len(nombres))

    # (a) WER y CER corpus
    ancho = 0.7 / 2
    for i, (metrica, etiqueta) in enumerate((("wer_corpus", "WER"),
                                             ("cer_corpus", "CER"))):
        valores = [100 * r["agg"][metrica] for r in resultados]
        barras = a1.bar(x + (i - 0.5) * ancho, valores, width=ancho * 0.85,
                        color=CB_SAFE[i], label=etiqueta, zorder=3,
                        edgecolor="white", linewidth=0.3)
        for b, v, r in zip(barras, valores, resultados):
            a1.text(b.get_x() + b.get_width() / 2,
                    b.get_height() + max(valores) * 0.02, f"{v:.2f}%",
                    ha="center", va="bottom", fontsize=9,
                    color=G900 if i == 0 else G500)
    a1.set_xticks(x)
    a1.set_xticklabels(nombres)
    a1.set_ylim(0, max(100 * r["agg"]["wer_corpus"] for r in resultados) * 1.25)
    a1.set_ylabel("% de error (corpus)")
    a1.set_title("Precisión global (menor es mejor)", loc="left",
                 fontsize=12)
    a1.yaxis.set_major_formatter(mticker.PercentFormatter(decimals=0))
    a1.legend(loc="upper left", bbox_to_anchor=(1.01, 1))
    a1.yaxis.grid(True, alpha=0.08, color=G300)
    a1.set_axisbelow(True)

    # (b) RTF corpus
    valores = [r["agg"]["rtf_corpus"] for r in resultados]
    barras = a2.bar(x, valores, width=0.5, zorder=3, edgecolor="white",
                    color=[_color_modelo(r["modelo"], i)
                           for i, r in enumerate(resultados)])
    for b, v, r in zip(barras, valores, resultados):
        a2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.05,
                f"{v:.2f}  ({r['agg']['velocidad_x']:.2f}×)", ha="center",
                va="bottom", fontsize=9, color=G900)
    a2.axhline(1.0, color="#CC3311", linestyle="--", linewidth=1.4, zorder=4)
    a2.text(len(nombres) - 0.55, 1.0 + 0.04, "tiempo real (RTF=1)",
            color="#CC3311", fontsize=9, ha="right")
    a2.set_xticks(x)
    a2.set_xticklabels(nombres)
    a2.set_ylim(0, max(valores) * 1.28)
    a2.set_ylabel("RTF (menor es mejor)")
    a2.set_title("Eficiencia temporal global", loc="left", fontsize=12)
    a2.yaxis.grid(True, alpha=0.08, color=G300)
    a2.set_axisbelow(True)
    _guardar(fig, ruta)
    return ruta


# ------------------------------------------------------------------ veredicto


def decidir_veredicto(resultados):
    """Compara WER / CER / RTF corpus y decide el mejor modelo.

    Un punto por métrica ganada (empate exacto = medio punto). Si hay
    empate en puntos, decide el WER: la precisión es la métrica
    principal de un ASR (la velocidad se compensa con GPU; el error no).
    """
    if len(resultados) < 2:
        return {"comparable": False,
                "global": resultados[0]["modelo"] if resultados else None,
                "ganadores": {}, "puntos": {}}
    metricas = {"WER": "wer_corpus", "CER": "cer_corpus", "RTF": "rtf_corpus"}
    ganadores, puntos = {}, {r["modelo"]: 0.0 for r in resultados}
    for nombre, clave in metricas.items():
        mejor = min(resultados, key=lambda r: r["agg"][clave])
        empatados = [r for r in resultados
                     if abs(r["agg"][clave] - mejor["agg"][clave]) < 1e-12]
        if len(empatados) == len(resultados):
            ganadores[nombre] = "empate"
            for r in resultados:
                puntos[r["modelo"]] += 0.5
        else:
            ganadores[nombre] = mejor["modelo"]
            puntos[mejor["modelo"]] += 1
    mejor_puntaje = max(puntos.values())
    candidatos = [m for m, p in puntos.items() if p == mejor_puntaje]
    global_ = candidatos[0] if len(candidatos) == 1 else ganadores["WER"]
    return {"comparable": True, "global": global_, "ganadores": ganadores,
            "puntos": puntos}


def _texto_veredicto_corto(v, resultados):
    if not v["comparable"]:
        r = resultados[0]
        return (f"solo se evaluó {r['modelo']} (WER {_pct(r['agg']['wer_corpus'])}, "
                f"RTF {r['agg']['rtf_corpus']:.2f}); re-ejecuta sin --modelos "
                f"para comparar los dos")
    por = ", ".join(f"{m}→{g}" for m, g in v["ganadores"].items())
    return f"mejor modelo global: {v['global']} ({por})"


def _texto_modelo(res):
    """Párrafo de resultados con los números reales del modelo."""
    a = res["agg"]
    ops = a["ops_palabras"]
    wer = a["wer_corpus"] * 100
    if wer < 5:
        nivel = "un nivel excelente, típico de frase leída limpia dentro del dominio del fine-tuning"
    elif wer < 15:
        nivel = "un buen nivel, dentro del rango habitual de los test de Common Voice"
    elif wer < 30:
        nivel = "un nivel mejorable: conviene revisar los peores clips de la tabla inferior (ruido, codec o dominio fuera del entrenamiento)"
    else:
        nivel = "un nivel bajo: el audio parece estar fuera del dominio del fine-tuning (ver sección Calidad del README)"
    if a["rtf_corpus"] < 1:
        rapidez = f"más rápido que tiempo real ({a['velocidad_x']:.2f}×)"
    else:
        rapidez = f"{a['velocidad_x']:.2f}× más lento que tiempo real"
    calidad = (f"La capa anti-alucinación descartó {a['voiced_skip']} segmentos sin "
               f"voz y {a['low_conf']} por baja confianza, y filtró {a['text_filtered']} "
               f"textos basura; {a['hip_vacias']} hipótesis quedaron vacías.")
    return (f"{res['modelo']} transcribió {a['clips_ok']} clips "
            f"({a['audio_total_s']:.1f} s de audio) en {a['infer_total_s']:.1f} s "
            f"de inferencia: RTF {a['rtf_corpus']:.2f}, {rapidez}. Su WER corpus es "
            f"{_pct(a['wer_corpus'])} ({ops['s']} sustituciones, {ops['d']} borrados "
            f"y {ops['i']} inserciones sobre {ops['n']} palabras), lo que refleja "
            f"{nivel}. El CER corpus es {_pct(a['cer_corpus'])}, sensible a faltas de "
            f"ortografía y acentos. {calidad}")


def _tabla_peores(res):
    """Filas [clip, WER, referencia, hipótesis] de los 5 peores por WER."""
    peores = sorted(res["clips"], key=lambda c: -c["wer"])[:5]

    def corta(t, n=80):
        t = (t or "").strip()
        return t[:n] + ("…" if len(t) > n else "")

    filas = [["Clip", "WER", "Referencia", "Hipótesis"]]
    for c in peores:
        filas.append([c["archivo"], _pct(c["wer"]),
                      corta(c["referencia"]) or "—",
                      corta(c["hipotesis"]) or "(vacía)"])
    return filas


# ------------------------------------------------------------- docx (python-docx)


def _estilos_doc(doc):
    """Tipografía del informe: Calibri, negro, interlineado 1.3."""
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(11)
    normal.font.color.rgb = RGBColor(0, 0, 0)
    normal.paragraph_format.line_spacing = 1.3
    normal.paragraph_format.space_after = Pt(6)
    titulo = doc.styles["Title"]
    titulo.font.name = "Calibri"
    titulo.font.size = Pt(22)
    titulo.font.bold = True
    titulo.font.color.rgb = RGBColor(0, 0, 0)
    for nivel, tam in ((1, 16), (2, 13), (3, 11.5)):
        est = doc.styles[f"Heading {nivel}"]
        est.font.name = "Calibri"
        est.font.size = Pt(tam)
        est.font.bold = True
        est.font.color.rgb = RGBColor(0, 0, 0)
        est.paragraph_format.space_before = Pt(16 if nivel == 1 else 10)
        est.paragraph_format.space_after = Pt(6)
        est.paragraph_format.keep_with_next = True


def _celda(celda, texto, negrita=False, fondo=None, tam=None, centrar=False):
    p = celda.paragraphs[0]
    p.alignment = (WD_ALIGN_PARAGRAPH.CENTER if centrar
                   else WD_ALIGN_PARAGRAPH.LEFT)
    p.paragraph_format.line_spacing = 1.0
    p.paragraph_format.space_after = Pt(2)
    run = p.add_run(str(texto))
    run.font.bold = negrita
    if tam:
        run.font.size = Pt(tam)
    if fondo:
        tcPr = celda._tc.get_or_add_tcPr()
        shd = OxmlElement("w:shd")
        shd.set(qn("w:val"), "clear")
        shd.set(qn("w:fill"), fondo)
        tcPr.append(shd)


def _tabla(doc, filas, anchos_cm=None, tam=9.5):
    """Tabla con estilo Grid, cabecera sombreada (se repite entre páginas)."""
    t = doc.add_table(rows=len(filas), cols=len(filas[0]))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, fila in enumerate(filas):
        trPr = t.rows[i]._tr.get_or_add_trPr()
        trPr.append(OxmlElement("w:cantSplit"))
        if i == 0:
            trPr.append(OxmlElement("w:tblHeader"))
        for j, texto in enumerate(fila):
            _celda(t.rows[i].cells[j], texto, negrita=(i == 0),
                   fondo="DBEAFE" if i == 0 else None, tam=tam,
                   centrar=(i == 0 or (j > 0 and len(str(texto)) <= 12)))
    if anchos_cm:
        for fila in t.rows:
            for celda, ancho in zip(fila.cells, anchos_cm):
                celda.width = Cm(ancho)
    return t


def _figura(doc, ruta, caption, num, ancho_cm=15.0):
    """Imagen centrada + pie 'Figura N — ...' (juntos, sin separarse)."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_before = Pt(8)
    p.add_run().add_picture(ruta, width=Cm(ancho_cm))
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = cap.add_run(f"Figura {num} — {caption}")
    run.font.size = Pt(9.5)
    run.font.italic = True
    run.font.color.rgb = RGBColor(0x55, 0x55, 0x55)
    cap.paragraph_format.space_after = Pt(10)


def _pie_pagina(doc):
    """Número de página centrado (campo PAGE)."""
    p = doc.sections[0].footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    run.font.size = Pt(9)
    run.font.color.rgb = RGBColor(0x80, 0x80, 0x80)
    fld1 = OxmlElement("w:fldChar")
    fld1.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = "PAGE"
    fld2 = OxmlElement("w:fldChar")
    fld2.set(qn("w:fldCharType"), "end")
    for el in (fld1, instr, fld2):
        run._r.append(el)


def _texto_veredicto(v, resultados):
    """Frase(s) del veredicto con los números y márgenes reales."""
    if not v["comparable"]:
        r = resultados[0]
        return (f"Solo se evaluó un modelo ({r['modelo']}): WER "
                f"{_pct(r['agg']['wer_corpus'])}, CER {_pct(r['agg']['cer_corpus'])} "
                f"y RTF {r['agg']['rtf_corpus']:.2f} "
                f"({r['agg']['velocidad_x']:.2f}× tiempo real). Para comparar los dos "
                f"modelos, vuelve a ejecutar evaluar_modelos.py sin --modelos.")
    partes = []
    for nombre, clave, fmt in (("WER", "wer_corpus", _pct),
                               ("CER", "cer_corpus", _pct),
                               ("RTF", "rtf_corpus", lambda x: f"{x:.2f}")):
        gan = v["ganadores"].get(nombre)
        orden = sorted(resultados, key=lambda r: r["agg"][clave])
        detalle = " vs ".join(f"{r['modelo']} {fmt(r['agg'][clave])}"
                             for r in orden)
        partes.append(f"{nombre} ({detalle}) → gana "
                      f"{gan if gan != 'empate' else 'empate'}")
    return (f"{v['global']} es el mejor modelo global de este conjunto. "
            f"Por métrica: " + "; ".join(partes) + ".")


def _texto_recomendacion(v, resultados):
    """Recomendación por caso de uso con los números de cada modelo."""
    if not v["comparable"]:
        return ("Con un solo modelo evaluado no hay comparativa posible; el "
                "detalle de sus métricas está en la sección 3.")
    g_wer = v["ganadores"].get("WER")
    g_rtf = v["ganadores"].get("RTF")
    if g_wer == g_rtf and g_wer:
        return (f"{g_wer} gana tanto en precisión como en velocidad: es el "
                f"modelo recomendado para el streaming en vivo "
                f"(/api/ws/transcribe) y también para la transcripción por "
                f"lotes (/api/transcribe).")
    if g_wer and g_rtf:
        mejor_wer = min(resultados, key=lambda r: r["agg"]["wer_corpus"])
        peor_wer = max(resultados, key=lambda r: r["agg"]["wer_corpus"])
        mejor_rtf = min(resultados, key=lambda r: r["agg"]["rtf_corpus"])
        peor_rtf = max(resultados, key=lambda r: r["agg"]["rtf_corpus"])
        return (f"Recomendación por caso de uso. Para transcribir entrevistas "
                f"grabadas (endpoint REST por lotes) se recomienda {g_wer}: su "
                f"WER es {_pct(mejor_wer['agg']['wer_corpus'])} frente al "
                f"{_pct(peor_wer['agg']['wer_corpus'])} de {peor_wer['modelo']}. "
                f"Para el streaming en vivo (WebSocket), donde responder antes "
                f"de que termine el audio pesa más que la última palabra, se "
                f"recomienda {g_rtf}: su RTF es "
                f"{mejor_rtf['agg']['rtf_corpus']:.2f} frente al "
                f"{peor_rtf['agg']['rtf_corpus']:.2f} de {peor_rtf['modelo']}. "
                f"En la Tesla T4 el RTF de {g_wer} baja varias veces, así que "
                f"con GPU puede usarse también en vivo.")
    return "No hay recomendación comparativa disponible."


def generar_docx(resultados, meta, rutas, ruta_docx):
    """Construye el informe completo con tablas, figuras y veredicto."""
    doc = Document()
    _estilos_doc(doc)
    _pie_pagina(doc)
    sec = doc.sections[0]
    sec.left_margin, sec.right_margin = Cm(3.0), Cm(2.5)
    sec.top_margin, sec.bottom_margin = Cm(2.54), Cm(2.54)

    v = decidir_veredicto(resultados)
    num_fig = [0]

    def fig(clave, caption, ancho=15.0):
        if clave in rutas:
            num_fig[0] += 1
            _figura(doc, rutas[clave], caption, num_fig[0], ancho)

    # ------- cabecera del informe -------
    doc.add_paragraph("Informe de evaluación de modelos ASR", style="Title")
    sub = doc.add_paragraph()
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = sub.add_run(
        f"{meta.get('fecha', '')} · dispositivo "
        f"{str(meta.get('device', '?')).upper()} · filtros anti-alucinación "
        f"{'activadas' if meta.get('filtros') else 'desactivadas'} · idioma "
        f"{meta.get('language') or 'es'}")
    run.font.size = Pt(10)
    run.font.color.rgb = RGBColor(0x55, 0x55, 0x55)
    linea = doc.add_paragraph()
    linea.paragraph_format.space_after = Pt(12)
    pPr = linea._p.get_or_add_pPr()
    pBdr = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), "8")
    bottom.set(qn("w:color"), "1F4E79")
    bottom.set(qn("w:space"), "1")
    pBdr.append(bottom)
    pPr.append(pBdr)

    # ------- 1. resumen ejecutivo -------
    doc.add_heading("1. Resumen ejecutivo", level=1)
    dur = float(meta.get("duracion_total_s", 0.0))
    doc.add_paragraph(
        f"Se evaluaron {len(resultados)} modelos sobre {meta.get('num_clips', '?')} "
        f"clips ({int(dur // 60)} min {int(dur % 60)} s de audio) con las "
        f"transcripciones de referencia del dataset. La tabla resume las tres "
        f"métricas: WER y CER (menor es mejor) y RTF (transcurrido entre "
        f"duración; menor a 1 significa más rápido que el tiempo real).")
    filas = [["Modelo", "WER", "CER", "RTF", "Velocidad", "Clips"]]
    for r in resultados:
        a = r["agg"]
        filas.append([r["modelo"], _pct(a["wer_corpus"]),
                      _pct(a["cer_corpus"]), f"{a['rtf_corpus']:.2f}",
                      f"{a['velocidad_x']:.2f}×",
                      f"{a['clips_ok']}/{meta.get('num_clips', a['clips_ok'])}"])
    _tabla(doc, filas, [2.8, 2.2, 2.2, 2.0, 2.6, 2.6])
    vp = doc.add_paragraph()
    vp.paragraph_format.space_before = Pt(10)
    run = vp.add_run("Veredicto: " + _texto_veredicto(v, resultados))
    run.font.bold = True

    # ------- 2. datos y configuración -------
    doc.add_heading("2. Datos y configuración", level=1)
    modelos_str = ", ".join(
        f"{r['modelo']} ({meta.get('dirs', {}).get(r['modelo'], '—')})"
        for r in resultados)
    doc.add_paragraph(
        f"Los {meta.get('num_clips', '?')} clips provienen de "
        f"{meta.get('datos', '?')} y suman {int(dur // 60)} min "
        f"{int(dur % 60)} s de audio. La comparación se hace sobre texto "
        f"normalizado (minúsculas, sin puntuación, acentos intactos) para no "
        f"penalizar que Whisper puntué y Wav2Vec2 no. Cada clip pasó por el "
        f"mismo pipeline de producción del backend (VAD, segmentación de "
        f"audios largos y capa de calidad), así que las métricas reflejan lo "
        f"que el backend realmente devuelve. El primer clip de cada modelo se "
        f"usó como calentamiento: cuenta para WER/CER pero su tiempo no "
        f"contamina el RTF. Modelos evaluados: {modelos_str}. Se evaluaron "
        f"{meta.get('calentamiento', 0)} clip(s) de calentamiento por modelo.")

    # ------- 3. resultados por modelo -------
    doc.add_heading("3. Resultados por modelo", level=1)
    for i, res in enumerate(resultados):
        doc.add_heading(f"3.{i + 1} {res['modelo']}", level=2)
        doc.add_paragraph(_texto_modelo(res))
        a = res["agg"]
        ops, opc = a["ops_palabras"], a["ops_caracteres"]
        filas = [
            ["Métrica", "Valor"],
            ["WER corpus (S+D+I)/N", _pct(a["wer_corpus"])],
            ["WER por clip (media · p50 · p95)",
             f"{_pct(a['wer_media'])} · {_pct(a['wer_p50'])} · "
             f"{_pct(a['wer_p95'])}"],
            ["CER corpus", _pct(a["cer_corpus"])],
            ["CER medio por clip", _pct(a["cer_media"])],
            ["Errores de palabra S / D / I",
             f"{ops['s']} / {ops['d']} / {ops['i']} (sobre {ops['n']} palabras)"],
            ["RTF corpus / media por clip",
             f"{a['rtf_corpus']:.2f} / {a['rtf_media']:.2f}"],
            ["Velocidad", f"{a['velocidad_x']:.2f}× tiempo real"],
            ["Audio → inferencia",
             f"{a['audio_total_s']:.1f} s → {a['infer_total_s']:.1f} s"],
            ["Anti-alucinación (sin voz / conf. baja / texto filtrado)",
             f"{a['voiced_skip']} / {a['low_conf']} / {a['text_filtered']}"],
            ["Hipótesis vacías / errores de audio",
             f"{a['hip_vacias']} / {len(res['errores'])}"],
            ["Carga del modelo (medida aparte)", f"{res['carga_s']:.1f} s"],
        ]
        _tabla(doc, filas, [8.0, 7.5])
        fig(f"wer_{res['modelo']}",
            f"WER por clip de {res['modelo']}, ordenado de mayor a menor error",
            15.0)
        fig(f"cer_{res['modelo']}",
            f"CER por clip de {res['modelo']}, ordenado de mayor a menor error",
            15.0)
        fig(f"rtf_{res['modelo']}",
            f"RTF por clip de {res['modelo']}; la línea roja marca el tiempo real",
            15.0)
        if any(c["wer"] > 0 for c in res["clips"]):
            doc.add_paragraph("Clips con mayor WER (donde mirar primero):")
            _tabla(doc, _tabla_peores(res), [3.0, 1.6, 5.5, 5.4], tam=9)

    # ------- 4. comparativa -------
    if v["comparable"]:
        doc.add_heading("4. Comparativa", level=1)
        doc.add_paragraph(
            f"Las cajas muestran la distribución por clip de cada modelo "
            f"(los puntos son clips individuales): la caja cubre del p25 al "
            f"p75 y la línea central es la mediana. {_texto_veredicto(v, resultados)}")
        fig("comp_wer_cer",
            "Distribución de WER y CER por clip y modelo", 14.5)
        fig("comp_rtf",
            "Distribución de RTF por clip y modelo; la línea roja marca el tiempo real",
            12.5)
        fig("comp_metricas",
            "Métricas globales por modelo: error corpus (izquierda) y eficiencia temporal (derecha)",
            14.5)
        filas = [["Métrica", *[r["modelo"] for r in resultados], "Mejor"]]
        for nombre, clave, fmt in (("WER", "wer_corpus", _pct),
                                   ("CER", "cer_corpus", _pct),
                                   ("RTF", "rtf_corpus",
                                    lambda x: f"{x:.2f}")):
            fila = [nombre]
            fila += [fmt(r["agg"][clave]) for r in resultados]
            fila.append(v["ganadores"].get(nombre, "—"))
            filas.append(fila)
        anchos = [2.4] + [3.4] * len(resultados) + [2.9]
        _tabla(doc, filas, anchos)

    # ------- veredicto -------
    num = 5 if v["comparable"] else 4
    doc.add_heading(f"{num}. Veredicto y recomendación", level=1)
    doc.add_paragraph(_texto_veredicto(v, resultados))
    if v["comparable"]:
        filas = [["Métrica", "Ganador", "Valores (mejor a peor)"]]
        for nombre, clave, fmt in (("WER", "wer_corpus", _pct),
                                   ("CER", "cer_corpus", _pct),
                                   ("RTF", "rtf_corpus",
                                    lambda x: f"{x:.2f}")):
            orden = sorted(resultados, key=lambda r: r["agg"][clave])
            detalle = " vs ".join(f"{r['modelo']} {fmt(r['agg'][clave])}"
                                  for r in orden)
            filas.append([nombre, v["ganadores"].get(nombre, "—"), detalle])
        _tabla(doc, filas, [2.5, 3.0, 10.0])
    doc.add_paragraph(_texto_recomendacion(v, resultados))
    doc.add_paragraph(
        "Nota: si esta evaluación se hizo con la capa anti-alucinación "
        "activada (lo normal), re-ejecutar evaluar_modelos.py con "
        "--sin_filtros y comparar ambos informes permite medir cuánto "
        "aporta esa capa sobre este dataset.")
    doc.save(ruta_docx)
    print(f"  - documento: {os.path.basename(ruta_docx)}")
    return ruta_docx


# --------------------------------------------------------------------- main


def _ultimo_json(dir_="eval"):
    cands = sorted(glob.glob(os.path.join(dir_, "evaluacion_*.json")),
                   key=os.path.getmtime)
    if not cands:
        raise SystemExit(f"[informe] no hay evaluacion_*.json en {dir_}/; "
                         f"ejecuta primero evaluar_modelos.py (o pasa --json)")
    return cands[-1]


def _resultados_ejemplo():
    """Dataset sintético para --ejemplo: whisper preciso y lento frente a
    wav2vec2 impreciso y rápido. Sirve para ver qué produce el informe sin
    haber ejecutado todavía la evaluación real."""
    from evaluar_modelos import percentil

    def modelo(nombre, ks, rtf_base, paso_rtf, calidad):
        clips, op_s, op_d, n_tot, rtf_lista = [], 0, 0, 0, []
        for i, k in enumerate(ks):  # k = palabras erróneas de 12
            dur = round(4.0 + 0.5 * i, 1)
            rtf = None if i == 0 else round(rtf_base + paso_rtf * i, 3)
            if rtf is not None:
                rtf_lista.append(rtf)
            s, d = k // 2, k - k // 2
            op_s += s
            op_d += d
            n_tot += 12
            clips.append({
                "archivo": f"spontaneous-speech-es-{i + 1}.mp3",
                "referencia": "La entrevista se grabó con el micrófono del portátil",
                "hipotesis": ("la entrevista se grabó con el micrófono del portátil"
                              if k == 0 else
                              "la entrevista se grabo con el microfono del portátil"),
                "duracion_s": dur,
                "transcurrido_s": round(dur * (rtf or 2.0), 3),
                "rtf": rtf, "wer": round(k / 12, 4),
                "cer": round(k / 12 * 0.3, 4), "palabras_ref": 12,
                "errores": {"s": s, "d": d, "i": 0},
                "calentamiento": i == 0,
            })
        wers = [c["wer"] for c in clips]
        cers = [c["cer"] for c in clips]
        tot_ela = sum(c["transcurrido_s"] for c in clips[1:])
        tot_dur = sum(c["duracion_s"] for c in clips[1:])
        return {
            "modelo": nombre, "carga_s": 6.2, "clips": clips, "errores": [],
            "agg": {
                "wer_corpus": (op_s + op_d) / n_tot,
                "cer_corpus": sum(cers) / len(cers),
                "ops_palabras": {"s": op_s, "d": op_d, "i": 0, "n": n_tot},
                "ops_caracteres": {"s": op_s * 3, "d": op_d * 3, "i": 0,
                                   "n": n_tot * 8},
                "wer_media": sum(wers) / len(wers),
                "wer_p50": percentil(wers, 50),
                "wer_p95": percentil(wers, 95),
                "cer_media": sum(cers) / len(cers),
                "rtf_corpus": tot_ela / tot_dur,
                "velocidad_x": tot_dur / tot_ela,
                "rtf_media": sum(rtf_lista) / len(rtf_lista),
                "audio_total_s": round(tot_dur, 3),
                "infer_total_s": round(tot_ela, 3),
                "clips_ok": len(clips), "hip_vacias": 1,
                **calidad,
            },
        }

    resultados = [
        modelo("whisper", [0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 4], 1.70, 0.04,
               {"voiced_skip": 1, "low_conf": 0, "text_filtered": 1}),
        modelo("wav2vec2", [1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5], 0.45, 0.02,
               {"voiced_skip": 0, "low_conf": 2, "text_filtered": 0}),
    ]
    meta = {"fecha": datetime.now().strftime("%Y-%m-%d %H:%M"), "device": "cpu",
            "filtros": True, "language": "es",
            "datos": "(dataset sintético de ejemplo)", "num_clips": 12,
            "duracion_total_s": 87.0, "calentamiento": 1,
            "dirs": {"whisper": "models/modelo",
                     "wav2vec2": "models/modelo_wav2vec2"}}
    return meta, resultados


def _fecha_salida(meta, ruta_json):
    try:
        return datetime.strptime(meta.get("fecha", ""),
                                 "%Y-%m-%d %H:%M").strftime("%Y%m%d_%H%M")
    except ValueError:
        m = re.search(r"(\d{8}_\d{6})", os.path.basename(ruta_json))
        if m:
            return m.group(1)[:-2]
        return datetime.now().strftime("%Y%m%d_%H%M")


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Gráficas e informe Word (.docx) desde el JSON de evaluar_modelos.py",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("Ejemplos:")[1] if __doc__ else None)
    ap.add_argument("--json", default=None,
                    help="ruta del evaluacion_*.json (default: el más reciente en eval/)")
    ap.add_argument("--salida", default="informes",
                    help="carpeta del informe y las gráficas (default informes/)")
    ap.add_argument("--ejemplo", action="store_true",
                    help="generar el informe con datos sintéticos (sin evaluar)")
    args = ap.parse_args(argv)

    if args.ejemplo:
        meta, resultados = _resultados_ejemplo()
        ruta_json = "(ejemplo sintético)"
    else:
        ruta_json = args.json or _ultimo_json("eval")
        with open(ruta_json, encoding="utf-8") as fh:
            data = json.load(fh)
        meta = data.get("meta") or {}
        resultados = data.get("resultados") or []
        if not resultados:
            raise SystemExit(f"[informe] {ruta_json} no tiene resultados; "
                             f"ejecuta evaluar_modelos.py primero")

    _estilo_matplotlib()
    dir_graf = os.path.join(args.salida, "graficos")
    os.makedirs(dir_graf, exist_ok=True)
    print(f"[informe] leyendo {os.path.basename(ruta_json)}: "
          f"{len(resultados)} modelo(s), {meta.get('num_clips', '?')} clips")

    rutas = {}
    for res in resultados:
        for metrica in ("wer", "cer", "rtf"):
            ruta = grafico_por_clips(
                res, metrica,
                os.path.join(dir_graf, f"{metrica}_{res['modelo']}.png"))
            if ruta:
                rutas[f"{metrica}_{res['modelo']}"] = ruta
    if len(resultados) >= 2:
        grafico_comparativa_cajas(resultados,
                                  os.path.join(dir_graf, "comparativa_wer_cer.png"))
        grafico_comparativa_rtf(resultados,
                                os.path.join(dir_graf, "comparativa_rtf.png"))
        grafico_metricas_globales(resultados,
                                  os.path.join(dir_graf, "comparativa_metricas.png"))
        rutas["comp_wer_cer"] = os.path.join(dir_graf, "comparativa_wer_cer.png")
        rutas["comp_rtf"] = os.path.join(dir_graf, "comparativa_rtf.png")
        rutas["comp_metricas"] = os.path.join(dir_graf, "comparativa_metricas.png")

    ruta_docx = os.path.join(
        args.salida,
        f"informe_evaluacion_{_fecha_salida(meta, ruta_json)}.docx")
    generar_docx(resultados, meta, rutas, ruta_docx)

    v = decidir_veredicto(resultados)
    print(f"\n[informe] VEREDICTO: {_texto_veredicto_corto(v, resultados)}")
    print(f"[informe] documento: {os.path.abspath(ruta_docx)}")
    print(f"[informe] gráficas:  {os.path.abspath(dir_graf)}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())

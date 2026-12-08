# TIC-ASR-Streaming-Accesibilidad 🎙️⚡

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24986749.svg)](https://doi.org/10.5281/zenodo.24986749)
[![GitHub release](https://img.shields.io/github/v/release/nayely77/TIC-ASR-Streaming-Accesibilidad)](https://github.com/nayely77/TIC-ASR-Streaming-Accesibilidad/releases/latest)

Repositorio del **Trabajo de Integración Curricular (TIC)** de la **Universidad Nacional de Loja (UNL)**: *Análisis comparativo de modelos de reconocimiento automático del habla (ASR) en streaming para la accesibilidad comunicativa de personas con discapacidad auditiva*.

---

## 📌 Descripción del proyecto

Este proyecto implementa un sistema de reconocimiento automático del habla (*Automatic Speech Recognition*, ASR) en streaming y compara el desempeño de dos modelos previamente ajustados (*fine-tuning*): **Whisper** y **Wav2Vec2**.

La evaluación considera la precisión de las transcripciones mediante las métricas **Word Error Rate (WER)** y **Character Error Rate (CER)**, así como la eficiencia temporal mediante el tiempo de procesamiento y el factor de tiempo real (*Real-Time Factor*, RTF).

El sistema cuenta con un backend desarrollado con Flask, una interfaz web desarrollada con React y mecanismos de comunicación para la transcripción en streaming.

---

## 📂 Estructura del repositorio

```text
TIC-ASR-Streaming-Accesibilidad/
├── asr-docker/
│   └── asr-docker/              # Configuración para ejecución con Docker
├── asr-frontend/
│   └── asr-frontend/            # Interfaz web desarrollada con React
├── backend/
│   ├── app/                     # Aplicación Flask
│   │   ├── controllers/         # Controladores de la API
│   │   ├── middleware/          # Middleware de autenticación
│   │   ├── models/              # Gestión y procesamiento de modelos
│   │   └── views/               # Vistas y respuestas de la API
│   ├── eval/                    # Resumen de resultados de evaluación
│   ├── informes/                # Gráficos de evaluación
│   ├── models/
│   │   ├── modelo/              # Modelo Whisper ajustado
│   │   └── modelo_wav2vec2/     # Modelo Wav2Vec2 ajustado
│   ├── requirements.txt         # Dependencias del backend
│   └── run.py                   # Punto de entrada del backend
├── notebooks/                   # Notebooks de experimentación
├── .gitattributes               # Configuración de Git LFS
├── .gitignore                   # Archivos excluidos del control de versiones
└── README.md
```

---

## 🧪 Evaluación de los modelos

La evaluación comparativa utiliza audios pregrabados en español con sus respectivas transcripciones de referencia.

Se consideran las siguientes métricas:

- **WER:** proporción de errores a nivel de palabra.
- **CER:** proporción de errores a nivel de carácter.
- **RTF:** relación entre el tiempo de procesamiento y la duración del audio.

El resumen de los resultados de evaluación se encuentra en:

`backend/eval/RESUMEN_50_AUDIOS.md`

---

## 🛠️ Tecnologías utilizadas

- **Python y Flask:** desarrollo del backend y servicios de transcripción.
- **React y Vite:** desarrollo de la interfaz web.
- **Whisper y Wav2Vec2:** modelos de reconocimiento automático del habla.
- **Git y Git LFS:** control de versiones y almacenamiento de los archivos de los modelos.
- **Docker:** configuración para la ejecución contenerizada.

---

## 📦 Modelos y descarga del repositorio

Los modelos ajustados se encuentran en `backend/models/`. Debido al tamaño de sus archivos de pesos, se utiliza **Git Large File Storage (Git LFS)**.

Para clonar el repositorio y descargar los modelos, se requiere tener Git y Git LFS instalados:

```bash
git lfs install
git clone https://github.com/nayely77/TIC-ASR-Streaming-Accesibilidad.git
```

---

## 📚 Publicación y versionado

El código fuente se encuentra disponible en GitHub y las versiones publicadas se archivan en Zenodo.

- **Versión actual:** [v1.1.0](https://github.com/nayely77/TIC-ASR-Streaming-Accesibilidad/releases/tag/v1.1.0).
- **DOI de la versión actual:** [10.5281/zenodo.24986749](https://doi.org/10.5281/zenodo.24986749).
- **DOI de la versión anterior:** [10.5281/zenodo.24090013](https://doi.org/10.5281/zenodo.24090013).

---

## 📄 Información académica

**Institución:** Universidad Nacional de Loja (UNL).

**Trabajo:** Trabajo de Integración Curricular.

**Tema:** Análisis comparativo de modelos de reconocimiento automático del habla (ASR) en streaming para la accesibilidad comunicativa de personas con discapacidad auditiva.

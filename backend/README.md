# Backend ASR REST + WebSocket — Flask + MVC + API key (Whisper + Wav2Vec2)

Backend **REST + WebSocket** en un solo proceso Flask para tus dos modelos
refinados (Whisper-small y Wav2Vec2 XLS-R 300M), estructurado con patrón
**MVC**, con **carpeta `models/`** para subir los modelos entrenados y
**API key obligatoria en TODOS los endpoints** (incluido el WebSocket).
Los **audios largos (> 1 min)** se transcriben segmentando por silencios
reales (VAD), sin cortar palabras.

```
                          +--------------------------------------------+
 cliente (web/python/curl)|  Flask (REST + WebSocket)                  |
      POST /api/...  ---> |  middleware: API key (header o ?api_key WS)|
      WS   /api/ws/.. ---> |  controllers  -> validan HTTP y eligen vista|
                          |  views        -> respuestas JSON unificadas |
                          |  models       -> audio + VAD + ModelManager |
                          |                        |                    |---> models/modelo         (Whisper)
                          |                        +--------------------|---> models/modelo_wav2vec2 (Wav2Vec2)
                          +--------------------------------------------+
```

## Estructura (MVC)

| Carpeta | Rol MVC | Contenido |
|---|---|---|
| `app/models/` | **Modelo** | `asr_manager.py` (carga/inferencia/lotes), `audio.py` (decodificación, remuestreo, **segmentación VAD**) |
| `app/views/` | **Vista** | `api_views.py`: todas las respuestas JSON (`{"success":true,"data":...}` / `{"success":false,"error":{...}}`) |
| `app/controllers/` | **Controlador** | `health_controller.py`, `transcription_controller.py`, `model_controller.py`, `ws_controller.py` (blueprints + WebSocket) |
| `app/middleware/` | (transversal) | `auth.py`: API key en tiempo constante |
| `app/config.py` | (configuración) | defaults + variables de entorno `ASR_*` |
| `app/static/index.html` | (demo) | Consola web para probar todo el API |
| `models/` | (datos) | **carpeta para subir los modelos entrenados** (ver abajo) |
| `run.py` | (entrada) | arranque del servidor |
| `evaluar_modelos.py` | (evaluación) | WER/CER/eficiencia temporal de ambos modelos (CPU default) |
| `informe_evaluacion.py` | (informe) | gráficas por modelo + comparativas + DOCX con veredicto |

## Instalación

Requisitos: **Python 3.10–3.12** (evita 3.13: torch aún no publica ruedas
estables para esa versión), `pip` ≥ 23 y **ffmpeg** para decodificar
mp3/webm/m4a. El `requirements.txt` **no incluye torch, torchaudio ni
transformers** a propósito: son pesados y dependen de tu hardware (CPU vs
CUDA), así que se instalan aparte en los pasos 1–2.

> ¿Ya hiciste el fine-tuning en un venv? Puedes **reutilizarlo** (ahí ya
> están torch/transformers): actívalo y salta al paso 3. Las instrucciones
> de abajo son para crear un venv limpio solo para el backend.

### 1) Crear el entorno virtual

**Linux (bash):**
```bash
cd asr-backend-mvc
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
```

**Windows (PowerShell):**
```powershell
cd asr-backend-mvc
py -3.12 -m venv venv
venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```
> Si PowerShell bloquea el script de activación, ejecuta una sola vez:
> `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.
> En CMD clásico usa `venv\Scripts\activate.bat` en lugar de `Activate.ps1`.

### 2) Instalar PyTorch (elige CPU o CUDA)

Primero decide CPU o GPU. Con NVIDIA ejecuta `nvidia-smi`; arriba verás la
versión del driver de CUDA (ej. `CUDA Version: 12.4`). Usa el índice que
coincida (`cu118` / `cu121` / `cu124`). Sin NVIDIA o sin `nvidia-smi` → CPU.

**Opción CPU — Linux y Windows (igual):**
```bash
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
```

**Opción CUDA 12.4 — Linux y Windows:**
```bash
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124
```
Para CUDA 12.1 cambia `cu124` → `cu121`; para 11.8 usa `cu118`. La rueda
de Windows y la de Linux son distintas pero el comando es el mismo: pip
elige la correcta según tu SO automáticamente.

Después, independientemente de CPU o CUDA:
```bash
pip install "transformers>=4.40"
```

### 3) Dependencias del backend

Con el venv activado:
```bash
pip install -r requirements.txt
pip install silero-vad        # MUY recomendado: VAD neuronal para audios largos/ruidosos
```
`requirements.txt` instala flask, numpy, soundfile, flask-sock,
simple-websocket y (para el cliente de prueba) requests + websocket-client.

### 4) ffmpeg

**Linux (Debian/Ubuntu):**
```bash
sudo apt install ffmpeg
```
(Fedora: `sudo dnf install ffmpeg`; Arch: `sudo pacman -S ffmpeg`.)

**Windows — cualquiera de estas tres:**
```powershell
winget install Gyan.FFmpeg            # si tienes winget (Win10 2004+)
# o
choco install ffmpeg                  # si usas Chocolatey
```
Sin gestor de paquetes: descarga `ffmpeg-release-full.7z` desde
<https://www.gyan.dev/ffmpeg/builds/>, descomprímelo y añade la carpeta
`bin\` (la que contiene `ffmpeg.exe`) al `PATH` (Variables de entorno →
editar `Path` → Nuevo → pegar la ruta). Abre una terminal **nueva** y
verifica: `ffmpeg -version`.

### 5) Verificar que todo carga

```bash
python -c "import torch, torchaudio, transformers, flask, soundfile; print('torch', torch.__version__, '| CUDA:', torch.cuda.is_available())"
```
- **CPU**: imprime `CUDA: False` sin errores → listo.
- **CUDA**: imprime `CUDA: True` y el nombre de tu GPU → listo.

Si alguna librería no importó, repite el paso que la instala. Si con GPU
presente dice `CUDA: False`, reinstalaste el torch de CPU por error: repite
el paso 2 con el `--index-url` de CUDA correcto (el paquete CPU no ve la
tarjeta).

## Subir los modelos entrenados

**Opción A — copiar carpetas** (recomendada la primera vez): descomprime
tus ZIP dentro de `models/`:

```
models/
├── modelo/              <- tu Whisper refinado (config.json, model.safetensors, ...)
└── modelo_wav2vec2/     <- tu Wav2Vec2 refinado
```

**Opción B — subir por API** (sin tocar el servidor):

```bash
curl -H "X-API-Key: $KEY" -F "file=@modelo-20261109T111826Z-1-001.zip" \
     -F "name=modelo" http://localhost:8000/api/models/upload
```

El ZIP se extrae de forma segura en `models/<nombre>/` y después lo activas:

```bash
curl -H "X-API-Key: $KEY" -H "Content-Type: application/json" \
     -d '{"model":"whisper","dir":"modelo"}' http://localhost:8000/api/models/load
```

## Audios largos (> 1 minuto) — cómo se resuelven

Trocear a ciegas en ventanas fijas (25-30 s) **corta palabras por la mitad**
en cada frontera, degrada el CTC de Wav2Vec2 en trozos largos y hace que
Whisper alucine sobre los silencios. Este backend **normaliza el audio**
(quita DC, pico consistente) y segmenta **antes** de inferir, igual para
ambos modelos:

1. Detección de voz con **Silero-VAD** si está instalada (recomendado:
   `pip install silero-vad`, distingue voz real de música/ruido) o con
   **energía medida solo en la banda de voz 80-3800 Hz** (ignora hum de
   red, ventiladores y siseos), umbral adaptativo por percentiles y
   limpieza morfológica.
2. Corte en **silencios reales** (pausas ≥ 0.6 s), con un pequeño margen de
   contexto; objetivo ~12 s por segmento, máximo 20 s.
3. Las **pausas largas no se transcriben** (menos alucinaciones y menos cómputo).
4. Cada segmento se transcribe **entero** (nunca a medias) y, en GPU, los
   segmentos se procesan **en lotes** (`BATCH_SIZE`) para acelerar.
5. La respuesta incluye `segments` con marcas de tiempo y un bloque `vad`
   de diagnóstico: método usado, % de voz detectada y saturación del audio.

Si en tu dominio aún pierde algo, prueba `ASR_SEGMENT_MAX_S=15` (segmentos
más cortos y conservadores) o instala `silero-vad`.

## Calidad: por qué Wav2Vec2 puede devolver "otro idioma" (y cómo evitarlo)

Salidas tipo `obeebeeeeaueeee armocoanldo mouua...` **no son otro idioma**:
es el CTC alucinando sílabas cuando el audio de entrada no se parece a lo
que el modelo vio en el fine-tuning. Wav2Vec2 XLS-R se entrenó AQUÍ solo
con Common Voice "es" (frases leídas, limpias, 16 kHz): es excelente en
ese dominio y **muy frágil fuera de él**. Checklist de mayor a menor
impacto:

1. **Formato de entrada**: convierte todo a WAV 16 kHz mono antes de
   subirlo — `ffmpeg -i entrada.mp3 -ar 16000 -ac 1 salida.wav`.
   Evita re-codificaciones agresivas (Opus de WhatsApp/Zoom, HE-AAC de
   baja tasa): el backend las decodifica, pero ya traen la voz destruida.
2. **Ruido y música de fondo**: micrófono lejos, eco, música, calle:
   Wav2Vec2 CV-only se derrumba. Instala `pip install silero-vad` y la
   segmentación ignorará casi todo lo que no sea voz; si el problema es
   la propia voz con ruido, la solución es re-entrenar con *data
   augmentation* (ruido MUSAN + reverberación RIRS sobre Common Voice).
3. **Llamadas telefónicas** (banda 300-3400 Hz, 8 kHz): fuera de dominio.
   Para ese caso usa Whisper (más robusto por sus 680k h de audio diverso).
4. **Audio saturado o casi inaudible**: el backend ahora normaliza el
   pico y avisa en el log si detecta saturación, pero lo saturado no se
   recupera — re-graba con la ganancia correcta.
5. **Sanity check**: prueba tu modelo con 3-4 clips limpios de Common
   Voice "es" (validation). Si esos salen bien, el modelo está bien: el
   problema es el dominio del audio de producción, no el modelo.
6. **Subir de nivel (opcional)**: añadir a Wav2Vec2 un decodificador con
   modelo de lenguaje (kenlm + `pyctcdecode` con un LM de español tipo
   LibreOffice/Wikipedia) reduce errores y alucinaciones de forma notable.

Comparativa práctica con tu material: si **Whisper** transcribe el mismo
archivo decentemente y Wav2Vec2 no, es dominio/ruido (puntos 1-3); si
**ambos** fallan, revisa el punto 1 (formato/codec) y el 5 (sanity check).

## Anti-alucinaciones: la capa de calidad integrada (nueva)

El backend ya no emite ciegamente lo que dicen los modelos: entre la
inferencia y la respuesta hay **5 filtros en cascada**. Todo es
configurable y todo queda reflejado en el diagnóstico de la respuesta.

1. **Segmentación VAD previa**: las pausas largas y el silencio NO se
   transcriben (la mayor fuente de alucinaciones de ambos modelos).
2. **Puerta de voz por segmento** (`fraccion_voz`): antes de gastar GPU,
   mide qué fracción del segmento es voz REAL en banda 80-3800 Hz. Los
   segmentos de música, hum de red o ruido constante se **descartan sin
   inferir** (menos alucinaciones Y más velocidad).
3. **Parámetros anti-bucle de Whisper**: decodificación con escalera de
   temperaturas (0.0→1.0), `compression_ratio_threshold=2.4` (detecta
   bucles tipo "vamos a ver vamos a ver..."), `logprob_threshold=-1.0` y
   `no_speech_threshold=0.6` (silencio → texto VACÍO, no inventado) y
   `condition_on_prev_tokens=False` (sin arrastre de contexto). Los
   parámetros que tu versión de transformers no soporte se eliminan
   solos (compatible con cualquier versión reciente).
4. **Confianza CTC de Wav2Vec2**: la inferencia directa calcula la
   probabilidad media del token más probable por frame (voz clara ≈
   0.8-0.95; audio fuera de dominio ≈ 0.2-0.5). Si queda por debajo de
   `CTC_MIN_CONF`, el segmento se queda VACÍO en vez de escupir
   "obeebeeeeaueeee". Cada segmento incluye su `"conf"` en la respuesta.
5. **Filtros de texto** (`app/models/quality.py`): colapsa bucles (el
   mismo n-grama repetido ≥4 veces consecutivas → 1 copia), descarta las
   frases clásicas de subtítulos ("Gracias por ver el vídeo", "Thank you
   for watching", "Suscríbete y dale like"...) y la basura de 1-2
   caracteres o solo vocales ("e", "aue", "eeeee"). Nunca toca texto
   real: las frases solo se descartan si el segmento COMPLETO es la frase.

Cada segmento descartado aparece en `segments` con `"text": ""` y una
`"nota"` explicando el motivo (`"sin voz"`, `"confianza baja"`,
`"alucinación filtrada"`, `"bucle colapsado"`, `"basura filtrada"`), y
la respuesta añade un bloque:

```json
"quality": {"voiced_skip": 1, "low_conf": 2, "text_filtered": 1}
```

**Ajuste fino** (variables de entorno o flags de run.py):

| Knob | Default | Efecto |
|---|---|---|
| `ASR_MIN_VOICED` | `0.05` | descarta segmentos con menos fracción de voz real. `0` lo desactiva. Si notas que se pierde frases reales, bájalo; si aún ves alucinaciones con música, súbelo a `0.15` |
| `ASR_CTC_MIN_CONF` | `0.5` | confianza CTC mínima de Wav2Vec2. `0` desactiva. Modelo muy estricto: `0.6`. Si descarta frases buenas, baja a `0.4` |
| `ASR_TEXT_FILTERS` | `1` | filtros de texto on/off (flag `--no_text_filters`) |

Ejemplo: `python run.py --ctc_min_conf 0.6 --min_voiced 0.1`.
Si tras todo esto aún ves alucinaciones, ya no es el backend: es el
**dominio** del audio de producción (revisa el checklist de la sección
anterior; la solución definitiva es data augmentation en el fine-tuning).

## API key

- **Todos los endpoints `/api/*` exigen key** (header `X-API-Key: <clave>`
  o `Authorization: Bearer <clave>`). Sin key → `401`.
- Si no configuras ninguna, se **genera automáticamente** (aleatoria y
  segura), se imprime en el arranque de `run.py` y se guarda en
  `secrets/api_key.txt` para sobrevivir a reinicios.
- Para fijar la tuya: `ASR_API_KEY=miclave python run.py` o `--api_key`.
- Excepción opcional: `ASR_PUBLIC_HEALTH=1` deja `/api/health` sin key.

## Arrancar

Con el venv activado, desde la carpeta del backend:

```bash
python run.py                          # autodetecta GPU (cuda) o CPU
python run.py --device cpu             # fuerza CPU aunque haya GPU
python run.py --device cuda --batch_size 8   # CUDA con lotes grandes
python run.py --host 0.0.0.0 --port 8000
```

Al arrancar imprime la **API key** (o fíjala antes con la variable
`ASR_API_KEY`). Abre `http://localhost:8000/` para la demo web.

**Windows:** los comandos son idénticos (`python run.py ...`). Para poner
la API key como variable en PowerShell:
`$env:ASR_API_KEY="tu-clave"; python run.py`, y en CMD:
`set ASR_API_KEY=tu-clave && python run.py`.

**CPU — ajustes recomendados** (Whisper/Wav2Vec2 corren ~1–3× tiempo real,
así que conviene segmentos cortos y sin lotes):
```bash
python run.py --device cpu --batch_size 1 --segment_max_s 12
```

**Producción** (¡1 solo worker!: los modelos viven en el proceso y
duplicarías la VRAM):
```bash
gunicorn --workers 1 --threads 16 --timeout 0 -b 0.0.0.0:8000 "app:create_app()"
```
En Windows no hay gunicorn nativo; usa **waitress**:
```bash
pip install waitress
waitress-serve --listen=0.0.0.0:8000 app:create_app
```

## Endpoints

Todas las respuestas usan el envoltorio
`{"success": true, "data": {...}}` o `{"success": false, "error": {"code", "message"}}`.

### `GET /api/health`
Estado del servicio y de los dos slots de modelo.

### `POST /api/transcribe` (multipart/form-data)
Campos: `file` (audio: wav/flac/ogg/mp3/webm/m4a) y `model`
(`whisper` | `wav2vec2`, default `whisper`).

```bash
curl -H "X-API-Key: $KEY" -F "file=@entrevista.mp3" -F "model=whisper" \
     http://localhost:8000/api/transcribe
```

```json
{"success": true, "data": {
  "model": "whisper", "text": "hola, esta es una prueba larga...",
  "duration_s": 184.2, "elapsed_s": 21.3,
  "segments": [
    {"start": 0.0, "end": 11.8, "text": "hola, esta es una prueba larga..."},
    {"start": 12.4, "end": 24.1, "text": "segundo fragmento de la grabación"}
  ],
  "vad": {"method": "energy", "speech_ratio": 0.71, "num_segments": 15,
          "clipped_fraction": 0.0}
}}
```

Errores: `401` key inválida · `400` modelo inválido / sin archivo / audio
ilegible · `413` > 100 MB (configurable) · `500` fallo de inferencia o
carpeta del modelo inexistente.

## Formatos de audio: ¿tengo que convertir algo a mano? — NO

El servidor convierte CUALQUIER entrada a lo que los modelos necesitan
(float32 mono 16 kHz) automáticamente:

| Canal | Qué envías | Qué hace el servidor |
|---|---|---|
| REST (archivo) | wav/flac/ogg/mp3/webm/m4a... | `load_audio_bytes()` decodifica y remuestrea solo |
| WebSocket | PCM mono (pcm16/float32) a cualquier tasa | remuestrea cada trozo con torchaudio (declara tu tasa en `?sample_rate=`) |

El consejo de "evita Opus de WhatsApp y AAC de baja calidad" NO es que debas
convertir a mano: es que esos códecs **ya destruyeron la voz antes** de
llegar al servidor. Cuando puedas, sube el archivo ORIGINAL en vez de una
re-compresión (recodificar un Opus de WhatsApp a WAV no lo mejora).

**Lo único que sí importa en WebSocket**: declarar la tasa REAL del audio
(`?sample_rate=48000`). Si envías 48 kHz declarando 16 kHz, el audio llega
3x acelerado y el CTC devuelve basura tipo "obeebeeeeaueeee".

## WebSocket `/api/ws/transcribe` (streaming en vivo)

Misma protección de API key que el REST:

- **clientes Python/curl**: header `X-API-Key` (o `Authorization: Bearer`)
  en el handshake;
- **navegadores**: NO pueden poner headers al abrir un WebSocket, así que
  se admite `?api_key=...` en la URL (SOLO en `/api/ws/*`).

**URL**: `ws://host:puerto/api/ws/transcribe?model=whisper&sample_rate=48000&format=pcm16&api_key=...`

| Parámetro | Valores | Default |
|---|---|---|
| `model` | `whisper` \| `wav2vec2` | `whisper` |
| `sample_rate` | Hz del audio que envías (se remuestrea a 16 kHz) | `16000` |
| `format` | `pcm16` (int16 LE) \| `float32` (LE) | `pcm16` |
| `api_key` | tu API key (alternativa al header; solo navegadores) | — |

**Protocolo** (primero el servidor manda `ready`):

| Dirección | Mensaje | Significado |
|---|---|---|
| cliente -> servidor | binario | trozo de audio PCM mono (cualquier tamaño) |
| cliente -> servidor | `{"type":"end"}` | termina: transcribe TODO el buffer acumulado |
| cliente -> servidor | `{"type":"reset"}` | descarta el buffer acumulado |
| servidor -> cliente | `{"type":"ready", ...}` | conexión aceptada (eco de la tasa declarada) |
| servidor -> cliente | `{"type":"partial","text":...,"buffer_s":...}` | parcial de la ventana móvil (últimos 15 s, cada 1.5 s) |
| servidor -> cliente | `{"type":"final",...,"segments":[...],"vad":{...}}` | resultado completo con marcas de tiempo y diagnóstico |
| servidor -> cliente | `{"type":"info"\|"error","message":...}` | avisos |

Tras un `final` la conexión **sigue abierta** para otra frase (envía más
audio y otro `end`); ciérrala cuando quieras.

**Cómo funciona el streaming**: Whisper y Wav2Vec2 no son streaming puros,
asi que el servidor hace *pseudo-streaming*: cada 1.5 s de audio nuevo
transcribe la **ventana móvil de los últimos 15 s** (parcial, no bloquea
la GPU: si está ocupada se salta) y, con `end`, transcribe **todo** el
audio acumulado (normalizado + segmentado por VAD + lotes). El resultado
confiable es el **final**; los parciales son orientativos.

**Ejemplo mínimo en Python**:

```python
import json, numpy as np, websocket   # pip install websocket-client

ws = websocket.create_connection(
    "ws://localhost:8000/api/ws/transcribe?model=whisper&sample_rate=16000",
    header=["X-API-Key: TU_API_KEY"])

for trozo in trozos_de_audio:          # numpy float32 mono @16 kHz
    ws.send_binary((np.clip(trozo, -1, 1) * 32767).astype("<i2").tobytes())

ws.send(json.dumps({"type": "end"}))
while True:
    m = json.loads(ws.recv())
    if m["type"] == "partial":
        print("parcial:", m["text"])
    elif m["type"] == "final":
        print("FINAL:", m["text"]); break
ws.close()
```

### `GET /api/models`
Estado de los slots (`whisper`/`wav2vec2`: cargado, carpeta, existe) y
listado de carpetas de modelo disponibles en `models/`.

### `POST /api/models/upload` (multipart/form-data)
Sube un ZIP con un modelo entrenado. Campos: `file` (ZIP),
`name` (nombre de carpeta destino; si se omite usa la carpeta raíz del ZIP)
y `replace` (`true` para sobreescribir). El ZIP debe contener un
`config.json`; se valida que no haya rutas absolutas ni `..`.

```bash
curl -H "X-API-Key: $KEY" -F "file=@modelo_wav2vec2-XXX.zip" \
     -F "name=modelo_wav2vec2" -F "replace=true" \
     http://localhost:8000/api/models/upload
```

### `POST /api/models/load` (JSON)
Apunta un slot a una carpeta (absoluta o relativa a `models/`) y lo carga
en memoria. Sin `dir` simplemente recarga el slot actual.

```bash
curl -H "X-API-Key: $KEY" -H "Content-Type: application/json" \
     -d '{"model":"wav2vec2","dir":"modelo_wav2vec2"}' \
     http://localhost:8000/api/models/load
```

### `POST /api/models/unload` (JSON)
Libera un modelo de memoria (VRAM): `{"model": "whisper"}`.

## Ejemplo para tu otro proyecto (Python)

```python
import requests

BASE = "http://localhost:8000"
HEAD = {"X-API-Key": "TU_API_KEY"}

# transcribir (corto o largo: la segmentación es automática)
with open("entrevista.wav", "rb") as f:
    r = requests.post(f"{BASE}/api/transcribe", headers=HEAD,
                      files={"file": f}, data={"model": "whisper"}, timeout=3600)
data = r.json()["data"]
print(data["text"])
for s in data["segments"]:          # marcas de tiempo
    print(f"[{s['start']} - {s['end']}] {s['text']}")

# subir y activar un modelo reentrenado
requests.post(f"{BASE}/api/models/upload", headers=HEAD,
              files={"file": open("modelo.zip", "rb")}, data={"name": "modelo_v2"})
requests.post(f"{BASE}/api/models/load", headers=HEAD,
              json={"model": "whisper", "dir": "modelo_v2"})
```

## Configuración (variables de entorno)

| Variable | Default | Descripción |
|---|---|---|
| `ASR_API_KEY` | autogenerada | API key de los endpoints |
| `ASR_WHISPER_DIR` | `models/modelo` | carpeta del slot whisper |
| `ASR_WAV2VEC2_DIR` | `models/modelo_wav2vec2` | carpeta del slot wav2vec2 |
| `ASR_MODELS_ROOT` | `models` | raíz de modelos subidos |
| `ASR_DEVICE` | automático | `cuda`, `cpu`, `cuda:0` |
| `ASR_LANGUAGE` | `es` | idioma forzado en Whisper (`""` no forzar) |
| `ASR_MAX_AUDIO_MB` | `100` | límite de audio por transcripción |
| `ASR_MAX_MODEL_MB` | `2500` | límite del ZIP de modelo |
| `ASR_BATCH_SIZE` | `4` | segmentos por lote en GPU (1 = secuencial) |
| `ASR_SEGMENT_TARGET_S` | `12` | duración objetivo de segmento (s) |
| `ASR_SEGMENT_MAX_S` | `20` | duración máxima de segmento (s) |
| `ASR_SEGMENT_GAP_S` | `0.6` | pausa (s) que separa dos segmentos |
| `ASR_VAD` | `auto` | detector de voz: `auto` (silero si está instalada), `silero`, `energy` |
| `ASR_MIN_VOICED` | `0.05` | anti-alucinación: descarta segmentos con menos voz real (`0` desactiva) |
| `ASR_CTC_MIN_CONF` | `0.5` | anti-alucinación: confianza CTC mínima de wav2vec2 (`0` desactiva) |
| `ASR_TEXT_FILTERS` | `1` | anti-alucinación: filtros de texto (bucles/subtítulos/basura) |
| `ASR_PARTIAL_EVERY_S` | `1.5` | WS: parcial cada N segundos de audio nuevo |
| `ASR_PARTIAL_WINDOW_S` | `15` | WS: ventana móvil transcrita en los parciales |
| `ASR_LAZY` | `0` | `1`: cargar modelos en la 1ª petición |
| `ASR_PUBLIC_HEALTH` | `0` | `1`: `/api/health` sin API key |

## Demo web

Abre `http://localhost:8000/`: pega tu API key, comprueba el estado,
transcribe archivos por REST, **habla por el micrófono en vivo por
WebSocket** (parciales + final), sube ZIPs de modelos y carga/libera slots
— todo contra el mismo backend MVC.

## Consola React (Whisper vs Wav2Vec2 en vivo)

Abre `http://localhost:8000/static/asr-react.html`: un **WebSocket
independiente por modelo** (`?model=whisper` y `?model=wav2vec2`) alimenta
ambos con el mismo micrófono al mismo tiempo, para comparar los parciales
y los finales lado a lado. Incluye VU, modo dictado (auto-`end` cada N s),
auto-reconexión, descarga del texto en `.txt` y errores de permiso de
micrófono explicados en español. Es un archivo único (`app/static/asr-react.html`,
React 18 por CDN, sin build), también utilizable contra otro backend
cambiando la URL en la propia página.

## Cliente de prueba por consola

```bash
python cliente_prueba.py --audio prueba.wav                          # REST, whisper
python cliente_prueba.py --audio prueba.wav --model wav2vec2 --ws    # WebSocket (streaming)
python cliente_prueba.py --audio entrevista.mp3 --segmentos          # + marcas de tiempo
```

## Evaluación de modelos: WER, CER y eficiencia temporal

`evaluar_modelos.py` mide la calidad de tus dos modelos sobre un conjunto
de audios **con transcripción de referencia**, pasando cada clip por el
MISMO pipeline de producción del backend (VAD + capa anti-alucinación).
Corre en **CPU por defecto**. Mide por modelo:

- **WER** (word error rate): `(S+D+I)/N` palabras — sustituciones,
  borrados e inserciones sobre el total de palabras de referencia.
  Se calcula a nivel **corpus** (suma global) y por clip (media, p50, p95).
- **CER** (character error rate): igual pero por caracteres — más
  sensible a ortografía y acentos (`cómo` vs `como` es WER 0% pero CER alta).
- **Eficiencia temporal**: tiempo por clip, **RTF** (transcurrido ÷
  duración; RTF < 1 = más rápido que tiempo real) y **velocidad**
  (N× tiempo real). La carga del modelo y el clip de calentamiento se
  miden aparte y NO contaminan el RTF.

La comparación es en texto plano (minúsculas, sin puntuación, acentos
intactos), así que no penaliza que Whisper puntué y Wav2Vec2 no.

### Preparar los datos

**Opción A — carpeta con índice Excel/TSV** (audios + un solo archivo con
las transcripciones): pon en la MISMA carpeta los audios y el `.xlsx`
(o `.tsv`/`.csv`) con una columna de audio y otra de referencia — se
detecta solo:

```
audio_test/
├── clip_0001.mp3
├── clip_0002.mp3
├── ...
└── seleccion_recomendada_50_audios_es.xlsx   <- columnas path + sentence
```

```bash
python evaluar_modelos.py --datos audio_test/
```

- Columnas auto-detectadas: audio (`path`/`filename`/`audio`/`file`/
  `clip`/`archivo`) y referencia (`sentence`/`text`/`transcripcion`/
  `ref`/`frase`). Si las tuyas se llaman distinto:
  `--col_audio mi_columna --col_ref otra`.
- Hoja concreta del Excel: `--hoja datos` (default: la primera).
- Las rutas son tolerantes: acepta solo el nombre del archivo, rutas
  Common Voice completas (`clips/xxx.mp3`), IDs sin extensión y hasta
  extensión cambiada (dice `.mp3`, en disco hay `.wav`).
- Para leer `.xlsx` hace falta `pip install openpyxl`.
- Si en la carpeta hay VARIOS .xlsx/.tsv/.csv, el script te pide el
  concreto: `--datos audio_test/seleccion_recomendada_50_audios_es.xlsx`.

**Opción B — carpeta de pares** (un .txt por audio): audios + un `.txt`
con el MISMO nombre que contiene la referencia:

```
eval_data/
├── entrevista_01.wav
├── entrevista_01.txt    <- "Buenos días, ¿me escucha bien?"
├── entrevista_02.mp3
└── entrevista_02.txt
```

**Opción C — TSV de Common Voice** (`validation.tsv` o un recorte tuyo):
columnas `path` + `sentence`; las rutas relativas se resuelven junto al
TSV o dentro de `clips/` (el layout estándar de Common Voice):

```bash
python evaluar_modelos.py --datos cv/validation.tsv
```

### Ejecutar

```bash
# ambos modelos en CPU (default):
python evaluar_modelos.py --datos eval_data/

# solo whisper, solo 20 clips (prueba rápida):
python evaluar_modelos.py --datos eval_data/ --modelos whisper --limite 20

# modelo PURO, sin la capa anti-alucinación (para medir cuánto aporta):
python evaluar_modelos.py --datos eval_data/ --sin_filtros

# con GPU (si la tienes):
python evaluar_modelos.py --datos eval_data/ --device cuda
```

Al terminar imprime una tabla comparativa y escribe en `eval/` tres
archivos con fecha y hora: `evaluacion_*.json` (detalle completo),
`evaluacion_*.csv` (una fila por clip, con S/D/I y ref/hipótesis) e
`evaluacion_*.md` (informe con los 5 peores clips e interpretación).

### Interpretar los números

| Métrica | Bien | Aceptable | Revisar |
|---|---|---|---|
| WER | < 5% | 5–15% | > 30% = audio fuera de dominio |
| RTF (CPU) | < 1 (más rápido que tiempo real) | 1–3 | > 3 → `--segment_max_s 12` o GPU |

Reglas prácticas: si **Whisper sale bien y Wav2Vec2 mal**, es dominio del
audio (ruido/codec — mira la sección "Calidad"); si **ambos salen mal**,
revisa la calidad de las grabaciones. Wav2Vec2 suele ganar en CER sobre
Common Voice (frase leída limpia) y Whisper en audio real (entrevistas).
Ejecuta dos veces (con y sin `--sin_filtros`) para ver cuánto aporta la
capa anti-alucinación a TU dataset.

### Informe con gráficas y veredicto (informe_evaluacion.py)

Tras la evaluación, **otro script** lee el JSON de resultados y produce
las gráficas estadísticas y el documento con el veredicto:

```bash
pip install matplotlib python-docx   # solo la 1ª vez (solo para el informe)
python informe_evaluacion.py        # toma el evaluacion_*.json más reciente
```

Genera en `informes/`:

- **Gráficas por modelo, por separado** (`informes/graficos/`):
  `wer_<modelo>.png`, `cer_<modelo>.png` y `rtf_<modelo>.png` — barras
  por clip ordenadas de mayor a menor error, con las líneas de media y
  p95 (en el RTF, la línea roja marca el tiempo real).
- **Gráficas comparativas**: `comparativa_wer_cer.png` (cajas por modelo,
  un punto por clip), `comparativa_rtf.png` (cajas + tiempo real) y
  `comparativa_metricas.png` (error global y eficiencia por barras).
- **`informe_evaluacion_<fecha>.docx`**: documento Word con la tabla
  comparativa, las tablas de métricas por modelo, las 9 gráficas
  embebidas, los 5 peores clips y el **veredicto** de qué modelo es mejor
  según las métricas (WER/CER/RTF), con recomendación por caso de uso:
  transcripción por lotes (REST) vs streaming en vivo (WebSocket).

Extras: `--json RUTA` para un informe concreto, `--salida DIR` para otra
carpeta, y `--ejemplo` para ver cómo queda el informe con datos
sintéticos sin haber evaluado nada todavía.

## Rendimiento esperado (Tesla T4)

| | Whisper-small (fp16) | Wav2Vec2 XLS-R (autocast) |
|---|---|---|
| Velocidad (con lotes) | ~8-15x tiempo real | ~12-25x tiempo real |
| VRAM | ~1-2 GB (según batch) | ~1.5-2.5 GB (según batch) |

En GPU solo se ejecuta **una petición de inferencia a la vez** (lock
global): las peticiones simultáneas se encolan en orden de llegada.

## Solución de problemas

- **`No module named 'torch'` al arrancar** → el `requirements.txt` no
  incluye torch a propósito. Vuelve al paso 2 de Instalación:
  `pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu`
  (CPU) o `.../whl/cu124` (CUDA 12.4), dentro del venv **activado**.
- **Quiero CPU aunque tenga GPU** → `python run.py --device cpu` o
  `ASR_DEVICE=cpu`. El código carga Whisper/Wav2Vec2 en fp32 y sin autocast,
  así que no tira el error de fp16-en-CPU.
- **`CUDA: False` teniendo NVIDIA** → instalaste el torch de CPU. Reinstala
  con el `--index-url` de CUDA que coincida con tu `nvidia-smi`
  (cu118/cu121/cu124). Comprueba con
  `python -c "import torch; print(torch.cuda.is_available())"`.
- **`Could not load library libcudnn` / errores de cuDNN** → CUDA y cuDNN
  desalineados. Lo más simple: deja que el torch de pip traiga sus propias
  libs (el `--index-url` de CUDA ya incluye cuDNN) y no mezcles con un
  CUDA Toolkit instalado a mano en el sistema.
- **Windows: `Activate.ps1` no se puede cargar** →
  `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` (una sola vez).
- **`401 unauthorized`** → falta/errónea la `X-API-Key`; copia la que
  imprime `run.py` o mira `secrets/api_key.txt`.
- **`model_missing` al transcribir** → el slot apunta a una carpeta que no
  existe: revisa `models/` o usa `/api/models/load`.
- **`no se pudo decodificar el audio`** → instala ffmpeg o convierte antes:
  `ffmpeg -i entrada.webm -ar 16000 -ac 1 salida.wav`.
- **`exists` al subir un ZIP** → añade `-F "replace=true"`.
- **Poca VRAM / CPU** → arranca con `--device cpu`, `ASR_LAZY=1` o baja
  `ASR_BATCH_SIZE=1`.
- **Quiero cambiar la key** → borra `secrets/api_key.txt` (o exporta
  `ASR_API_KEY`) y reinicia.
- **El ZIP no pasa la validación** → debe contener un `config.json` y no
  puede tener rutas absolutas ni `..`.
- **Un audio largo aún sale mal** → instala `silero-vad`, y prueba
  `ASR_SEGMENT_MAX_S=15` y `ASR_SEGMENT_GAP_S=0.4` (segmentos más cortos
  y cortes más frecuentes).
- **Wav2Vec2 devuelve basura tipo "obeebeeeeaueeee"** → audio fuera de
  dominio (ruido/música/codec telefónico): mira la sección "Calidad" de
  arriba; comprueba `vad.speech_ratio` y `vad.clipped_fraction` en la
  respuesta para diagnosticar.

## Notas

- El texto de Whisper sale con su puntuación/capitalización; el de
  Wav2Vec2 se devuelve en minúsculas sin puntuación (así se entrenó su CTC).
- La segmentación VAD nunca descarta audio con voz: si no detecta voz
  (p. ej. silencio total), transcribe el archivo completo por partes.
- Los archivos subidos por API se leen en RAM antes de extraerlos: con los
  ~1.2 GB de tu Wav2Vec2 asegúrate de tener RAM libre (o usa la Opción A).
- CORS está abierto (`*`) y admite preflight; restríngelo en
  `app/__init__.py` si tu despliegue lo exige.

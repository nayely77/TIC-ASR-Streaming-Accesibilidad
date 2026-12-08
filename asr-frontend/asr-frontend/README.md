# ASR Frontend — React (Vite)

Frontend del backend ASR (`run.py`): **una pantalla por modelo** (Whisper y
Wav2Vec2), cada una con **su propio WebSocket** y su micrófono. Sin campo de
API key ni selector de modelo en la interfaz: el proxy de Vite inyecta la
clave por ti.

## Requisitos

- Node.js 18 o superior (`node --version`)
- El backend ASR corriendo (`python run.py`) — imprime la API key al arrancar

## Puesta en marcha

```bash
npm install
```

Copia `.env.example` a `.env` (si no existe) y pon **tu** API key (la que
imprime `run.py`, también guardada en `secrets/api_key.txt`):

```env
ASR_BACKEND=http://127.0.0.1:8000
ASR_API_KEY=la-clave-que-imprime-run-py
```

Arranca el frontend:

```bash
npm run dev
```

Abre **http://localhost:5173** → cae directamente en la pantalla de Whisper;
la pestaña *Wav2Vec2* lleva a la otra pantalla.

## Cómo funciona

- Cada pantalla (`/whisper`, `/wav2vec2`) se **auto-conecta** al entrar a
  `ws://localhost:5173/api/ws/transcribe?model=…&sample_rate=…&format=pcm16`
  y al cambiar de pantalla se desconecta y libera micrófono y socket.
- La **API key nunca llega al navegador**: `vite.config.js` hace de proxy
  hacia `ASR_BACKEND` y la añade él mismo (`?api_key=…` en el handshake del
  WebSocket y `X-API-Key` en `GET /api/health`). Eso también elimina CORS.
- Audio: `getUserMedia` + `AudioWorklet` (fallback `ScriptProcessor`),
  contexto a 16 kHz cuando el navegador lo permite; si no, se declara la
  tasa nativa y el servidor remuestrea. PCM16 little-endian mono por el WS.
- Controles por pantalla: **Finalizar frase (end)**, **Vaciar buffer
  (reset)**, **modo dictado** (auto-`end` cada 3/5/8/12 s), auto-reconexión
  (3 s), copiar, limpiar y descargar `.txt`. El historial de finales se
  conserva en `localStorage` por modelo, así que no se pierde al cambiar de
  pantalla.

## Estructura

```
src/
├── main.jsx                # arranque (BrowserRouter + estilos)
├── App.jsx                 # rutas: / → /whisper, /whisper, /wav2vec2
├── config.js               # metadatos de los modelos (nombre, descripción)
├── styles.css              # tema oscuro, acento por modelo, responsive
├── components/
│   ├── TopBar.jsx          # pestañas de las dos pantallas
│   └── VuMeter.jsx         # barra de nivel (actualizada por ref)
├── screens/
│   └── LiveScreen.jsx      # pantalla de un modelo (mic, parciales, finales)
└── hooks/
    └── useAsrStream.js     # WebSocket + micrófono + parciales/finales
```

## Producción (opcional)

```bash
npm run build     # genera dist/
npm run preview   # sirve dist/ con el MISMO proxy (http://localhost:4173)
```

## Docker

Este proyecto incluye su `Dockerfile` multi-etapa (Node compila con Vite,
nginx sirve `dist/` y replica el proxy de desarrollo: inyecta la API key
en `/api/health` y en el WebSocket, y enruta al backend por el nombre de
servicio `asr-backend`). Para levantarlo junto con el backend:

```bash
cd ../asr-docker
cp .env.example .env     # edita ASR_API_KEY
docker compose up --build -d
# frontend: http://localhost:8080
```

## Notas

- Si la clave falta, `npm run dev` avisa en la consola y la interfaz muestra
  el error del backend (`API key ausente o inválida`).
- Depuración sin micrófono (solo en `npm run dev`): en la consola del
  navegador, `window.__ASR_DEBUG.feedChunk(16000)` inyecta 1 s de tono.

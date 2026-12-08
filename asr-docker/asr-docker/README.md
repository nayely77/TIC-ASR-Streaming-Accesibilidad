# Pila Docker: backend ASR + frontend React

Los dos proyectos corriendo juntos con un solo comando:

| Servicio | Imagen | Puerto | Qué es |
| --- | --- | --- | --- |
| `asr-backend` | Flask + torch + transformers (CPU) | **8000** | REST + WebSocket de transcripción (Whisper + Wav2Vec2 refinados) |
| `asr-frontend` | nginx + React compilado (Vite) | **8080** | Las dos pantallas en vivo (`/whisper` y `/wav2vec2`) |

El nginx del frontend replica el proxy de desarrollo de Vite: sirve la app
compilada, inyecta la **API key** en `/api/health` y en el WebSocket
(header `X-API-Key`), y redirige `asr-backend:8000` — la clave nunca llega
al navegador.

## Estructura esperada

Las tres carpetas una al lado de la otra (así salen de los ZIPs):

```
mi-carpeta/
├── asr-backend-mvc/     <- backend (Dockerfile dentro)
│   └── models/
│       ├── modelo/            <- tu Whisper refinado (config.json + model.safetensors + ...)
│       └── modelo_wav2vec2/    <- tu Wav2Vec2 refinado
├── asr-frontend/       <- frontend (Dockerfile + nginx/ dentro)
└── asr-docker/         <- ESTA carpeta (docker-compose.yml)
```

Los modelos **no** van dentro de la imagen: `docker-compose.yml` monta
`../asr-backend-mvc/models` como volumen, así que puedes cambiarlos sin
reconstruir (y subir ZIPs nuevos por `POST /api/models/upload`, que caen en
la misma carpeta). Si al arrancar falta un modelo, el backend lo avisa en
los logs y sigue funcionando; cárgalo con `POST /api/models/load` o
rearranca con `docker compose restart asr-backend`.

## Puesta en marcha

Requisitos: Docker Desktop (Windows/Mac) o Docker Engine (Linux).

```bash
cd asr-docker
cp .env.example .env        # edita .env y pon TU ASR_API_KEY
docker compose up --build -d
```

- **Frontend React**: http://localhost:8080 (redirige a `/whisper`)
- **Backend**: http://localhost:8000 (demo REST original del backend)
- La primera construcción tarda (descarga torch CPU ~200 MB); el arranque
  del backend, mientras carga los dos modelos, puede tardar 1-2 minutos.

Ver qué pasa:

```bash
docker compose logs -f asr-backend    # banner con la API key y carga de modelos
docker compose ps                      # estado + healthcheck
docker compose down                    # parar (down -v no hace falta: no hay volúmenes nombrados)
```

Probar el backend desde dentro (opcional):

```bash
docker compose exec asr-backend python cliente_prueba.py --audio mi.wav --model whisper
```

## Notas importantes

- **La API key**: la defines tú en `asr-docker/.env` (compartida por los
  dos servicios). Si prefieres que el backend genere una aleatoria, borra
  `ASR_API_KEY` del `.env` y de los `environment` del compose y mírala en
  `../asr-backend-mvc/secrets/api_key.txt` — pero entonces nginx no la
  conocerá y tendrás que devolvérsela de alguna forma. Recomendado: usa el
  `.env`.
- **GPU**: la imagen por defecto usa los wheels CPU de torch. Para GPU,
  cambia la base del `Dockerfile` del backend a una imagen CUDA (p. ej.
  `pytorch/pytorch:2.3.1-cuda12.1-cudnn8-runtime`, quitando el `pip
  install` de torch) y descomenta el bloque `deploy:` del
  `docker-compose.yml` (requiere el toolkit de NVIDIA en el host).
- **Micrófono desde otro dispositivo**: el navegador solo da acceso al
  micrófono en contextos seguros. `http://localhost:8080` funciona; si
  abres la app desde otro equipo con `http://IP:8080`, el micrófono se
  bloqueará. Opciones: (1) hacer la demo desde el propio equipo con
  `localhost`, (2) en Chrome del equipo cliente, marcar la IP como
  trusted en `chrome://flags/#unsafely-treat-insecure-origin-as-secure` y
  reiniciar, o (3) servir el frontend con HTTPS (certificado propio en
  nginx). El micrófono es lo único afectado: parciales y finales de audio
  inyectado por WS funcionarían igual.
- **Cambio de clave o de modelos**: tras editar `.env` haz `docker
  compose up -d` de nuevo (recrea los contenedores con el nuevo entorno);
  tras cambiar los archivos de `models/`, `docker compose restart
  asr-backend`.

import { defineConfig, loadEnv } from 'vite'
import react from '@vitejs/plugin-react'

/**
 * La API key NO se pide en la interfaz ni llega nunca al navegador:
 * el servidor de desarrollo de Vite hace de proxy hacia el backend y la
 * añade él mismo (header X-API-Key en /api/health y ?api_key=… en el WS).
 * Esto además elimina cualquier problema de CORS.
 *
 * Configúrala en el archivo .env (ver .env.example):
 *   ASR_BACKEND=http://127.0.0.1:8000
 *   ASR_API_KEY=la-que-imprime-run.py
 */
export default defineConfig(({ mode }) => {
  const env = { ...loadEnv(mode, process.cwd(), ''), ...process.env }
  const BACKEND = env.ASR_BACKEND || 'http://127.0.0.1:8000'
  const API_KEY = env.ASR_API_KEY || ''

  if (!API_KEY) {
    console.warn(
      '\n⚠  [asr-frontend] ASR_API_KEY está vacía en .env — ' +
      'el backend rechazará las conexiones.\n' +
      '    Pega la clave que imprime `python run.py` en el archivo .env\n')
  }

  const proxy = {
    '/api/health': {
      target: BACKEND,
      headers: { 'X-API-Key': API_KEY },
    },
    '/api/ws': {
      target: BACKEND,
      ws: true,
      changeOrigin: true,
      configure(proxy) {
        // Añade la API key al handshake del WebSocket sin que salga del navegador
        proxy.on('proxyReqWs', (proxyReq) => {
          const path = proxyReq.path || ''
          if (/api_key=/.test(path)) return
          path.includes('?') ? (proxyReq.path = path + '&api_key=' + encodeURIComponent(API_KEY))
            : (proxyReq.path = path + '?api_key=' + encodeURIComponent(API_KEY))
        })
      },
    },
  }

  return {
    plugins: [react()],
    server: { port: 5173, proxy },
    preview: { port: 4173, proxy },
  }
})

# Frontend React (Vite) — dos etapas
#
# Construir (desde la carpeta asr-frontend):
#     docker build -t asr-frontend:nginx .
# O con el docker-compose de ../asr-docker.
#
# En producción nginx hace el mismo papel que el proxy de Vite en
# desarrollo: sirve los archivos estáticos de dist/ e inyecta la API key
# en /api/health y en el WebSocket (header X-API-Key), sin exponerla al
# navegador. Las variables ASR_BACKEND y ASR_API_KEY llegan como
# variables de entorno del contenedor.

# ---------- etapa 1: compilar con Vite ----------
FROM node:20-alpine AS build
WORKDIR /app

# primero solo los manifiestos: esta capa queda cacheada mientras no
# cambien las dependencias
COPY package.json package-lock.json ./
RUN npm ci

COPY . .
RUN npm run build

# ---------- etapa 2: nginx sirve dist/ y hace de proxy ----------
FROM nginx:1.27-alpine

# el entrypoint oficial procesa esta plantilla con envsubst usando las
# variables de entorno del contenedor (ASR_BACKEND, ASR_API_KEY)
COPY nginx/default.conf.template /etc/nginx/templates/default.conf.template
COPY --from=build /app/dist /usr/share/nginx/html

EXPOSE 80

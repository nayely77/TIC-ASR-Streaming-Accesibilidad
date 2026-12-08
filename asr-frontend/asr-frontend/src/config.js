/**
 * Metadatos de los dos modelos (uno por pantalla). Ni la API key ni la URL
 * del backend viven aquí: están en el .env que lee vite.config.js, y el
 * proxy de Vite las añade por nosotros.
 */
export const MODELOS = {
  whisper: {
    nombre: 'Whisper',
    desc: 'transformer secuencia-a-secuencia · parciales de ventana móvil y final con VAD, segmentos y marcas de tiempo',
  },
  wav2vec2: {
    nombre: 'Wav2Vec2',
    desc: 'CTC sobre representaciones preentrenadas · parciales de ventana móvil y final con confianza por token',
  },
}

export function fmtSeg(s) {
  const m = Math.floor(s / 60)
  const r = Math.floor(s % 60)
  return m + ':' + String(r).padStart(2, '0')
}

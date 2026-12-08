import { useCallback, useEffect, useRef, useState } from 'react'

/* AudioWorklet: acumula bloques de 128 muestras hasta 4096, calcula el RMS
   (para el VU) y envía el trozo al hilo principal (buffer transferido). */
const WORKLET_CODE = `
class ASRCapture extends AudioWorkletProcessor {
  constructor() { super(); this._buf = new Float32Array(4096); this._n = 0; this._s2 = 0; this._c = 0; }
  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (!ch) return true;
    for (let i = 0; i < ch.length; i++) {
      const v = ch[i];
      this._buf[this._n++] = v; this._s2 += v * v; this._c++;
      if (this._n === this._buf.length) {
        const out = this._buf.slice(0);
        const rms = Math.sqrt(this._s2 / this._c);
        this._s2 = 0; this._c = 0; this._n = 0;
        this.port.postMessage({ type: 'chunk', data: out, rms: rms }, [out.buffer]);
      }
    }
    return true;
  }
}
registerProcessor('asr-capture', ASRCapture);
`

/* Float32 [-1,1] -> PCM16 little-endian (lo mismo que espera el backend) */
function float32ToPcm16(f) {
  const o = new Int16Array(f.length)
  for (let i = 0; i < f.length; i++) {
    const s = Math.max(-1, Math.min(1, f[i]))
    o[i] = s < 0 ? s * 0x8000 : s * 0x7fff
  }
  return o.buffer
}

function wsUrlFor(model, sr) {
  const proto = location.protocol === 'https:' ? 'wss' : 'ws'
  // misma origen que la página: el proxy de Vite añade la API key y
  // redirige al backend real, así que aquí no hay key ni backend que elegir
  return `${proto}://${location.host}/api/ws/transcribe?model=${model}&sample_rate=${sr}&format=pcm16`
}

/**
 * Estado y lógica de UNA pantalla de transcripción en vivo:
 * su WebSocket (model fijo), su micrófono, parciales y finales.
 */
export function useAsrStream(model) {
  const [conn, setConn] = useState({ status: 'idle', info: '', error: '' })
  const [partial, setPartial] = useState('')
  const [bufferS, setBufferS] = useState(0)
  const [nPartials, setNPartials] = useState(0)
  const [finals, setFinals] = useState(() => {
    try { return JSON.parse(localStorage.getItem(`asr.finals.${model}`)) || [] }
    catch { return [] }
  })
  const [mic, setMic] = useState({ status: 'off', msg: '' })
  const [micSegs, setMicSegs] = useState(0)
  const [autoEndS, setAutoEndS] = useState(0)
  const [autoRe, setAutoRe] = useState(true)
  const [health, setHealth] = useState({ estado: '', detalle: '' })

  /* refs: socket, audio y todo lo que debe sobrevivir sin re-crear handlers */
  const wsRef = useRef(null)
  const manualRef = useRef(false)        // cierre intencionado (no reintenta)
  const mountedRef = useRef(true)
  const autoReRef = useRef(true)
  const declaredSrRef = useRef(null)    // sample rate con el que se abrió el WS
  const audioRef = useRef({ ctx: null, stream: null, node: null, proc: null })
  const ctxSrRef = useRef(null)          // sample rate real del AudioContext
  const secsRef = useRef(0)              // segundos transmitidos
  const autoEndAccRef = useRef(0)        // acumulador del modo dictado
  const timerRef = useRef(null)
  const meterRef = useRef(null)          // barra VU (DOM directo, sin re-render)
  const connectRef = useRef(null)
  /* espejos de estado para los handlers (siempre frescos, sin re-bind) */
  const micRef = useRef(mic); micRef.current = mic
  const autoEndSRef = useRef(autoEndS); autoEndSRef.current = autoEndS

  useEffect(() => {
    try { localStorage.setItem(`asr.finals.${model}`, JSON.stringify(finals.slice(-200))) }
    catch { /* cuota llena: no es crítico */ }
  }, [model, finals])

  /* --------------------------------------------------------- WebSocket */
  const connect = useCallback(() => {
    const previo = wsRef.current
    if (previo) {
      manualRef.current = true
      try { previo.close() } catch { /* ya estaba cerrado */ }
      wsRef.current = null
    }
    manualRef.current = false
    const sr = ctxSrRef.current || 16000   // tasa real del mic si ya está activo
    declaredSrRef.current = sr
    setConn(p => ({ ...p, status: 'connecting', error: '', info: 'conectando…' }))
    let ws
    try { ws = new WebSocket(wsUrlFor(model, sr)) }
    catch (e) {
      setConn(p => ({ ...p, status: 'idle', error: 'URL inválida: ' + e.message }))
      return
    }
    ws.binaryType = 'arraybuffer'
    /* todos los handlers comprueban que ESTE socket sigue siendo el actual:
       si fue reemplazado (StrictMode, reconexión, cambio de tasa), sus
       eventos ya no deben tocar el estado ni el wsRef */
    ws.onopen = () => {
      if (wsRef.current !== ws) return
      setConn(p => ({ ...p, status: 'ready', error: '', info: '' }))
    }
    ws.onmessage = (ev) => {
      if (wsRef.current !== ws) return
      let m; try { m = JSON.parse(ev.data) } catch { return }
      if (m.type === 'ready') {
        setConn(p => ({ ...p,
          info: `${m.sample_rate_entrada || '?'} Hz → servidor 16 kHz · ${m.format || '?'}` }))
      } else if (m.type === 'partial') {
        setPartial(m.text || '')
        setBufferS(m.buffer_s || 0)
        setNPartials(n => n + 1)
      } else if (m.type === 'final') {
        const f = {
          text: m.text || '',
          dur: m.duration_s || 0,
          inf: m.elapsed_s || 0,
          rtf: m.duration_s ? m.elapsed_s / m.duration_s : null,
          voz: m.vad && m.vad.speech_ratio != null ? m.vad.speech_ratio : null,
          segs: (m.segments || []).length,
          ts: new Date().toISOString(),
        }
        setPartial('')
        setBufferS(0)
        setFinals(prev => [...prev, f].slice(-200))
      } else if (m.type === 'info') {
        setConn(p => ({ ...p, info: m.message || '' }))
      } else if (m.type === 'error') {
        setConn(p => ({ ...p, error: m.message || 'error del servidor' }))
      }
    }
    ws.onclose = () => {
      if (wsRef.current !== ws) return   // reemplazado por otro socket: ignorar
      wsRef.current = null
      const manual = manualRef.current
      const re = autoReRef.current
      setConn(p => ({ ...p, status: 'idle',
        info: manual ? '' : (re ? 'conexión perdida · reintento en 3 s…' : 'conexión cerrada') }))
      if (!manual && re) {
        setTimeout(() => {
          if (mountedRef.current && autoReRef.current && !wsRef.current)
            connectRef.current && connectRef.current()
        }, 3000)
      }
    }
    ws.onerror = () => {
      if (wsRef.current !== ws) return
      setConn(p => ({ ...p,
        error: 'error de WebSocket (¿backend parado? revisa ASR_BACKEND en .env)' }))
    }
    wsRef.current = ws
  }, [model])
  connectRef.current = connect

  const disconnect = useCallback(() => {
    manualRef.current = true            // el onclose no debe reintentar
    const ws = wsRef.current
    if (ws) { try { ws.close() } catch { /* nada */ } }
    wsRef.current = null
    setConn(p => ({ ...p, status: 'idle', info: '' }))
  }, [])

  /* ------------------------------------------------ comandos de control */
  const enviarEnd = useCallback(() => {
    const ws = wsRef.current
    if (ws && ws.readyState === 1) ws.send('{"type":"end"}')
  }, [])

  const enviarReset = useCallback(() => {
    const ws = wsRef.current
    if (ws && ws.readyState === 1) ws.send('{"type":"reset"}')
    setPartial('')
    setBufferS(0)
  }, [])

  /* Trozo de audio (float32 + rms) -> PCM16 -> el socket de ESTE modelo.
     También actualiza el VU, el contador de segundos y el modo dictado. */
  const feedChunk = useCallback((f32, rms, sr) => {
    if (meterRef.current) {
      const db = 20 * Math.log10((rms || 0) + 1e-8)
      const pct = Math.max(0, Math.min(100, (db + 60) / 50 * 100))
      meterRef.current.style.width = pct.toFixed(1) + '%'
    }
    const ws = wsRef.current
    if (ws && ws.readyState === 1) {
      ws.send(float32ToPcm16(f32))
      const dt = f32.length / (sr || 16000)
      secsRef.current += dt
      const ae = autoEndSRef.current
      if (ae > 0) {
        autoEndAccRef.current += dt
        if (autoEndAccRef.current >= ae) {
          autoEndAccRef.current = 0
          enviarEnd()                    // modo dictado: finaliza cada N s
        }
      }
    }
  }, [enviarEnd])

  /* ------------------------------------------------ micrófono (getUserMedia) */
  const pararMic = useCallback(() => {
    clearInterval(timerRef.current)
    timerRef.current = null
    const a = audioRef.current
    if (a.node) { try { if (a.node.port) a.node.port.onmessage = null; a.node.disconnect() } catch { /* nada */ } }
    if (a.proc) { try { a.proc.onaudioprocess = null; a.proc.disconnect() } catch { /* nada */ } }
    if (a.stream) a.stream.getTracks().forEach(t => t.stop())
    if (a.ctx) { try { a.ctx.close() } catch { /* nada */ } }
    audioRef.current = { ctx: null, stream: null, node: null, proc: null }
    ctxSrRef.current = null
    if (meterRef.current) meterRef.current.style.width = '0%'
    secsRef.current = 0
    autoEndAccRef.current = 0
    setMicSegs(0)
    setMic({ status: 'off', msg: '' })
  }, [])

  const iniciarMic = useCallback(async () => {
    if (micRef.current.status === 'on' || micRef.current.status === 'starting') return
    setMic({ status: 'starting', msg: 'pidiendo permiso de micrófono…' })
    try {
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia)
        throw Object.assign(new Error('Este navegador no expone el micrófono aquí; abre la página en http://localhost o https'), { name: 'NoMediaDevices' })
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
      })
      let ctx
      try { ctx = new AudioContext({ sampleRate: 16000 }) }  // 16 kHz directo si se deja
      catch { ctx = new AudioContext() }                      // si no: tasa nativa
      await ctx.resume()
      ctxSrRef.current = ctx.sampleRate
      /* si el WS se abrió con otra tasa, reabrirlo con la correcta */
      if (wsRef.current && declaredSrRef.current !== ctx.sampleRate) connectRef.current()
      const feed = (f32, rms) => feedChunk(f32, rms, ctx.sampleRate)
      const src = ctx.createMediaStreamSource(stream)
      const mute = ctx.createGain(); mute.gain.value = 0    // sin eco local
      let montado = false
      try {
        const url = URL.createObjectURL(new Blob([WORKLET_CODE], { type: 'application/javascript' }))
        await ctx.audioWorklet.addModule(url)
        const node = new AudioWorkletNode(ctx, 'asr-capture')
        node.port.onmessage = (e) => {
          if (e.data && e.data.type === 'chunk') feed(new Float32Array(e.data.data), e.data.rms)
        }
        src.connect(node); node.connect(mute); mute.connect(ctx.destination)
        audioRef.current = { ctx, stream, node, proc: null }
        montado = true
      } catch { /* sin AudioWorklet -> ScriptProcessor (navegadores viejos) */ }
      if (!montado) {
        const proc = ctx.createScriptProcessor(4096, 1, 1)
        const acc = new Float32Array(4096)
        let n = 0, s2 = 0, c = 0
        proc.onaudioprocess = (ev) => {
          const ch = ev.inputBuffer.getChannelData(0)
          for (let i = 0; i < ch.length; i++) {
            acc[n++] = ch[i]; s2 += ch[i] * ch[i]; c++
            if (n === acc.length) { feed(acc.slice(0), Math.sqrt(s2 / c)); n = 0; s2 = 0; c = 0 }
          }
        }
        src.connect(proc); proc.connect(mute); mute.connect(ctx.destination)
        audioRef.current = { ctx, stream, node: null, proc }
      }
      secsRef.current = 0
      autoEndAccRef.current = 0
      setMicSegs(0)
      setMic({ status: 'on', msg: '' })
      clearInterval(timerRef.current)
      timerRef.current = setInterval(() => setMicSegs(secsRef.current), 500)
    } catch (e) {
      let msg = 'No se pudo acceder al micrófono: ' + (e.message || e.name || e)
      if (e && e.name === 'NotAllowedError')
        msg = 'Permiso denegado: haz clic en el icono de micrófono de la barra de direcciones → Permitir, y vuelve a pulsar.'
      else if (e && e.name === 'NotFoundError')
        msg = 'No hay ningún micrófono conectado al equipo.'
      else if (e && e.name === 'NotReadableError')
        msg = 'El micrófono está siendo usado por otra aplicación.'
      setMic({ status: 'error', msg })
    }
  }, [feedChunk])

  /* ----------------------------------------------------- salud backend */
  const comprobarSalud = useCallback(async () => {
    setHealth({ estado: 'wait', detalle: '' })
    try {
      const r = await fetch('/api/health')
      const j = await r.json().catch(() => null)
      if (r.ok && j && j.success) {
        const d = j.data || {}
        const mods = Object.entries(d.models || {})
          .map(([n, m]) => `${n}${m && m.loaded ? ' ✓' : ' —'}`).join(' · ')
        setHealth({ estado: 'ok', detalle: (d.device || '?') + (mods ? ' · ' + mods : '') })
      } else {
        setHealth({ estado: 'err', detalle: (j && j.error) || `HTTP ${r.status}` })
      }
    } catch {
      setHealth({ estado: 'err', detalle: 'backend no accesible (¿está arrancado run.py?)' })
    }
  }, [])

  /* ------------------------------------ ciclo de vida: conectar y limpiar */
  const pararMicRefCurrent = useRef(pararMic)
  pararMicRefCurrent.current = pararMic

  useEffect(() => {
    mountedRef.current = true
    // conectar diferido: evita abrir (y abortar) sockets durante el doble
    // montaje de React.StrictMode en desarrollo; la limpieza cancela el timer
    const t = setTimeout(() => {
      if (mountedRef.current) connectRef.current()
    }, 80)
    comprobarSalud()
    return () => {                 // al cambiar de pantalla: cerrar todo
      mountedRef.current = false
      clearTimeout(t)
      manualRef.current = true
      const ws = wsRef.current
      if (ws) { try { ws.close() } catch { /* nada */ } }
      wsRef.current = null
      pararMicRefCurrent.current()
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  /* gancho de depuración/pruebas (solo en desarrollo): inyectar audio sin micro */
  useEffect(() => {
    if (!import.meta.env.DEV) return undefined
    window.__ASR_DEBUG = {
      feedChunk: (n = 16000) => {
        const f = new Float32Array(n).fill(0.25)
        feedChunk(f, 0.25, 16000)
      },
      socket: () => (wsRef.current ? wsRef.current.readyState : null),
    }
    return () => { delete window.__ASR_DEBUG }
  }, [feedChunk])

  /* ------------------------------------------------------------ extras */
  const limpiar = useCallback(() => {
    setFinals([])
    setNPartials(0)
    setPartial('')
    setBufferS(0)
  }, [])

  const descargarTxt = useCallback(() => {
    const L = [`Transcripción ${model} en vivo — ${new Date().toLocaleString('es')}`, '']
    if (!finals.length) L.push('(sin finales)')
    finals.forEach((f, i) => L.push(
      `[${i + 1}] ${new Date(f.ts).toLocaleTimeString('es')} · ${f.dur.toFixed(1)} s\n${f.text || '(sin texto)'}`))
    const blob = new Blob([L.join('\n')], { type: 'text/plain;charset=utf-8' })
    const a = document.createElement('a')
    a.href = URL.createObjectURL(blob)
    a.download = `transcripcion_${model}_${new Date().toISOString().slice(0, 19).replace(/[:T]/g, '-')}.txt`
    document.body.appendChild(a)
    a.click()
    a.remove()
    setTimeout(() => URL.revokeObjectURL(a.href), 5000)
  }, [model, finals])

  /* setAutoRe que mantiene sincronizado el ref que leen los handlers del WS */
  const setAutoReSynced = useCallback((v) => {
    autoReRef.current = v
    setAutoRe(v)
  }, [])

  return {
    conn, partial, bufferS, nPartials, finals, mic, micSegs,
    autoEndS, setAutoEndS, autoRe, setAutoRe: setAutoReSynced, health,
    connect, disconnect, enviarEnd, enviarReset,
    iniciarMic, pararMic, limpiar, descargarTxt,
    comprobarSalud, meterRef,
  }
}

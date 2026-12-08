import { useEffect, useRef, useState } from 'react'
import { MODELOS, fmtSeg } from '../config.js'
import { useAsrStream } from '../hooks/useAsrStream.js'
import VuMeter from '../components/VuMeter.jsx'

const OPCIONES_DICTADO = [
  { v: 0, t: 'desactivado' },
  { v: 3, t: 'cada 3 s' },
  { v: 5, t: 'cada 5 s' },
  { v: 8, t: 'cada 8 s' },
  { v: 12, t: 'cada 12 s' },
]

/**
 * Pantalla de transcripción en vivo de UN modelo (whisper o wav2vec2).
 * Se auto-conecta al entrar y libera micrófono y WebSocket al salir.
 */
export default function LiveScreen({ model }) {
  const info = MODELOS[model]
  const asr = useAsrStream(model)
  const [copiado, setCopiado] = useState(false)
  const listaRef = useRef(null)

  /* autoscroll del transcript al llegar parciales/finales */
  useEffect(() => {
    const el = listaRef.current
    if (el) el.scrollTop = el.scrollHeight
  }, [asr.partial, asr.finals.length])

  const abierto = asr.conn.status === 'ready'
  const etiqueta = { idle: 'desconectado', connecting: 'conectando…', ready: 'listo' }[asr.conn.status]
    || asr.conn.status
  const nChars = asr.finals.reduce((a, f) => a + (f.text || '').length, 0)

  const copiar = async () => {
    const txt = asr.finals.map(f => f.text).join('\n').trim()
    if (!txt) return
    try {
      await navigator.clipboard.writeText(txt)
      setCopiado(true)
      setTimeout(() => setCopiado(false), 1500)
    } catch { /* clipboard bloqueado: no crítico */ }
  }

  return (
    <main className={`pantalla modelo-${model}`}>
      <header className="cab">
        <span className="modeltag">{info.nombre}</span>
        <span className="desc">{info.desc}</span>
        <span className={`pill ${asr.conn.status}`}>
          <span className="dot" />{etiqueta}
        </span>
        {!abierto && (
          <button className="ghost small" onClick={asr.connect}>Conectar</button>
        )}
        {asr.health.estado && (
          <span
            className={`badge ${asr.health.estado === 'ok' ? 'ok' : asr.health.estado === 'err' ? 'err' : 'wait'}`}
            title={asr.health.detalle}
            onClick={asr.comprobarSalud}
          >
            {asr.health.estado === 'ok'
              ? `backend · ${asr.health.detalle}`
              : asr.health.estado === 'err'
                ? 'backend sin acceso'
                : 'comprobando…'}
          </span>
        )}
      </header>

      <section className="card micbar">
        <button
          className={`micbtn ${asr.mic.status === 'on' ? 'on' : asr.mic.status === 'starting' ? 'wait' : ''}`}
          onClick={asr.mic.status === 'on' ? asr.pararMic : asr.iniciarMic}
          disabled={asr.mic.status === 'starting'}
          title={asr.mic.status === 'on' ? 'Parar el micrófono' : 'Activar el micrófono'}
        >
          {asr.mic.status === 'on' ? '⏹' : '🎙️'}
        </button>
        <div className="micmid">
          <div className="microw">
            <b>{asr.mic.status === 'on' ? 'Escuchando…' : 'Micrófono parado'}</b>
            <span className="tiempo">
              {asr.mic.status === 'on' ? `${fmtSeg(asr.micSegs)} transmitidos` : ''}
            </span>
          </div>
          <VuMeter fillRef={asr.meterRef} />
        </div>
        <div className="controls">
          <button className="ghost" onClick={asr.enviarEnd} disabled={!abierto}
                  title='Envía {"type":"end"}: transcribe el audio acumulado y devuelve el texto final'>
            Finalizar frase (end)
          </button>
          <button className="ghost" onClick={asr.enviarReset} disabled={!abierto}
                  title='Envía {"type":"reset"}: vacía el buffer de audio acumulado en el servidor'>
            Vaciar buffer (reset)
          </button>
          <label className="sel">
            Modo dictado
            <select value={asr.autoEndS} onChange={e => asr.setAutoEndS(Number(e.target.value))}>
              {OPCIONES_DICTADO.map(o => <option key={o.v} value={o.v}>{o.t}</option>)}
            </select>
          </label>
          <span className="sep" />
          <button className="ghost" onClick={asr.descargarTxt} disabled={!asr.finals.length}>
            Descargar .txt
          </button>
        </div>
        <div
          className={`micmsg ${asr.mic.status === 'error' ? 'err' : asr.mic.status === 'on' ? 'on' : ''}`}
          role="status"
        >
          {asr.mic.msg
            || 'Al entrar en la pantalla se abre SU WebSocket. Activa el micrófono, habla y verás los parciales en vivo; pulsa «end» (o usa el modo dictado) para el texto final.'}
        </div>
      </section>

      <section className="card transcripcion">
        <div className="chips">
          <span className="chip">buffer {asr.bufferS ? asr.bufferS.toFixed(1) + ' s' : '—'}</span>
          <span className="chip">{asr.nPartials} parciales</span>
          <span className="chip">{asr.finals.length} finales · {nChars.toLocaleString('es')} caracteres</span>
          <span className="sep" />
          <label className="chk">
            <input type="checkbox" checked={asr.autoRe} onChange={e => asr.setAutoRe(e.target.checked)} />
            auto-reconectar
          </label>
          <button className="ghost small" onClick={copiar} disabled={!asr.finals.length}>
            {copiado ? '¡copiado!' : 'Copiar'}
          </button>
          <button className="ghost small" onClick={asr.limpiar} disabled={!asr.finals.length}>
            Limpiar
          </button>
        </div>

        <div className="partial" aria-live="polite">
          {asr.partial || <span className="ph">los parciales en vivo aparecerán aquí…</span>}
        </div>

        <div className="finals" ref={listaRef}>
          {asr.finals.length === 0 && (
            <div className="empty">
              sin frases finalizadas — pulsa «Finalizar frase (end)» o activa el modo dictado
            </div>
          )}
          {asr.finals.map((f, i) => (
            <div className="final" key={i}>
              <div className="texto">{f.text || '(sin texto)'}</div>
              <div className="meta">
                {new Date(f.ts).toLocaleTimeString('es')} · audio {f.dur.toFixed(1)} s ·
                inferencia {f.inf.toFixed(2)} s
                {f.rtf != null ? ` · RTF ${f.rtf.toFixed(2)}` : ''}
                {f.voz != null ? ` · voz ${Math.round(f.voz * 100)}%` : ''}
                {f.segs ? ` · ${f.segs} seg.` : ''}
              </div>
            </div>
          ))}
        </div>
      </section>

      <div className="msgline">
        {asr.conn.error ? <span className="err">⚠ {asr.conn.error}</span> : asr.conn.info}
      </div>

      <footer>
        ws /api/ws/transcribe?model={model} · PCM16 LE mono → el servidor remuestrea a 16 kHz ·
        la API key la inyecta el proxy de Vite (nunca llega al navegador)
      </footer>
    </main>
  )
}

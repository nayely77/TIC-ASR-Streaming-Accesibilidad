import { NavLink } from 'react-router-dom'

/** Navegación entre las dos pantallas: una por modelo. */
export default function TopBar() {
  return (
    <header className="topbar">
      <div className="marca">
        <strong>ASR en vivo</strong>
        <span className="tagline">transcripción por WebSocket · PCM16 mono · 16 kHz en servidor</span>
      </div>
      <nav className="tabs" aria-label="elegir modelo">
        <NavLink to="/whisper" className={({ isActive }) => 'tab' + (isActive ? ' activo' : '')}>
          Whisper
        </NavLink>
        <NavLink to="/wav2vec2" className={({ isActive }) => 'tab' + (isActive ? ' activo' : '')}>
          Wav2Vec2
        </NavLink>
      </nav>
    </header>
  )
}

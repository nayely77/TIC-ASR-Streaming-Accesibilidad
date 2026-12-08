import { Routes, Route, Navigate } from 'react-router-dom'
import TopBar from './components/TopBar.jsx'
import LiveScreen from './screens/LiveScreen.jsx'

/**
 * Dos pantallas, una por modelo. Cada una monta su propio WebSocket
 * (ws /api/ws/transcribe?model=whisper | wav2vec2) y su micrófono;
 * al cambiar de pantalla la anterior se desconecta y limpia sus recursos.
 */
export default function App() {
  return (
    <div className="app">
      <TopBar />
      <Routes>
        <Route path="/" element={<Navigate to="/whisper" replace />} />
        {/* key por modelo: sin ella React Router reutilizaría la misma
            instancia de LiveScreen entre rutas y arrastraría el socket y
            el transcript de la pantalla anterior */}
        <Route path="/whisper" element={<LiveScreen key="whisper" model="whisper" />} />
        <Route path="/wav2vec2" element={<LiveScreen key="wav2vec2" model="wav2vec2" />} />
        <Route path="*" element={<Navigate to="/whisper" replace />} />
      </Routes>
    </div>
  )
}

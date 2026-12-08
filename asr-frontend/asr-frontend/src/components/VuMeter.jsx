/**
 * Barra de nivel (VU). La actualiza el hook por ref (style.width) para no
 * re-renderizar React ~12 veces por segundo mientras se habla.
 */
export default function VuMeter({ fillRef }) {
  return (
    <div className="vu">
      <div className="track">
        <div className="fill" ref={fillRef} />
      </div>
    </div>
  )
}

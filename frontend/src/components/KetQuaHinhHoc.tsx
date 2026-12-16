import type { KetQuaHinhHocData } from '../services/api'

interface KetQuaHinhHocProps {
  geometry: KetQuaHinhHocData
  overlayUrl?: string
}

function fmt(val: number | null | undefined, digits = 2): string {
  if (val === null || val === undefined || !Number.isFinite(val)) {
    return '—'
  }
  return val.toFixed(digits)
}

export function KetQuaHinhHoc({ geometry, overlayUrl }: KetQuaHinhHocProps) {
  return (
    <section className="bg-white rounded-xl border border-slate-200 p-6 space-y-5">
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2 border-b border-slate-100 pb-4">
        <div>
          <h2 className="text-sm font-medium text-slate-500">
            Phân tích kích thước &amp; hình dạng 2D
          </h2>
          <p className="text-lg font-bold text-slate-900 mt-0.5">
            {geometry.shape_label}
          </p>
        </div>
        <span
          className={`text-xs font-medium px-3 py-1 rounded-full border self-start sm:self-auto ${
            geometry.calibrated
              ? 'bg-emerald-50 text-emerald-700 border-emerald-200'
              : 'bg-slate-100 text-slate-600 border-slate-200'
          }`}
        >
          {geometry.calibrated
            ? `Đã hiệu chuẩn (${geometry.px_per_cm} px/cm)`
            : 'Chưa hiệu chuẩn cm (đo theo pixel)'}
        </span>
      </div>

      {!geometry.valid ? (
        <p className="text-sm text-amber-800 bg-amber-50 border border-amber-200 rounded-lg px-3 py-2">
          {geometry.shape_note}
        </p>
      ) : (
        <div className="grid grid-cols-1 md:grid-cols-3 gap-6 items-start">
          {overlayUrl && (
            <div className="space-y-2 text-center">
              <p className="text-sm font-medium text-slate-700">
                Đường bao &amp; Elip khớp trục
              </p>
              <div className="w-full h-52 bg-slate-900 rounded-lg border border-slate-200 flex items-center justify-center p-2">
                <img
                  src={overlayUrl}
                  alt="Overlay hình học"
                  className="max-w-full max-h-full object-contain"
                />
              </div>
            </div>
          )}

          <div
            className={`grid grid-cols-2 sm:grid-cols-3 gap-3 ${
              overlayUrl ? 'md:col-span-2' : 'md:col-span-3'
            }`}
          >
            <div className="bg-slate-50 rounded-lg border border-slate-200 p-3">
              <p className="text-xs text-slate-500">Đường kính tương đương</p>
              <p className="text-base font-semibold text-slate-900 mt-0.5">
                {geometry.calibrated
                  ? `${fmt(geometry.equivalent_diameter_cm, 2)} cm`
                  : `${fmt(geometry.equivalent_diameter_px, 1)} px`}
              </p>
              {geometry.calibrated && (
                <p className="text-xs text-slate-400">
                  {fmt(geometry.equivalent_diameter_px, 1)} px
                </p>
              )}
            </div>

            <div className="bg-slate-50 rounded-lg border border-slate-200 p-3">
              <p className="text-xs text-slate-500">Diện tích hình chiếu</p>
              <p className="text-base font-semibold text-slate-900 mt-0.5">
                {geometry.calibrated
                  ? `${fmt(geometry.area_cm2, 2)} cm²`
                  : `${fmt(geometry.area_px, 0)} px²`}
              </p>
              {geometry.calibrated && (
                <p className="text-xs text-slate-400">
                  {fmt(geometry.area_px, 0)} px²
                </p>
              )}
            </div>

            <div className="bg-slate-50 rounded-lg border border-slate-200 p-3">
              <p className="text-xs text-slate-500">Trục dài × Trục ngắn</p>
              <p className="text-base font-semibold text-slate-900 mt-0.5">
                {geometry.calibrated
                  ? `${fmt(geometry.major_axis_cm, 2)} × ${fmt(
                      geometry.minor_axis_cm,
                      2
                    )} cm`
                  : `${fmt(geometry.major_axis_px, 1)} × ${fmt(
                      geometry.minor_axis_px,
                      1
                    )} px`}
              </p>
            </div>

            <div className="bg-slate-50 rounded-lg border border-slate-200 p-3">
              <p className="text-xs text-slate-500">Độ tròn (Circularity)</p>
              <p className="text-base font-semibold text-slate-900 mt-0.5">
                {fmt(geometry.circularity, 3)}
              </p>
            </div>

            <div className="bg-slate-50 rounded-lg border border-slate-200 p-3">
              <p className="text-xs text-slate-500">Độ lệch tâm (Eccentricity)</p>
              <p className="text-base font-semibold text-slate-900 mt-0.5">
                {fmt(geometry.eccentricity, 3)}
              </p>
            </div>

            <div className="bg-slate-50 rounded-lg border border-slate-200 p-3">
              <p className="text-xs text-slate-500">Độ đặc (Solidity)</p>
              <p className="text-base font-semibold text-slate-900 mt-0.5">
                {fmt(geometry.solidity, 3)}
              </p>
            </div>
          </div>
        </div>
      )}

      <p className="text-xs text-slate-600 bg-slate-50 border border-slate-200 rounded-lg px-3 py-2">
        {geometry.shape_note}
      </p>
    </section>
  )
}

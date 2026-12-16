import type { KetQuaPhanTich } from '../services/api'

const THONG_TIN_NHAN: Record<
  string,
  { ten: string; huyHieu: string; thanhMau: string }
> = {
  UNRIPE: {
    ten: 'Cà chua xanh',
    huyHieu: 'bg-emerald-50 text-emerald-800 border-emerald-300',
    thanhMau: 'bg-emerald-600',
  },
  SEMI_RIPE: {
    ten: 'Cà chua ương',
    huyHieu: 'bg-amber-50 text-amber-800 border-amber-300',
    thanhMau: 'bg-amber-500',
  },
  RIPE: {
    ten: 'Cà chua chín',
    huyHieu: 'bg-red-50 text-red-800 border-red-300',
    thanhMau: 'bg-red-600',
  },
  UNCERTAIN: {
    ten: 'Chưa xác định',
    huyHieu: 'bg-slate-100 text-slate-700 border-slate-300',
    thanhMau: 'bg-slate-500',
  },
}

const THU_TU_DO_CHIN = ['UNRIPE', 'SEMI_RIPE', 'RIPE'] as const

function dinhDangPhanTram(giaTri: number, soThapPhan = 1): string {
  const phanTram = Math.max(0, Math.min(100, giaTri * 100))
  return `${phanTram.toFixed(soThapPhan).replace('.', ',')}%`
}

function dinhDangGiay(ms: number): string {
  return `${(ms / 1000).toFixed(2).replace('.', ',')} giây`
}

export function KetQuaDoChin({ ketQua }: { ketQua: KetQuaPhanTich }) {
  const nhanHienTai = THONG_TIN_NHAN[ketQua.label] || THONG_TIN_NHAN.UNCERTAIN

  return (
    <section className="bg-white rounded-xl border border-slate-200 p-6 space-y-6">
      <div className="border-b border-slate-100 pb-4 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
        <div className="space-y-1.5">
          <h2 className="text-sm font-medium text-slate-500">
            Kết quả phân loại độ chín (SVM)
          </h2>
          <div className="flex flex-wrap items-center gap-3">
            <span
              className={`px-4 py-1.5 rounded-full text-lg font-bold border ${nhanHienTai.huyHieu}`}
            >
              {nhanHienTai.ten}
            </span>
            <span className="text-sm text-slate-700">
              Mức tin cậy:{' '}
              <strong className="text-slate-900">
                {dinhDangPhanTram(ketQua.confidence)}
              </strong>
            </span>
          </div>
          {ketQua.is_uncertain && (
            <p className="text-sm text-amber-800 bg-amber-50 border border-amber-200 rounded-lg px-3 py-1.5">
              Chưa xác định được độ chín. Hãy thử ảnh rõ nét hơn.
            </p>
          )}
        </div>

        <div className="text-sm text-slate-600 sm:text-right space-y-1">
          <p>
            Thời gian phân tích:{' '}
            <strong className="text-slate-900">
              {dinhDangGiay(ketQua.processing_time_ms)}
            </strong>
          </p>
          <p className="text-xs text-slate-500">
            Kết quả chỉ mang tính tham khảo.
          </p>
        </div>
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
        <div className="space-y-2 text-center">
          <p className="text-sm font-medium text-slate-700">Ảnh gốc</p>
          <div className="w-full h-48 bg-slate-100 rounded-lg border border-slate-200 flex items-center justify-center p-2">
            <img
              src={ketQua.visuals.original}
              alt="Ảnh gốc"
              className="max-w-full max-h-full object-contain"
            />
          </div>
        </div>
        <div className="space-y-2 text-center">
          <p className="text-sm font-medium text-slate-700">Vùng nhận diện</p>
          <div className="w-full h-48 bg-slate-900 rounded-lg border border-slate-200 flex items-center justify-center p-2">
            <img
              src={ketQua.visuals.mask}
              alt="Vùng nhận diện"
              className="max-w-full max-h-full object-contain"
            />
          </div>
        </div>
        <div className="space-y-2 text-center">
          <p className="text-sm font-medium text-slate-700">Ảnh tách nền</p>
          <div className="w-full h-48 bg-slate-900 rounded-lg border border-slate-200 flex items-center justify-center p-2">
            <img
              src={ketQua.visuals.segmented}
              alt="Ảnh tách nền"
              className="max-w-full max-h-full object-contain"
            />
          </div>
        </div>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        <div className="bg-slate-50 rounded-xl border border-slate-200 p-4 space-y-3">
          <h3 className="text-sm font-semibold text-slate-800">
            Mức độ phù hợp
          </h3>
          <div className="space-y-3">
            {THU_TU_DO_CHIN.map((ma) => {
              const tt = THONG_TIN_NHAN[ma]
              const giaTri = ketQua.probabilities[ma] ?? 0
              const doRong = Math.max(0, Math.min(100, giaTri * 100))
              return (
                <div key={ma} className="space-y-1">
                  <div className="flex justify-between text-sm">
                    <span className="text-slate-700">{tt.ten}</span>
                    <span className="font-medium text-slate-900">
                      {dinhDangPhanTram(giaTri)}
                    </span>
                  </div>
                  <div className="w-full h-2.5 bg-slate-200 rounded-full overflow-hidden">
                    <div
                      className={`h-full rounded-full ${tt.thanhMau}`}
                      style={{ width: `${doRong}%` }}
                    />
                  </div>
                </div>
              )
            })}
          </div>
        </div>

        <div className="bg-slate-50 rounded-xl border border-slate-200 p-4 space-y-3">
          <h3 className="text-sm font-semibold text-slate-800">
            Đặc trưng màu sắc
          </h3>
          <div className="grid grid-cols-2 gap-3">
            <div className="bg-white rounded-lg border border-slate-200 p-3">
              <p className="text-xs text-slate-500">Tỷ lệ màu đỏ</p>
              <p className="text-base font-semibold text-slate-900 mt-0.5">
                {dinhDangPhanTram(ketQua.key_features.red_ratio ?? 0)}
              </p>
            </div>
            <div className="bg-white rounded-lg border border-slate-200 p-3">
              <p className="text-xs text-slate-500">Tỷ lệ màu xanh</p>
              <p className="text-base font-semibold text-slate-900 mt-0.5">
                {dinhDangPhanTram(ketQua.key_features.green_ratio ?? 0)}
              </p>
            </div>
            <div className="bg-white rounded-lg border border-slate-200 p-3">
              <p className="text-xs text-slate-500">Tỷ lệ màu vàng, cam</p>
              <p className="text-base font-semibold text-slate-900 mt-0.5">
                {dinhDangPhanTram(ketQua.key_features.yellow_orange_ratio ?? 0)}
              </p>
            </div>
            <div className="bg-white rounded-lg border border-slate-200 p-3">
              <p className="text-xs text-slate-500">Kênh a* (CIELAB)</p>
              <p className="text-base font-semibold text-slate-900 mt-0.5">
                {(ketQua.key_features.lab_a_mean ?? 0).toFixed(1)}
              </p>
            </div>
          </div>
        </div>
      </div>

      <details className="text-xs text-slate-600 border-t border-slate-100 pt-3">
        <summary className="cursor-pointer font-medium text-slate-700">
          Thông số màu sắc chi tiết
        </summary>
        <div className="mt-2 grid grid-cols-2 sm:grid-cols-4 gap-2 bg-slate-50 rounded-lg p-3 border border-slate-200">
          <div>
            <span className="text-slate-500">Kênh a* trung bình: </span>
            <span className="font-mono text-slate-800">
              {(ketQua.key_features.lab_a_mean ?? 0).toFixed(2)}
            </span>
          </div>
          <div>
            <span className="text-slate-500">Góc sắc độ (HSV): </span>
            <span className="font-mono text-slate-800">
              {(ketQua.key_features.hsv_h_circular_mean_deg ?? 0).toFixed(1)}°
            </span>
          </div>
          <div>
            <span className="text-slate-500">Độ đặc vùng: </span>
            <span className="font-mono text-slate-800">
              {(ketQua.key_features.solidity ?? 0).toFixed(3)}
            </span>
          </div>
          <div>
            <span className="text-slate-500">Tỷ lệ diện tích: </span>
            <span className="font-mono text-slate-800">
              {(ketQua.key_features.area_ratio ?? 0).toFixed(3)}
            </span>
          </div>
        </div>
      </details>
    </section>
  )
}

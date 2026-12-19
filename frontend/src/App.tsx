import { useEffect, useMemo, useState } from 'react'

interface KetQuaDayDu {
  do_chin: {
    nhan: string
    do_tin_cay: number
    is_uncertain: boolean
    ly_do: string | null
    xac_suat: Record<string, number>
  }
  chat_luong: {
    nhan: string
    do_tin_cay: number
    xac_suat: Record<string, number>
    ly_do: string | null
  }
  hinh_hoc: {
    dien_tich_px2: number
    chu_vi_px: number
    duong_kinh_px: number
    truc_lon_px: number
    truc_nho_px: number
    do_tron: number
    do_lech_tam: number
    do_loi: number
    ty_le_truc: number
    mo_ta_hinh_dang: string
    dien_tich_cm2?: number
    chu_vi_cm?: number
    duong_kinh_cm?: number
    truc_lon_cm?: number
    truc_nho_cm?: number
  }
  khuyet_tat: {
    so_vung: number
    ty_le_pct: number
  }
  tong_ms: number
  thoi_gian_ms: Record<string, number>
  anh_trung_gian: {
    anh_goc: string
    mask: string
    tach_nen: string
    overlay_khuyet_tat: string
  }
}

const NHAN_DO_CHIN: Record<string, { ten: string; mau: string; thanh: string }> = {
  UNRIPE: {
    ten: 'Chưa chín',
    mau: 'bg-emerald-50 text-emerald-800 border-emerald-300',
    thanh: 'bg-emerald-600',
  },
  SEMI_RIPE: {
    ten: 'Đang chín',
    mau: 'bg-amber-50 text-amber-800 border-amber-300',
    thanh: 'bg-amber-500',
  },
  RIPE: {
    ten: 'Chín',
    mau: 'bg-red-50 text-red-800 border-red-300',
    thanh: 'bg-red-600',
  },
  UNCERTAIN: {
    ten: 'Chưa xác định',
    mau: 'bg-slate-100 text-slate-700 border-slate-300',
    thanh: 'bg-slate-500',
  },
}

const NHAN_CHAT_LUONG: Record<string, { ten: string; mau: string }> = {
  Fresh: {
    ten: 'Tươi',
    mau: 'bg-emerald-50 text-emerald-800 border-emerald-300',
  },
  Rotten: {
    ten: 'Hư hỏng',
    mau: 'bg-rose-50 text-rose-800 border-rose-300',
  },
  UNCERTAIN: {
    ten: 'Chưa xác định',
    mau: 'bg-slate-100 text-slate-700 border-slate-300',
  },
}

function pt(val: number): string {
  return `${Math.max(0, Math.min(100, val * 100)).toFixed(1).replace('.', ',')}%`
}

function App() {
  const [loiKetNoi, setLoiKetNoi] = useState(false)
  const [tepAnh, setTepAnh] = useState<File | null>(null)
  const [pxCm, setPxCm] = useState('')
  const [cheDo, setCheDo] = useState<'classic' | 'deep'>('classic')
  const [keoTha, setKeoTha] = useState(false)
  const [dangXuLy, setDangXuLy] = useState(false)
  const [loi, setLoi] = useState<string | null>(null)
  const [kq, setKq] = useState<KetQuaDayDu | null>(null)

  const anhXemTruoc = useMemo(
    () => (tepAnh ? URL.createObjectURL(tepAnh) : null),
    [tepAnh]
  )

  useEffect(() => {
    let hieuLuc = true
    fetch('/api/v1/health')
      .then((r) => r.json().then((d) => ({ ok: r.ok, d })))
      .then(({ ok, d }) => {
        if (hieuLuc) setLoiKetNoi(!(ok && d.status === 'ok' && d.model_ready))
      })
      .catch(() => {
        if (hieuLuc) setLoiKetNoi(true)
      })
    return () => {
      hieuLuc = false
    }
  }, [])

  useEffect(() => {
    return () => {
      if (anhXemTruoc) URL.revokeObjectURL(anhXemTruoc)
    }
  }, [anhXemTruoc])

  function datTep(tep: File | null) {
    setTepAnh(tep)
    setKq(null)
    setLoi(null)
  }

  async function phanTich(e: React.FormEvent) {
    e.preventDefault()
    if (!tepAnh) {
      setLoi('Vui lòng chọn ảnh cà chua.')
      return
    }
    if (pxCm.trim() !== '' && (Number.isNaN(Number(pxCm)) || Number(pxCm) <= 0)) {
      setLoi('Giá trị px/cm phải lớn hơn 0.')
      return
    }

    setDangXuLy(true)
    setLoi(null)
    try {
      const form = new FormData()
      form.append('file', tepAnh)
      form.append('mode', cheDo)
      if (pxCm.trim() !== '') {
        form.append('px_cm', pxCm.trim())
      }
      const res = await fetch('/api/v1/analyze', { method: 'POST', body: form })
      if (!res.ok) {
        setKq(null)
        setLoi(
          res.status === 400
            ? 'Không thể đọc ảnh. Vui lòng chọn ảnh khác.'
            : 'Không thể phân tích ảnh. Vui lòng thử lại.'
        )
        return
      }
      const data: KetQuaDayDu = await res.json()
      setLoiKetNoi(false)
      setKq(data)
    } catch {
      setLoiKetNoi(true)
      setKq(null)
      setLoi('Không thể kết nối hệ thống.')
    } finally {
      setDangXuLy(false)
    }
  }

  const ttChin = kq ? NHAN_DO_CHIN[kq.do_chin.nhan] || NHAN_DO_CHIN.UNCERTAIN : null
  const ttCl = kq ? NHAN_CHAT_LUONG[kq.chat_luong.nhan] || NHAN_CHAT_LUONG.UNCERTAIN : null

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 py-6 px-4">
      <div className="max-w-5xl mx-auto space-y-5">
        <header className="bg-white rounded-xl border border-slate-200 px-6 py-4 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2">
          <div>
            <h1 className="text-2xl sm:text-3xl font-bold text-red-600">
              TomatoVision
            </h1>
            <p className="text-sm text-slate-600">
              Đánh giá độ chín, chất lượng, hình học và khuyết tật trái cà chua
            </p>
          </div>
          {loiKetNoi && (
            <p className="text-sm text-red-700 bg-red-50 border border-red-200 rounded-lg px-3 py-1.5">
              Không thể kết nối hệ thống.
            </p>
          )}
        </header>

        <section className="bg-white rounded-xl border border-slate-200 p-6 space-y-4">
          <form onSubmit={phanTich} className="space-y-4">
            <div
              onDragOver={(e) => {
                e.preventDefault()
                setKeoTha(true)
              }}
              onDragLeave={() => setKeoTha(false)}
              onDrop={(e) => {
                e.preventDefault()
                setKeoTha(false)
                datTep(e.dataTransfer.files?.[0] || null)
              }}
              className={`border-2 border-dashed rounded-xl p-5 text-center transition-colors ${
                keoTha ? 'border-red-500 bg-red-50' : 'border-slate-300 bg-slate-50'
              }`}
            >
              <p className="text-sm text-slate-700 mb-3">
                Kéo thả ảnh vào đây, chọn tệp hoặc chụp ảnh một trái cà chua (JPG, PNG, WEBP)
              </p>
              <div className="flex flex-col sm:flex-row items-center justify-center gap-2.5">
                <label className="w-full sm:w-auto inline-flex items-center justify-center bg-red-50 hover:bg-red-100 text-red-700 font-medium text-sm px-4 py-2 rounded-lg border border-red-200 cursor-pointer">
                  {tepAnh ? 'Chọn lại ảnh' : 'Chọn ảnh'}
                  <input
                    type="file"
                    accept=".jpg,.jpeg,.png,.webp,image/jpeg,image/png,image/webp"
                    onChange={(e) => {
                      datTep(e.target.files?.[0] || null)
                      e.target.value = ''
                    }}
                    className="sr-only"
                  />
                </label>
                <label className="w-full sm:w-auto inline-flex items-center justify-center bg-red-600 hover:bg-red-700 text-white font-medium text-sm px-4 py-2 rounded-lg cursor-pointer">
                  Chụp ảnh thực tế
                  <input
                    type="file"
                    accept="image/*"
                    capture="environment"
                    onChange={(e) => {
                      datTep(e.target.files?.[0] || null)
                      e.target.value = ''
                    }}
                    className="sr-only"
                  />
                </label>
              </div>
              {tepAnh && (
                <p className="text-xs text-slate-600 mt-2 truncate">{tepAnh.name}</p>
              )}
            </div>

            <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-3">
              <div className="w-full sm:w-56">
                <label className="block text-xs font-medium text-slate-600 mb-1">
                  Hiệu chuẩn px/cm (tùy chọn)
                </label>
                <input
                  type="number"
                  step="any"
                  min="0"
                  placeholder="Ví dụ: 35.5"
                  value={pxCm}
                  onChange={(e) => setPxCm(e.target.value)}
                  className="w-full text-sm px-3 py-2 rounded-lg border border-slate-300 bg-white"
                />
              </div>

              <div className="inline-flex rounded-lg border border-slate-300 bg-slate-100 p-0.5 self-start sm:self-auto">
                <button
                  type="button"
                  onClick={() => setCheDo('classic')}
                  className={`px-3 py-1.5 text-xs font-medium rounded-md ${
                    cheDo === 'classic'
                      ? 'bg-white text-slate-900 shadow-sm'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  Cơ bản
                </button>
                <button
                  type="button"
                  onClick={() => setCheDo('deep')}
                  className={`px-3 py-1.5 text-xs font-medium rounded-md ${
                    cheDo === 'deep'
                      ? 'bg-red-600 text-white shadow-sm'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  Nâng cao
                </button>
              </div>

              <button
                type="submit"
                disabled={!tepAnh || dangXuLy}
                className="bg-red-600 hover:bg-red-700 disabled:bg-slate-300 disabled:cursor-not-allowed text-white font-medium text-sm px-6 py-2.5 rounded-lg"
              >
                {dangXuLy ? 'Đang phân tích...' : 'Phân tích'}
              </button>
            </div>

            {anhXemTruoc && !kq && (
              <img
                src={anhXemTruoc}
                alt="Ảnh xem trước"
                className="w-40 h-40 object-contain bg-slate-100 rounded-lg border border-slate-200"
              />
            )}

            {loi && (
              <p className="text-sm text-red-700 bg-red-50 border border-red-200 rounded-lg px-3 py-2">
                {loi}
              </p>
            )}
          </form>
        </section>

        {kq && ttChin && ttCl && (
          <section className="bg-white rounded-xl border border-slate-200 p-6 space-y-6">
            <div className="grid grid-cols-1 md:grid-cols-3 gap-4 border-b border-slate-100 pb-5">
              <div className="bg-slate-50 rounded-xl border border-slate-200 p-4 space-y-2">
                <p className="text-xs font-medium text-slate-500">Độ chín</p>
                <span className={`inline-block px-3 py-1 rounded-full text-base font-bold border ${ttChin.mau}`}>
                  {ttChin.ten}
                </span>
                <p className="text-sm text-slate-700">
                  Độ tin cậy: <strong>{pt(kq.do_chin.do_tin_cay)}</strong>
                </p>
                {kq.do_chin.ly_do && (
                  <p className="text-xs text-amber-700">{kq.do_chin.ly_do}</p>
                )}
              </div>

              <div className="bg-slate-50 rounded-xl border border-slate-200 p-4 space-y-2">
                <p className="text-xs font-medium text-slate-500">Chất lượng bề mặt</p>
                <span className={`inline-block px-3 py-1 rounded-full text-base font-bold border ${ttCl.mau}`}>
                  {ttCl.ten}
                </span>
                <p className="text-sm text-slate-700">
                  Độ tin cậy: <strong>{pt(kq.chat_luong.do_tin_cay)}</strong>
                </p>
                {kq.chat_luong.ly_do && (
                  <p className="text-xs text-amber-700">{kq.chat_luong.ly_do}</p>
                )}
              </div>

              <div className="bg-slate-50 rounded-xl border border-slate-200 p-4 space-y-2">
                <p className="text-xs font-medium text-slate-500">Khuyết tật & Thời gian</p>
                <p className="text-sm text-slate-800">
                  Vùng nghi ngờ: <strong>{kq.khuyet_tat.so_vung}</strong> ({kq.khuyet_tat.ty_le_pct}%)
                </p>
                <p className="text-sm text-slate-800">
                  Hình dáng: <strong>{kq.hinh_hoc.mo_ta_hinh_dang}</strong>
                </p>
                <p className="text-xs text-slate-600">
                  Tổng thời gian: <strong>{kq.tong_ms.toFixed(1)} ms</strong>
                </p>
              </div>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
              {[
                { tieuDe: 'Ảnh gốc', src: kq.anh_trung_gian.anh_goc, nen: 'bg-slate-100' },
                { tieuDe: 'Mặt nạ phân vùng', src: kq.anh_trung_gian.mask, nen: 'bg-slate-900' },
                { tieuDe: 'Ảnh tách nền', src: kq.anh_trung_gian.tach_nen, nen: 'bg-slate-900' },
                { tieuDe: 'Vùng nghi ngờ khuyết tật', src: kq.anh_trung_gian.overlay_khuyet_tat, nen: 'bg-slate-100' },
              ].map((item) => (
                <div key={item.tieuDe} className="space-y-1.5 text-center">
                  <p className="text-xs font-medium text-slate-700">{item.tieuDe}</p>
                  <div className={`w-full h-44 ${item.nen} rounded-lg border border-slate-200 flex items-center justify-center p-1.5`}>
                    <img
                      src={item.src}
                      alt={item.tieuDe}
                      className="max-w-full max-h-full object-contain"
                    />
                  </div>
                </div>
              ))}
            </div>

            <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
              <div className="bg-slate-50 rounded-xl border border-slate-200 p-4 space-y-3">
                <h3 className="text-sm font-semibold text-slate-800">Xác suất độ chín</h3>
                <div className="space-y-2.5">
                  {(['UNRIPE', 'SEMI_RIPE', 'RIPE'] as const).map((ma) => {
                    const tt = NHAN_DO_CHIN[ma]
                    const val = kq.do_chin.xac_suat[ma] ?? 0
                    return (
                      <div key={ma} className="space-y-1">
                        <div className="flex justify-between text-xs">
                          <span>{tt.ten}</span>
                          <span className="font-medium">{pt(val)}</span>
                        </div>
                        <div className="w-full h-2 bg-slate-200 rounded-full overflow-hidden">
                          <div
                            className={`h-full rounded-full ${tt.thanh}`}
                            style={{ width: `${Math.max(0, Math.min(100, val * 100))}%` }}
                          />
                        </div>
                      </div>
                    )
                  })}
                </div>
              </div>

              <div className="bg-slate-50 rounded-xl border border-slate-200 p-4 space-y-2">
                <h3 className="text-sm font-semibold text-slate-800">Kích thước & Hình dạng</h3>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-x-4 gap-y-1.5 text-xs">
                  <div className="flex justify-between">
                    <span className="text-slate-600">Diện tích</span>
                    <span className="font-mono">
                      {kq.hinh_hoc.dien_tich_px2} px²
                      {kq.hinh_hoc.dien_tich_cm2 !== undefined ? ` (${kq.hinh_hoc.dien_tich_cm2} cm²)` : ''}
                    </span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-slate-600">Chu vi</span>
                    <span className="font-mono">
                      {kq.hinh_hoc.chu_vi_px} px
                      {kq.hinh_hoc.chu_vi_cm !== undefined ? ` (${kq.hinh_hoc.chu_vi_cm} cm)` : ''}
                    </span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-slate-600">Đường kính</span>
                    <span className="font-mono">
                      {kq.hinh_hoc.duong_kinh_px} px
                      {kq.hinh_hoc.duong_kinh_cm !== undefined ? ` (${kq.hinh_hoc.duong_kinh_cm} cm)` : ''}
                    </span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-slate-600">Trục lớn / nhỏ</span>
                    <span className="font-mono">
                      {kq.hinh_hoc.truc_lon_px} / {kq.hinh_hoc.truc_nho_px} px
                      {kq.hinh_hoc.truc_lon_cm !== undefined ? ` (${kq.hinh_hoc.truc_lon_cm}/${kq.hinh_hoc.truc_nho_cm} cm)` : ''}
                    </span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-slate-600">Độ tròn</span>
                    <span className="font-mono">{kq.hinh_hoc.do_tron}</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-slate-600">Độ lệch tâm</span>
                    <span className="font-mono">{kq.hinh_hoc.do_lech_tam}</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-slate-600">Độ lồi</span>
                    <span className="font-mono">{kq.hinh_hoc.do_loi}</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-slate-600">Tỷ lệ trục</span>
                    <span className="font-mono">{kq.hinh_hoc.ty_le_truc}</span>
                  </div>
                </div>
              </div>
            </div>
          </section>
        )}
      </div>
    </div>
  )
}

export default App

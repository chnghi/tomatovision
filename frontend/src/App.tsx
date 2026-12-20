import { useCallback, useEffect, useMemo, useRef, useState } from 'react'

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
    mo_ta_hinh_dang: string
  }
  khuyet_tat: {
    so_vung: number
    ty_le_pct: number
  }
  tong_ms: number
  anh_trung_gian: {
    anh_goc: string
    mask: string
    tach_nen: string
    overlay_khuyet_tat: string
  }
}

interface KetQuaRealtime {
  do_chin: string
  do_tin_cay_chin: number
  chat_luong: string
  do_tin_cay_cl: number
  ty_le_khuyet_tat: number
  bbox: [number, number, number, number] | null
  tong_ms: number
  fps: number
  error?: string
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

function boPhieuDaSo(ds: string[]): string {
  const dem: Record<string, number> = {}
  let totNhat = ds[ds.length - 1]
  let maxSl = 0
  for (let i = ds.length - 1; i >= 0; i--) {
    const k = ds[i]
    dem[k] = (dem[k] || 0) + 1
    if (dem[k] > maxSl) {
      maxSl = dem[k]
      totNhat = k
    }
  }
  return totNhat
}

function App() {
  const [tab, setTab] = useState<'don' | 'realtime'>('don')
  const [loiKetNoi, setLoiKetNoi] = useState(false)
  const [tepAnh, setTepAnh] = useState<File | null>(null)
  const [keoTha, setKeoTha] = useState(false)
  const [dangXuLy, setDangXuLy] = useState(false)
  const [loi, setLoi] = useState<string | null>(null)
  const [kq, setKq] = useState<KetQuaDayDu | null>(null)

  const [dangQuet, setDangQuet] = useState(false)
  const [daHoanTat, setDaHoanTat] = useState(false)
  const [soKhungDaThu, setSoKhungDaThu] = useState(0)
  const [loiRt, setLoiRt] = useState<string | null>(null)
  const [kqRt, setKqRt] = useState<KetQuaRealtime | null>(null)

  const videoRef = useRef<HTMLVideoElement | null>(null)
  const canvasAnRef = useRef<HTMLCanvasElement | null>(null)
  const luongRef = useRef<MediaStream | null>(null)
  const wsRef = useRef<WebSocket | null>(null)
  const dangQuetRef = useRef(false)
  const daHoanTatRef = useRef(false)
  const choPhanHoiRef = useRef(false)
  const boDemRtRef = useRef<KetQuaRealtime[]>([])
  const bboxMuotRef = useRef<[number, number, number, number] | null>(null)
  const demTrongRef = useRef(0)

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

  const datLaiBoDemRt = useCallback(() => {
    boDemRtRef.current = []
    bboxMuotRef.current = null
    demTrongRef.current = 0
    setSoKhungDaThu(0)
  }, [])

  const dungQuet = useCallback(() => {
    dangQuetRef.current = false
    daHoanTatRef.current = false
    choPhanHoiRef.current = false
    datLaiBoDemRt()
    setDangQuet(false)
    setDaHoanTat(false)
    if (wsRef.current) {
      wsRef.current.close()
      wsRef.current = null
    }
    if (luongRef.current) {
      luongRef.current.getTracks().forEach((t) => t.stop())
      luongRef.current = null
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null
    }
  }, [datLaiBoDemRt])

  useEffect(() => {
    return () => {
      dungQuet()
    }
  }, [dungQuet])

  async function batDauQuet() {
    setLoiRt(null)
    setKqRt(null)
    setDaHoanTat(false)
    datLaiBoDemRt()
    if (!navigator.mediaDevices?.getUserMedia) {
      setLoiRt('Trình duyệt không hỗ trợ mở camera trực tiếp.')
      return
    }
    try {
      const luong = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: 'environment' },
        audio: false,
      })
      luongRef.current = luong
      if (videoRef.current) {
        videoRef.current.srcObject = luong
        await videoRef.current.play()
      }

      const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
      const wsUrl = `${proto}//${window.location.host}/ws/realtime?mode=deep`
      const ws = new WebSocket(wsUrl)
      wsRef.current = ws
      dangQuetRef.current = true
      daHoanTatRef.current = false
      choPhanHoiRef.current = false
      setDangQuet(true)

      const guiKhungHinh = () => {
        if (!dangQuetRef.current || daHoanTatRef.current || choPhanHoiRef.current) return
        const video = videoRef.current
        if (!video || ws.readyState !== WebSocket.OPEN) return
        if (video.videoWidth === 0 || video.videoHeight === 0) {
          requestAnimationFrame(guiKhungHinh)
          return
        }
        if (!canvasAnRef.current) {
          canvasAnRef.current = document.createElement('canvas')
        }
        const canvas = canvasAnRef.current
        const tyLe = Math.min(1, 640 / video.videoWidth)
        canvas.width = Math.max(1, Math.round(video.videoWidth * tyLe))
        canvas.height = Math.max(1, Math.round(video.videoHeight * tyLe))
        const ctx = canvas.getContext('2d')
        if (!ctx) return
        ctx.drawImage(video, 0, 0, canvas.width, canvas.height)

        choPhanHoiRef.current = true
        canvas.toBlob(
          (blob) => {
            if (!blob || !dangQuetRef.current || ws.readyState !== WebSocket.OPEN) {
              choPhanHoiRef.current = false
              return
            }
            ws.send(blob)
          },
          'image/jpeg',
          0.8
        )
      }

      ws.onopen = () => {
        guiKhungHinh()
      }
      ws.onmessage = (ev) => {
        choPhanHoiRef.current = false
        if (daHoanTatRef.current) return
        try {
          const data: KetQuaRealtime = JSON.parse(ev.data)
          if (data.error) {
            setLoiRt(data.error)
          } else if (!data.bbox) {
            demTrongRef.current += 1
            if (demTrongRef.current >= 4) {
              datLaiBoDemRt()
              setKqRt(data)
            }
          } else {
            demTrongRef.current = 0
            const boDem = [...boDemRtRef.current, data].slice(-10)
            boDemRtRef.current = boDem
            setSoKhungDaThu(boDem.length)

            const cu = bboxMuotRef.current
            const moi = data.bbox
            const bboxMuot: [number, number, number, number] = cu
              ? [
                  0.75 * cu[0] + 0.25 * moi[0],
                  0.75 * cu[1] + 0.25 * moi[1],
                  0.75 * cu[2] + 0.25 * moi[2],
                  0.75 * cu[3] + 0.25 * moi[3],
                ]
              : moi
            bboxMuotRef.current = bboxMuot

            if (boDem.length >= 10) {
              daHoanTatRef.current = true
              dangQuetRef.current = false
              setDaHoanTat(true)
              setDangQuet(false)
              ws.close()
              videoRef.current?.pause()

              const chinChot = boPhieuDaSo(boDem.map((x) => x.do_chin))
              const khungChin = boDem.filter((x) => x.do_chin === chinChot)
              const xsChin =
                khungChin.reduce((s, x) => s + x.do_tin_cay_chin, 0) /
                Math.max(1, khungChin.length)

              const soRotten = boDem.filter((x) => x.chat_luong === 'Rotten').length
              const clChot = soRotten >= 4 ? 'Rotten' : 'Fresh'
              const khungCl = boDem.filter((x) => x.chat_luong === clChot)
              const xsCl =
                khungCl.length > 0
                  ? khungCl.reduce((s, x) => s + x.do_tin_cay_cl, 0) / khungCl.length
                  : boDem.reduce((s, x) => s + x.do_tin_cay_cl, 0) / boDem.length

              const ktChot =
                clChot === 'Rotten'
                  ? Math.max(...boDem.map((x) => x.ty_le_khuyet_tat))
                  : boDem.reduce((s, x) => s + x.ty_le_khuyet_tat, 0) / boDem.length

              setKqRt({
                do_chin: chinChot,
                do_tin_cay_chin: +xsChin.toFixed(4),
                chat_luong: clChot,
                do_tin_cay_cl: +xsCl.toFixed(4),
                ty_le_khuyet_tat: +ktChot.toFixed(2),
                bbox: bboxMuot,
                tong_ms: data.tong_ms,
                fps: data.fps,
              })
              return
            }

            setKqRt({
              do_chin: boPhieuDaSo(boDem.map((x) => x.do_chin)),
              do_tin_cay_chin: +(
                boDem.reduce((s, x) => s + x.do_tin_cay_chin, 0) / boDem.length
              ).toFixed(4),
              chat_luong: boPhieuDaSo(boDem.map((x) => x.chat_luong)),
              do_tin_cay_cl: +(
                boDem.reduce((s, x) => s + x.do_tin_cay_cl, 0) / boDem.length
              ).toFixed(4),
              ty_le_khuyet_tat: +(
                boDem.reduce((s, x) => s + x.ty_le_khuyet_tat, 0) / boDem.length
              ).toFixed(2),
              bbox: bboxMuot,
              tong_ms: data.tong_ms,
              fps: data.fps,
            })
          }
        } catch {
          setLoiRt('Phản hồi từ máy chủ không hợp lệ.')
        }
        if (dangQuetRef.current && !daHoanTatRef.current) {
          requestAnimationFrame(guiKhungHinh)
        }
      }
      ws.onerror = () => {
        setLoiRt('Lỗi kết nối WebSocket thời gian thực.')
        dungQuet()
      }
      ws.onclose = () => {
        if (dangQuetRef.current && !daHoanTatRef.current) {
          dungQuet()
        }
      }
    } catch {
      setLoiRt('Không thể truy cập camera. Vui lòng cấp quyền camera.')
      dungQuet()
    }
  }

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

    setDangXuLy(true)
    setLoi(null)
    try {
      const form = new FormData()
      form.append('file', tepAnh)
      form.append('mode', 'deep')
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

  const rtChin = kqRt ? NHAN_DO_CHIN[kqRt.do_chin] || NHAN_DO_CHIN.UNCERTAIN : null
  const rtCl = kqRt ? NHAN_CHAT_LUONG[kqRt.chat_luong] || NHAN_CHAT_LUONG.UNCERTAIN : null

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 py-6 px-4">
      <div className="max-w-5xl mx-auto space-y-5">
        <header className="bg-white rounded-xl border border-slate-200 px-6 py-4 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
          <div>
            <h1 className="text-2xl sm:text-3xl font-bold text-red-600">
              TomatoVision
            </h1>
            <p className="text-sm text-slate-600">
              Đánh giá độ chín, chất lượng và quét cà chua thời gian thực
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <div className="inline-flex rounded-lg border border-slate-300 bg-slate-100 p-0.5">
              <button
                type="button"
                onClick={() => {
                  dungQuet()
                  setTab('don')
                }}
                className={`px-3 py-1.5 text-xs font-medium rounded-md ${
                  tab === 'don'
                    ? 'bg-white text-slate-900 shadow-sm'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                Phân tích ảnh
              </button>
              <button
                type="button"
                onClick={() => setTab('realtime')}
                className={`px-3 py-1.5 text-xs font-medium rounded-md ${
                  tab === 'realtime'
                    ? 'bg-red-600 text-white shadow-sm'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                Quét trực tiếp (Camera)
              </button>
            </div>
            {loiKetNoi && (
              <p className="text-xs text-red-700 bg-red-50 border border-red-200 rounded-lg px-3 py-1.5">
                Không thể kết nối hệ thống.
              </p>
            )}
          </div>
        </header>

        {tab === 'don' && (
          <>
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
                    Kéo thả ảnh vào đây hoặc chọn tệp ảnh một trái cà chua (JPG, PNG, WEBP)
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
                    <button
                      type="submit"
                      disabled={!tepAnh || dangXuLy}
                      className="w-full sm:w-auto bg-red-600 hover:bg-red-700 disabled:bg-slate-300 disabled:cursor-not-allowed text-white font-medium text-sm px-6 py-2 rounded-lg"
                    >
                      {dangXuLy ? 'Đang phân tích...' : 'Phân tích'}
                    </button>
                  </div>
                  {tepAnh && (
                    <p className="text-xs text-slate-600 mt-2 truncate">{tepAnh.name}</p>
                  )}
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

                <div className="bg-slate-50 rounded-xl border border-slate-200 p-4 space-y-3">
                  <h3 className="text-sm font-semibold text-slate-800">Xác suất độ chín</h3>
                  <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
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
              </section>
            )}
          </>
        )}

        {tab === 'realtime' && (
          <section className="bg-white rounded-xl border border-slate-200 p-6 space-y-4">
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
              <div>
                <h2 className="text-lg font-semibold text-slate-900">
                  Quét nhận dạng trực tiếp qua Camera
                </h2>
                <p className="text-sm text-slate-600">
                  Hướng camera về phía trái cà chua để nhận diện độ chín và chất lượng theo thời gian thực.
                </p>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                {daHoanTat ? (
                  <button
                    type="button"
                    onClick={() => {
                      dungQuet()
                      setKqRt(null)
                      setLoiRt(null)
                      batDauQuet()
                    }}
                    className="bg-red-600 hover:bg-red-700 text-white font-medium text-sm px-5 py-2 rounded-lg whitespace-nowrap"
                  >
                    Quét trái mới
                  </button>
                ) : !dangQuet ? (
                  <button
                    type="button"
                    onClick={batDauQuet}
                    className="bg-red-600 hover:bg-red-700 text-white font-medium text-sm px-5 py-2 rounded-lg whitespace-nowrap"
                  >
                    Bắt đầu quét
                  </button>
                ) : (
                  <button
                    type="button"
                    onClick={dungQuet}
                    className="bg-slate-800 hover:bg-slate-900 text-white font-medium text-sm px-5 py-2 rounded-lg whitespace-nowrap"
                  >
                    Dừng quét
                  </button>
                )}
              </div>
            </div>

            {loiRt && (
              <p className="text-sm text-red-700 bg-red-50 border border-red-200 rounded-lg px-3 py-2">
                {loiRt}
              </p>
            )}

            <div className="relative w-full max-w-xl mx-auto rounded-xl overflow-hidden bg-slate-900 border border-slate-200 aspect-video flex items-center justify-center">
              <video
                ref={videoRef}
                playsInline
                muted
                className="w-full h-full object-contain"
              />
              {!dangQuet && !daHoanTat && (
                <p className="absolute text-sm text-slate-300 px-4 text-center">
                  Nhấn &ldquo;Bắt đầu quét&rdquo; để mở camera
                </p>
              )}
              {dangQuet && !daHoanTat && (
                <div className="absolute bottom-2 left-2 right-2 bg-slate-900/80 rounded-lg px-3 py-2 space-y-1">
                  <div className="flex justify-between text-xs text-white">
                    <span>Đang phân tích: {soKhungDaThu}/10 khung hình...</span>
                    <span>{soKhungDaThu * 10}%</span>
                  </div>
                  <div className="w-full h-1.5 bg-slate-700 rounded-full overflow-hidden">
                    <div
                      className="h-full bg-emerald-400 transition-all"
                      style={{ width: `${soKhungDaThu * 10}%` }}
                    />
                  </div>
                </div>
              )}
              {(dangQuet || daHoanTat) && kqRt?.bbox && rtChin && rtCl && (
                <div
                  className="absolute border-2 border-emerald-400 pointer-events-none rounded-md"
                  style={{
                    left: `${kqRt.bbox[0] * 100}%`,
                    top: `${kqRt.bbox[1] * 100}%`,
                    width: `${kqRt.bbox[2] * 100}%`,
                    height: `${kqRt.bbox[3] * 100}%`,
                  }}
                >
                  <div className="absolute -top-7 left-0 bg-slate-900/85 text-white text-[11px] px-2 py-0.5 rounded whitespace-nowrap">
                    {rtChin.ten} ({pt(kqRt.do_tin_cay_chin)}) · {rtCl.ten} ({pt(kqRt.do_tin_cay_cl)})
                  </div>
                </div>
              )}
            </div>

            {kqRt && rtChin && rtCl && (
              <div className="space-y-3">
                {daHoanTat && (
                  <div className="inline-flex items-center gap-2 bg-emerald-50 text-emerald-800 border border-emerald-200 text-xs font-semibold px-3 py-1.5 rounded-full">
                    Đã hoàn tất phân tích
                  </div>
                )}
                <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-sm">
                <div className="bg-slate-50 border border-slate-200 rounded-lg p-3">
                  <p className="text-xs text-slate-500">Độ chín</p>
                  <p className="font-bold text-slate-900 mt-0.5">
                    {rtChin.ten} ({pt(kqRt.do_tin_cay_chin)})
                  </p>
                </div>
                <div className="bg-slate-50 border border-slate-200 rounded-lg p-3">
                  <p className="text-xs text-slate-500">Chất lượng</p>
                  <p className="font-bold text-slate-900 mt-0.5">
                    {rtCl.ten} ({pt(kqRt.do_tin_cay_cl)})
                  </p>
                </div>
                <div className="bg-slate-50 border border-slate-200 rounded-lg p-3">
                  <p className="text-xs text-slate-500">Khuyết tật</p>
                  <p className="font-bold text-slate-900 mt-0.5">
                    {kqRt.ty_le_khuyet_tat}%
                  </p>
                </div>
                <div className="bg-slate-50 border border-slate-200 rounded-lg p-3">
                  <p className="text-xs text-slate-500">Tốc độ</p>
                  <p className="font-bold text-slate-900 mt-0.5">
                    {kqRt.tong_ms} ms ({kqRt.fps} FPS)
                  </p>
                </div>
                </div>
              </div>
            )}
          </section>
        )}
      </div>
    </div>
  )
}

export default App

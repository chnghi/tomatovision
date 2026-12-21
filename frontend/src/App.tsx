import { useCallback, useEffect, useRef, useState } from 'react'

interface KetQuaRealtime {
  do_chin: string
  do_tin_cay_chin: number
  chat_luong: string
  do_tin_cay_cl: number
  bbox: [number, number, number, number] | null
  tong_ms: number
  fps: number
  error?: string
}

const NHAN_DO_CHIN: Record<string, { ten: string; mau: string }> = {
  UNRIPE: {
    ten: 'Chưa chín',
    mau: 'bg-emerald-50 text-emerald-800 border-emerald-300',
  },
  SEMI_RIPE: {
    ten: 'Đang chín',
    mau: 'bg-amber-50 text-amber-800 border-amber-300',
  },
  RIPE: {
    ten: 'Chín',
    mau: 'bg-red-50 text-red-800 border-red-300',
  },
  UNCERTAIN: {
    ten: 'Chưa xác định',
    mau: 'bg-slate-100 text-slate-700 border-slate-300',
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
  const [loiKetNoi, setLoiKetNoi] = useState(false)
  const [dangQuet, setDangQuet] = useState(false)
  const [daHoanTat, setDaHoanTat] = useState(false)
  const [soKhungDaThu, setSoKhungDaThu] = useState(0)
  const [loiRt, setLoiRt] = useState<string | null>(null)
  const [kqRt, setKqRt] = useState<KetQuaRealtime | null>(null)

  // Bbox is normalized against the image, not the letterboxed video element.
  const [vungVideo, setVungVideo] = useState({ left: 0, top: 0, width: 100, height: 100 })
  const videoRef = useRef<HTMLVideoElement | null>(null)
  const capNhatVungVideo = useCallback(() => {
    const video = videoRef.current
    if (!video || !video.videoWidth || !video.videoHeight || !video.clientWidth || !video.clientHeight) return
    const scale = Math.min(video.clientWidth / video.videoWidth, video.clientHeight / video.videoHeight)
    const width = (video.videoWidth * scale / video.clientWidth) * 100
    const height = (video.videoHeight * scale / video.clientHeight) * 100
    setVungVideo({ left: (100 - width) / 2, top: (100 - height) / 2, width, height })
  }, [])
  useEffect(() => {
    const video = videoRef.current
    if (!video) return
    const observer = new ResizeObserver(capNhatVungVideo)
    observer.observe(video)
    return () => observer.disconnect()
  }, [capNhatVungVideo])
  const canvasAnRef = useRef<HTMLCanvasElement | null>(null)
  const luongRef = useRef<MediaStream | null>(null)
  const wsRef = useRef<WebSocket | null>(null)
  const dangQuetRef = useRef(false)
  const daHoanTatRef = useRef(false)
  const choPhanHoiRef = useRef(false)
  const boDemRtRef = useRef<KetQuaRealtime[]>([])
  const bboxMuotRef = useRef<[number, number, number, number] | null>(null)
  const demTrongRef = useRef(0)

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
    setDangQuet(false)
    setDaHoanTat(false)
    datLaiBoDemRt()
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
    datLaiBoDemRt()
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
      const wsUrl = `${proto}//${window.location.host}/ws/realtime`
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

              setKqRt({
                do_chin: chinChot,
                do_tin_cay_chin: +xsChin.toFixed(4),
                chat_luong: clChot,
                do_tin_cay_cl: +xsCl.toFixed(4),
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
              bbox: bboxMuot,
              tong_ms: data.tong_ms,
              fps: data.fps,
            })
          }
        } catch {
          setLoiRt('Dữ liệu phản hồi không hợp lệ')
        }
        if (dangQuetRef.current && !daHoanTatRef.current) {
          requestAnimationFrame(guiKhungHinh)
        }
      }
      ws.onerror = () => {
        setLoiRt('Mất kết nối WebSocket tới máy chủ.')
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

  const rtChin = kqRt ? NHAN_DO_CHIN[kqRt.do_chin] || NHAN_DO_CHIN.UNCERTAIN : null
  const rtCl = kqRt ? NHAN_CHAT_LUONG[kqRt.chat_luong] || NHAN_CHAT_LUONG.UNCERTAIN : null

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 py-4 px-3 sm:py-6 sm:px-4">
      <div className="max-w-3xl mx-auto space-y-4">
        <header className="bg-white rounded-xl border border-slate-200 px-5 py-4 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2">
          <div>
            <h1 className="text-2xl sm:text-3xl font-bold text-red-600">
              TomatoVision
            </h1>
            <p className="text-sm text-slate-600">
              Quét nhận dạng độ chín và chất lượng trái cà chua qua Camera
            </p>
          </div>
        </header>

        {loiKetNoi && (
          <div className="bg-red-50 border border-red-200 text-red-800 rounded-xl px-4 py-3 text-sm">
            Không thể kết nối tới hệ thống phân tích hoặc mô hình chưa sẵn sàng.
          </div>
        )}

        <section className="bg-white rounded-xl border border-slate-200 p-4 sm:p-6 space-y-4">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
            <div>
              <h2 className="text-base sm:text-lg font-semibold text-slate-900">
                Quét trực tiếp bằng Camera
              </h2>
              <p className="text-xs sm:text-sm text-slate-600">
                Hướng camera vào một trái cà chua rõ nét để phân tích tự động trong 10 khung hình.
              </p>
            </div>
            <div className="flex items-center gap-2">
              {daHoanTat ? (
                <button
                  type="button"
                  onClick={() => {
                    dungQuet()
                    setKqRt(null)
                    setLoiRt(null)
                    batDauQuet()
                  }}
                  className="w-full sm:w-auto bg-red-600 hover:bg-red-700 text-white font-medium text-sm px-5 py-2.5 rounded-lg whitespace-nowrap"
                >
                  Quét trái mới
                </button>
              ) : !dangQuet ? (
                <button
                  type="button"
                  onClick={batDauQuet}
                  className="w-full sm:w-auto bg-red-600 hover:bg-red-700 text-white font-medium text-sm px-5 py-2.5 rounded-lg whitespace-nowrap"
                >
                  Bắt đầu quét
                </button>
              ) : (
                <button
                  type="button"
                  onClick={dungQuet}
                  className="w-full sm:w-auto bg-slate-800 hover:bg-slate-900 text-white font-medium text-sm px-5 py-2.5 rounded-lg whitespace-nowrap"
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

          <div className="relative w-full rounded-xl overflow-hidden bg-slate-900 border border-slate-200 aspect-video flex items-center justify-center">
            <video
              ref={videoRef}
              onLoadedMetadata={capNhatVungVideo}
              onResize={capNhatVungVideo}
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
                  left: `${vungVideo.left + kqRt.bbox[0] * vungVideo.width}%`,
                  top: `${vungVideo.top + kqRt.bbox[1] * vungVideo.height}%`,
                  width: `${kqRt.bbox[2] * vungVideo.width}%`,
                  height: `${kqRt.bbox[3] * vungVideo.height}%`,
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
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 text-sm">
                <div className={`border rounded-lg p-3 ${rtChin.mau}`}>
                  <p className="text-xs opacity-75">Độ chín</p>
                  <p className="font-bold mt-0.5">
                    {rtChin.ten} ({pt(kqRt.do_tin_cay_chin)})
                  </p>
                </div>
                <div className={`border rounded-lg p-3 ${rtCl.mau}`}>
                  <p className="text-xs opacity-75">Chất lượng</p>
                  <p className="font-bold mt-0.5">
                    {rtCl.ten} ({pt(kqRt.do_tin_cay_cl)})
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
      </div>
    </div>
  )
}

export default App

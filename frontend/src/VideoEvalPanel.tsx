import { useCallback, useEffect, useRef, useState } from 'react'

export interface BangChungQuaHu {
  frame_index: number
  timestamp_s: number
  p_rotten: number
  anh_khung_hinh: string
  anh_heatmap: string
}

export interface KetQuaTungQua {
  id: number
  do_chin: string
  do_tin_cay_chin: number
  chat_luong: string
  do_tin_cay_cl: number
  so_khung_thay: number
  so_khung_hu: number
  p_rotten_max: number
  anh_dai_dien: string | null
  bang_chung: BangChungQuaHu[]
}

export interface KetQuaVideo {
  tong_quan: {
    tong_so_qua: number
    so_qua_tuoi: number
    so_qua_hu: number
    phan_bo_do_chin: Record<string, number>
    thoi_luong_s: number
    so_khung_phan_tich: number
    tong_ms: number
  }
  danh_sach_qua: KetQuaTungQua[]
}

interface QuaRealtimeOverlay {
  trackId: number
  do_chin: string
  do_tin_cay_chin: number
  chat_luong: string
  do_tin_cay_cl: number
  p_rotten: number
  lab_a?: number
  bbox: [number, number, number, number]
}

interface OverlayTrackState {
  nextId: number
  tracks: {
    id: number
    bbox: [number, number, number, number]
    lab_a: number | null
    missed: number
    rottenHits: number
    daPhatHienHu: boolean
  }[]
}

const TRACK_IOU_THRESHOLD = 0.25
const TRACK_MAX_CENTER_DIST = 1.15
const TRACK_MAX_SCALE_RATIO = 2.8
const TRACK_MAX_LAB_A_DIFF = 22.0
const TRACK_MAX_MISSED = 3
const TRACK_INF_COST = 1e6

function tinhIouBox(
  a: [number, number, number, number],
  b: [number, number, number, number]
): number {
  const ix1 = Math.max(a[0], b[0])
  const iy1 = Math.max(a[1], b[1])
  const ix2 = Math.min(a[0] + a[2], b[0] + b[2])
  const iy2 = Math.min(a[1] + a[3], b[1] + b[3])
  const inter = Math.max(0, ix2 - ix1) * Math.max(0, iy2 - iy1)
  if (inter <= 0) return 0
  const union = a[2] * a[3] + b[2] * b[3] - inter
  return union > 0 ? inter / union : 0
}

// Minimum-cost linear sum assignment (Hungarian / Jonker-Volgenant style) matching scipy.optimize.linear_sum_assignment.
function hungarianAssign(cost: number[][]): [number, number][] {
  const nRows = cost.length
  const nCols = nRows > 0 ? cost[0].length : 0
  if (nRows === 0 || nCols === 0) return []

  const transposed = nRows > nCols
  const rows = transposed ? nCols : nRows
  const cols = transposed ? nRows : nCols
  const matrix: number[][] = Array.from({ length: rows + 1 }, (_, i) =>
    Array.from({ length: cols + 1 }, (_, j) => {
      if (i === 0 || j === 0) return 0
      return transposed ? cost[j - 1][i - 1] : cost[i - 1][j - 1]
    })
  )

  const u = new Array<number>(rows + 1).fill(0)
  const v = new Array<number>(cols + 1).fill(0)
  const p = new Array<number>(cols + 1).fill(0)
  const way = new Array<number>(cols + 1).fill(0)

  for (let i = 1; i <= rows; i++) {
    p[0] = i
    let j0 = 0
    const minv = new Array<number>(cols + 1).fill(Infinity)
    const used = new Array<boolean>(cols + 1).fill(false)
    do {
      used[j0] = true
      const i0 = p[j0]
      let delta = Infinity
      let j1 = 0
      for (let j = 1; j <= cols; j++) {
        if (!used[j]) {
          const cur = matrix[i0][j] - u[i0] - v[j]
          if (cur < minv[j]) {
            minv[j] = cur
            way[j] = j0
          }
          if (minv[j] < delta) {
            delta = minv[j]
            j1 = j
          }
        }
      }
      for (let j = 0; j <= cols; j++) {
        if (used[j]) {
          u[p[j]] += delta
          v[j] -= delta
        } else {
          minv[j] -= delta
        }
      }
      j0 = j1
    } while (p[j0] !== 0)

    do {
      const j1 = way[j0]
      p[j0] = p[j1]
      j0 = j1
    } while (j0 !== 0)
  }

  const pairs: [number, number][] = []
  for (let j = 1; j <= cols; j++) {
    if (p[j] > 0) {
      pairs.push(transposed ? [j - 1, p[j] - 1] : [p[j] - 1, j - 1])
    }
  }
  return pairs
}

function ganTrackIdOverlay(
  raw: Omit<QuaRealtimeOverlay, 'trackId'>[],
  state: OverlayTrackState
): QuaRealtimeOverlay[] {
  const detToTrack = new Map<number, OverlayTrackState['tracks'][number]>()
  const usedTrk = new Set<number>()

  if (raw.length > 0 && state.tracks.length > 0) {
    const cost: number[][] = Array.from({ length: raw.length }, () =>
      new Array<number>(state.tracks.length).fill(TRACK_INF_COST)
    )
    for (let i = 0; i < raw.length; i++) {
      const a = raw[i].bbox
      const detA = typeof raw[i].lab_a === 'number' ? raw[i].lab_a! : null
      const acx = a[0] + a[2] * 0.5
      const acy = a[1] + a[3] * 0.5
      const areaA = Math.max(1e-6, a[2] * a[3])
      for (let j = 0; j < state.tracks.length; j++) {
        const trk = state.tracks[j]
        if (detA !== null && trk.lab_a !== null && Math.abs(detA - trk.lab_a) > TRACK_MAX_LAB_A_DIFF) {
          continue
        }
        const b = trk.bbox
        const iou = tinhIouBox(a, b)
        const diag = 0.5 * (Math.hypot(a[2], a[3]) + Math.hypot(b[2], b[3]))
        const distNorm = Math.hypot(acx - (b[0] + b[2] * 0.5), acy - (b[1] + b[3] * 0.5)) / Math.max(diag, 1e-4)
        const areaB = Math.max(1e-6, b[2] * b[3])
        const scaleRatio = Math.max(areaA, areaB) / Math.min(areaA, areaB)
        const canMatch =
          iou >= TRACK_IOU_THRESHOLD || (distNorm <= TRACK_MAX_CENTER_DIST && scaleRatio <= TRACK_MAX_SCALE_RATIO)
        if (!canMatch) continue
        cost[i][j] = (1.0 - iou) * 0.65 + Math.min(distNorm, 2.0) * 0.35
      }
    }

    for (const [detIdx, trkIdx] of hungarianAssign(cost)) {
      if (cost[detIdx][trkIdx] >= TRACK_INF_COST * 0.5) continue
      const trk = state.tracks[trkIdx]
      const det = raw[detIdx]
      usedTrk.add(trkIdx)
      trk.bbox = det.bbox
      if (typeof det.lab_a === 'number') {
        trk.lab_a = det.lab_a
      }
      trk.missed = 0
      if (det.p_rotten >= 0.65) {
        trk.rottenHits += 1
      }
      if (det.p_rotten >= 0.85 || trk.rottenHits >= 2) {
        trk.daPhatHienHu = true
      }
      detToTrack.set(detIdx, trk)
    }
  }

  state.tracks = state.tracks
    .map((t, idx) => (usedTrk.has(idx) ? t : { ...t, missed: t.missed + 1 }))
    .filter((t) => t.missed <= TRACK_MAX_MISSED)

  return raw.map((item, idx) => {
    let trk = detToTrack.get(idx)
    if (!trk) {
      const isRot = item.p_rotten >= 0.65
      trk = {
        id: state.nextId++,
        bbox: item.bbox,
        lab_a: typeof item.lab_a === 'number' ? item.lab_a : null,
        missed: 0,
        rottenHits: isRot ? 1 : 0,
        daPhatHienHu: item.p_rotten >= 0.85,
      }
      state.tracks.push(trk)
    }
    // Match backend 0.35/0.65/0.85 rule: borderline scores show UNCERTAIN instead of Fresh.
    const chatLuong =
      trk.daPhatHienHu || item.p_rotten >= 0.65
        ? 'Rotten'
        : item.p_rotten <= 0.35
          ? 'Fresh'
          : 'UNCERTAIN'
    return { ...item, chat_luong: chatLuong, trackId: trk.id }
  })
}

interface VideoEvalPanelProps {
  nhanDoChin: Record<string, { ten: string; mau: string }>
  nhanChatLuong: Record<string, { ten: string; mau: string }>
  pt: (val: number) => string
}

function dinhDangGiay(tongGiay: number): string {
  const phut = Math.floor(tongGiay / 60)
  const giay = tongGiay % 60
  return phut > 0 ? `${phut}:${String(giay).padStart(2, '0')}` : `${giay}s`
}

function chonMimeType(): string {
  const uuTien = [
    'video/webm;codecs=vp8',
    'video/webm',
    'video/mp4',
  ]
  if (typeof MediaRecorder === 'undefined') return ''
  for (const mime of uuTien) {
    if (MediaRecorder.isTypeSupported(mime)) return mime
  }
  return ''
}

function taiAnhBase64(dataUrl: string, fileName: string) {
  const link = document.createElement('a')
  link.href = dataUrl
  link.download = fileName
  document.body.appendChild(link)
  link.click()
  link.remove()
}

export function VideoEvalPanel({
  nhanDoChin,
  nhanChatLuong,
  pt,
}: VideoEvalPanelProps) {
  const [dangQuay, setDangQuay] = useState(false)
  const [dangPhat, setDangPhat] = useState(false)
  const [giayQuay, setGiayQuay] = useState(0)
  const [dangPhanTich, setDangPhanTich] = useState(false)
  const [loi, setLoi] = useState<string | null>(null)
  const [previewUrl, setPreviewUrl] = useState<string | null>(null)
  const [ketQua, setKetQua] = useState<KetQuaVideo | null>(null)
  const [chiHienQuaHu, setChiHienQuaHu] = useState(false)
  const [quaTrenVideo, setQuaTrenVideo] = useState<QuaRealtimeOverlay[]>([])
  const [msKhung, setMsKhung] = useState<number | null>(null)
  const [vungVideo, setVungVideo] = useState({ left: 0, top: 0, width: 100, height: 100 })

  const liveVideoRef = useRef<HTMLVideoElement | null>(null)
  const previewVideoRef = useRef<HTMLVideoElement | null>(null)
  const canvasAnRef = useRef<HTMLCanvasElement | null>(null)
  const streamRef = useRef<MediaStream | null>(null)
  const recorderRef = useRef<MediaRecorder | null>(null)
  const chunksRef = useRef<Blob[]>([])
  const timerRef = useRef<number | null>(null)
  const fileInputRef = useRef<HTMLInputElement | null>(null)
  const overlayTrackerRef = useRef<OverlayTrackState>({ nextId: 1, tracks: [] })

  const capNhatVungVideo = useCallback((video: HTMLVideoElement | null) => {
    if (!video || !video.videoWidth || !video.videoHeight || !video.clientWidth || !video.clientHeight) return
    const scale = Math.min(video.clientWidth / video.videoWidth, video.clientHeight / video.videoHeight)
    const width = ((video.videoWidth * scale) / video.clientWidth) * 100
    const height = ((video.videoHeight * scale) / video.clientHeight) * 100
    setVungVideo({ left: (100 - width) / 2, top: (100 - height) / 2, width, height })
  }, [])

  useEffect(() => {
    const video = dangQuay ? liveVideoRef.current : previewVideoRef.current
    if (!video) return
    capNhatVungVideo(video)
    const observer = new ResizeObserver(() => capNhatVungVideo(video))
    observer.observe(video)
    return () => observer.disconnect()
  }, [capNhatVungVideo, dangQuay, previewUrl])

  // Realtime frame analysis loop while recording from camera OR playing a video.
  useEffect(() => {
    const kichHoat = dangQuay || dangPhat
    if (!kichHoat) return

    let biHuy = false
    let dangGui = false
    let henGio: number | null = null

    const quetMotKhung = () => {
      if (biHuy || dangGui) return
      const video = dangQuay ? liveVideoRef.current : previewVideoRef.current
      if (!video || video.videoWidth === 0 || video.videoHeight === 0 || (!dangQuay && video.paused)) {
        henGio = window.setTimeout(quetMotKhung, 200)
        return
      }
      capNhatVungVideo(video)
      if (!canvasAnRef.current) {
        canvasAnRef.current = document.createElement('canvas')
      }
      const canvas = canvasAnRef.current
      const tyLe = Math.min(1, 400 / video.videoWidth)
      canvas.width = Math.max(1, Math.round(video.videoWidth * tyLe))
      canvas.height = Math.max(1, Math.round(video.videoHeight * tyLe))
      const ctx = canvas.getContext('2d')
      if (!ctx) return
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height)

      dangGui = true
      const sentTime = dangQuay ? null : video.currentTime
      canvas.toBlob(
        async (blob) => {
          if (biHuy) {
            dangGui = false
            return
          }
          if (!blob) {
            dangGui = false
            henGio = window.setTimeout(quetMotKhung, 50)
            return
          }
          try {
            const fd = new FormData()
            fd.append('file', blob, 'frame.jpg')
            const res = await fetch('/api/v1/analyze-frame', {
              method: 'POST',
              body: fd,
            })
            if (!biHuy && res.ok) {
              const curVideo = dangQuay ? liveVideoRef.current : previewVideoRef.current
              const lechThoiGian =
                sentTime !== null && curVideo ? Math.abs(curVideo.currentTime - sentTime) : 0
              if (lechThoiGian <= 0.65) {
                const data = await res.json()
                const rawList = (data.danh_sach_qua || []) as Omit<QuaRealtimeOverlay, 'trackId'>[]
                setQuaTrenVideo(ganTrackIdOverlay(rawList, overlayTrackerRef.current))
                setMsKhung(typeof data.tong_ms === 'number' ? data.tong_ms : null)
              }
            }
          } catch {
            // Keep video playback/recording smooth even if one frame fails.
          } finally {
            dangGui = false
            if (!biHuy) {
              henGio = window.setTimeout(quetMotKhung, 50)
            }
          }
        },
        'image/jpeg',
        0.7
      )
    }

    quetMotKhung()
    return () => {
      biHuy = true
      if (henGio !== null) window.clearTimeout(henGio)
    }
  }, [dangQuay, dangPhat, capNhatVungVideo])

  const dongCamera = useCallback(() => {
    if (timerRef.current !== null) {
      window.clearInterval(timerRef.current)
      timerRef.current = null
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop())
      streamRef.current = null
    }
    if (liveVideoRef.current) {
      liveVideoRef.current.srcObject = null
    }
    setDangQuay(false)
  }, [])

  useEffect(() => {
    return () => {
      if (recorderRef.current && recorderRef.current.state !== 'inactive') {
        recorderRef.current.onstop = null
        recorderRef.current.stop()
      }
      dongCamera()
    }
  }, [dongCamera])

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl)
    }
  }, [previewUrl])

  const guiVideoPhanTich = useCallback(async (blob: Blob, tenFile: string) => {
    setLoi(null)
    setKetQua(null)
    setChiHienQuaHu(false)
    setDangPhanTich(true)
    setPreviewUrl(URL.createObjectURL(blob))

    try {
      const formData = new FormData()
      formData.append('file', blob, tenFile)
      const res = await fetch('/api/v1/analyze-video', {
        method: 'POST',
        body: formData,
      })
      const data = await res.json().catch(() => ({}))
      if (!res.ok) {
        setLoi(data.detail || 'Không thể phân tích video.')
        return
      }
      setKetQua(data as KetQuaVideo)
    } catch {
      setLoi('Lỗi kết nối tới máy chủ khi phân tích video.')
    } finally {
      setDangPhanTich(false)
    }
  }, [])

  const dungQuay = useCallback(() => {
    if (recorderRef.current && recorderRef.current.state === 'recording') {
      recorderRef.current.stop()
    } else {
      dongCamera()
    }
  }, [dongCamera])

  async function batDauQuay() {
    setLoi(null)
    setKetQua(null)
    setChiHienQuaHu(false)
    setQuaTrenVideo([])
    overlayTrackerRef.current = { nextId: 1, tracks: [] }
    setMsKhung(null)
    setDangPhat(false)
    setGiayQuay(0)
    if (typeof MediaRecorder === 'undefined') {
      setLoi('Trình duyệt không hỗ trợ quay video trực tiếp. Vui lòng tải file video lên.')
      return
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: 'environment' },
        audio: false,
      })
      streamRef.current = stream
      if (liveVideoRef.current) {
        liveVideoRef.current.srcObject = stream
        await liveVideoRef.current.play()
        capNhatVungVideo(liveVideoRef.current)
      }

      const mimeType = chonMimeType()
      const recorder = mimeType
        ? new MediaRecorder(stream, { mimeType })
        : new MediaRecorder(stream)
      chunksRef.current = []
      recorderRef.current = recorder

      recorder.ondataavailable = (ev) => {
        if (ev.data && ev.data.size > 0) chunksRef.current.push(ev.data)
      }
      recorder.onstop = () => {
        const outType = recorder.mimeType || mimeType || 'video/webm'
        const ext = outType.includes('mp4') ? 'mp4' : 'webm'
        const videoBlob = new Blob(chunksRef.current, { type: outType })
        dongCamera()
        setQuaTrenVideo([])
        if (videoBlob.size > 0) {
          void guiVideoPhanTich(videoBlob, `recorded.${ext}`)
        } else {
          setLoi('Không thu được dữ liệu video.')
        }
      }

      recorder.start(250)
      setDangQuay(true)
      const tStart = Date.now()
      timerRef.current = window.setInterval(() => {
        const sec = Math.floor((Date.now() - tStart) / 1000)
        setGiayQuay(sec)
      }, 250)
    } catch {
      setLoi('Không thể mở camera để quay video. Vui lòng cấp quyền camera.')
      dongCamera()
    }
  }

  function chonFileVideo(ev: React.ChangeEvent<HTMLInputElement>) {
    const file = ev.target.files?.[0]
    ev.target.value = ''
    if (!file) return
    dongCamera()
    setQuaTrenVideo([])
    overlayTrackerRef.current = { nextId: 1, tracks: [] }
    setDangPhat(false)
    void guiVideoPhanTich(file, file.name)
  }

  const danhSachHienThi = ketQua
    ? chiHienQuaHu
      ? ketQua.danh_sach_qua.filter((q) => q.chat_luong === 'Rotten')
      : ketQua.danh_sach_qua
    : []

  return (
    <section className="bg-white rounded-xl border border-slate-200 p-4 sm:p-6 space-y-5">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
        <div>
          <h2 className="text-base sm:text-lg font-semibold text-slate-900">
            Đánh giá cà chua qua Video
          </h2>
          <p className="text-xs sm:text-sm text-slate-600">
            Nhận dạng trực tiếp ngay trên video khi quay hoặc phát, sau đó tổng hợp độ chín, phân loại Tươi/Hư và xuất bằng chứng nếu quả hư.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          {!dangQuay ? (
            <button
              type="button"
              disabled={dangPhanTich}
              onClick={batDauQuay}
              className="bg-red-600 hover:bg-red-700 disabled:opacity-50 text-white font-medium text-sm px-4 py-2.5 rounded-lg whitespace-nowrap"
            >
              Quay video bằng Camera
            </button>
          ) : (
            <button
              type="button"
              onClick={dungQuay}
              className="bg-slate-900 hover:bg-slate-800 text-white font-medium text-sm px-4 py-2.5 rounded-lg whitespace-nowrap"
            >
              Dừng &amp; Đánh giá ({dinhDangGiay(giayQuay)})
            </button>
          )}
          <input
            ref={fileInputRef}
            type="file"
            accept="video/mp4,video/webm,video/quicktime,.mp4,.webm,.mov,.avi,.mkv"
            onChange={chonFileVideo}
            className="hidden"
          />
          <button
            type="button"
            disabled={dangQuay || dangPhanTich}
            onClick={() => fileInputRef.current?.click()}
            className="bg-slate-100 hover:bg-slate-200 disabled:opacity-50 text-slate-800 border border-slate-300 font-medium text-sm px-4 py-2.5 rounded-lg whitespace-nowrap"
          >
            Tải video có sẵn
          </button>
        </div>
      </div>

      {loi && (
        <p className="text-sm text-red-700 bg-red-50 border border-red-200 rounded-lg px-3 py-2">
          {loi}
        </p>
      )}

      <div className="relative w-full rounded-xl overflow-hidden bg-slate-900 border border-slate-200 aspect-video flex items-center justify-center">
        <video
          ref={liveVideoRef}
          onLoadedMetadata={() => capNhatVungVideo(liveVideoRef.current)}
          onResize={() => capNhatVungVideo(liveVideoRef.current)}
          playsInline
          muted
          className={`w-full h-full object-contain ${dangQuay ? 'block' : 'hidden'}`}
        />
        {!dangQuay && previewUrl && (
          <video
            ref={previewVideoRef}
            src={previewUrl}
            onLoadedMetadata={() => capNhatVungVideo(previewVideoRef.current)}
            onResize={() => capNhatVungVideo(previewVideoRef.current)}
            onPlay={() => {
              capNhatVungVideo(previewVideoRef.current)
              setDangPhat(true)
            }}
            onPlaying={() => {
              capNhatVungVideo(previewVideoRef.current)
              setDangPhat(true)
            }}
            onPause={() => setDangPhat(false)}
            onSeeking={() => {
              setQuaTrenVideo([])
              overlayTrackerRef.current = { nextId: 1, tracks: [] }
            }}
            onEnded={() => {
              setDangPhat(false)
              setQuaTrenVideo([])
            }}
            autoPlay
            muted
            controls
            playsInline
            className="w-full h-full object-contain"
          />
        )}
        {!dangQuay && !previewUrl && (
          <p className="text-sm text-slate-300 px-4 text-center">
            Nhấn &ldquo;Quay video bằng Camera&rdquo; hoặc &ldquo;Tải video có sẵn&rdquo;
          </p>
        )}
        {dangQuay && (
          <div className="absolute top-3 left-3 inline-flex items-center gap-2 bg-red-600/90 text-white text-xs font-semibold px-3 py-1 rounded-full">
            <span className="w-2 h-2 rounded-full bg-white animate-pulse" />
            Đang quay {dinhDangGiay(giayQuay)}
          </div>
        )}
        {(dangQuay || dangPhat) && msKhung !== null && (
          <div className="absolute top-3 right-3 bg-slate-900/80 text-white text-xs px-2.5 py-1 rounded-full pointer-events-none">
            Realtime: {quaTrenVideo.length} quả · {msKhung} ms
          </div>
        )}
        {(dangQuay || dangPhat) &&
          quaTrenVideo.map((q) => {
            const qChin = nhanDoChin[q.do_chin] || nhanDoChin.UNCERTAIN
            const qCl = nhanChatLuong[q.chat_luong] || nhanChatLuong.UNCERTAIN
            const borderColor =
              q.chat_luong === 'Rotten'
                ? 'border-rose-500'
                : q.chat_luong === 'UNCERTAIN'
                  ? 'border-amber-400'
                  : 'border-emerald-400'
            return (
              <div
                key={q.trackId}
                className={`absolute border-2 pointer-events-none rounded-md ${borderColor}`}
                style={{
                  left: `${vungVideo.left + q.bbox[0] * vungVideo.width}%`,
                  top: `${vungVideo.top + q.bbox[1] * vungVideo.height}%`,
                  width: `${q.bbox[2] * vungVideo.width}%`,
                  height: `${q.bbox[3] * vungVideo.height}%`,
                }}
              >
                <div className="absolute -top-6 left-0 bg-slate-900/85 text-white text-[11px] px-2 py-0.5 rounded whitespace-nowrap">
                  #{q.trackId} · {qChin.ten} · {qCl.ten}
                </div>
              </div>
            )
          })}
      </div>

      {(dangQuay || dangPhat) && (
        <div className="bg-slate-50 border border-slate-200 rounded-lg p-3 space-y-2">
          <div className="flex flex-wrap items-center justify-between gap-2 text-xs sm:text-sm">
            <span className="font-medium text-slate-800">
              Kết quả trực tiếp trên khung hình hiện tại: <strong>{quaTrenVideo.length}</strong> quả
            </span>
            <div className="flex items-center gap-2 text-xs">
              <span className="px-2 py-0.5 rounded bg-emerald-50 text-emerald-800 border border-emerald-200">
                Tươi: {quaTrenVideo.filter((q) => q.chat_luong === 'Fresh').length}
              </span>
              <span className="px-2 py-0.5 rounded bg-rose-50 text-rose-800 border border-rose-200">
                Hư hỏng: {quaTrenVideo.filter((q) => q.chat_luong === 'Rotten').length}
              </span>
              {quaTrenVideo.filter((q) => q.chat_luong === 'UNCERTAIN').length > 0 && (
                <span className="px-2 py-0.5 rounded bg-amber-50 text-amber-800 border border-amber-200">
                  Chưa rõ: {quaTrenVideo.filter((q) => q.chat_luong === 'UNCERTAIN').length}
                </span>
              )}
            </div>
          </div>
          {quaTrenVideo.length > 0 && (
            <div className="flex flex-wrap gap-2">
              {quaTrenVideo.map((q) => {
                const qChin = nhanDoChin[q.do_chin] || nhanDoChin.UNCERTAIN
                const qCl = nhanChatLuong[q.chat_luong] || nhanChatLuong.UNCERTAIN
                return (
                  <div
                    key={q.trackId}
                    className="inline-flex items-center gap-1.5 bg-white border border-slate-200 rounded-md px-2.5 py-1 text-xs"
                  >
                    <span className="font-semibold text-slate-800">#{q.trackId}</span>
                    <span className={`px-1.5 py-0.5 rounded border ${qChin.mau}`}>
                      {qChin.ten}
                    </span>
                    <span className={`px-1.5 py-0.5 rounded border ${qCl.mau}`}>
                      {qCl.ten}
                    </span>
                  </div>
                )
              })}
            </div>
          )}
        </div>
      )}

      {dangPhanTich && (
        <div className="bg-amber-50 border border-amber-200 text-amber-900 rounded-lg px-4 py-3 text-sm flex items-center gap-3">
          <span className="inline-block w-4 h-4 border-2 border-amber-600 border-t-transparent rounded-full animate-spin" />
          Đang tách khung hình, theo dõi các quả cà chua và kiểm tra vết hư...
        </div>
      )}

      {ketQua && (
        <div className="space-y-4">
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-sm">
            <div className="bg-slate-50 border border-slate-200 rounded-lg p-3">
              <p className="text-xs text-slate-500">Tổng số quả</p>
              <p className="text-xl font-bold text-slate-900 mt-0.5">
                {ketQua.tong_quan.tong_so_qua}
              </p>
            </div>
            <div className="bg-emerald-50 border border-emerald-200 rounded-lg p-3 text-emerald-900">
              <p className="text-xs opacity-75">Quả tươi</p>
              <p className="text-xl font-bold mt-0.5">{ketQua.tong_quan.so_qua_tuoi}</p>
            </div>
            <div className="bg-rose-50 border border-rose-200 rounded-lg p-3 text-rose-900">
              <p className="text-xs opacity-75">Quả hư hỏng</p>
              <p className="text-xl font-bold mt-0.5">{ketQua.tong_quan.so_qua_hu}</p>
            </div>
            <div className="bg-slate-50 border border-slate-200 rounded-lg p-3">
              <p className="text-xs text-slate-500">Video &amp; Xử lý</p>
              <p className="font-semibold text-slate-900 mt-0.5">
                {ketQua.tong_quan.thoi_luong_s}s · {ketQua.tong_quan.so_khung_phan_tich} khung
              </p>
              <p className="text-xs text-slate-500">{ketQua.tong_quan.tong_ms} ms</p>
            </div>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-2 bg-slate-50 border border-slate-200 rounded-lg px-3 py-2.5 text-xs sm:text-sm">
            <div className="flex flex-wrap items-center gap-2">
              <span className="font-medium text-slate-700">Độ chín:</span>
              <span className="px-2 py-0.5 rounded bg-red-50 text-red-800 border border-red-200">
                Chín: {ketQua.tong_quan.phan_bo_do_chin.RIPE ?? 0}
              </span>
              <span className="px-2 py-0.5 rounded bg-amber-50 text-amber-800 border border-amber-200">
                Đang chín: {ketQua.tong_quan.phan_bo_do_chin.SEMI_RIPE ?? 0}
              </span>
              <span className="px-2 py-0.5 rounded bg-emerald-50 text-emerald-800 border border-emerald-200">
                Chưa chín: {ketQua.tong_quan.phan_bo_do_chin.UNRIPE ?? 0}
              </span>
              {(ketQua.tong_quan.phan_bo_do_chin.UNCERTAIN ?? 0) > 0 && (
                <span className="px-2 py-0.5 rounded bg-slate-100 text-slate-700 border border-slate-300">
                  Chưa xác định: {ketQua.tong_quan.phan_bo_do_chin.UNCERTAIN}
                </span>
              )}
            </div>
            {ketQua.tong_quan.so_qua_hu > 0 && (
              <label className="inline-flex items-center gap-1.5 text-xs text-slate-700 cursor-pointer">
                <input
                  type="checkbox"
                  checked={chiHienQuaHu}
                  onChange={(e) => setChiHienQuaHu(e.target.checked)}
                />
                Chỉ hiện quả hư
              </label>
            )}
          </div>

          {danhSachHienThi.length === 0 ? (
            <div className="text-sm text-slate-600 bg-slate-50 border border-slate-200 rounded-lg p-4 text-center">
              Không phát hiện quả cà chua nào rõ nét trong video.
            </div>
          ) : (
            <div className="space-y-4">
              {danhSachHienThi.map((qua) => {
                const infoChin = nhanDoChin[qua.do_chin] || nhanDoChin.UNCERTAIN
                const infoCl = nhanChatLuong[qua.chat_luong] || nhanChatLuong.UNCERTAIN
                return (
                  <div
                    key={qua.id}
                    className={`rounded-xl border p-4 space-y-3 ${
                      qua.chat_luong === 'Rotten'
                        ? 'border-rose-300 bg-rose-50/30'
                        : 'border-slate-200 bg-white'
                    }`}
                  >
                    <div className="flex flex-wrap items-center gap-3">
                      {qua.anh_dai_dien && (
                        <img
                          src={qua.anh_dai_dien}
                          alt={`Quả #${qua.id}`}
                          className="w-16 h-16 rounded-lg object-cover bg-slate-900 border border-slate-200"
                        />
                      )}
                      <div className="flex-1 min-w-[180px] space-y-1">
                        <div className="flex flex-wrap items-center gap-2">
                          <span className="font-semibold text-slate-900">
                            Quả #{qua.id}
                          </span>
                          <span className={`text-xs font-medium px-2 py-0.5 rounded border ${infoCl.mau}`}>
                            {infoCl.ten} ({pt(qua.do_tin_cay_cl)})
                          </span>
                          <span className={`text-xs font-medium px-2 py-0.5 rounded border ${infoChin.mau}`}>
                            {infoChin.ten} ({pt(qua.do_tin_cay_chin)})
                          </span>
                        </div>
                        <p className="text-xs text-slate-600">
                          Quan sát trong {qua.so_khung_thay} khung hình · Phát hiện hư ở {qua.so_khung_hu} khung · Xác suất hư cao nhất: {pt(qua.p_rotten_max)}
                        </p>
                      </div>
                    </div>

                    {qua.chat_luong === 'Rotten' && qua.bang_chung.length > 0 && (
                      <div className="space-y-2 pt-2 border-t border-rose-200">
                        <p className="text-xs font-semibold text-rose-800">
                          Bằng chứng quả hư ({qua.bang_chung.length} mốc thời gian)
                        </p>
                        <p className="text-[11px] text-slate-600">
                          Lưu ý: Bản đồ nhiệt Grad-CAM++ đa tỉ lệ được nhân trọng số theo xác suất hư (giới hạn từ 0,15 đến 1,0); viền vàng đánh dấu vùng bất thường cục bộ theo không gian màu CIELAB khi xác suất hư từ 50% trở lên. Đây là bằng chứng hỗ trợ giải thích mô hình, không phải biên vùng hư tuyệt đối.
                        </p>
                        <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                          {qua.bang_chung.map((bc, idx) => (
                            <div
                              key={`${qua.id}-${bc.frame_index}-${idx}`}
                              className="bg-white border border-rose-200 rounded-lg p-3 space-y-2"
                            >
                              <div className="flex items-center justify-between text-xs text-slate-700">
                                <span className="font-medium">
                                  Mốc {bc.timestamp_s.toFixed(1)}s (khung #{bc.frame_index})
                                </span>
                                <span className="font-semibold text-rose-700">
                                  Hư: {pt(bc.p_rotten)}
                                </span>
                              </div>
                              <div className="grid grid-cols-2 gap-2">
                                <div className="space-y-1">
                                  <img
                                    src={bc.anh_khung_hinh}
                                    alt={`Khung hình bằng chứng quả #${qua.id}`}
                                    className="w-full aspect-video object-contain bg-slate-900 rounded border border-slate-200"
                                  />
                                  <button
                                    type="button"
                                    onClick={() =>
                                      taiAnhBase64(
                                        bc.anh_khung_hinh,
                                        `qua-${qua.id}-khung-${bc.timestamp_s}s.jpg`
                                      )
                                    }
                                    className="w-full text-[11px] text-slate-700 hover:bg-slate-100 border border-slate-300 rounded py-1"
                                  >
                                    Tải khung hình
                                  </button>
                                </div>
                                <div className="space-y-1">
                                  <img
                                    src={bc.anh_heatmap}
                                    alt={`Bản đồ Grad-CAM++ và viền bất thường CIELAB quả #${qua.id}`}
                                    className="w-full aspect-video object-contain bg-slate-900 rounded border border-slate-200"
                                  />
                                  <button
                                    type="button"
                                    onClick={() =>
                                      taiAnhBase64(
                                        bc.anh_heatmap,
                                        `qua-${qua.id}-gradcam-${bc.timestamp_s}s.jpg`
                                      )
                                    }
                                    className="w-full text-[11px] text-rose-700 hover:bg-rose-50 border border-rose-300 rounded py-1"
                                  >
                                    Tải Grad-CAM++
                                  </button>
                                </div>
                              </div>
                            </div>
                          ))}
                        </div>
                      </div>
                    )}
                  </div>
                )
              })}
            </div>
          )}
        </div>
      )}
    </section>
  )
}

import {
  useEffect,
  useRef,
  useState,
  type ChangeEvent,
  type FormEvent,
} from 'react'

interface AnhDauVaoProps {
  tepAnh: File | null
  anhXemTruoc: string | null
  coKetQua: boolean
  dangXuLy: boolean
  loi: string | null
  pxPerCmInput: string
  onChonTep: (tep: File | null) => void
  onThayDoiPxPerCm: (val: string) => void
  onPhanTich: (e: FormEvent) => void
}

export function AnhDauVao({
  tepAnh,
  anhXemTruoc,
  coKetQua,
  dangXuLy,
  loi,
  pxPerCmInput,
  onChonTep,
  onThayDoiPxPerCm,
  onPhanTich,
}: AnhDauVaoProps) {
  const [moLiveCam, setMoLiveCam] = useState(false)
  const [loiCamera, setLoiCamera] = useState<string | null>(null)
  const videoRef = useRef<HTMLVideoElement | null>(null)
  const streamRef = useRef<MediaStream | null>(null)

  function dungStream() {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop())
      streamRef.current = null
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null
    }
  }

  useEffect(() => {
    return () => {
      dungStream()
    }
  }, [])

  function xuLyChonTep(e: ChangeEvent<HTMLInputElement>) {
    const tep = e.target.files?.[0] || null
    setLoiCamera(null)
    onChonTep(tep)
    e.target.value = ''
  }

  async function batLiveCamera() {
    setLoiCamera(null)
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setLoiCamera(
        'Trình duyệt không hỗ trợ mở camera trực tiếp qua HTTP. Trên điện thoại, hãy dùng nút "Chụp bằng Camera" bên cạnh.'
      )
      return
    }

    try {
      dungStream()
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: { ideal: 'environment' } },
        audio: false,
      })
      streamRef.current = stream
      setMoLiveCam(true)
      requestAnimationFrame(() => {
        if (videoRef.current) {
          videoRef.current.srcObject = stream
        }
      })
    } catch {
      dungStream()
      setMoLiveCam(false)
      setLoiCamera(
        'Không thể truy cập camera trực tiếp (chưa cấp quyền hoặc thiếu HTTPS). Trên điện thoại, hãy dùng nút "Chụp bằng Camera".'
      )
    }
  }

  function dongLiveCamera() {
    dungStream()
    setMoLiveCam(false)
  }

  function chupTuLiveCamera() {
    const video = videoRef.current
    if (!video || video.videoWidth === 0 || video.videoHeight === 0) {
      setLoiCamera('Camera chưa sẵn sàng, vui lòng thử lại.')
      return
    }

    const canvas = document.createElement('canvas')
    canvas.width = video.videoWidth
    canvas.height = video.videoHeight
    const ctx = canvas.getContext('2d')
    if (!ctx) {
      setLoiCamera('Không thể chụp ảnh từ khung hình camera.')
      return
    }
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height)
    canvas.toBlob(
      (blob) => {
        if (!blob) {
          setLoiCamera('Không thể tạo tệp ảnh từ camera.')
          return
        }
        const file = new File([blob], `camera_${Date.now()}.jpg`, {
          type: 'image/jpeg',
        })
        onChonTep(file)
        dongLiveCamera()
      },
      'image/jpeg',
      0.92
    )
  }

  return (
    <section className="bg-white rounded-xl border border-slate-200 p-6 space-y-4">
      <div>
        <h2 className="text-lg font-semibold text-slate-900">
          Tải ảnh hoặc chụp cà chua
        </h2>
        <p className="text-sm text-slate-600 mt-0.5">
          Chọn ảnh có sẵn hoặc chụp trực tiếp một trái cà chua rõ nét trên nền đơn giản
        </p>
      </div>

      <form onSubmit={onPhanTich} className="space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center gap-3 flex-wrap">
          <label className="inline-flex items-center justify-center bg-red-50 hover:bg-red-100 text-red-700 font-medium text-sm px-4 py-2.5 rounded-lg border border-red-200 cursor-pointer whitespace-nowrap">
            {tepAnh ? 'Chọn lại ảnh' : 'Chọn ảnh'}
            <input
              type="file"
              accept=".jpg,.jpeg,.png,.webp,image/jpeg,image/png,image/webp"
              onChange={xuLyChonTep}
              className="sr-only"
            />
          </label>

          <label className="inline-flex items-center justify-center bg-emerald-50 hover:bg-emerald-100 text-emerald-700 font-medium text-sm px-4 py-2.5 rounded-lg border border-emerald-200 cursor-pointer whitespace-nowrap">
            Chụp bằng Camera
            <input
              type="file"
              accept="image/*"
              capture="environment"
              onChange={xuLyChonTep}
              className="sr-only"
            />
          </label>

          <button
            type="button"
            onClick={moLiveCam ? dongLiveCamera : batLiveCamera}
            className="inline-flex items-center justify-center bg-slate-100 hover:bg-slate-200 text-slate-700 font-medium text-sm px-4 py-2.5 rounded-lg border border-slate-300 whitespace-nowrap"
          >
            {moLiveCam ? 'Đóng Webcam' : 'Mở Webcam'}
          </button>

          <span className="text-sm text-slate-600 truncate flex-1 min-w-36">
            {tepAnh ? tepAnh.name : 'Chưa chọn ảnh nào'}
          </span>

          <button
            type="submit"
            disabled={!tepAnh || dangXuLy}
            className="bg-red-600 hover:bg-red-700 disabled:bg-slate-300 disabled:cursor-not-allowed text-white font-medium text-sm px-6 py-2.5 rounded-lg whitespace-nowrap"
          >
            {dangXuLy ? 'Đang phân tích...' : 'Phân tích ảnh'}
          </button>
        </div>

        {moLiveCam && (
          <div className="bg-slate-900 rounded-xl p-4 space-y-3">
            <video
              ref={videoRef}
              autoPlay
              playsInline
              muted
              className="w-full max-h-80 mx-auto rounded-lg object-contain bg-black"
            />
            <div className="flex justify-center gap-3">
              <button
                type="button"
                onClick={chupTuLiveCamera}
                className="bg-emerald-600 hover:bg-emerald-700 text-white font-medium text-sm px-5 py-2 rounded-lg"
              >
                Chụp ảnh này
              </button>
              <button
                type="button"
                onClick={dongLiveCamera}
                className="bg-slate-700 hover:bg-slate-600 text-white font-medium text-sm px-4 py-2 rounded-lg"
              >
                Hủy
              </button>
            </div>
          </div>
        )}

        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 pt-1">
          <p className="text-xs text-slate-500">
            Định dạng hỗ trợ: JPG, PNG, WEBP. Trên điện thoại ưu tiên nút &ldquo;Chụp bằng Camera&rdquo;.
          </p>

          <label className="flex items-center gap-2 text-xs text-slate-600">
            <span>Hiệu chuẩn px/cm (tùy chọn):</span>
            <input
              type="number"
              min="0.1"
              step="0.1"
              placeholder="Ví dụ: 35"
              value={pxPerCmInput}
              onChange={(e) => onThayDoiPxPerCm(e.target.value)}
              className="w-28 px-2.5 py-1.5 rounded-md border border-slate-300 text-slate-900 text-xs focus:outline-none focus:ring-2 focus:ring-red-200"
            />
          </label>
        </div>

        {anhXemTruoc && !coKetQua && (
          <div className="pt-2">
            <img
              src={anhXemTruoc}
              alt="Ảnh đã chọn"
              className="w-44 h-44 object-contain bg-slate-100 rounded-lg border border-slate-200"
            />
          </div>
        )}

        {loiCamera && (
          <p className="text-sm text-amber-800 bg-amber-50 border border-amber-200 rounded-lg px-3 py-2">
            {loiCamera}
          </p>
        )}

        {loi && (
          <p className="text-sm text-red-700 bg-red-50 border border-red-200 rounded-lg px-3 py-2">
            {loi}
          </p>
        )}
      </form>
    </section>
  )
}

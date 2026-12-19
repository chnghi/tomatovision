import { useEffect, useMemo, useRef, useState } from 'react'

interface KetQuaDayDu {
  nguon_hieu_chuan?: string | null
  px_cm?: number | null
  anh_gradcam_b64?: string | null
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
  anh_trung_gian: {
    anh_goc: string
    mask: string
    tach_nen: string
    overlay_khuyet_tat: string
  }
}

interface KetQua3D {
  so_goc: number
  the_tich_px3: number
  the_tich_cm3: number | null
  khoi_luong_g: number | null
  px_cm: number | null
  nguon_hieu_chuan: string | null
  anh_3d_b64: string
  mesh_3d?: {
    verts: number[][]
    faces: number[][]
    colors?: number[][]
  }
  tong_ms: number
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

function tenNguonHieuChuan(nguon?: string | null): string | null {
  if (nguon === 'aruco') return 'Tự động (ArUco)'
  if (nguon === 'thu_cong') return 'Thủ công'
  return null
}

function TrinhXem3D({
  mesh,
}: {
  mesh: { verts: number[][]; faces: number[][]; colors?: number[][] }
}) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null)
  const [goc, setGoc] = useState({ yaw: 0.6, pitch: 0.35 })
  const [zoom, setZoom] = useState(1.0)
  const [khungLuoi, setKhungLuoi] = useState(false)
  const keoRef = useRef<{ x: number; y: number } | null>(null)

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas || mesh.verts.length === 0 || mesh.faces.length === 0) return
    const ctx = canvas.getContext('2d')
    if (!ctx) return

    const w = canvas.width
    const h = canvas.height
    ctx.clearRect(0, 0, w, h)
    ctx.fillStyle = '#f8fafc'
    ctx.fillRect(0, 0, w, h)

    const cy = Math.cos(goc.yaw)
    const sy = Math.sin(goc.yaw)
    const cp = Math.cos(goc.pitch)
    const sp = Math.sin(goc.pitch)
    const scale = Math.min(w, h) * 0.35 * zoom

    const chieu = (x: number, y: number, z: number): [number, number, number] => {
      const x1 = x * cy + z * sy
      const z1 = -x * sy + z * cy
      const y2 = y * cp - z1 * sp
      const z2 = y * sp + z1 * cp
      const persp = 3.2 / (3.2 - z2 * 0.65)
      return [w / 2 + x1 * scale * persp, h / 2 - y2 * scale * persp, z2]
    }

    // Mặt phẳng lưới 3D ở đáy (y = -1.05) và bóng đổ mờ dưới trái
    const ySan = -1.05
    ctx.strokeStyle = '#cbd5e1'
    ctx.lineWidth = 1
    for (let t = -1.2; t <= 1.21; t += 0.4) {
      const a = chieu(t, ySan, -1.2)
      const b = chieu(t, ySan, 1.2)
      ctx.beginPath()
      ctx.moveTo(a[0], a[1])
      ctx.lineTo(b[0], b[1])
      ctx.stroke()

      const c = chieu(-1.2, ySan, t)
      const d = chieu(1.2, ySan, t)
      ctx.beginPath()
      ctx.moveTo(c[0], c[1])
      ctx.lineTo(d[0], d[1])
      ctx.stroke()
    }

    const tamBong = chieu(0, ySan, 0)
    const bienX = chieu(0.75, ySan, 0)
    const bienZ = chieu(0, ySan, 0.75)
    const rx = Math.max(12, Math.hypot(bienX[0] - tamBong[0], bienX[1] - tamBong[1]))
    const ry = Math.max(6, Math.abs(bienZ[1] - tamBong[1]) + 6)
    ctx.save()
    ctx.fillStyle = 'rgba(15, 23, 42, 0.14)'
    ctx.beginPath()
    ctx.ellipse(tamBong[0], tamBong[1], rx, ry, 0, 0, Math.PI * 2)
    ctx.fill()
    ctx.restore()

    const p2d = mesh.verts.map(([x, y, z]) => chieu(x, y, z))

    // Vector ánh sáng & vector nửa góc cho Phong shading
    const lx = 0.4
    const ly = 0.65
    const lz = 0.64
    const hx = lx
    const hy = ly
    const hz = lz + 1.0
    const hLen = Math.hypot(hx, hy, hz) || 1
    const hnx = hx / hLen
    const hny = hy / hLen
    const hnz = hz / hLen

    const mat: { idx: number[]; z: number; diff: number; spec: number }[] = []
    for (let i = 0; i < mesh.faces.length; i++) {
      const f = mesh.faces[i]
      const a = p2d[f[0]]
      const b = p2d[f[1]]
      const c = p2d[f[2]]
      const ux = b[0] - a[0]
      const uy = b[1] - a[1]
      const uz = b[2] - a[2]
      const vx = c[0] - a[0]
      const vy = c[1] - a[1]
      const vz = c[2] - a[2]
      const nx = uy * vz - uz * vy
      const ny = uz * vx - ux * vz
      const nz = ux * vy - uy * vx
      if (nz <= 0) continue
      const len = Math.hypot(nx, ny, nz) || 1
      const nnx = nx / len
      const nny = -ny / len
      const nnz = nz / len
      const diff = Math.max(0.0, nnx * lx + nny * ly + nnz * lz)
      const nh = Math.max(0.0, nnx * hnx + nny * hny + nnz * hnz)
      const spec = Math.pow(nh, 24)
      mat.push({ idx: f, z: (a[2] + b[2] + c[2]) / 3, diff, spec })
    }

    const coMauDinh = Boolean(
      mesh.colors && mesh.colors.length === mesh.verts.length
    )
    mat.sort((m1, m2) => m1.z - m2.z)
    for (const m of mat) {
      const [i0, i1, i2] = m.idx
      const p0 = p2d[i0]
      const p1 = p2d[i1]
      const p2 = p2d[i2]
      let rBase = 218
      let gBase = 42
      let bBase = 30
      if (coMauDinh && mesh.colors) {
        const c0 = mesh.colors[i0]
        const c1 = mesh.colors[i1]
        const c2 = mesh.colors[i2]
        rBase = (c0[0] + c1[0] + c2[0]) / 3
        gBase = (c0[1] + c1[1] + c2[1]) / 3
        bBase = (c0[2] + c1[2] + c2[2]) / 3
      }
      const cuongDo = 0.25 + 0.72 * m.diff
      const bong = 95 * m.spec
      const r = Math.min(255, Math.round(rBase * cuongDo + bong))
      const g = Math.min(255, Math.round(gBase * cuongDo + bong))
      const b = Math.min(255, Math.round(bBase * cuongDo + bong))
      ctx.fillStyle = `rgb(${r},${g},${b})`
      ctx.strokeStyle = khungLuoi ? 'rgba(15, 23, 42, 0.35)' : `rgb(${r},${g},${b})`
      ctx.lineWidth = khungLuoi ? 0.6 : 1
      ctx.beginPath()
      ctx.moveTo(p0[0], p0[1])
      ctx.lineTo(p1[0], p1[1])
      ctx.lineTo(p2[0], p2[1])
      ctx.closePath()
      ctx.fill()
      ctx.stroke()
    }
  }, [mesh, goc, zoom, khungLuoi])

  return (
    <div className="space-y-2">
      <div className="relative rounded-xl border border-slate-200 overflow-hidden bg-slate-50">
        <canvas
          ref={canvasRef}
          width={380}
          height={320}
          onPointerDown={(e) => {
            e.currentTarget.setPointerCapture(e.pointerId)
            keoRef.current = { x: e.clientX, y: e.clientY }
          }}
          onPointerMove={(e) => {
            if (!keoRef.current) return
            const dx = e.clientX - keoRef.current.x
            const dy = e.clientY - keoRef.current.y
            keoRef.current = { x: e.clientX, y: e.clientY }
            setGoc((g) => ({
              yaw: g.yaw + dx * 0.012,
              pitch: Math.max(-1.45, Math.min(1.45, g.pitch + dy * 0.012)),
            }))
          }}
          onPointerUp={() => {
            keoRef.current = null
          }}
          onWheel={(e) => {
            e.preventDefault()
            setZoom((z) => Math.max(0.5, Math.min(2.5, z - e.deltaY * 0.001)))
          }}
          className="w-full h-72 touch-none cursor-grab active:cursor-grabbing block"
        />
      </div>
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-600">
        <span>Kéo hoặc vuốt để xoay 360°</span>
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={() => setKhungLuoi((v) => !v)}
            className={`px-2.5 py-1 rounded border ${
              khungLuoi
                ? 'border-red-600 bg-red-600 text-white'
                : 'border-slate-300 bg-white hover:bg-slate-100'
            }`}
          >
            Khung lưới
          </button>
          <button
            type="button"
            onClick={() => setZoom((z) => Math.max(0.5, +(z - 0.2).toFixed(2)))}
            className="px-2.5 py-1 rounded border border-slate-300 bg-white hover:bg-slate-100"
          >
            −
          </button>
          <button
            type="button"
            onClick={() => setZoom((z) => Math.min(2.5, +(z + 0.2).toFixed(2)))}
            className="px-2.5 py-1 rounded border border-slate-300 bg-white hover:bg-slate-100"
          >
            +
          </button>
          <button
            type="button"
            onClick={() => {
              setGoc({ yaw: 0.6, pitch: 0.35 })
              setZoom(1.0)
            }}
            className="px-2.5 py-1 rounded border border-slate-300 bg-white hover:bg-slate-100"
          >
            Đặt lại
          </button>
        </div>
      </div>
    </div>
  )
}

function App() {
  const [tab, setTab] = useState<'don' | '3d'>('don')
  const [loiKetNoi, setLoiKetNoi] = useState(false)
  const [tepAnh, setTepAnh] = useState<File | null>(null)
  const [pxCm, setPxCm] = useState('')
  const [arucoCm, setArucoCm] = useState('5.0')
  const [cheDo, setCheDo] = useState<'classic' | 'deep'>('classic')
  const [keoTha, setKeoTha] = useState(false)
  const [dangXuLy, setDangXuLy] = useState(false)
  const [loi, setLoi] = useState<string | null>(null)
  const [kq, setKq] = useState<KetQuaDayDu | null>(null)

  const [dsTep3D, setDsTep3D] = useState<File[]>([])
  const [dangXuLy3D, setDangXuLy3D] = useState(false)
  const [loi3D, setLoi3D] = useState<string | null>(null)
  const [kq3D, setKq3D] = useState<KetQua3D | null>(null)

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

  function themTep3D(files: FileList | null, thayThe: boolean) {
    if (!files || files.length === 0) return
    const moi = Array.from(files)
    setDsTep3D((cu) => (thayThe ? moi : [...cu, ...moi]).slice(0, 4))
    setKq3D(null)
    setLoi3D(null)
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
      if (arucoCm.trim() !== '') {
        form.append('kich_thuoc_aruco_cm', arucoCm.trim())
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

  async function phanTich3D(e: React.FormEvent) {
    e.preventDefault()
    if (dsTep3D.length < 2 || dsTep3D.length > 4) {
      setLoi3D('Vui lòng chọn hoặc chụp từ 2 đến 4 ảnh ở các góc khác nhau.')
      return
    }
    setDangXuLy3D(true)
    setLoi3D(null)
    try {
      const form = new FormData()
      dsTep3D.forEach((f) => form.append('files', f))
      form.append('mode', cheDo)
      if (pxCm.trim() !== '') {
        form.append('px_cm', pxCm.trim())
      }
      if (arucoCm.trim() !== '') {
        form.append('kich_thuoc_aruco_cm', arucoCm.trim())
      }
      const res = await fetch('/api/v1/analyze-3d', { method: 'POST', body: form })
      if (!res.ok) {
        setKq3D(null)
        setLoi3D('Không thể ước lượng 3D từ các ảnh này. Vui lòng thử lại.')
        return
      }
      const data: KetQua3D = await res.json()
      setLoiKetNoi(false)
      setKq3D(data)
    } catch {
      setLoiKetNoi(true)
      setKq3D(null)
      setLoi3D('Không thể kết nối hệ thống.')
    } finally {
      setDangXuLy3D(false)
    }
  }

  const ttChin = kq ? NHAN_DO_CHIN[kq.do_chin.nhan] || NHAN_DO_CHIN.UNCERTAIN : null
  const ttCl = kq ? NHAN_CHAT_LUONG[kq.chat_luong.nhan] || NHAN_CHAT_LUONG.UNCERTAIN : null
  const nguonDon = tenNguonHieuChuan(kq?.nguon_hieu_chuan)
  const nguon3D = tenNguonHieuChuan(kq3D?.nguon_hieu_chuan)

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 py-6 px-4">
      <div className="max-w-5xl mx-auto space-y-5">
        <header className="bg-white rounded-xl border border-slate-200 px-6 py-4 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
          <div>
            <h1 className="text-2xl sm:text-3xl font-bold text-red-600">
              TomatoVision
            </h1>
            <p className="text-sm text-slate-600">
              Đánh giá độ chín, chất lượng, hình học và ước lượng 3D trái cà chua
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <div className="inline-flex rounded-lg border border-slate-300 bg-slate-100 p-0.5">
              <button
                type="button"
                onClick={() => setTab('don')}
                className={`px-3 py-1.5 text-xs font-medium rounded-md ${
                  tab === 'don'
                    ? 'bg-white text-slate-900 shadow-sm'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                Phân tích 1 ảnh
              </button>
              <button
                type="button"
                onClick={() => setTab('3d')}
                className={`px-3 py-1.5 text-xs font-medium rounded-md ${
                  tab === '3d'
                    ? 'bg-red-600 text-white shadow-sm'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                Ước lượng 3D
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
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 w-full sm:w-auto">
                    <div>
                      <label className="block text-xs font-medium text-slate-600 mb-1">
                        Hiệu chuẩn px/cm (tùy chọn)
                      </label>
                      <input
                        type="number"
                        step="any"
                        min="0"
                        placeholder="Tự động nếu có ArUco"
                        value={pxCm}
                        onChange={(e) => setPxCm(e.target.value)}
                        className="w-full text-sm px-3 py-2 rounded-lg border border-slate-300 bg-white"
                      />
                    </div>
                    <div>
                      <label className="block text-xs font-medium text-slate-600 mb-1">
                        Cạnh thẻ ArUco (cm)
                      </label>
                      <input
                        type="number"
                        step="any"
                        min="0.1"
                        value={arucoCm}
                        onChange={(e) => setArucoCm(e.target.value)}
                        className="w-full text-sm px-3 py-2 rounded-lg border border-slate-300 bg-white"
                      />
                    </div>
                  </div>

                  <div className="flex items-center gap-3">
                    <div className="inline-flex rounded-lg border border-slate-300 bg-slate-100 p-0.5">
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

                <div
                  className={`grid grid-cols-1 sm:grid-cols-2 ${
                    kq.anh_gradcam_b64 ? 'lg:grid-cols-5' : 'lg:grid-cols-4'
                  } gap-4`}
                >
                  {[
                    { tieuDe: 'Ảnh gốc', src: kq.anh_trung_gian.anh_goc, nen: 'bg-slate-100' },
                    { tieuDe: 'Mặt nạ phân vùng', src: kq.anh_trung_gian.mask, nen: 'bg-slate-900' },
                    { tieuDe: 'Ảnh tách nền', src: kq.anh_trung_gian.tach_nen, nen: 'bg-slate-900' },
                    { tieuDe: 'Vùng nghi ngờ khuyết tật', src: kq.anh_trung_gian.overlay_khuyet_tat, nen: 'bg-slate-100' },
                    ...(kq.anh_gradcam_b64
                      ? [
                          {
                            tieuDe: 'Vùng AI chú ý (Grad-CAM)',
                            src: kq.anh_gradcam_b64,
                            nen: 'bg-slate-100',
                          },
                        ]
                      : []),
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
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <h3 className="text-sm font-semibold text-slate-800">Kích thước & Hình dạng</h3>
                      {nguonDon && (
                        <span className="text-[11px] bg-emerald-50 text-emerald-700 border border-emerald-200 px-2 py-0.5 rounded-full">
                          Hiệu chuẩn: {nguonDon}
                        </span>
                      )}
                    </div>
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
          </>
        )}

        {tab === '3d' && (
          <section className="bg-white rounded-xl border border-slate-200 p-6 space-y-5">
            <div>
              <h2 className="text-lg font-semibold text-slate-900">
                Ước lượng thể tích & khối lượng 3D đa góc
              </h2>
              <p className="text-sm text-slate-600">
                Chọn hoặc chụp 2 đến 4 ảnh xoay đều quanh trái cà chua. Đặt thẻ ArUco cạnh trái ở góc đầu tiên để tự động quy đổi sang cm³ và gam.
              </p>
            </div>

            <form onSubmit={phanTich3D} className="space-y-4">
              <div className="flex flex-col sm:flex-row gap-2.5">
                <label className="inline-flex items-center justify-center bg-red-50 hover:bg-red-100 text-red-700 font-medium text-sm px-4 py-2 rounded-lg border border-red-200 cursor-pointer">
                  Chọn 2–4 ảnh góc
                  <input
                    type="file"
                    multiple
                    accept=".jpg,.jpeg,.png,.webp,image/jpeg,image/png,image/webp"
                    onChange={(e) => {
                      themTep3D(e.target.files, true)
                      e.target.value = ''
                    }}
                    className="sr-only"
                  />
                </label>
                <label className="inline-flex items-center justify-center bg-red-600 hover:bg-red-700 text-white font-medium text-sm px-4 py-2 rounded-lg cursor-pointer">
                  Chụp thêm góc ({dsTep3D.length}/4)
                  <input
                    type="file"
                    accept="image/*"
                    capture="environment"
                    onChange={(e) => {
                      themTep3D(e.target.files, false)
                      e.target.value = ''
                    }}
                    className="sr-only"
                  />
                </label>
                {dsTep3D.length > 0 && (
                  <button
                    type="button"
                    onClick={() => {
                      setDsTep3D([])
                      setKq3D(null)
                    }}
                    className="text-xs text-slate-600 hover:text-red-600 px-3 py-2"
                  >
                    Xóa danh sách
                  </button>
                )}
              </div>

              {dsTep3D.length > 0 && (
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 text-xs">
                  {dsTep3D.map((f, idx) => (
                    <div
                      key={`${f.name}-${idx}`}
                      className="bg-slate-50 border border-slate-200 rounded-lg px-3 py-2 truncate"
                    >
                      Góc {idx + 1}: {f.name}
                    </div>
                  ))}
                </div>
              )}

              <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-3">
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 w-full sm:w-auto">
                  <div>
                    <label className="block text-xs font-medium text-slate-600 mb-1">
                      Hiệu chuẩn px/cm (tùy chọn)
                    </label>
                    <input
                      type="number"
                      step="any"
                      min="0"
                      placeholder="Tự động nếu có ArUco"
                      value={pxCm}
                      onChange={(e) => setPxCm(e.target.value)}
                      className="w-full text-sm px-3 py-2 rounded-lg border border-slate-300 bg-white"
                    />
                  </div>
                  <div>
                    <label className="block text-xs font-medium text-slate-600 mb-1">
                      Cạnh thẻ ArUco (cm)
                    </label>
                    <input
                      type="number"
                      step="any"
                      min="0.1"
                      value={arucoCm}
                      onChange={(e) => setArucoCm(e.target.value)}
                      className="w-full text-sm px-3 py-2 rounded-lg border border-slate-300 bg-white"
                    />
                  </div>
                </div>

                <button
                  type="submit"
                  disabled={dsTep3D.length < 2 || dangXuLy3D}
                  className="bg-red-600 hover:bg-red-700 disabled:bg-slate-300 disabled:cursor-not-allowed text-white font-medium text-sm px-6 py-2.5 rounded-lg"
                >
                  {dangXuLy3D ? 'Đang dựng 3D...' : 'Ước lượng 3D'}
                </button>
              </div>

              {loi3D && (
                <p className="text-sm text-red-700 bg-red-50 border border-red-200 rounded-lg px-3 py-2">
                  {loi3D}
                </p>
              )}
            </form>

            {kq3D && (
              <div className="grid grid-cols-1 md:grid-cols-2 gap-5 border-t border-slate-100 pt-5 items-center">
                <div className="bg-slate-50 rounded-xl border border-slate-200 p-4 space-y-2.5 text-sm">
                  <div className="flex justify-between">
                    <span className="text-slate-600">Số góc phân tích</span>
                    <strong>{kq3D.so_goc} góc</strong>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-slate-600">Thể tích ảnh</span>
                    <strong>{kq3D.the_tich_px3} px³</strong>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-slate-600">Thể tích thực tế</span>
                    <strong>
                      {kq3D.the_tich_cm3 !== null ? `${kq3D.the_tich_cm3} cm³` : 'Chưa hiệu chuẩn'}
                    </strong>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-slate-600">Khối lượng ước tính</span>
                    <strong>
                      {kq3D.khoi_luong_g !== null ? `${kq3D.khoi_luong_g} g` : 'Chưa hiệu chuẩn'}
                    </strong>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-slate-600">Nguồn hiệu chuẩn</span>
                    <strong>{nguon3D || 'Chưa có'}</strong>
                  </div>
                  <div className="flex justify-between text-xs text-slate-500 pt-1">
                    <span>Thời gian xử lý</span>
                    <span>{kq3D.tong_ms} ms</span>
                  </div>
                </div>

                <div className="text-center">
                  {kq3D.mesh_3d && kq3D.mesh_3d.faces.length > 0 ? (
                    <TrinhXem3D mesh={kq3D.mesh_3d} />
                  ) : (
                    <img
                      src={kq3D.anh_3d_b64}
                      alt="Mô phỏng 3D"
                      className="w-full max-w-sm mx-auto rounded-xl border border-slate-200 bg-white"
                    />
                  )}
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

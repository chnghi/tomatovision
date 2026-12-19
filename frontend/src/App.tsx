import { useEffect, useMemo, useState } from 'react'
import { AnhDauVao } from './components/AnhDauVao'
import { CacBuocXuLy } from './components/CacBuocXuLy'
import { KetQuaBeMat } from './components/KetQuaBeMat'
import { KetQuaDoChin } from './components/KetQuaDoChin'
import { KetQuaHinhHoc } from './components/KetQuaHinhHoc'
import {
  kiemTraHeThong,
  phanTichAnh,
  type KetQuaPhanTich,
} from './services/api'

function App() {
  const [loiKetNoi, setLoiKetNoi] = useState(false)
  const [tepAnh, setTepAnh] = useState<File | null>(null)
  const [pxPerCmInput, setPxPerCmInput] = useState('')
  const [dangXuLy, setDangXuLy] = useState(false)
  const [loi, setLoi] = useState<string | null>(null)
  const [ketQua, setKetQua] = useState<KetQuaPhanTich | null>(null)

  const anhXemTruoc = useMemo(
    () => (tepAnh ? URL.createObjectURL(tepAnh) : null),
    [tepAnh]
  )

  useEffect(() => {
    let conHieuLuc = true
    async function check() {
      try {
        const ok = await kiemTraHeThong()
        if (conHieuLuc) {
          setLoiKetNoi(!ok)
        }
      } catch {
        if (conHieuLuc) {
          setLoiKetNoi(true)
        }
      }
    }
    check()
    return () => {
      conHieuLuc = false
    }
  }, [])

  useEffect(() => {
    return () => {
      if (anhXemTruoc) {
        URL.revokeObjectURL(anhXemTruoc)
      }
    }
  }, [anhXemTruoc])

  function chonAnh(e: React.ChangeEvent<HTMLInputElement>) {
    const tep = e.target.files?.[0] || null
    setTepAnh(tep)
    setKetQua(null)
    setLoi(null)
    e.target.value = ''
  }

  async function phanTich(e: React.FormEvent) {
    e.preventDefault()
    if (!tepAnh) {
      setLoi('Vui lòng chọn ảnh cà chua.')
      return
    }

    let pxPerCm: number | null = null
    if (pxPerCmInput.trim() !== '') {
      const parsed = Number(pxPerCmInput)
      if (!Number.isFinite(parsed) || parsed <= 0) {
        setLoi('Hệ số hiệu chuẩn px/cm phải là số dương.')
        return
      }
      pxPerCm = parsed
    }

    setDangXuLy(true)
    setLoi(null)
    try {
      const res = await phanTichAnh(tepAnh, pxPerCm)
      if (!res.data) {
        setKetQua(null)
        setLoi(
          res.status === 400
            ? 'Không thể đọc ảnh hoặc tham số hiệu chuẩn. Vui lòng thử lại.'
            : 'Không thể phân tích ảnh. Vui lòng thử lại.'
        )
        return
      }
      setLoiKetNoi(false)
      setKetQua(res.data)
    } catch {
      setLoiKetNoi(true)
      setKetQua(null)
      setLoi('Không thể kết nối hệ thống.')
    } finally {
      setDangXuLy(false)
    }
  }

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 py-6 px-4">
      <div className="max-w-4xl mx-auto space-y-5">
        <header className="bg-white rounded-xl border border-slate-200 px-6 py-5 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2">
          <div>
            <h1 className="text-2xl sm:text-3xl font-bold text-red-600">
              TomatoVision
            </h1>
            <p className="text-sm text-slate-600 mt-0.5">
              Phân tích độ chín, kích thước, hình dạng và chất lượng bề mặt cà chua
            </p>
          </div>
          {loiKetNoi && (
            <p className="text-sm text-red-700 bg-red-50 border border-red-200 rounded-lg px-3 py-1.5">
              Không thể kết nối hệ thống.
            </p>
          )}
        </header>

        <AnhDauVao
          tepAnh={tepAnh}
          anhXemTruoc={anhXemTruoc}
          coKetQua={Boolean(ketQua)}
          dangXuLy={dangXuLy}
          loi={loi}
          pxPerCmInput={pxPerCmInput}
          onChonAnh={chonAnh}
          onThayDoiPxPerCm={setPxPerCmInput}
          onPhanTich={phanTich}
        />

        {ketQua && (
          <>
            <KetQuaDoChin ketQua={ketQua} />

            {ketQua.geometry && (
              <KetQuaHinhHoc
                geometry={ketQua.geometry}
                overlayUrl={ketQua.visuals.geometry}
              />
            )}

            <section className="bg-white rounded-xl border border-slate-200 p-6 space-y-5">
              <CacBuocXuLy visuals={ketQua.visuals} />
              {ketQua.surface && <KetQuaBeMat beMat={ketQua.surface} />}
            </section>
          </>
        )}
      </div>
    </div>
  )
}

export default App

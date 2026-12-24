import { useEffect, useState } from 'react'
import { VideoEvalPanel } from './VideoEvalPanel'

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

function App() {
  const [loiKetNoi, setLoiKetNoi] = useState(false)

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

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 py-4 px-3 sm:py-6 sm:px-4">
      <div className="max-w-4xl mx-auto space-y-4">
        <header className="bg-white rounded-xl border border-slate-200 px-5 py-4">
          <h1 className="text-2xl sm:text-3xl font-bold text-red-600">
            TomatoVision
          </h1>
          <p className="text-sm text-slate-600">
            Đánh giá độ chín (Chín / Đang chín / Chưa chín) và chất lượng (Tươi / Hư hỏng) từ video kèm bằng chứng
          </p>
        </header>

        {loiKetNoi && (
          <div className="bg-red-50 border border-red-200 text-red-800 rounded-xl px-4 py-3 text-sm">
            Không thể kết nối tới hệ thống phân tích hoặc mô hình chưa sẵn sàng.
          </div>
        )}

        <VideoEvalPanel
          nhanDoChin={NHAN_DO_CHIN}
          nhanChatLuong={NHAN_CHAT_LUONG}
          pt={pt}
        />
      </div>
    </div>
  )
}

export default App

import type { ChangeEvent, FormEvent } from 'react'

interface AnhDauVaoProps {
  tepAnh: File | null
  anhXemTruoc: string | null
  coKetQua: boolean
  dangXuLy: boolean
  loi: string | null
  pxPerCmInput: string
  onChonAnh: (e: ChangeEvent<HTMLInputElement>) => void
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
  onChonAnh,
  onThayDoiPxPerCm,
  onPhanTich,
}: AnhDauVaoProps) {
  return (
    <section className="bg-white rounded-xl border border-slate-200 p-6 space-y-4">
      <div>
        <h2 className="text-lg font-semibold text-slate-900">
          Tải ảnh cà chua
        </h2>
        <p className="text-sm text-slate-600 mt-0.5">
          Chọn ảnh có một trái cà chua rõ nét trên nền đơn giản
        </p>
      </div>

      <form onSubmit={onPhanTich} className="space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center gap-3">
          <label className="inline-flex items-center justify-center bg-red-50 hover:bg-red-100 text-red-700 font-medium text-sm px-4 py-2.5 rounded-lg border border-red-200 cursor-pointer whitespace-nowrap">
            {tepAnh ? 'Chọn lại ảnh' : 'Chọn ảnh'}
            <input
              type="file"
              accept=".jpg,.jpeg,.png,.webp,image/jpeg,image/png,image/webp"
              onChange={onChonAnh}
              className="sr-only"
            />
          </label>

          <span className="text-sm text-slate-600 truncate flex-1">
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

        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 pt-1">
          <p className="text-xs text-slate-500">
            Định dạng hỗ trợ: JPG, PNG, WEBP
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

        {loi && (
          <p className="text-sm text-red-700 bg-red-50 border border-red-200 rounded-lg px-3 py-2">
            {loi}
          </p>
        )}
      </form>
    </section>
  )
}

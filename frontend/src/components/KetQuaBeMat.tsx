export interface KetQuaBeMatDuLieu {
  available: boolean
  model_name: string
  label: string
  raw_label: string
  confidence: number
  is_uncertain: boolean
  uncertainty_reason: string | null
  probabilities: Record<string, number>
  defect_ratio_pct: number | null
  defect_region_count: number
  key_features: Record<string, number>
  processing_time_ms: number
  warning: string
}

interface KetQuaBeMatProps {
  beMat: KetQuaBeMatDuLieu
}

const THONG_TIN_BE_MAT: Record<
  string,
  { ten: string; huyHieu: string; thanhMau: string }
> = {
  FRESH: {
    ten: 'Tươi (Fresh)',
    huyHieu: 'bg-emerald-50 text-emerald-800 border-emerald-300',
    thanhMau: 'bg-emerald-600',
  },
  ROTTEN: {
    ten: 'Hư hỏng (Rotten)',
    huyHieu: 'bg-rose-50 text-rose-800 border-rose-300',
    thanhMau: 'bg-rose-600',
  },
  UNCERTAIN: {
    ten: 'Chưa xác định',
    huyHieu: 'bg-slate-100 text-slate-700 border-slate-300',
    thanhMau: 'bg-slate-500',
  },
}

const THU_TU_BE_MAT = ['FRESH', 'ROTTEN'] as const

function dinhDangPhanTram(giaTri: number, soThapPhan = 1): string {
  const phanTram = Math.max(0, Math.min(100, giaTri * 100))
  return `${phanTram.toFixed(soThapPhan).replace('.', ',')}%`
}

export function KetQuaBeMat({ beMat }: KetQuaBeMatProps) {
  const nhan = THONG_TIN_BE_MAT[beMat.label] || THONG_TIN_BE_MAT.UNCERTAIN

  return (
    <div className="bg-slate-50 rounded-xl border border-slate-200 p-4 space-y-4">
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2 border-b border-slate-200 pb-3">
        <div>
          <h3 className="text-sm font-semibold text-slate-800">
            Chất lượng bề mặt & vùng nghi ngờ khuyết tật
          </h3>
          <p className="text-xs text-slate-500 mt-0.5">
            Phân loại Fresh/Rotten (SVM kết cấu) và khoanh vùng bất thường cục bộ
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <span
            className={`px-3.5 py-1 rounded-full text-sm font-bold border ${nhan.huyHieu}`}
          >
            {nhan.ten}
          </span>
          {beMat.available && (
            <span className="text-xs text-slate-600">
              Tin cậy:{' '}
              <strong className="text-slate-900">
                {dinhDangPhanTram(beMat.confidence)}
              </strong>
            </span>
          )}
        </div>
      </div>

      {!beMat.available && (
        <p className="text-xs text-amber-800 bg-amber-50 border border-amber-200 rounded-lg px-3 py-2">
          Chưa nạp mô hình SVM chất lượng (<code>models/quality.joblib</code>).
          Chỉ hiển thị kết quả khoanh vùng nghi ngờ bằng xử lý ảnh.
        </p>
      )}

      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        <div className="bg-white rounded-lg border border-slate-200 p-3.5 space-y-2.5">
          <p className="text-xs font-semibold text-slate-700">
            Xác suất chất lượng bề mặt
          </p>
          {beMat.available ? (
            <div className="space-y-2.5">
              {THU_TU_BE_MAT.map((ma) => {
                const tt = THONG_TIN_BE_MAT[ma]
                const giaTri = beMat.probabilities[ma] ?? 0
                const doRong = Math.max(0, Math.min(100, giaTri * 100))
                return (
                  <div key={ma} className="space-y-1">
                    <div className="flex justify-between text-xs">
                      <span className="text-slate-700">{tt.ten}</span>
                      <span className="font-medium text-slate-900">
                        {dinhDangPhanTram(giaTri)}
                      </span>
                    </div>
                    <div className="w-full h-2 bg-slate-200 rounded-full overflow-hidden">
                      <div
                        className={`h-full rounded-full ${tt.thanhMau}`}
                        style={{ width: `${doRong}%` }}
                      />
                    </div>
                  </div>
                )
              })}
            </div>
          ) : (
            <p className="text-xs text-slate-500">Chưa khả dụng</p>
          )}
        </div>

        <div className="grid grid-cols-2 gap-2.5">
          <div className="bg-white rounded-lg border border-slate-200 p-3">
            <p className="text-xs text-slate-500">Tỷ lệ vùng nghi ngờ</p>
            <p className="text-base font-semibold text-slate-900 mt-0.5">
              {beMat.defect_ratio_pct !== null
                ? `${beMat.defect_ratio_pct.toFixed(2).replace('.', ',')}%`
                : 'Không tính được'}
            </p>
          </div>
          <div className="bg-white rounded-lg border border-slate-200 p-3">
            <p className="text-xs text-slate-500">Số vùng nghi ngờ</p>
            <p className="text-base font-semibold text-slate-900 mt-0.5">
              {beMat.defect_region_count}
            </p>
          </div>
          <div className="bg-white rounded-lg border border-slate-200 p-3">
            <p className="text-xs text-slate-500">GLCM Contrast</p>
            <p className="text-sm font-mono font-semibold text-slate-900 mt-0.5">
              {(beMat.key_features.glcm_d1_contrast ?? 0).toFixed(3)}
            </p>
          </div>
          <div className="bg-white rounded-lg border border-slate-200 p-3">
            <p className="text-xs text-slate-500">GLCM Homogeneity</p>
            <p className="text-sm font-mono font-semibold text-slate-900 mt-0.5">
              {(beMat.key_features.glcm_d1_homogeneity ?? 0).toFixed(3)}
            </p>
          </div>
        </div>
      </div>

      <p className="text-xs text-amber-900 bg-amber-50/80 border border-amber-200 rounded-lg px-3 py-2 leading-relaxed">
        <strong>Lưu ý giới hạn:</strong> {beMat.warning}
      </p>
    </div>
  )
}

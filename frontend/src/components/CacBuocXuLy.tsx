export interface AnhTrungGian {
  original: string
  mask: string
  segmented: string
  defect_mask?: string
  defect_overlay?: string
  glare_mask?: string
}

interface CacBuocXuLyProps {
  visuals: AnhTrungGian
}

export function CacBuocXuLy({ visuals }: CacBuocXuLyProps) {
  const danhSach = [
    {
      khoa: 'original',
      ten: '1. Ảnh đầu vào',
      src: visuals.original,
      nen: 'bg-slate-100',
    },
    {
      khoa: 'mask',
      ten: '2. Mask quả',
      src: visuals.mask,
      nen: 'bg-slate-900',
    },
    {
      khoa: 'segmented',
      ten: '3. Ảnh tách nền',
      src: visuals.segmented,
      nen: 'bg-slate-900',
    },
    ...(visuals.defect_mask
      ? [
          {
            khoa: 'defect_mask',
            ten: '4. Mask nghi ngờ lỗi',
            src: visuals.defect_mask,
            nen: 'bg-slate-900',
          },
        ]
      : []),
    ...(visuals.defect_overlay
      ? [
          {
            khoa: 'defect_overlay',
            ten: '5. Overlay bề mặt',
            src: visuals.defect_overlay,
            nen: 'bg-slate-100',
          },
        ]
      : []),
  ]

  return (
    <div className="space-y-2.5">
      <h3 className="text-sm font-semibold text-slate-800">
        Các bước xử lý ảnh trung gian
      </h3>
      <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 lg:grid-cols-5 gap-3">
        {danhSach.map((item) => (
          <div key={item.khoa} className="space-y-1.5 text-center">
            <p className="text-xs font-medium text-slate-700">{item.ten}</p>
            <div
              className={`w-full h-40 ${item.nen} rounded-lg border border-slate-200 flex items-center justify-center p-1.5`}
            >
              <img
                src={item.src}
                alt={item.ten}
                className="max-w-full max-h-full object-contain"
              />
            </div>
          </div>
        ))}
      </div>
    </div>
  )
}

import type { AnhTrungGian } from '../components/CacBuocXuLy'
import type { KetQuaBeMatDuLieu } from '../components/KetQuaBeMat'

export interface KetQuaHinhHocData {
  valid: boolean
  status: string
  area_px: number
  contour_area_px: number
  perimeter_px: number | null
  equivalent_diameter_px: number | null
  major_axis_px: number | null
  minor_axis_px: number | null
  circularity: number | null
  eccentricity: number | null
  solidity: number | null
  aspect_ratio: number | null
  ellipse_fitted: boolean
  calibrated: boolean
  px_per_cm: number | null
  unit_length: string
  unit_area: string
  area_cm2: number | null
  equivalent_diameter_cm: number | null
  major_axis_cm: number | null
  minor_axis_cm: number | null
  shape_label: string
  shape_note: string
}

export interface KetQuaPhanTich {
  label: string
  confidence: number
  is_uncertain: boolean
  probabilities: Record<string, number>
  processing_time_ms: number
  key_features: Record<string, number>
  geometry?: KetQuaHinhHocData
  surface?: KetQuaBeMatDuLieu
  warnings?: string[]
  visuals: AnhTrungGian & {
    geometry?: string
  }
}

export async function kiemTraHeThong(): Promise<boolean> {
  const res = await fetch('/api/v1/health')
  const data = await res.json()
  return Boolean(res.ok && data.status === 'ok' && data.model_ready)
}

export async function phanTichAnh(
  tepAnh: File,
  pxPerCm?: number | null
): Promise<{ status: number; data?: KetQuaPhanTich }> {
  const form = new FormData()
  form.append('file', tepAnh)
  form.append('single_crop', 'true')
  if (pxPerCm !== undefined && pxPerCm !== null && pxPerCm > 0) {
    form.append('px_per_cm', String(pxPerCm))
  }

  const res = await fetch('/api/v1/analyze', { method: 'POST', body: form })
  if (!res.ok) {
    return { status: res.status }
  }
  const data: KetQuaPhanTich = await res.json()
  return { status: res.status, data }
}

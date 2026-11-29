import { useState } from 'react'

function App() {
  const [trangThai, setTrangThai] = useState('Chưa kiểm tra')

  async function kiemTra() {
    try {
      const res = await fetch('/api/v1/health')
      const data = await res.json()

      setTrangThai(res.ok && data.status === 'ok'
        ? 'Kết nối thành công'
        : 'Kết nối thất bại')
    } catch {
      setTrangThai('Không kết nối được Backend')
    }
  }

  return (
    <div className="min-h-screen bg-gray-100 flex flex-col items-center justify-center gap-4">
      <h1 className="text-4xl font-bold text-red-600">
        TomatoVision
      </h1>

      <p>Hệ thống đánh giá và phân loại chất lượng trái cà chua</p>

      <p>Trạng thái: {trangThai}</p>

      <button
        onClick={kiemTra}
        className="bg-red-600 text-white px-5 py-2 rounded-lg"
      >
        Kiểm tra kết nối
      </button>
    </div>
  )
}

export default App
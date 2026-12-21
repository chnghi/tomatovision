# TomatoVision — giao diện camera

Ứng dụng React + TypeScript + Vite. Giao diện nhận kết quả độ chín, chất lượng và thời gian xử lý từ WebSocket, tổng hợp 10 khung hình.

## Chạy phát triển

Cài Node.js 24 (khuyến nghị), rồi từ thư mục gốc dự án:

```powershell
npm --prefix frontend ci
npm --prefix frontend run dev -- --host
```

Vite phục vụ cổng 5173 và chuyển tiếp `/api`, `/ws` đến backend cổng 8000. Cần khởi động backend trước khi quét. Để dùng camera điện thoại, mở link HTTPS từ tunnel và cấp quyền camera; xem [hướng dẫn gốc](../README.md).

## Kiểm tra và build

```powershell
npm --prefix frontend run lint
npm --prefix frontend run build
```

Thư mục `frontend/dist` được FastAPI phục vụ nếu đã build. Không có chức năng tải ảnh tĩnh hoặc hiển thị tỷ lệ khuyết tật.

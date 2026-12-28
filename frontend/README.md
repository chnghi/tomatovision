# TomatoVision — giao diện phân tích video

Ứng dụng React + TypeScript + Vite (`src/App.tsx`, `src/VideoEvalPanel.tsx`) hỗ trợ quay trực tiếp từ camera trình duyệt hoặc tải video có sẵn. Khi quay hoặc phát video, giao diện gửi khung hình JPEG tới `POST /api/v1/analyze-frame` để vẽ khung định vị, Track ID (Hungarian) và nhãn độ chín/chất lượng trực tiếp trên video; khi kết thúc quay hoặc chọn file, toàn bộ video được gửi tới `POST /api/v1/analyze-video` để tổng hợp từng quả và xuất ảnh bằng chứng `Grad-CAM++` cho quả hư.

## Chạy phát triển

Cài Node.js 20+ (khuyến nghị 24), rồi từ thư mục gốc dự án:

```powershell
npm --prefix frontend ci
npm --prefix frontend run dev -- --host
```

Vite phục vụ cổng `5173` và chuyển tiếp `/api` đến backend cổng `8000`. Cần khởi động backend trước khi chạy. Để dùng camera trên điện thoại, mở link HTTPS từ Cloudflare Tunnel và cấp quyền camera; xem [README.md](../README.md).

## Kiểm tra và build

```powershell
npm --prefix frontend run lint
npm --prefix frontend run build
```

Thư mục `frontend/dist` được FastAPI tự động phục vụ tại `http://127.0.0.1:8000` sau khi build.

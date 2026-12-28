> **Lưu ý phạm vi lịch sử (Phase 1 / Phase 2):** Tài liệu này lưu giữ kết quả đối chứng ở giai đoạn đầu (trước khi nâng cấp lên bản v3 cuối cùng). Số liệu và cấu hình triển khai chính thức mới nhất xem tại [README.md](../README.md), [FINAL_EXPERIMENTAL_RESULTS.md](FINAL_EXPERIMENTAL_RESULTS.md) và `reports/evidence/`.

# PHÂN TÍCH CÁC THỰC NGHIỆM CÒN THIẾU (EXPERIMENT GAP ANALYSIS)

> **Phạm vi:** Minh chứng lịch sử trước khi chốt luồng camera. Không dùng các mô tả chức năng/độ trễ cũ như đặc tả hiện hành; xem [kết quả cuối](FINAL_EXPERIMENTAL_RESULTS.md). Giữ nguyên các số liệu thực nghiệm gốc.

Tài liệu này liệt kê các thực nghiệm cần bổ sung để hoàn thiện tính thuyết phục khoa học cho hệ thống TomatoVision, phân loại theo mức độ ưu tiên, thời gian và tài nguyên ước tính (chờ người dùng phê duyệt trước khi chạy).

---

## 1. Bảng tổng hợp các thực nghiệm cần bổ sung

| STT | Thực nghiệm còn thiếu | Mức độ cần thiết | Dữ liệu / Công cụ | Thời gian & Tài nguyên dự kiến | Ghi chú phương pháp |
|---:|---|---|---|---|---|
| 1 | Đánh giá phân đoạn `YOLO11n-seg` | **Đã hoàn thành** | — | — | Xem `reports/YOLO_SEGMENTATION_EVALUATION.md`. |
| 2 | Kiểm định end-to-end `YOLO11n-seg + SoftVotingTop3` | **Đã hoàn thành** | — | — | Xem `reports/END_TO_END_RIPENESS_EVALUATION.md`. |
| 3 | Ablation Study (đặc trưng, inpaint, ensemble) | **Đã hoàn thành** | — | — | Xem `reports/ABLATION_STUDY.md`. |
| 4 | **Tập Test độc lập cho `EfficientNet-B0` (`Fresh`/`Rotten`)** | **Bắt buộc** | Quay thêm 4–6 video trái mới (2–3 `fresh`, 2–3 `rotten` chưa từng xuất hiện) | ~10 phút quay + ~1 phút chạy suy luận | Tách theo trái/video hoàn toàn độc lập với Train (13 video) và Val (2 video). |
| 5 | Benchmark độ trễ toàn hệ thống | **Đã hoàn thành** | — | — | Xem `reports/PIPELINE_LATENCY_EVALUATION.md` (chỉ còn thiếu bộ test nhiễu tổng hợp cho pipeline camera). |
| 6 | **Đối chứng backbone `EfficientNet-B0` vs `ResNet18` / `MobileNetV3-Small`** | **Tùy chọn** | `data/deep_quality_cls/` (`Train=1.281`, `Val=327`) | ~4–6 phút (GPU RTX 5060, 15 epoch/model) | Chỉ chạy nếu giảng viên yêu cầu bằng chứng đối chứng chọn backbone; giữ nguyên checkpoint triển khai `quality_deep_best.pt`. |
| 7 | **Kiểm chứng 1 khung hình vs tổng hợp 10 khung hình (Camera)** | **Tùy chọn** | 3–5 video quay cầm tay (`raw_videos/` hoặc video mới) | ~2 phút chạy mô phỏng offline | Đo độ ổn định nhãn (tỷ lệ lật nhãn/giây) và tỷ lệ đúng cuối cùng của cơ chế 10 khung hình. |

---

*(Nhóm tiếp tục ưu tiên bổ sung tập Test độc lập cho `EfficientNet-B0` và kiểm chứng 1-frame vs 10-frame cho camera nếu cần).*

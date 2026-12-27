> **Lưu ý phạm vi lịch sử (Phase 1 / Phase 2):** Tài liệu này lưu giữ kết quả đối chứng ở giai đoạn đầu (trước khi nâng cấp lên bản v3 cuối cùng). Số liệu và cấu hình triển khai chính thức mới nhất xem tại [README.md](../README.md), [FINAL_EXPERIMENTAL_RESULTS.md](FINAL_EXPERIMENTAL_RESULTS.md) và `reports/evidence/`.

# DANH MỤC MINH CHỨNG THỰC NGHIỆM (EXPERIMENTAL EVIDENCE INDEX)

Tài liệu này lập danh mục toàn bộ bảng biểu, biểu đồ và file số liệu hiện có cho hệ thống TomatoVision, kèm nguồn dữ liệu, script tạo và trạng thái hợp lệ.

---

## 1. Bảng kiểm kê biểu đồ và số liệu hợp lệ

| STT | Hạng mục minh chứng | Đường dẫn file | Dữ liệu nguồn & số mẫu | Script / Phương pháp tạo | Trạng thái |
|---:|---|---|---|---|---|
| 1 | Phân bố dữ liệu `Fresh`/`Rotten` theo video | `reports/charts/dataset_distribution.png` | `data/deep_quality_cls/` (`Train=1.281`, `Val=327`, 15 video) | `scripts/generate_dl_report.py` (`ve_phan_bo_du_lieu`) | **VERIFIED** |
| 2 | Minh họa tiền xử lý Pure DL (4 mẫu) | `reports/charts/preprocessing_steps.png` | `raw_videos/` (`fresh_01`, `fresh_07`, `rotten_02`, `rotten_07`) | `scripts/generate_dl_report.py` (`ve_preprocessing_steps`) | **VERIFIED** |
| 3 | Bảng so sánh 6 mô hình độ chín | `outputs/model_comparison.csv`, `outputs/classification_metrics.json` | `outputs/ripeness_features.csv` (`Train=6.557`, `Val=1.224`, `Test=1.996`) | `scripts/train_ripeness.py` | **VERIFIED** (trên mask `HYBRID_OR_GC`) |
| 4 | Biểu đồ so sánh `Macro-F1` độ chín | `reports/charts/ripeness_model_comparison.png` | `outputs/model_comparison.csv` (6 mô hình) | Python + `matplotlib` từ `model_comparison.csv` | **VERIFIED** |
| 5 | Confusion Matrix độ chín (`SoftVotingTop3` & các model đơn) | `outputs/confusion_matrix_softvotingtop3.png`, `outputs/confusion_matrix.png` | Laboro Test (`n = 1.996` crops từ 161 ảnh gốc) | `scripts/train_ripeness.py` | **VERIFIED** (trên mask `HYBRID_OR_GC`) |
| 6 | Kết quả đánh giá `EfficientNet-B0` trên tập Val | `reports/charts/quality_deep_metrics.json` | `data/deep_quality_cls/val` (`n = 327`: 144 `fresh`, 183 `rotten`) | `scripts/generate_dl_report.py` (`danh_gia_tap_val`) | **PARTIAL** (chưa có Test độc lập) |
| 7 | Confusion Matrix `EfficientNet-B0` (`Fresh`/`Rotten`) | `reports/charts/confusion_matrix_deep.png` | `data/deep_quality_cls/val` (`n = 327`: `TN=143, FP=1, FN=0, TP=183`) | `scripts/generate_dl_report.py` (`ve_confusion_matrix`) | **PARTIAL** (trên tập Val) |
| 8 | Đường cong ROC & Precision-Recall `EfficientNet-B0` | `reports/charts/roc_pr_curve_deep.png` | `data/deep_quality_cls/val` (`n = 327`, `ROC-AUC=1.0`, `AP=1.0`) | `scripts/generate_dl_report.py` (`ve_roc_pr_curve`) | **PARTIAL** (trên tập Val) |
| 9 | Đường cong huấn luyện 15 epoch (`EfficientNet-B0`) | `reports/charts/training_curves_deep.png`, `reports/charts/training_history_deep.json` | `data/deep_quality_cls/` (`Train=1.281`, `Val=327`) | `scripts/generate_dl_report.py` (tái lập 15 epoch cùng cấu hình `finetune_efficientnet.py`) | **PARTIAL** (đường cong tái lập, không phải log gốc của checkpoint) |
| 10 | Tổng hợp số liệu & độ trễ trung vị | `reports/charts/SUMMARY_METRICS.md` | `data/deep_quality_cls/val` + 6 video (`320px`, 18 lượt đo sau warmup) | `scripts/generate_dl_report.py` | **VERIFIED** (cho `YOLO11n-seg` + `EfficientNet-B0`) |
| 11 | Fine-tune `YOLO11n-seg` (`0: tomato`) & đường cong huấn luyện | `reports/YOLO_FINETUNING_REPORT.md`, `reports/charts/yolo_data_distribution.png`, `yolo_data_samples.png`, `yolo_training_curves.png` | `data/yolo_seg_tomato/` (`804` ảnh, `9.777` instances) | `scripts/prepare_yolo_seg_data.py`, `scripts/finetune_yolo_seg.py` | **VERIFIED** (`Val Mask mAP50=0.9215`) |
| 12 | Đối chứng `YOLO11n-seg` Pretrained COCO vs Fine-tuned | `reports/YOLO_MODEL_COMPARISON.md`, `reports/charts/yolo_comparison_metrics.png`, `yolo_miss_rate_by_ripeness.png`, `yolo_p2_success.png`, `yolo_p2_failures.png` | Laboro Val (`1.224` crops, `129` ảnh gốc) | `scripts/evaluate_yolo_phase2.py` | **VERIFIED** |
| 13 | Kiểm định End-to-End Ripeness Phase 2 | `reports/END_TO_END_RIPENESS_PHASE2.md`, `reports/charts/confusion_matrix_ripeness_phase2.png` | Laboro Val (`1.224`) & Test (`1.996`) | `scripts/evaluate_yolo_phase2.py` | **VERIFIED** (`Test Acc=0.8206` toàn bộ, `0.9254` chấp nhận) |
| 14 | Tối ưu tham số suy luận & tích hợp `yolo11n-seg-tomato.pt` | `reports/YOLO_INFERENCE_OPTIMIZATION.md`, `outputs/yolo_val_grid_search.json` | Laboro Val (`180` subset & `1.224` full Val) | `scripts/optimize_yolo_inference.py` | **VERIFIED** (`imgsz=320, conf=0.20`: `IoU Mean=0.7424`, `24.57 ms`) |
| 15 | Tối ưu hiệu năng suy luận & kiểm định tương đương | `reports/INFERENCE_OPTIMIZATION_REPORT.md`, `outputs/inference_optimization_benchmark.json`, `reports/charts/inference_optimization_comparison.png` | `120` ảnh Validation (40/lớp độ chín) | `scripts/benchmark_inference_optimization.py` | **LỊCH SỬ** (`100%` tương đương, `343.22 -> 190.92 ms`, `5.73 FPS`) |
| 16 | Đối chứng 3 kiến trúc CNN (`EfficientNet-B0`, `ResNet18`, `MobileNetV3-Small`) | `reports/QUALITY_MODEL_COMPARISON.md`, `outputs/quality_model_comparison.{json,csv}`, 4 biểu đồ `quality_model_*.png` | `data/deep_quality_cls/` (`Train=1.281`, `Val=327`, 15 epochs) | `scripts/compare_quality_models.py` | **PARTIAL** (cả 3 đều đạt `1.0000` trên Val 2 video; thiếu Test độc lập) |

---

## 2. Danh mục minh chứng CẦN BỔ SUNG hoặc KHÔNG ĐƯỢC DÙNG CHO PIPELINE CAMERA HIỆN TẠI

| Hạng mục | Đường dẫn hiện có (nếu có) | Trạng thái | Lưu ý sử dụng trong báo cáo |
|---|---|---|---|
| Đánh giá phân đoạn `YOLO11n-seg` (IoU, Dice, Boundary F1) | `reports/YOLO_SEGMENTATION_EVALUATION.md`, `outputs/yolo_seg_test_summary.json`, `reports/charts/yolo_seg_success.png`, `reports/charts/yolo_seg_failures.png` | **VERIFIED** | Đã đo trên `1.996` crops Test (`IoU Median=0.8054`, `Mean=0.5466`, mask rỗng `31.91%`) và `161` ảnh gốc (`78.88%`). |
| Độ chính xác end-to-end `YOLO11n-seg + SoftVotingTop3` | `reports/END_TO_END_RIPENESS_EVALUATION.md`, `outputs/end_to_end_ripeness_test.json`, `reports/charts/confusion_matrix_end_to_end_ripeness.png` | **VERIFIED** | Đã đo trên `1.996` crops Test (`Acc=0.9072` / `Macro-F1=0.8723` trên `1.358` mẫu chấp nhận; `Acc=0.6172` trên toàn bộ mẫu). |
| Tập Test độc lập cho `EfficientNet-B0` (`Fresh`/`Rotten`) | *Chưa có* (`data/deep_quality_cls/` mới có `train`/`val`) | **MISSING** | Cần thu thập thêm ít nhất 2–4 trái/video mới chưa từng tham gia Train/Val. |
| Bảng Ablation Study (69 đặc trưng, inpaint, ensemble) | `reports/ABLATION_STUDY.md`, `outputs/ablation_study_results.json`, `reports/charts/ablation_features.png` | **VERIFIED** | Đã hoàn thành trên tập Validation (`69` đặc trưng đạt `0.9092`, `INPAINT_TELEA` đổi nhãn `8/866` mẫu). |
| Độ trễ pipeline trước tinh gọn (P50/P95 từng bước) | `reports/PIPELINE_LATENCY_EVALUATION.md`, `outputs/pipeline_latency_v2.json`, `reports/charts/pipeline_latency_breakdown.png` | **VERIFIED** | Thực nghiệm lịch sử, đã đo 30 lượt (`48.42 ms` cho 2 model DL; `450.28 ms` toàn bộ pipeline). |
| Độ bền vững pipeline camera trên nhiễu tổng hợp | *Chưa có* (`outputs/robustness_results.json` là của pipeline truyền thống) | **OUTDATED** | Chưa chạy lại benchmark nhiễu tổng hợp cho pipeline camera. |

## Đối chiếu ứng dụng cuối

Xem [FINAL_EXPERIMENTAL_RESULTS.md](FINAL_EXPERIMENTAL_RESULTS.md) cho phân đoạn fine-tuned, độ chín end-to-end, chất lượng Val video và benchmark camera 30 lượt. Các script benchmark lịch sử có detector khuyết tật không còn chạy được với mã detector hiện tại. Các file `outputs/` là kết quả cục bộ, không nằm trong Git.

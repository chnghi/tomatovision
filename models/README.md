# Checkpoints chính thức (v3)

Tải đủ 3 tệp checkpoint tại Google Drive (`models/`):
https://drive.google.com/drive/folders/16ZXit0nHqIGlbu9c19pEOlmdYSuUcHln

| Tệp checkpoint | Dung lượng | SHA-256 | Vai trò |
|---|---:|---|---|
| `yolo11n-seg-tomato.pt` | 5,99 MB (5,71 MiB) | `1e381f157c7664cab0823ad4e805da7a2ae9c8f9ce24c0b75017c478405f5262` | Phân đoạn nhiều quả v2 (`0: tomato`, `conf=0,35`, diện tích `0,5%–90%`) |
| `ripeness_best_model.joblib` | 8,21 MB (7,83 MiB) | `fbe7de13dcd2220eca1f5119dc1f9be6d1790c802e6902b5e29bf93f041e51b7` | Phân loại độ chín 3 lớp v3 (`SoftVote_HGB_SVM`, 76 đặc trưng, `class_scales` cho `SEMI_RIPE`) |
| `quality_deep_best.pt` | 16,34 MB (15,59 MiB) | `f9220fc230c56fa9249b0fa096fdac5befbf57add401603d755ee05db39eda87` | Phân loại chất lượng v3 (`EfficientNet-B0 320×320`), Re-ID `1280-dim` & giải thích `Multi-Scale Grad-CAM++` |

Kiểm tra nhanh SHA-256 trên Windows PowerShell:

```powershell
Get-FileHash models\*.pt, models\*.joblib -Algorithm SHA256
```

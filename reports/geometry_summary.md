# Báo cáo thực nghiệm Hình học 2D (TV-04)

## 1. Kiểm chứng trên mask hình học chuẩn và độ nhạy theo độ phân giải (resize)

| experiment        |   size_px |   gt_diameter_px |   measured_diameter_px |   diameter_rel_err_pct |   gt_area_px |   measured_area_px |   circularity |   eccentricity |   solidity |   gt_eccentricity |   eccentricity_abs_err |
|:------------------|----------:|-----------------:|-----------------------:|-----------------------:|-------------:|-------------------:|--------------:|---------------:|-----------:|------------------:|-----------------------:|
| synthetic_circle  |        64 |           40.000 |                 40.006 |                  0.014 |     1256.637 |           1257.000 |         0.867 |          0.000 |      0.974 |           nan     |                nan     |
| synthetic_ellipse |        64 |           35.889 |                 36.807 |                  2.558 |     1011.593 |           1064.000 |         0.809 |          0.794 |      0.980 |             0.793 |                  0.001 |
| synthetic_circle  |       128 |           80.000 |                 79.988 |                  0.015 |     5026.548 |           5025.000 |         0.887 |          0.000 |      0.986 |           nan     |                nan     |
| synthetic_ellipse |       128 |           71.777 |                 72.743 |                  1.346 |     4046.371 |           4156.000 |         0.816 |          0.794 |      0.984 |             0.793 |                  0.001 |
| synthetic_circle  |       256 |          162.000 |                161.925 |                  0.046 |    20611.989 |          20593.000 |         0.892 |          0.000 |      0.992 |           nan     |                nan     |
| synthetic_ellipse |       256 |          143.555 |                144.450 |                  0.624 |    16185.485 |          16388.000 |         0.825 |          0.793 |      0.993 |             0.793 |                  0.000 |
| synthetic_circle  |       512 |          326.000 |                325.977 |                  0.007 |    83468.975 |          83457.000 |         0.896 |          0.000 |      0.996 |           nan     |                nan     |
| synthetic_ellipse |       512 |          287.110 |                287.978 |                  0.302 |    64741.941 |          65134.000 |         0.817 |          0.794 |      0.995 |             0.793 |                  0.000 |

## 2. So sánh trên tập Validation Laboro (ROI chuẩn vs phân đoạn tự động)

- Số mẫu đánh giá: 80 (hợp lệ phân đoạn tự động: 80/80)
- Sai số đường kính tương đương trung bình (MAE): 31.10 px (11.59%)
- Sai số Circularity trung bình (MAE): 0.258
- Sai số Solidity trung bình (MAE): 0.065

Lưu ý: Kết quả đo trên hình chiếu 2D; không quy đổi sang cm nếu chưa có vật chuẩn hiệu chuẩn `px_per_cm`.
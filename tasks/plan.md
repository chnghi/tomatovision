# Kế hoạch triển khai hệ thống TomatoVision

> **Phạm vi:** Tài liệu ghi nhận toàn bộ kế hoạch từ giai đoạn 1 (29/11/2026) tới bản hoàn thiện cuối ngày 27/12/2026 (bản nâng cấp v3: YOLO11n-seg v2, độ chín 76 đặc trưng + `SoftVote_HGB_SVM`, chất lượng `EfficientNet-B0 320×320`, Hungarian + Re-ID gallery, Multi-Scale Grad-CAM++ kèm viền `CIELAB ΔE`, kiểm định 2 video CVAT và stress-test NeSTCount). Chi tiết vận hành hiện tại xem [README](../README.md).

**Đề tài:** Xây dựng hệ thống đánh giá và phân loại chất lượng ngoại quan của trái cà chua  
**Môn học:** Xử lý ảnh số  
**Ngày cập nhật:** 27/12/2026  
**Trạng thái:** Đã hoàn tất triển khai bản v3, rà soát toàn bộ mã nguồn, dọn dữ liệu trung gian/Augment không dùng, kiểm định 2 video độc lập có ground truth CVAT và stress-test NeSTCount; 112/112 test backend, ESLint và build frontend đều pass.

## 1. Tổng quan hệ thống

Xây dựng hệ thống đánh giá chất lượng ngoại quan của trái cà chua từ ảnh bằng các kỹ thuật xử lý ảnh số truyền thống kết hợp Support Vector Machine (SVM). Hệ thống thu nhận ảnh từ bộ dữ liệu, ảnh tải lên hoặc ảnh chụp bằng camera; thực hiện tiền xử lý, phân đoạn, xử lý hình thái học, trích xuất đặc trưng và hiển thị kết quả trên ứng dụng web.

### 1.1. Phạm vi và kết quả đầu ra

| Tiêu chí | Kết quả cần có | Giới hạn |
|---|---|---|
| Độ chín | Chưa chín, đang chín, chín; thống kê đặc trưng màu | Nhãn theo dữ liệu huấn luyện; không đồng nhất Mature với Ripe khi chưa kiểm chứng |
| Kích thước | Diện tích (px²), đường kính tương đương (px), kích thước hai trục (px) | Chỉ quy đổi sang cm/cm² và phân cỡ nhỏ/vừa/lớn khi có hiệu chuẩn, ngưỡng phù hợp |
| Hình dạng | Circularity, Eccentricity, Solidity; nhận xét độ tròn/độ đều | Đánh giá hình chiếu 2D, không suy ra hình dạng 3D hoặc chất lượng thương mại tuyệt đối |
| Bề mặt | Phân loại Fresh/Rotten (tươi/hư thối theo nhãn); khoanh vùng nghi ngờ bất thường và tỷ lệ diện tích | Không đồng nhất Reject với Rotten; không có mask khuyết tật chuẩn được xác nhận; tỷ lệ chỉ trên phần quả nhìn thấy |

Trọng tâm: kiểm định một trái cà chua sau thu hoạch trên nền tương đối đơn giản, ánh sáng ổn định. Ảnh nhiều trái và nền tự nhiên dùng để thực nghiệm riêng, không cam kết tách chính xác mọi trái bị che khuất. Nếu ảnh không phù hợp hoặc không tách được đối tượng, báo cho người dùng thay vì trả kết quả giả.

- Bắt buộc: tiền xử lý, phân đoạn một trái, hình thái học, ba mức độ chín, chỉ số hình học 2D, phân loại chất lượng bề mặt, hiển thị ảnh trung gian và kết quả.
- Ưu tiên sau lõi: khoanh vùng nghi ngờ khuyết tật, chụp ảnh từ camera điện thoại.
- Mở rộng nếu đủ thời gian: hiệu chuẩn kích thước thực, phân đoạn nhiều trái trên nền phức tạp, quét nhiều góc, xử lý liên tục. Không triển khai 3D trong phạm vi hiện tại.

Không đánh giá chất lượng bên trong, độ an toàn thực phẩm, khối lượng hoặc phần bề mặt bị khuất. Không tự đặt chuẩn thương mại từ dữ liệu chưa có nhãn tương ứng. Các mức đánh giá hình dạng hoặc kích cỡ nếu bổ sung phải ghi rõ là quy tắc thực nghiệm của nhóm, không phải tiêu chuẩn chính thức.

## 2. Dữ liệu nghiên cứu

### 2.1. Kết quả kiểm kê ngày 29/11/2026

| Nguồn | Số tệp ảnh | Kết quả chính |
|---|---:|---|
| [Laboro Tomato](https://github.com/laboroai/LaboroTomato) | 804 | Train 643 ảnh/7.781 đối tượng; Test 161 ảnh/1.996 đối tượng; tất cả 9.777 nhãn dạng Polygon. Không thiếu ảnh được tham chiếu, không lỗi tham chiếu, không trùng SHA-256 trong hoặc giữa Train/Test |
| [Tomato Fruits Dataset](https://data.mendeley.com/datasets/x4s2jz55dx/1) | 4.800 | Two Classes và Three Classes mỗi tập 2.400 tệp; ảnh 640 × 480; 1.559 nội dung trùng giữa hai tập; mỗi bài toán có 3 nhóm xung đột nhãn tương ứng |
| [Tomato Maturity Detection and Quality Grading](https://data.mendeley.com/datasets/s42kpg8h37/1) | 12.986 | 2.986 ảnh gốc, 10.000 ảnh tăng cường; không phát hiện xung đột nhãn SHA-256 trong từng bài toán ảnh gốc |
| Tổng | 18.590 | 0 ảnh lỗi khi đọc; 1.631 nhóm trùng SHA-256, 3.313 bản sao dư; 15.277 nội dung tệp khác nhau toàn bộ |

Số liệu lấy từ kết quả chạy `audit_dataset.py`, `check_duplicate.py`, `check_labels.py`, `check_conflict.py` và quan sát `preview_dataset.py`. SHA-256 chỉ phát hiện trùng byte, không xác nhận các ảnh khác nhau là các mẫu độc lập. Chưa có mã định danh từng trái, chưa kiểm tra hết ảnh gần trùng hay độ chính xác hình học của Polygon. Không coi ảnh tăng cường là ảnh độc lập.

**Laboro – quy đổi nhãn độ chín:**

| Nhãn gốc | Nhãn thống nhất | Train | Test | Tổng |
|---|---|---:|---:|---:|
| `b_green`, `l_green` | Chưa chín | 5.134 | 1.316 | 6.450 |
| `b_half_ripened`, `l_half_ripened` | Đang chín | 1.317 | 339 | 1.656 |
| `b_fully_ripened`, `l_fully_ripened` | Chín | 1.330 | 341 | 1.671 |
| Tổng | | 7.781 | 1.996 | 9.777 |

Tiền tố `b_`, `l_` được lưu lại trong metadata; không dùng làm nhãn kích thước vật lý.

**Tomato Fruits – Three Classes:**

| Nhãn | Tệp ban đầu | Nội dung khác nhau trong lớp | Còn lại sau loại nhóm xung đột |
|---|---:|---:|---:|
| Reject | 800 | 669 | 666 |
| Ripe | 800 | 800 | 797 |
| Unripe | 800 | 93 | 93 |
| Tổng | 2.400 | 1.562 | 1.556 |

Các số còn lại là theo kiểm tra SHA-256, trước lọc chất lượng, ảnh gần trùng hoặc nhóm cùng trái. Two Classes có cùng 1.556 nội dung còn lại tính theo từng lớp sau loại xung đột (Healthy 890, Reject 666); không cộng hai tập để tăng số mẫu.

**Maturity & Quality – phân bố:**

| Nhóm | Nhãn | Ảnh gốc | Khác nhau trong lớp gốc | Tăng cường |
|---|---|---:|---:|---:|
| Maturity | Immature | 500 | 433 | 2.000 |
| Maturity | Mature | 500 | 498 | 2.000 |
| Quality | Fresh | 1.350 | 1.350 | 3.000 |
| Quality | Rotten | 636 | 636 | 3.000 |
| Tổng | | 2.986 | 2.917 | 10.000 |

### 2.2. Vai trò từng bộ dữ liệu

| Nguồn | Vai trò chính | Cách sử dụng |
|---|---|---|
| Tomato Fruits | Tiền xử lý, phân đoạn một trái, hình học và thử nghiệm bề mặt | Ưu tiên Three Classes đã loại trùng/xung đột; Two Classes chỉ dùng cho bài toán Healthy/Reject riêng nếu cần, không làm tập kiểm thử độc lập |
| Laboro | Huấn luyện/đánh giá độ chín 3 mức; đánh giá phân đoạn | Dùng Polygon tách ROI khi chuẩn bị dữ liệu; giữ nguyên Test của tác giả; đánh giá riêng trường hợp có ROI chuẩn và phân đoạn tự động |
| Quality Grading – Original | Huấn luyện và đánh giá mô hình Fresh/Rotten | Lọc ảnh một trái hoặc ảnh có nhãn từng trái được xác nhận; không tự gán nhãn cấp ảnh cho mọi quả trong ảnh nhiều trái |
| Maturity Detection – Original | Kiểm thử bổ sung trên nền tự nhiên | Chỉ tính chỉ số phân loại chéo nếu định nghĩa nhãn tương thích; nếu không, chỉ báo cáo định tính hoặc bài toán hai lớp riêng |
| Augment Dataset | Dự phòng | Chưa sử dụng trong baseline; chỉ dùng cho Train nếu truy được ảnh nguồn hoặc tạo tăng cường từ Train sau khi chia dữ liệu |

### 2.3. Quy tắc chuẩn bị và phân chia

- Giữ `data/raw/` nguyên vẹn. Không xóa ảnh gốc; loại trùng, xung đột và mẫu không phù hợp bằng danh sách đường dẫn (manifest CSV).
- Mỗi dòng manifest ghi nguồn, đường dẫn tương đối, nhãn gốc/nhãn chuẩn, SHA-256, mã ảnh nguồn/nhóm (nếu biết), split, trạng thái sử dụng và lý do loại. Laboro thêm `image_id`, `annotation_id` khi tạo mẫu từng trái.
- Laboro giữ Test 161 ảnh, chia Train 643 ảnh thành train/val theo ảnh nguồn (dự kiến 80/20); không chia ngẫu nhiên từng quả từ cùng ảnh sang các tập khác nhau. ROI và biến thể từ một ảnh luôn cùng split. Giữ Test khóa; nếu phát hiện gần trùng giữa Train/Test, loại hoặc cách ly mẫu Train liên quan và ghi rõ.
- Quality Grading gốc: sau lọc và loại trùng, chia train/val/test dự kiến 70/15/15, phân tầng theo nhãn và nhóm ảnh cùng nguồn/trái nếu biết. Cố định seed 42; nếu không xác định được nhóm, kiểm tra gần trùng và ghi giới hạn. Tomato Fruits khi cần huấn luyện cũng theo quy tắc này, chia nhất quán hai cách tổ chức nhãn.
- Dùng SHA-256 kiểm tra chồng lấn giữa các split và kiểm tra gần trùng bằng hash cảm nhận (pHash/dHash) kết hợp xem mẫu; không tự loại mọi cặp gần giống. Kiểm tra thêm các ảnh chụp liên tiếp theo tên/thời gian nếu có. Không tuyên bố đã loại hết rò rỉ dữ liệu khi chưa xác minh mã từng trái.
- Chỉ học tham số chuẩn hóa, cân bằng lớp, ngưỡng và SVM trên Train; dùng Validation chọn phương pháp. Test chỉ dùng sau khi chốt mô hình. Nếu dùng kiểm thử chéo, không điều chỉnh mô hình theo tập kiểm thử đó.

## 3. Kiến trúc và phương pháp

### 3.1. Công nghệ

- Frontend: React, TypeScript, Vite, Tailwind CSS; biểu đồ đơn giản, có thể dùng Recharts nếu cần.
- Backend: Python 3.11, FastAPI, Uvicorn; REST API, Swagger UI; Vite proxy khi phát triển.
- Xử lý ảnh: OpenCV, NumPy, Scikit-image, Pillow; SVM: Scikit-learn (`Pipeline`, `StandardScaler`, `SVC`), Joblib; thực nghiệm: Matplotlib, Pandas.
- Kiểm thử: Pytest, ESLint, TypeScript build; CI: GitHub Actions. Chưa cần database, đăng nhập, Docker hoặc kiến trúc nhiều dịch vụ.
- Code, comment và giao diện tiếng Việt khi phù hợp; đặt tên ngắn gọn, giữ thuật ngữ kỹ thuật chuẩn. README tiếng Anh phục vụ Portfolio.

### 3.2. Luồng xử lý

```mermaid
flowchart TD
    A[Ảnh tải lên hoặc camera] --> FE[React]
    FE -->|REST API| API[FastAPI]
    API --> B[Tiền xử lý]
    B --> C[Phân đoạn và hình thái học]
    C --> K{Tách được quả?}
    K -->|Không| ERR[Thông báo không đủ điều kiện]
    K -->|Có| D1[Đặc trưng màu và SVM độ chín]
    K -->|Có| D2[Chỉ số kích thước và hình dạng 2D]
    K -->|Có| D3[Đặc trưng kết cấu và SVM chất lượng]
    K -->|Có| D4[Khoanh vùng nghi ngờ bất thường]
    D1 --> E[Tổng hợp kết quả và ảnh trung gian]
    D2 --> E
    D3 --> E
    D4 --> E
    E --> FE
    ERR --> FE
    DS[Manifest dữ liệu sạch] --> TR[Huấn luyện và đánh giá offline]
    TR --> D1
    TR --> D3
```

### 3.3. Phương pháp và cách kiểm chứng

| Công đoạn | Phương pháp dự kiến | Cách đánh giá |
|---|---|---|
| Tiền xử lý | Resize giữ tỷ lệ; Gaussian/Median; CLAHE kênh L* tùy chọn; nhận diện vùng chói | So sánh có/không tiền xử lý trên cùng mẫu, ảnh trung gian và kết quả phân đoạn; giữ ảnh màu gốc để đối chiếu |
| Phân đoạn | HSV/Lab, Otsu trên kênh phù hợp; Opening, Closing, Fill Holes, contour/connected components | IoU, Dice với mask Polygon Laboro; phân biệt ROI chuẩn và toàn ảnh; bổ sung mẫu nền đơn giản có mask thủ công nếu khả thi |
| Độ chín | Histogram HSV/Lab, thống kê màu trong mask; baseline ngưỡng màu và SVM Linear/RBF, Polynomial nếu còn thời gian | Accuracy, macro-F1, Precision/Recall từng lớp, Confusion Matrix trên Test Laboro; đo cả ROI chuẩn và pipeline tự động nếu đủ điều kiện |
| Hình học | Area, Perimeter, Equivalent Diameter, Circularity, Eccentricity, Solidity, trục dài/ngắn | Kiểm tra mask hình học biết trước; so với mask chuẩn khi có; phân tích độ nhạy theo resize; sai số cm chỉ khi có vật chuẩn |
| Chất lượng | Đặc trưng màu, GLCM (Contrast, Homogeneity, Energy, Correlation; LBP nếu cần) và SVM Linear/RBF | Accuracy, macro-F1, Recall lớp Rotten, Confusion Matrix; ghi rõ mẫu một trái và các trường hợp bị loại |
| Vùng nghi ngờ lỗi | Phân ngưỡng màu/độ sáng cục bộ trong mask, loại chói và nhiễu nhỏ; tính tỷ lệ | Quan sát ảnh overlay và báo cáo sai lệch; chỉ tính IoU/Dice vùng lỗi nếu có mask lỗi gán thủ công phù hợp |

SVM độ chín và SVM chất lượng là hai mô hình riêng. Không dùng một nhãn SVM để suy ra đồng thời cả bốn tiêu chí. Không tự gán nhãn pixel khuyết tật từ nhãn Fresh/Rotten.

**Công thức cơ bản:** diện tích chiếu A = số pixel foreground; đường kính tương đương D = sqrt(4A/pi); Circularity = 4πA/P² (P > 0); Eccentricity = sqrt(1 - b²/a²) với a ≥ b > 0; Solidity = A/A_hull; tỷ lệ vùng nghi ngờ = 100 × số pixel vùng nghi ngờ nằm trong mask / số pixel mask quả. Nếu có hệ số s = px/cm hợp lệ tại cùng mặt phẳng chụp, D_cm = D/s và A_cm² = A/s². Nếu resize phải quy đổi lại tọa độ hoặc hệ số. Diện tích là diện tích hình chiếu, không phải diện tích bề mặt toàn quả.

Không mặc định dùng ngưỡng kích cỡ 5,5 cm/7 cm của kế hoạch cũ khi chưa có căn cứ. Tròn đều/tương đối đều/không đều chỉ là nhãn mô tả nếu đã xác định ngưỡng trên Validation, không mặc định quả thuôn dài là quả lỗi.

### 3.4. Giao diện kết nối tối thiểu

Các module nhận ảnh màu BGR `uint8` của OpenCV; mask `uint8` 0/255 cùng kích thước ảnh xử lý. Thống nhất tọa độ, scale và quy tắc ROI trước khi code; Pillow/Matplotlib chuyển RGB khi hiển thị. Các hàm chỉ là hợp đồng dự kiến, nhóm chốt tại đầu giai đoạn:

| Module | Hàm chính | Đầu ra |
|---|---|---|
| `preprocess.py` | `tien_xl(img)` | Ảnh xử lý, scale, mask chói, ảnh trung gian |
| `segmentation.py` | `phan_doan(img)` | Mask quả và thông tin phát hiện/không phát hiện |
| `geometry.py` | `hinh_hoc(mask, px_per_cm=None)` | Chỉ số hình học, đơn vị và thông tin hiệu chuẩn |
| `ripeness.py` | `dac_trung_mau(img, mask)`, `du_doan_do_chin(...)` | Vector màu, nhãn độ chín |
| `defects.py` | `vung_nghi_loi(img, mask, mask_choi)` | Mask vùng nghi ngờ, tỷ lệ |
| `quality.py` | `dac_trung_be_mat(img, mask)`, `du_doan_chat_luong(...)` | Vector bề mặt, nhãn chất lượng |
| `pipeline.py` | `phan_tich(img, px_per_cm=None)` | Kết quả tổng hợp, ảnh trung gian và cảnh báo |

REST API: giữ `GET /`, `GET /api/v1/health`; bổ sung `POST /api/v1/analyze` (multipart ảnh và tham số hiệu chuẩn tùy chọn). Trả JSON có trạng thái, kết quả 4 tiêu chí, đơn vị, cảnh báo và ảnh trung gian (PNG mã hóa base64 hoặc cơ chế tương đương thống nhất). Ảnh không hợp lệ trả lỗi rõ ràng; chưa có model hoặc hiệu chuẩn thì báo chưa khả dụng. Chỉ nhận file ảnh giới hạn dung lượng/kích thước do nhóm chốt; không lưu ảnh người dùng mặc định. Không gọi model huấn luyện trong API.

## 4. Cấu trúc thư mục

```text
TomatoVision/
├── backend/
│   ├── app/main.py              # FastAPI, endpoint kiểm định
│   ├── vision/
│   │   ├── preprocess.py
│   │   ├── segmentation.py
│   │   ├── geometry.py
│   │   ├── ripeness.py
│   │   ├── defects.py
│   │   ├── quality.py
│   │   └── pipeline.py
│   ├── tests/                   # test_api.py và test từng module
│   └── requirements.txt
├── frontend/                    # React + TypeScript + Vite + Tailwind
│   └── src/                     # App.tsx, components/, services/
├── scripts/
│   ├── audit_dataset.py         # Đã chạy
│   ├── check_duplicate.py       # Đã chạy
│   ├── check_labels.py          # Đã chạy
│   ├── check_conflict.py         # Đã chạy
│   ├── preview_dataset.py       # Đã chạy
│   ├── prepare_dataset.py       # Manifest, chia dữ liệu
│   ├── eval_segmentation.py
│   ├── train_ripeness.py
│   ├── train_quality.py
│   └── evaluate.py              # Tổng hợp số liệu
├── data/
│   ├── README.md                # Nguồn, điều khoản, hướng dẫn chuẩn bị
│   ├── raw/                     # Ba Dataset gốc, không commit
│   └── splits/                  # Manifest sinh tự động, không commit mặc định
├── models/                      # Mô hình sinh sau huấn luyện
├── outputs/                     # Ảnh minh họa sinh tự động
├── reports/                     # Kết quả thực nghiệm và tài liệu
├── tasks/                       # plan.md, todo.md
├── .github/workflows/ci.yml
├── .gitattributes
├── .gitignore
└── README.md
```

Cây trên là cấu trúc mục tiêu, không khẳng định mọi file đã được tạo. `backend/vision/` giữ độc lập với FastAPI để dễ chạy thực nghiệm. Dữ liệu, môi trường ảo, node_modules và kết quả lớn không đưa lên GitHub. Chỉ công bố dữ liệu mẫu/nhãn/mô hình nếu điều khoản nguồn cho phép.

## 5. Phân công ba thành viên (đề xuất)

Chia theo ba nhóm thuật toán chạy song song, không chia tuần tự thành dữ liệu → tất cả thuật toán → giao diện. Mỗi thành viên chịu trách nhiệm module, kiểm thử và thực nghiệm của mình, đồng thời tham gia một phần tích hợp web. Tỷ lệ đóng góp mục tiêu khoảng 1/3 mỗi người, chưa phải tỷ lệ đánh giá thực tế. Đánh giá lại theo kết quả, độ khó và thời gian; không mặc định ba task là khối lượng bằng nhau.

| Thành viên | Phần nghiên cứu và triển khai | Phần tích hợp/đầu ra | Task |
|---|---|---|---|
| Châu Hữu Nghị | Chuẩn bị dữ liệu; tiền xử lý, phân đoạn và hình thái học | Pipeline, FastAPI; thực nghiệm IoU/Dice và tác động tiền xử lý | TV-01–03 |
| Trần Hữu Lộc | Đặc trưng hình học; đặc trưng màu và SVM độ chín | React nhập ảnh và hiển thị hình học/độ chín; thực nghiệm hình học, Confusion Matrix độ chín | TV-04–06 |
| Lê Bá Tâm | Khoanh vùng bất thường; đặc trưng kết cấu và SVM chất lượng | React kết quả bề mặt/ảnh trung gian; tổng hợp thực nghiệm, kiểm thử tích hợp | TV-07–09 |

Nghị cung cấp sớm quy ước img/mask, manifest và mẫu mask để Lộc/Tâm có thể phát triển trước khi phân đoạn hoàn tất. Lộc/Tâm sử dụng mask chuẩn hoặc mask kiểm thử tạm thời khi phát triển, không coi đó là kết quả phân đoạn tự động. Mỗi người tự chạy thực nghiệm và viết phần báo cáo thuật toán mình phụ trách. Cả nhóm hỗ trợ hiệu chuẩn hoặc gán mask mẫu nếu cần; ưu tiên lõi, cắt tính năng mở rộng khi quá tải.

## 6. Tiến độ và mốc kiểm tra

| Mốc nội bộ đề xuất | Kết quả cần đạt |
|---|---|
| 29/11–05/12 | Chốt phạm vi, phân công, hợp đồng img/mask, manifest và split; tiền xử lý/phân đoạn baseline; hình học, đặc trưng màu và bề mặt chạy trên mask mẫu; chuẩn bị nội dung báo cáo tiến độ |
| 06/12–12/12 | Hoàn thành SVM baseline độ chín và chất lượng; thực nghiệm Validation; đo phân đoạn và hình học; có API kiểm định và giao diện tải ảnh sơ bộ |
| 13/12–18/12 | Tích hợp đủ 4 tiêu chí, kiểm thử ảnh thực tế, khóa mô hình và chạy Test; xuất bảng/biểu đồ, chuẩn bị báo cáo và demo |
| 19/12–20/12 | Sửa lỗi quan trọng, hoàn thiện tài liệu, chạy thử thuyết trình, hợp nhất phiên bản ổn định |
| 21/12 | Báo cáo cuối kỳ lần 3 |

Chỉ ngày 21/12 được xác định là hạn báo cáo cuối theo thông tin hiện có; các mốc còn lại là kế hoạch nội bộ. Ngày chính thức của lần báo cáo 1 và 2 cần đối chiếu lịch giảng viên; mỗi mốc báo cáo phải có sản phẩm và số liệu thật đã hoàn thành.

### Trạng thái hiện tại (27/12/2026)

- [x] Khởi tạo repository, chuẩn hóa dữ liệu 3 bộ nguồn (`data/splits/`), kiểm thử tự động và CI (`main`, `develop`, `big-update`).
- [x] Huấn luyện và chốt đúng 3 checkpoint triển khai chính thức v3 trong `models/`: `yolo11n-seg-tomato.pt` v2 (`~6,0 MB`), `ripeness_best_model.joblib` v3 (`~8,2 MB`, 76 đặc trưng, `SoftVote_HGB_SVM` + `class_scales`), `quality_deep_best.pt` v3 (`~16,3 MB`, `EfficientNet-B0 320×320`, `weights_only=True`).
- [x] Hoàn thiện luồng **Đánh giá Video nhiều quả**: `backend/vision/video_eval.py` (`IoUTracker` Hungarian + **Re-ID lost gallery** trên embedding `1280-dim` chuẩn hóa L2, suy luận theo batch, lấy mẫu đều `cap.grab` và nhánh fallback WebM không cắt cụt thời lượng, quy tắc chất lượng `Rotten`/`Fresh`/`UNCERTAIN`), `_DEEP_QUALITY_LOCK` & `_YOLO_LOCK`, Multi-Scale Grad-CAM++ nhân trọng số `p_rotten` kèm viền vàng `CIELAB ΔE`, nén bằng chứng JPEG quality 82 (tối đa 2 mốc/quả hư), hỗ trợ hiệu chuẩn kích thước thực bằng ArUco trong `geometry.py`.
- [x] API FastAPI hiện hành: `GET /api/v1/health`, `POST /api/v1/analyze-frame` (`max_size=400`, crop `160 px`, giới hạn 10 MB), `POST /api/v1/analyze-video` (stream chunk 1 MB, giới hạn 200 MB), CORS cấu hình qua `TOMATOVISION_CORS_ORIGINS`, `_MODELS_LOCK` an toàn đa luồng.
- [x] Giao diện React ([VideoEvalPanel.tsx](../frontend/src/VideoEvalPanel.tsx)): quay camera không giới hạn thời gian, tự động phát video tải lên kèm **Track ID xuyên suốt** không phần trăm, tách màu/bộ đếm cho `Tươi` / `Hư hỏng` / `Chưa rõ`, tự bỏ khung trễ (`> 0,65s`), xóa khung khi tua, reset bộ lọc khi đổi video, khóa trạng thái `Hư hỏng` chống nhấp nháy và tải ảnh bằng chứng JPG.
- [x] Thực nghiệm đối chứng tham số (`reports/VIDEO_UPGRADE_EXPERIMENTS.md`), đánh giá 2 video độc lập có ground truth CVAT (`video_tong_hop.mp4`, `Video_ca_chua_hu.mp4`), stress-test NeSTCount (`tomato_01/02`) và đối chứng 3 backbone chất lượng (`reports/FINAL_EXPERIMENTAL_RESULTS.md`).
- [x] Dọn dẹp `data/` (gỡ `Augment Dataset`, `Two Classes` trùng lặp và các thư mục crop/YOLO trung gian không dùng khi chạy hệ thống, giữ nguyên dữ liệu gốc, `data/splits/` và `data/external/`).
- [x] Kiểm thử: `pytest backend/tests` đạt **112/112 passed**, `npm run lint` và `npm run build` sạch lỗi; báo cáo Word cục bộ đồng bộ (`*.docx` nằm trong `.gitignore`).

Quản lý công việc: `main` là bản ổn định, `develop` là nhánh tích hợp, `feature/tv-XX-*` cho từng task. Tạo Issue theo `todo.md`, review PR vào develop, CI xanh trước merge. Không push dữ liệu gốc. Không đưa MSSV hoặc thông tin cá nhân không cần thiết vào repository public. Tỷ lệ đóng góp và kết quả chỉ công bố theo thực tế.

## 7. Rủi ro và giới hạn

| Rủi ro | Mức | Xử lý |
|---|---|---|
| Ảnh trùng, gần trùng, ảnh cùng trái hoặc ảnh tăng cường sang Test | Cao | Manifest, hash, nhóm theo ảnh nguồn/trái nếu biết, cách ly Test, báo giới hạn còn lại |
| Nhãn xung đột hoặc không tương thích giữa nguồn | Cao | Loại nhóm xung đột; giữ định nghĩa nhãn từng bài toán, không gộp tùy ý |
| Lá cây giống màu quả xanh; nhiều trái che lấp | Cao | Nền kiểm soát là phạm vi chính; đo riêng trên ROI/ảnh toàn cảnh, báo lỗi phân đoạn |
| Phản xạ sáng, bóng đổ, thay đổi màu | Cao | Mask chói, thử CLAHE có/không, không làm mất thông tin màu; hướng dẫn ánh sáng đều |
| Mất cân bằng lớp | Cao | Phân tầng, thử class_weight trên Train; báo macro-F1, Recall từng lớp |
| Chưa có nhãn mask lỗi, kích thước vật lý, độ đồng đều chuẩn | Cao | Chỉ số 2D, vùng nghi ngờ; gán mask/đo vật chuẩn trên mẫu riêng nếu khả thi; không cam kết độ chính xác chưa đo |
| Quality Grading ảnh nhiều trái, nhãn cấp ảnh | Cao | Lọc/kiểm tra thủ công ảnh một trái; giữ ảnh nhiều trái ngoài bài toán từng quả nếu không có nhãn phù hợp |
| Điện thoại không cấp quyền camera qua HTTP mạng nội bộ | Trung bình | Dùng tải ảnh làm phương án bắt buộc; thử HTTPS/secure context hoặc chụp bằng camera rồi tải ảnh |
| Thời gian ngắn, tích hợp chậm | Cao | Làm song song theo hợp đồng module; ưu tiên MVP; loại phần mở rộng trước khi cắt thực nghiệm |

## 8. Điều kiện hoàn thành

- Có dữ liệu sạch tái lập được; số mẫu và quy tắc chia được ghi trong báo cáo.
- Hệ thống tải ảnh một trái, phân đoạn và hiển thị kết quả 4 tiêu chí, ảnh trung gian; trường hợp không hợp lệ có cảnh báo.
- Có thực nghiệm phân đoạn, hình học, phân loại độ chín và chất lượng; không đặt trước Accuracy/IoU khi chưa chạy.
- Chạy được backend/frontend theo README; pytest, lint, build và CI thành công. CI không cần tải bộ dữ liệu lớn hay huấn luyện model.
- Báo cáo và demo nêu rõ đóng góp từng người, nguồn dữ liệu, phương pháp, kết quả thực tế, hạn chế và hướng phát triển.

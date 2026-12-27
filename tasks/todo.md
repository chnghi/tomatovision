Danh sách công việc chi tiết: TomatoVision

> **Phạm vi:** Theo dõi tiến độ toàn dự án (phần 1–5 là kế hoạch gốc giai đoạn đầu; mục 7–9 ghi nhận bản nâng cấp cuối, bản v3 và đợt rà soát toàn diện ngày 24–27/12/2026). Xem hướng dẫn vận hành mới nhất tại [README](../README.md).
Cập nhật: 27/12/2026
Kế hoạch liên quan: tasks/plan.md
Trạng thái: Đã hoàn tất hệ thống v3, kiểm định 2 video độc lập có ground truth CVAT + stress-test NeSTCount, rà soát khắc phục toàn bộ lỗi code/UI và tối ưu dữ liệu; 112/112 test backend, ESLint và build frontend đều pass.
0. Công việc chung và tiến độ hiện tại
- [x] Khởi tạo GitHub, main/develop, README, .gitignore, .gitattributes.
- [x] Khởi tạo Python 3.11, FastAPI, React + TypeScript + Vite + Tailwind CSS.
- [x] Kiểm tra API health, Swagger, ESLint, build và CI cơ bản.
- [x] Tải và tổ chức ba Dataset trong data/raw/.
- [x] Chạy audit_dataset.py, check_duplicate.py, check_labels.py, check_conflict.py, preview_dataset.py.
- [ ] Kiểm tra nút kết nối Frontend–Backend; xác nhận CI Badge và quyền tham gia repository.
- [ ] Nhóm thống nhất phạm vi, phân công, lịch báo cáo lần 1 và 2.
- [ ] Chốt quy ước BGR uint8, mask 0/255, kích thước ảnh, scale và hợp đồng kết quả.
- [x] Thống nhất bỏ qua GitHub Issues, Labels và Projects ở giai đoạn này; theo dõi công việc bằng plan.md, todo.md và các nhánh Git.
1. Phân công và nguyên tắc làm việc
Thành viên	Task	Thuật toán chính	Tích hợp
Châu Hữu Nghị	TV-01, TV-02, TV-03	Chuẩn bị dữ liệu, tiền xử lý, phân đoạn, hình thái học	Pipeline + FastAPI
Trần Hữu Lộc	TV-04, TV-05, TV-06	Hình học, màu sắc, SVM độ chín	React nhập ảnh và kết quả hình học/độ chín
Lê Bá Tâm	TV-07, TV-08, TV-09	Khoanh vùng nghi ngờ khuyết tật, kết cấu, SVM chất lượng	React kết quả bề mặt, thực nghiệm chung, kiểm thử tích hợp


Mỗi người tự kiểm thử, thực nghiệm và viết phần báo cáo của module mình. Tỷ lệ mục tiêu khoảng 1/3 mỗi người, điều chỉnh theo khối lượng thực tế. Làm song song ngay khi có quy ước ảnh/mask; không đợi toàn bộ phân đoạn hoàn thành mới bắt đầu các module còn lại.

Mỗi task có nhánh feature/tv-XX-*, PR về develop. Không push trực tiếp main. Không commit ảnh gốc, ảnh tăng cường, mô hình lớn hoặc môi trường cài đặt. Không đưa MSSV lên repository public. Code ngắn, ưu tiên tiếng Việt khi phù hợp, giữ thuật ngữ kỹ thuật thông dụng.
2. Châu Hữu Nghị – Dữ liệu, tiền xử lý, phân đoạn và Backend
TV-01 – Chuẩn bị dữ liệu sạch
Mục tiêu: Tạo manifest tái lập được cho ba bộ dữ liệu, không chỉnh sửa data/raw/.

Đầu việc:
- [x] Lưu kết quả kiểm kê vào reports/dataset_summary.md và tạo data/README.md hướng dẫn nguồn và cách tái tạo dữ liệu.
- [ ] Kiểm tra điều kiện giấy phép từng Dataset trước khi công khai repository hoặc phân phối lại dữ liệu.
- [x] Tạo manifest.csv gồm nguồn, đường dẫn, nhãn, SHA-256, nhóm nguồn nếu biết, split, trạng thái và lý do loại.
- [x] Tomato Fruits: loại bản sao và 3 nhóm xung đột nhãn, giữ 1.556 ảnh ứng viên từ Three Classes (797 Ripe, 93 Unripe, 666 Reject); không gộp Two Classes như nguồn độc lập. Chỉ dùng cho thực nghiệm xử lý ảnh và hình học, không dùng làm nguồn chính cho huấn luyện/đánh giá SVM.
- [x] Laboro: giữ 161 ảnh Test, chia 643 ảnh Train thành 514 Train và 129 Validation theo ảnh nguồn, seed 42; xử lý EXIF, tạo ROI/mask từ Polygon; chuẩn hóa 3 nhãn độ chín. Tổng 804 ảnh, 9.777 đối tượng.
- [x] Quality Grading: duyệt 1.986 ảnh gốc, giữ 1.090 ảnh một trái (850 Fresh, 240 Rotten); chia theo 41 nhóm với seed 42, lưu quality_split.csv (756 Train, 166 Validation, 168 Test).
- [x] Kiểm tra SHA-256 và pHash; phân nhóm Quality theo ngày trong tên ảnh, Hamming ≤ 2 và gộp phòng ngừa 10 ảnh có số thứ tự tên gần nhau nhưng thiếu ngày. Không sử dụng ảnh tăng cường cho baseline.
- [x] Kiểm tra Laboro: 0 lỗi ảnh/mask, 0 nhóm SHA-256 trùng và 0 cặp pHash ≤ 6 giữa các tập; chưa xác minh được tính độc lập cấp từng trái.
- [x] Ghi nhận giới hạn Quality: 82 cặp nghi ngờ gần trùng khác tập (11 khác nhau theo đánh giá thủ công, 8 không rõ, 63 chưa duyệt). Giữ nguyên split; không khẳng định loại bỏ hoàn toàn Data Leakage.
- [x] Maturity Detection: giữ 931 ảnh ứng viên (433 Immature, 498 Mature) để kiểm thử bổ sung nếu xác minh nhãn tương thích; chưa dùng để đánh giá chính thức.
- [x] Kiểm thử cục bộ: 18 passed, 2 skipped, 1 warning; không có kiểm thử thất bại. Chưa xác định lý do skip.
- [ ] Commit, push nhánh feature/tv-01-dataset, kiểm tra CI và merge vào develop.
- [ ] Bàn giao CSV, hướng dẫn tái tạo ảnh/mask, dữ liệu mẫu và thống nhất hợp đồng ảnh/mask với Lộc, Tâm.
Tệp: scripts/prepare_dataset.py, scripts/prepare_laboro.py, scripts/verify_laboro.py, scripts/group_quality.py, scripts/split_quality.py, data/README.md, data/splits/, reports/dataset_summary.md và các script hỗ trợ kiểm kê/duyệt ảnh.

Nghiệm thu:
- [x] python scripts/prepare_dataset.py tạo manifest; thống kê dữ liệu sau lọc theo lớp.
- [x] Laboro và Quality không phát hiện trùng SHA-256 hoặc nhóm đã xác định giữa các split; kết quả xử lý không yêu cầu sửa ảnh gốc.
- [x] Có báo cáo ảnh bị loại, giới hạn ảnh gần trùng và quy định không dùng Test để chọn tham số.
- [x] Có CSV phân chia chính thức để tái lập thực nghiệm, không chia lại ngẫu nhiên.
- [x] Kiểm thử cục bộ không có test thất bại (18 passed, 2 skipped).
- [ ] Xác nhận CI trên PR và bàn giao để cả nhóm sử dụng cùng split.
Phụ thuộc: Không; cần Lộc/Tâm thống nhất định dạng manifest và tiêu chí chọn mẫu.
Mốc đề xuất: 05/12; cung cấp ảnh/mask mẫu sớm hơn.
Khối lượng: Cao, cần hoàn thành phần lõi sớm để nhóm chạy song song.
TV-02 – Tiền xử lý, phân đoạn và hình thái học
Mục tiêu: Tách vùng một trái trên nền kiểm soát; thực nghiệm thêm trên Laboro.

Đầu việc:
- [ ] Chuẩn hóa ảnh giữ tỷ lệ, kiểm tra ảnh hợp lệ, giữ scale và ảnh gốc.
- [ ] Thử Gaussian/Median, CLAHE kênh L* có thể bật/tắt, phát hiện vùng chói.
- [ ] Thử HSV/Lab và Otsu trên kênh phù hợp; Opening, Closing, Fill Holes; contour hoặc connected components.
- [ ] Xác định mask quả, loại nhiễu, trả trạng thái khi không tách được hoặc ảnh ngoài phạm vi.
- [x] Tạo mask chuẩn từ Polygon Laboro và kiểm tra overlay trên ảnh mẫu (đã thực hiện ở TV-01).
- [ ] So sánh các phương pháp trên Validation; đánh giá toàn ảnh và ROI chuẩn riêng biệt, không dùng nhãn Test làm đầu vào pipeline tự động.
- [ ] Xuất ảnh trước/sau từng bước, IoU, Dice, thời gian chạy, trường hợp sai; bổ sung mask thủ công ảnh nền đơn giản nếu khả thi.
Tệp: backend/vision/preprocess.py, backend/vision/segmentation.py, scripts/eval_segmentation.py, backend/tests/test_preprocess.py, backend/tests/test_segmentation.py.

Nghiệm thu:
- [ ] Ảnh và mask đúng kiểu dữ liệu, kích thước và hệ tọa độ; mask nhị phân 0/255; ảnh lỗi/mask rỗng được xử lý.
- [ ] Có baseline trước và sau hình thái học, ảnh minh họa cùng mẫu và IoU/Dice trên tập có ground truth; báo đúng phạm vi ROI hay toàn ảnh.
- [ ] python -m pytest backend/tests/test_preprocess.py backend/tests/test_segmentation.py -q chạy thành công.
Phụ thuộc: TV-01 cho tập thực nghiệm; có thể bắt đầu với ảnh/mask mẫu.
Mốc đề xuất: baseline 05/12, thực nghiệm Validation 12/12, Test sau khóa phương pháp.
Khối lượng: Cao.
TV-03 – Pipeline và FastAPI
Mục tiêu: Tích hợp bốn tiêu chí thành API kiểm định đơn giản.

Đầu việc:
- [ ] Chốt hợp đồng hàm với Lộc/Tâm, dùng pipeline.py điều phối các module thay vì viết lại thuật toán.
- [ ] Giữ API root/health; bổ sung POST /api/v1/analyze nhận multipart ảnh và px_per_cm tùy chọn.
- [ ] Kiểm tra định dạng, dung lượng và kích thước ảnh; trả lỗi/cảnh báo rõ khi ảnh không hợp lệ, không có mask/model/hiệu chuẩn.
- [ ] Trả JSON kết quả bốn tiêu chí, đơn vị, ảnh trung gian (base64 hoặc cơ chế đã thống nhất); không lưu ảnh mặc định.
- [ ] Dùng kết quả mẫu ghi rõ là giả lập khi phát triển giao diện; sau tích hợp phải thay bằng module thật. Không huấn luyện model trong request.
- [ ] Bổ sung kiểm thử API và hướng dẫn chạy Backend/Frontend trong README; phối hợp Tâm tích hợp và kiểm tra CI.
Tệp: backend/vision/pipeline.py, backend/app/main.py, backend/tests/test_api.py, README.md (hướng dẫn chạy; phối hợp review).

Nghiệm thu:
- [ ] Health API tiếp tục hoạt động, Swagger hiển thị API analyze; thử tải ảnh hợp lệ và ảnh lỗi.
- [ ] API trả kết quả thật sau tích hợp, không trả cm nếu chưa hiệu chuẩn, không giả định có vùng lỗi.
- [ ] python -m pytest backend/tests/test_api.py -q thành công; React gọi được API.
Phụ thuộc: Hợp đồng TV-02/04/05/07/08; tích hợp hoàn chỉnh sau khi các module sẵn sàng.
Mốc đề xuất: API sơ bộ 12/12, tích hợp 18/12.
Khối lượng: Trung bình–cao.
3. Trần Hữu Lộc – Hình học, màu sắc, độ chín và Frontend
TV-04 – Phân tích kích thước và hình dạng
Mục tiêu: Định lượng hình chiếu 2D từ mask quả; quy đổi vật lý chỉ khi đủ điều kiện.

Đầu việc:
- [ ] Tính diện tích pixel, chu vi, đường kính tương đương, trục dài/ngắn, Circularity, Eccentricity và Solidity.
- [ ] Xử lý mask rỗng, contour nhỏ, trường hợp không fit được ellipse hoặc mẫu số bằng 0; giữ đơn vị và scale đúng.
- [ ] Vẽ contour, ellipse hoặc trục trên ảnh; nhận xét độ tròn/độ đều theo chỉ số. Chỉ đặt ngưỡng phân nhóm khi có mẫu và căn cứ thực nghiệm.
- [ ] Nếu đủ thời gian, kiểm tra hiệu chuẩn bằng vật chuẩn cùng mặt phẳng, tính cm/cm², đánh giá sai số so với kích thước đo thực tế. Không mặc định ngưỡng 5,5/7 cm cũ.
- [ ] Kiểm tra bằng mask hình học có giá trị biết trước và ảnh Tomato Fruits/Laboro phù hợp; đo ảnh hưởng của resize và sai số mask.
Tệp: backend/vision/geometry.py, backend/tests/test_geometry.py, kết quả reports/geometry_*.

Nghiệm thu:
- [ ] Các chỉ số có giá trị hợp lệ hoặc trả trạng thái không tính được; không NaN/Inf không xử lý.
- [ ] Kiểm thử mask tròn, elip, rỗng; ghi cách tính, sai lệch và ảnh overlay; không gọi diện tích hình chiếu là diện tích bề mặt thật.
- [ ] python -m pytest backend/tests/test_geometry.py -q thành công.
Phụ thuộc: Hợp đồng mask TV-02; có thể code với mask chuẩn/mẫu ngay.
Mốc đề xuất: module 05/12, thực nghiệm 12/12.
Khối lượng: Trung bình–cao.
TV-05 – Đặc trưng màu và SVM độ chín
Mục tiêu: Phân loại Chưa chín/Đang chín/Chín theo nhãn Laboro.

Đầu việc:
- [ ] Tính thống kê và histogram HSV/Lab trong mask, xử lý pixel chói hợp lý; vector cố định, có tên đặc trưng và không NaN/Inf.
- [ ] Xây baseline ngưỡng màu; dùng ROI Polygon để huấn luyện từ manifest Laboro, giữ ảnh nguồn cùng split.
- [ ] Huấn luyện Pipeline(StandardScaler, SVC) với Linear/RBF; thử class_weight do mất cân bằng; Polynomial nếu đủ thời gian.
- [ ] Chọn đặc trưng/tham số trên Validation; lưu model và metadata (nhãn, feature order, cấu hình) bằng Joblib. Không chọn tham số trên Test.
- [ ] Đánh giá Accuracy, macro-F1, Precision/Recall từng lớp, Confusion Matrix; phân biệt kết quả ROI chuẩn với kết quả pipeline tự động; ghi thời gian chạy và mẫu sai.
- [ ] Kiểm thử bổ sung trên Tomato Fruits/Maturity Detection chỉ với nhãn tương thích được xác nhận; không tự gán nhãn đang chín cho Unripe/Immature.
Tệp: backend/vision/ripeness.py, scripts/train_ripeness.py, backend/tests/test_ripeness.py, models/ripeness.joblib, reports/ripeness_*.

Nghiệm thu:
- [ ] Script train tạo model và số liệu Validation; model được lưu/nạp, dự đoán đúng tập nhãn cho ảnh hợp lệ.
- [ ] Có kết quả baseline và SVM trên cùng giao thức; báo rõ Test theo ảnh nguồn, không công bố số dự đoán chưa đo.
- [ ] python -m pytest backend/tests/test_ripeness.py -q thành công.
Phụ thuộc: TV-01 cho manifest/ROI; TV-02 cho đánh giá pipeline tự động.
Mốc đề xuất: đặc trưng 05/12, baseline 12/12, khóa mô hình và Test 18/12.
Khối lượng: Cao.
TV-06 – Giao diện nhập ảnh, độ chín và hình học
Mục tiêu: Giao diện tiếng Việt gọn, hiển thị được kết quả thuật toán do Lộc phụ trách.

Đầu việc:
- [ ] Tạo giao diện tải ảnh, xem trước, gửi API; trạng thái đang xử lý/lỗi/chưa có kết quả.
- [ ] Hiển thị nhãn độ chín, đặc trưng màu và kích thước/hình dạng kèm đơn vị và diễn giải ngắn.
- [ ] Chỉ hiện nhập hiệu chuẩn hoặc cm khi nhóm hoàn thành tính năng này; ưu tiên tải ảnh trước, camera điện thoại nếu đủ thời gian (HTTPS/secure context).
- [ ] Phối hợp Tâm thống nhất giao diện, kiểu dữ liệu TS và component; Tâm phụ trách component kết quả chất lượng riêng, tránh sửa đồng thời App.tsx.
Tệp: frontend/src/App.tsx (Lộc phụ trách bố cục), frontend/src/components/AnhDauVao.tsx, frontend/src/components/KetQuaHinhHoc.tsx, frontend/src/components/KetQuaDoChin.tsx, frontend/src/services/api.ts.

Nghiệm thu:
- [ ] Tải ảnh và gọi API; hiển thị kết quả thật, trạng thái lỗi rõ, bố cục dùng được trên máy tính/điện thoại.
- [ ] npm run lint và npm run build trong frontend thành công.
Phụ thuộc: Hợp đồng TV-03; có thể dùng dữ liệu mẫu ghi rõ giả lập trước khi API sẵn sàng.
Mốc đề xuất: giao diện sơ bộ 12/12, kết nối 18/12.
Khối lượng: Trung bình.
4. Lê Bá Tâm – Bề mặt, SVM chất lượng, thực nghiệm và tích hợp
TV-07 – Khoanh vùng nghi ngờ khuyết tật
Mục tiêu: Xác định vùng bất thường có thể quan sát trên ảnh, không nhầm với mô hình phân loại cấp ảnh.

Đầu việc:
- [ ] Phân tích màu/độ sáng cục bộ trong mask quả, thử ngưỡng HSV/Lab, loại điểm chói, nhiễu nhỏ và vùng ngoài quả.
- [ ] Tạo mask nghi ngờ và overlay; tính tỷ lệ pixel vùng nghi ngờ so với mask quả, xử lý trường hợp mask rỗng.
- [ ] Quan sát ảnh Fresh/Rotten và Tomato Fruits; kiểm tra các tình huống dễ nhầm cuống, bóng, chói, chuyển màu tự nhiên.
- [ ] Nếu đủ thời gian, gán mask lỗi thủ công trên mẫu riêng để đánh giá IoU/Dice; nếu không có mask chuẩn thì chỉ báo cáo định tính và tỷ lệ ước tính.
Tệp: backend/vision/defects.py, backend/tests/test_defects.py, kết quả reports/defects_*.

Nghiệm thu:
- [ ] Mask lỗi không vượt mask quả; tỷ lệ nằm trong 0–100% hoặc trạng thái không tính được; hiển thị vị trí rõ.
- [ ] Có ví dụ đúng/sai và giải thích hiện tượng nhầm; không coi vùng nghi ngờ là kết luận xác định bệnh hoặc hư hỏng.
- [ ] python -m pytest backend/tests/test_defects.py -q thành công.
Phụ thuộc: Hợp đồng mask/chói TV-02; bắt đầu bằng mask mẫu.
Mốc đề xuất: baseline 05/12, thực nghiệm 12/12.
Khối lượng: Cao.
TV-08 – Đặc trưng kết cấu và SVM chất lượng
Mục tiêu: Phân loại Fresh/Rotten trên ảnh từng trái có nhãn phù hợp.

Đầu việc:
- [x] Dữ liệu Quality Grading – Original đã được lọc ảnh một trái trong TV-01 (1.090 ảnh); không sử dụng ảnh nhiều trái cho mô hình phân loại từng trái.
- [ ] Tâm tiếp nhận quality_split.csv, kiểm tra định dạng và sử dụng đúng split đã chốt.
- [ ] Trích đặc trưng GLCM (Contrast, Homogeneity, Energy, Correlation; thêm Dissimilarity/LBP nếu cần), thống kê màu và vùng nghi ngờ nếu phù hợp; tránh đặc trưng nền, giữ quy tắc ROI nhất quán.
- [ ] Huấn luyện Pipeline(StandardScaler, SVC) Linear/RBF; thử class_weight; so sánh đặc trưng màu với màu + kết cấu trên Validation.
- [ ] Lưu model Joblib và metadata; đánh giá trên Test sau khóa mô hình: Accuracy, macro-F1, Precision/Recall, Recall Rotten, Confusion Matrix, thời gian chạy.
- [ ] Nếu dùng Tomato Fruits Healthy/Reject, kiểm tra ý nghĩa nhãn và báo kết quả riêng, không mặc định Reject = Rotten.
Tệp: backend/vision/quality.py, scripts/train_quality.py, backend/tests/test_quality.py, models/quality.joblib, reports/quality_*.

Nghiệm thu:
- [ ] Manifest cuối ghi rõ số lượng ảnh phù hợp theo lớp/split; không dùng ảnh tăng cường không truy được nguồn trong Test/Train baseline.
- [ ] Vector đặc trưng cố định, model lưu/nạp được; có so sánh thực nghiệm và mẫu dự đoán sai.
- [ ] python -m pytest backend/tests/test_quality.py -q thành công.
Phụ thuộc: TV-01, hợp đồng TV-02; TV-07 nếu thêm đặc trưng vùng nghi ngờ. Có thể huấn luyện baseline màu/kết cấu không cần đợi TV-07.
Mốc đề xuất: đặc trưng 05/12, baseline 12/12, khóa mô hình và Test 18/12.
Khối lượng: Cao.
TV-09 – Giao diện bề mặt, tổng hợp thực nghiệm và kiểm thử tích hợp
Mục tiêu: Hiển thị đúng kết quả, thống nhất giao thức thực nghiệm và kiểm tra toàn hệ thống.

Đầu việc:
- [ ] Tạo component hiển thị Fresh/Rotten, vùng nghi ngờ/tỷ lệ và cảnh báo giới hạn; hiển thị ảnh trung gian; bàn giao component cho Lộc ghép bố cục.
- [ ] Viết scripts/evaluate.py tổng hợp số liệu từ các script của từng người, không huấn luyện lại trên Test. Chuẩn bị mẫu CSV dùng chung ngay tuần đầu để mọi người xuất kết quả thống nhất.
- [ ] Tổng hợp IoU/Dice, chỉ số hình học, Accuracy/macro-F1/Recall từng lớp và Confusion Matrix theo từng bài toán; ghi nguồn, split, điều kiện đánh giá, seed và cấu hình. Không trộn chỉ số ROI chuẩn với pipeline tự động.
- [ ] Viết test tích hợp không phụ thuộc dataset lớn: ảnh mẫu nhỏ, mask hình học, model giả lập có ghi rõ dùng cho test hoặc model fixture; kiểm tra ảnh hợp lệ/lỗi, mask rỗng, thiếu model, không hiệu chuẩn và JSON API.
- [ ] Phối hợp chạy thử tải ảnh thật từ ba nguồn và ảnh tự chụp nếu có; ghi trường hợp thành công/thất bại, không nhận kết quả giả lập làm kết quả thực nghiệm.
- [ ] Kiểm tra Pytest, ESLint, build và GitHub Actions; tổng hợp báo cáo/demo cùng hai thành viên.
Tệp: frontend/src/components/KetQuaBeMat.tsx, frontend/src/components/CacBuocXuLy.tsx, scripts/evaluate.py, backend/tests/test_pipeline.py, reports/experiment_results.md, reports/experiment_metrics.csv, biểu đồ trong reports/.

Nghiệm thu:
- [ ] python scripts/evaluate.py xuất báo cáo từ số liệu thật; thiếu kết quả thì báo thiếu, không tự điền số.
- [ ] python -m pytest backend/tests -q thành công; frontend lint/build và CI xanh; ảnh thực tế cho thấy API và UI kết nối được.
- [ ] Báo cáo tách rõ kết quả phân đoạn, độ chín, hình học, chất lượng; vùng lỗi và cm chỉ ghi trong phạm vi có căn cứ.
Phụ thuộc: Hợp đồng API/UI TV-03/06 và định dạng số liệu TV-02/04/05/07/08; có thể viết test và khung báo cáo trước.
Mốc đề xuất: mẫu báo cáo 05/12, component/test sơ bộ 12/12, tích hợp 18/12.
Khối lượng: Trung bình–cao; các thành viên tự chịu trách nhiệm kết quả module mình, Tâm không phải làm lại toàn bộ thực nghiệm.
5. Checkpoint và báo cáo
Checkpoint 1 – Nền tảng thuật toán (đề xuất 05/12)
- [ ] Phân công và hợp đồng img/mask được chốt; manifest và split có thống kê, không ghi đè ảnh gốc.
- [ ] Nghị có baseline tiền xử lý/phân đoạn; Lộc có hình học và đặc trưng màu; Tâm có vùng nghi ngờ và đặc trưng kết cấu chạy trên mask mẫu.
- [ ] Cả ba có hình minh họa hoặc kết quả bước đầu và phần lý thuyết mình phụ trách.
Checkpoint 2 – Chức năng lõi (đề xuất 12/12)
- [ ] Hai mô hình SVM baseline huấn luyện được; có kết quả Validation, chưa sử dụng Test để chọn tham số.
- [ ] Có kết quả phân đoạn, hình học và bề mặt; API và giao diện tải ảnh sơ bộ.
- [ ] Ghi rõ khó khăn, mẫu sai và quyết định giữ/bỏ tính năng mở rộng.
Checkpoint 3 – Hoàn tất (đề xuất 18–20/12)
- [ ] Khóa mô hình/ngưỡng và chạy Test, tổng hợp kết quả thực tế; không thay đổi tham số theo Test.
- [ ] Web hiển thị đủ bốn tiêu chí và ảnh trung gian; có cảnh báo trường hợp ngoài phạm vi.
- [ ] Kiểm thử toàn hệ thống, CI xanh, README hướng dẫn chạy, nguồn dữ liệu và giới hạn rõ ràng.
- [ ] Merge bản ổn định vào main; chuẩn bị slide, báo cáo, ảnh demo, phân chia thuyết trình.
- [ ] Báo cáo cuối kỳ lần 3 ngày 21/12/2026.
Các ngày Checkpoint là mốc nội bộ đề xuất, không thay thế lịch báo cáo chính thức của giảng viên. Nếu thiếu thời gian, bỏ camera/quét nhiều góc/đo cm/phân đoạn nền phức tạp trước; giữ phần thuật toán lõi và thực nghiệm trung thực.
6. Lệnh kiểm tra chung
Chạy tại thư mục gốc TomatoVision với môi trường .venv:
python -m pip check
python -m pytest backend/tests -q
python -m uvicorn backend.app.main:app --reload
Terminal khác:
cd frontend
npm ci
npm run lint
npm run build
npm run dev
Trước khi commit, kiểm tra git status và git diff --cached --stat; chỉ add file đúng phạm vi task. CI không chạy huấn luyện toàn bộ Dataset.

7. Giai đoạn nâng cấp Video nhiều quả và Bằng chứng quả hư (24/12/2026)
- [x] Bổ sung `phan_doan_nhieu_qua` trong `backend/vision/deep_seg.py` (lọc `conf=0.45`, tỷ lệ cạnh và `solidity >= 0.65` để loại cành/lá).
- [x] Bổ sung `du_doan_chat_luong_deep_batch` và `tao_gradcam_rotten` trong `backend/vision/deep_quality.py`.
- [x] Bổ sung `_cat_crop_va_mask` và `_du_doan_do_chin_nhieu_mask` trong `backend/vision/pipeline.py` (chuẩn hóa crop 160/320px theo phân phối huấn luyện).
- [x] Xây dựng `backend/vision/video_eval.py`: lấy mẫu khung hình đều (`cap.grab`), `IoUTracker` kết hợp độ lệch màu Lab `a*`, giữ track 1 khung khi `conf >= 0.75`, chốt độ chín 3 mức + Tươi/Hư (bắt hư 1 mặt) và xuất tối đa 3 bằng chứng ảnh/heatmap mỗi quả hư.
- [x] Cập nhật `backend/app/main.py`: `POST /api/v1/analyze-video` (giới hạn 200 MB), `POST /api/v1/analyze-frame`, gỡ `/ws/realtime`.
- [x] Cập nhật giao diện `frontend/src/App.tsx` và `frontend/src/VideoEvalPanel.tsx`: quay camera không giới hạn thời gian, tải video có sẵn, vẽ khung + nhãn trực tiếp trên video (không hiện phần trăm trên overlay), thống kê tổng quan và tải ảnh bằng chứng PNG.
- [x] Dọn thư mục `models/` giữ đúng 3 checkpoint chính thức; cài đủ PyTorch CUDA + torchvision + ultralytics trong `.venv`.
- [x] Thêm kiểm thử `backend/tests/test_video_eval.py` và cập nhật `backend/tests/test_api.py`; chạy pass toàn bộ `pytest`, `npm run lint`, `npm run build`.
- [x] Cập nhật `README.md`, `tasks/plan.md`, `tasks/todo.md` và báo cáo Word cục bộ (< 30 trang, không commit `.docx`).

8. Khắc phục phản biện kỹ thuật, tối ưu phản hồi và kiểm định 2 video độc lập (25–26/12/2026)
- [x] Bổ sung `_DEEP_QUALITY_LOCK` (`deep_quality.py`) và `_YOLO_LOCK` (`deep_seg.py`) chống xung đột đa luồng giữa Grad-CAM và `/api/v1/analyze-frame` + test đa luồng.
- [x] Nâng cấp `IoUTracker` lên ghép tối ưu **Hungarian** (`scipy.optimize.linear_sum_assignment`: IoU + khoảng cách tâm + Lab `a*`), giảm 83–91% phân mảnh track 1 khung.
- [x] Sửa `chot_chat_luong` phân tách rõ `Rotten`, `Fresh`, `UNCERTAIN` (loại bỏ ca biên `84% Hư -> 16% Tươi`, đúng 8/8 kịch bản).
- [x] Gán **Track ID xuyên suốt** trên overlay video, bỏ khung trễ `> 0,65s`, xóa khung khi tua, khóa trạng thái `Hư hỏng` chống nhấp nháy (`VideoEvalPanel.tsx`).
- [x] Tối ưu tốc độ phản hồi: mặc định `max_frames=20` (tùy chỉnh `1–120`), `conf=0,35` + lọc diện tích `0,5%–60%`, nén bằng chứng JPEG quality 82 (tối đa 2 mốc/quả hư, giảm ~10× payload JSON).
- [x] Chạy thực nghiệm đối chứng 5 tham số (`scripts/ablation_video_upgrade.py`) và đánh giá 2 video độc lập (`scripts/evaluate_external_videos.py`, `video_tong_hop.mp4` & `Video_ca_chua_hu.mp4`) -> lưu tại `reports/VIDEO_UPGRADE_EXPERIMENTS.md` và `data/external/video_eval_manifest.csv` kèm link Google Drive.
- [x] Chạy `pytest backend/tests` đạt **109/109 passed**, `npm run lint` & `npm run build` sạch lỗi, thêm `*.docx` vào `.gitignore` và push toàn bộ lên `origin/big-update`.

9. Bản nâng cấp v3, rà soát toàn bộ mã nguồn và tối ưu dữ liệu (27/12/2026)
- [x] Nâng cấp 3 mô hình v3: `YOLO11n-seg v2` (`max_area_ratio=0,90`), độ chín `SoftVote_HGB_SVM` 76 đặc trưng (gồm 10 đặc trưng 4 góc phần tư + `class_scales` cho `SEMI_RIPE`), chất lượng `EfficientNet-B0 320×320` kèm Re-ID `1280-dim` và Multi-Scale Grad-CAM++ có viền vàng `CIELAB ΔE`.
- [x] Bổ sung hiệu chuẩn kích thước thực ArUco trong `geometry.py`, đánh giá CVAT MOTA/IDF1 cho 2 video độc lập và stress-test NeSTCount (`tomato_01/02`).
- [x] Rà soát từng dòng code và khắc phục: đồng bộ `class_scales` trong `RipenessPredictor`, chống crash mask rỗng sau resize, bảo vệ `fitEllipse`/`aruco`, chuẩn hóa L2 cho Re-ID, đọc hết video WebM không có `CAP_PROP_FRAME_COUNT`, `weights_only=True` và lock cache model, giới hạn 413 cho `/analyze-frame` + stream chunk cho `/analyze-video`, reset bộ lọc UI, giữ vòng lặp realtime khi `toBlob` trả `null`, thêm màu/đếm `UNCERTAIN`, xóa `App.css` thừa, bật CI cho `big-update`.
- [x] Đồng bộ `README.md`, `tasks/plan.md`, `tasks/todo.md`, `reports/FINAL_SYSTEM_ARCHITECTURE.md`, `reports/VIDEO_UPGRADE_EXPERIMENTS.md` và `.gitignore`.
- [x] Tối ưu `data/`: xóa `Augment Dataset`, `Two Classes` trùng lặp và các thư mục crop/YOLO trung gian không dùng (~7,5 GB), giữ nguyên dữ liệu gốc, `data/splits/` và `data/external/`.
- [x] Kiểm thử đạt **112/112 passed** (`pytest backend/tests -q`), `npm run lint` và `npm run build` sạch lỗi.
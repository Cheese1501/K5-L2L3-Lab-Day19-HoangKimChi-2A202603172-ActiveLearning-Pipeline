# Báo cáo Day 19 · Active learning

Tôi đã rà, chỉnh sửa và import đủ 30 ảnh test, 20 ảnh round0, 15 ảnh round1 và 15 ảnh round2. Tôi đã chạy baseline, round0 và round1; nhãn round2 đã hoàn tất nhưng chưa train nên kết quả vòng này vẫn được ghi N/A.

## 1. Dữ liệu

- **Weight khởi tạo:** tôi dùng `yolo26n.pt` (COCO). Round0 đã chạy 50 epoch, kích thước ảnh 640 và `freeze=23`. Tôi sẽ giữ cùng weight và cấu hình này ở các vòng tiếp theo.
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`):

| Nội dung | Số lượng |
|---|---:|
| Ảnh test | 30 |
| Ảnh đã duyệt | 30 / 30 |
| Box car | 83 |
| Box truck | 10 |
| Box pedestrian | 11 |
| Tổng box | 104 |
| Ảnh 0 box | 4 |

Bốn ảnh tôi duyệt với 0 box là `d19_035.jpg`, `d19_068.jpg`, `d19_139.jpg` và `d19_267.jpg`. Trong các ảnh này, tôi không gán box cho vật không đạt tiêu chí kích thước hoặc không đủ rõ để nhận ra lớp.

Ở ảnh `d19_280.jpg`, tôi giữ box 4 và 12 vì đó là hai xe khác nhau chồng che, trong đó một xe bị che khoảng 4/5. Tôi áp dụng cách gán một vật một box và chỉ bao phần nhìn thấy theo GUIDELINE.

Sau khi import, công cụ kiểm tra không phát hiện box sai tên lớp, nằm ngoài ảnh, cao dưới 16 px hoặc cặp box có IoU trên 0,7. Việc kiểm tra này giúp phát hiện lỗi hình học, còn độ sát của box và việc có bỏ sót vật hay không vẫn cần rà trên ảnh.

| Đoạn ghi test | Số ảnh |
|---|---:|
| R04 | 10 |
| R05 | 10 |
| R06 | 10 |

- **Cách tôi chọn 20 ảnh vòng 0 và lý do:** danh sách `selections/round0.txt` khớp kết quả của `python tools/al.py init --seed 42`; tôi giữ nguyên 20 ID được gợi ý. Các ảnh thuộc pool, không trùng ID và hai ảnh cùng đoạn cách nhau ít nhất 3 giây. Danh sách trải trên 7 đoạn ghi, mỗi đoạn 2–3 ảnh, giúp tập train ban đầu có nhiều bối cảnh hơn và hạn chế chọn các ảnh quá sát nhau.

| Đoạn ghi pool | Số ảnh vòng 0 | Khoảng cách nhỏ nhất (giây) |
|---|---:|---:|
| R01 | 3 | 4,25 |
| R02 | 3 | 24,25 |
| R03 | 3 | 10,75 |
| R07 | 3 | 3,25 |
| R08 | 3 | 7,25 |
| R09 | 3 | 240,5 |
| R10 | 2 | 126,5 |

Tôi đã duyệt 20/20 ảnh vòng 0. Nhãn được import có 45 box: 34 car, 6 truck và 5 pedestrian. Bốn ảnh 0 box là `d19_039.jpg`, `d19_155.jpg`, `d19_195.jpg` và `d19_278.jpg`. Audit cấu trúc không phát hiện lỗi lớp, tọa độ, chiều cao dưới 16 px, box tại dải capo hoặc cặp box IoU trên 0,7. Phân bố lớp này là số liệu sau khi gán nhãn, không phải căn cứ dùng trước để chọn ảnh.
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có): tôi chưa ghi nhận quy ước riêng ngoài GUIDELINE. Trường hợp `d19_280.jpg` nêu trên là cách tôi xử lý hai xe chồng che theo hướng dẫn một vật một box.

## 2. Kết quả từng phase

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.641 | 0.816 | 0.769 | 0.792 | 0.868 | 0.326 | 0.730 |
| round0 | 20 | 0.738 | 0.885 | 0.817 | 0.850 | 0.936 | 0.486 | 0.793 |
| round1 | 35 | 0.761 | 0.892 | 0.798 | 0.843 | 0.922 | 0.543 | 0.818 |

Sau round0, mAP50 tăng từ 0,641 lên 0,738. Đến round1, chỉ số tiếp tục tăng lên 0,761, tăng 0,022 so với round0 và 0,120 so với baseline. Tuy nhiên, recall giảm từ 0,817 xuống 0,798 và F1 giảm từ 0,850 xuống 0,843. Tôi chưa xem việc mAP50 tăng là mọi chỉ số đều tốt hơn.

Bảng trên giữ nguyên định dạng số do công cụ summary tạo. Tôi chưa có kết quả round2.

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 54 / 8 / 0 / 1 / 7 | Điểm bất định cao: `d19_086.jpg` (0.9514); `d19_030.jpg` (0.9227); `d19_207.jpg` (0.9037); cần rà trên ảnh và pre-label trước khi giải thích nguyên nhân |
| round2 | 15 / 15 | 39 / 4 / 0 / 3 / 4 | Điểm bất định cao: `d19_012.jpg` (0.8288); `d19_157.jpg` (0.6414); `d19_013.jpg` (0.6138); cần rà ảnh và pre-label trước khi giải thích nguyên nhân |

Tôi đã soát và duyệt đủ 15/15 ảnh round1. Nhãn sau import có 63 box: 56 car, 4 truck và 3 pedestrian; không có ảnh 0 box. So với pre-label, tôi giữ 54, chỉnh 8, đổi lớp 0, thêm 1 và xóa 7 box, theo `labels/round1.edits.json`. Tôi đã train round1 và nhập kết quả; round2 đã hoàn tất soát và import nhãn, đang chờ huấn luyện. Sau mỗi vòng, tôi sẽ ghi số ảnh đã duyệt trên tổng số ảnh model thực sự chọn, lấy thống kê chỉnh sửa từ `labels/roundN.edits.json` và chọn ví dụ từ `scores.csv` cùng pre-label của vòng tương ứng.

Tôi đã duyệt và import đủ 15/15 ảnh round2, với 46 box: 41 car, 2 truck và 3 pedestrian. Hai ảnh `d19_048.jpg` và `d19_061.jpg` có 0 box. Thống kê từ `labels/round2.edits.json` là giữ 39, chỉnh 4, đổi lớp 0, thêm 3 và xóa 4. Tổng nhãn train của ba vòng là 50 ảnh, 154 box (131 car, 12 truck, 11 pedestrian); đây là dữ liệu chuẩn bị cho lần train round2, chưa phải kết quả huấn luyện.

## 4. Phân tích

- **So sánh model sau train với baseline COCO:** hiện tôi có baseline, round0 và round1; chưa có kết quả round2.

| Lớp | AP50 baseline | AP50 round0 | AP50 round1 | AP50 round2 | Chênh lệch round1 − baseline |
|---|---:|---:|---:|---:|---:|
| car | 0,868 | 0,936 | 0,922 | N/A | +0,054 |
| truck | 0,326 | 0,486 | 0,543 | N/A | +0,217 |
| pedestrian | 0,730 | 0,793 | 0,818 | N/A | +0,088 |

- **Lớp cải thiện nhiều nhất, lớp kém nhất và nguyên nhân:** so với baseline, AP50 truck tăng nhiều nhất (+0,217), còn car tăng ít nhất (+0,054). So với round0, AP50 car giảm từ 0,936 xuống 0,922; truck và pedestrian tăng lần lượt từ 0,486 lên 0,543 và từ 0,793 lên 0,818. Tổng nhãn train của hai vòng có 90 box car, 10 truck và 8 pedestrian; test có 83, 10 và 11 box tương ứng. Số vật hai lớp ít còn nhỏ nên tôi chưa khẳng định nguyên nhân thay đổi chỉ dựa vào kết quả này.

  car: TP 74 → 72, FP 4 → 8, FN 9 → 11 ở confidence 0,25.

  truck: TP 5 → 5, FP 6 → 1, FN 5 → 5 ở confidence 0,25.

  pedestrian: TP 6 → 6, FP 1 → 1, FN 5 → 5 ở confidence 0,25.

- **Lỗi theo ID ảnh:** round1 có 10 FP và 21 FN ở confidence 0,25. Tôi chưa chọn và phân tích ví dụ cụ thể trên ảnh; mục này cần bổ sung ID, mô tả và giả thuyết khi đối chiếu dự đoán với nhãn test. Round1 chưa phải vòng cuối dự kiến.
- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0:** round0 có 20 ảnh và 45 box (34 car, 6 truck, 5 pedestrian), trong đó 4 ảnh 0 box. Round1 có 15 ảnh và 63 box đã duyệt (56 car, 4 truck, 3 pedestrian), không có ảnh 0 box. Số box trung bình tăng từ 2,25 lên 4,20 box/ảnh. Như vậy, đợt ảnh model chọn này có nhiều vật được gán trên mỗi ảnh hơn vòng đầu; tôi chưa xem đây là bằng chứng chắc chắn rằng cách chọn này tốt hơn chọn ngẫu nhiên vì chưa có thí nghiệm đối chứng.

## 5. Giới hạn

- Bộ test của tôi chỉ có 30 ảnh từ ba đoạn R04–R06, mỗi đoạn 10 ảnh. Trong 104 box, car chiếm 83 box, còn truck và pedestrian chỉ có lần lượt 10 và 11 box. Với số vật ít ở hai lớp này, một vài trường hợp nhận đúng hoặc sai cũng có thể làm chỉ số thay đổi rõ. Tôi cần thận trọng khi diễn giải kết quả trên các đoạn ghi hoặc điều kiện khác.
- Tôi tự rà và chỉnh nhãn, chưa có người thứ hai kiểm tra độc lập. Vì vậy, nhãn vẫn có thể còn vật bị sót hoặc box chưa sát dù đã qua kiểm tra cấu trúc. Những ảnh có xe chồng che như `d19_280.jpg` là trường hợp cần chú ý khi gán nhãn.
- **Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ:** tôi đã hoàn thành baseline, round0 và round1; nhãn 15 ảnh round2 đã được duyệt và import, nhưng chưa train round2. Nếu có thêm hai giờ, tôi dự kiến ưu tiên train round2 trên tổng cộng 50 ảnh đã duyệt, nhập kết quả, phân tích ví dụ FP/FN và hoàn thiện báo cáo. Tôi chưa thực hiện round3.

Tôi sẽ cập nhật các mục N/A bằng kết quả thực tế sau khi hoàn thành các bước tiếp theo.

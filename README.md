# Feature Extraction

Thư mục này dùng để trích xuất đặc trưng khung xương người từ video hành động, sau đó tạo các file CSV phục vụ huấn luyện và đánh giá mô hình nhận dạng hành động người.

Đặc trưng được lấy bằng MediaPipe Pose. Mỗi frame được biểu diễn bởi 33 landmark cơ thể, mỗi landmark gồm 3 tọa độ `x`, `y`, `z`, tổng cộng 99 đặc trưng cho một frame.

## Cấu trúc thư mục

```text
feature_extraction/
├── extraction/
│   ├── 01_trich_xuat_dac_trung_isoluted.py
│   └── 02_trich_xuat_dac_trung_continuous.py
├── tools/
│   ├── 01_gop_dataset.py
│   ├── 02_01_chia_train_test_nocont.py
│   └── 02_02_chia_train_test.py
└── output/
    ├── feature_extraction/
    └── processed/
```

## Nhãn hành động

| Label | Class |
|---:|---|
| 0 | walking |
| 1 | standing |
| 2 | standing_up |
| 3 | sitting |
| 4 | sitting_down |
| 5 | lying |
| 6 | falling |

## Yêu cầu thư viện

Cài các thư viện Python cần thiết:

```bash
pip install opencv-python mediapipe pandas scikit-learn
```

Các script đang sử dụng đường dẫn tuyệt đối trong máy. Trước khi chạy, kiểm tra và chỉnh lại các biến đường dẫn như `DATASET_FOLDER`, `VIDEO_FOLDER`, `CSV_FOLDER`, `OUTPUT_CSV`, `INPUT_CSV`, `OUTPUT_DIR` nếu dữ liệu nằm ở vị trí khác.

## Trích xuất đặc trưng từ video isolated

Script:

```bash
python extraction/01_trich_xuat_dac_trung_isoluted.py
```

Script này đọc video theo từng thư mục lớp hành động. Tên thư mục được dùng để xác định nhãn. Kết quả được lưu ra file CSV trong `output/feature_extraction/`.

Định dạng dữ liệu đầu ra gồm:

```text
x0, y0, z0, ..., x32, y32, z32, label, video, class, frame
```

## Trích xuất đặc trưng từ video continuous

Script:

```bash
python extraction/02_trich_xuat_dac_trung_continuous.py
```

Script này đọc video liên tục và file CSV gán nhãn tương ứng. File nhãn cần có các cột:

```text
video, label, start, end
```

Trong đó `start` và `end` là thời điểm bắt đầu và kết thúc của hành động. Script sẽ quy đổi thời gian sang giây, tìm nhãn tương ứng cho từng frame, rồi lưu đặc trưng ra `HUYHAR.csv`.

## Gộp dataset

Script:

```bash
python tools/01_gop_dataset.py
```

Script này gộp dữ liệu đã trích xuất từ dataset có sẵn và dataset tự thu thập thành một file CSV chung trong `output/processed/`.

## Chia train/test và tách continuous test

Script:

```bash
python tools/02_01_chia_train_test_nocont.py
```

Script này chia dataset thành train/test theo video, tránh việc cùng một video xuất hiện ở cả train và test. Một số video continuous được tách riêng ra file `test_continuous.csv` để dùng cho đánh giá riêng.

## Chia train/test cho dataset HUY_HAR isolated

Script:

```bash
python tools/02_02_chia_train_test.py
```

Script này dùng cho dataset HUY_HAR dạng isolated. Dữ liệu được chia train/test theo video, có phân tầng theo nhãn và tạo thêm file summary thống kê số frame, số video theo từng lớp.

## Xử lý khi không phát hiện pose

Nếu MediaPipe không phát hiện được pose ở một frame:

- Nếu đã có landmark hợp lệ trước đó, script dùng lại landmark gần nhất.
- Nếu chưa có landmark hợp lệ nào, script gán vector 99 giá trị bằng `0`.

## Ghi chú đầu ra

Các file CSV sau khi xử lý thường nằm trong:

```text
output/feature_extraction/
output/processed/
```

Các file quan trọng gồm:

- `DVFHAR_train.csv`
- `DVFHAR_test.csv`
- `HUYHAR.csv`
- `DVFHAR_HUYHAR.csv`
- `train_isolated_DVFHAR_11HUYHAR.csv`
- `test_isolated_DVFHAR_11HUYHAR.csv`
- `test_continuous.csv`

## Quy trình chạy đề xuất

```bash
python extraction/01_trich_xuat_dac_trung_isoluted.py
python extraction/02_trich_xuat_dac_trung_continuous.py
python tools/01_gop_dataset.py
python tools/02_01_chia_train_test_nocont.py
```

Nếu chỉ xử lý riêng dataset HUY_HAR isolated, chạy:

```bash
python tools/02_02_chia_train_test.py
```

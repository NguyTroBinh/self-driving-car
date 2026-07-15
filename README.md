# Self-Driving Car

Dự án xe tự lái sử dụng mạng CNN (kiến trúc NVIDIA End-to-End) để dự đoán góc lái từ ảnh camera, kết hợp với phần mềm mô phỏng của Udacity.

---

## Cấu trúc thư mục

```
self-driving-car/
├── src/
│   ├── main.py       # Training model
│   ├── drive.py      # Kết nối với simulator để xe tự lái
│   └── utils.py      # Tiền xử lý ảnh và data augmentation
├── data/
│   ├── driving_log.csv   # Log dữ liệu lái xe (được tạo bởi simulator)
│   └── IMG/              # Ảnh từ 3 camera
├── models/               # Model đã train 
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Thu thập dữ liệu

1. Tải phần mềm mô phỏng tại: https://github.com/udacity/self-driving-car-sim
2. Chạy simulator, chọn **Training Mode**
3. Lái xe khoảng **3 - 4 vòng** quanh đường đua để thu thập dữ liệu
4. Simulator sẽ tự động lưu:
   - `driving_log.csv` — ghi lại góc lái, throttle, tốc độ và đường dẫn ảnh tương ứng
   - Thư mục `IMG/` — ảnh từ 3 camera (trái, giữa, phải) ở mỗi frame
5. Đặt `driving_log.csv` vào `data/` và thư mục `IMG/` vào `data/IMG/`

---

## Xử lý dữ liệu

Dữ liệu thô từ simulator được xử lý qua các bước sau (`utils.py`):

**Cân bằng dataset:** Dữ liệu lái thẳng (góc = 0) thường chiếm đa số, gây mất cân bằng. Script giới hạn tối đa 2000 mẫu có góc lái bằng 0 trước khi training.

**Tiền xử lý ảnh (`preprocess`):**
- Crop bỏ phần bầu trời phía trên và mũi xe phía dưới
- Resize về kích thước `200x66` (định dạng NVIDIA)
- Chuyển không gian màu từ RGB sang YUV

**Data Augmentation** (chỉ áp dụng khi training, xác suất 60%):
- Chọn ngẫu nhiên 1 trong 3 camera; camera trái/phải được bù góc lái `±0.2`
- Lật ảnh ngang ngẫu nhiên (và đảo dấu góc lái)
- Dịch chuyển ảnh ngẫu nhiên theo trục X/Y
- Thêm bóng ngẫu nhiên
- Thay đổi độ sáng ngẫu nhiên

---

## Kiến trúc model

Model theo kiến trúc **NVIDIA End-to-End Self-Driving**:

| Layer | Chi tiết |
|---|---|
| Lambda | Chuẩn hóa pixel từ `[0, 255]` về `[-1, 1]` |
| Conv2D × 3 | 24, 36, 48 filters — kernel 5×5 — stride 2×2 — ELU |
| Conv2D × 2 | 64 filters — kernel 3×3 — ELU |
| Dropout | 0.5 |
| Flatten | — |
| Dense | 100 — ELU |
| Dropout | 0.5 |
| Dense | 50 — ELU |
| Dense | 10 — ELU |
| Dense | 1 (output: góc lái) |

**Hyperparameters:** epochs=10, batch_size=32, learning_rate=1e-4, loss=MSE, optimizer=Adam

---

## Cài đặt

```bash
pip install -r requirements.txt
```

---

## Chạy dự án

**Bước 1 — Training:**
```bash
cd src
python main.py
```
Model sau mỗi epoch sẽ được lưu vào `models/model-{epoch}.keras`.

**Bước 2 — Chạy xe tự lái:**

Mở simulator, chọn **Autonomous Mode**, sau đó chạy:
```bash
cd src
python drive.py ../models/model-001.keras
```

Nếu muốn lưu lại ảnh trong quá trình chạy:
```bash
python drive.py ../models/model-001.keras <đường_dẫn_thư_mục_lưu_ảnh>
```

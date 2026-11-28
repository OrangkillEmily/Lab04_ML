# Bài thực hành LAB 04: Dự đoán Giá nhà với Mạng Nơ-ron Đa tầng (`PyTorch MLP Regression`)

## 1. Giới thiệu chung

Bài thực hành **LAB 04 — Practice Exercise 4 (Chapter 5: Artificial Neural Networks)** tại **Trường Đại học Giao thông Vận tải TP.HCM (UTH)** yêu cầu xây dựng hệ thống hồi quy dự đoán giá trị nhà trung vị (`MEDV`, đơn vị `$1,000 USD`) trên bộ dữ liệu **Boston Housing (`506 × 14`)** bằng mạng nơ-ron đa tầng **PyTorch MLP Regression (`BostonMLPNet`)** và đối sánh với 3 mô hình học máy cổ điển (`Linear Regression`, `Decision Tree`, `Random Forest`).

## 2. Cơ sở Lý thuyết Chương 5 & Yêu cầu Kỹ thuật Cốt lõi

1. **Lan truyền thuận & Hàm kích hoạt**:
   - Các tầng ẩn sử dụng `nn.ReLU()` (`max(0, z)`) để học biểu diễn phi tuyến và hạn chế suy giảm gradient.
   - Tầng đầu ra sử dụng hàm tuyến tính `Linear` (`f(z) = z`) vì biến mục tiêu `MEDV` là đại lượng liên tục thuộc `[5.0, 50.0]` (`$5,000 – $50,000 USD`), không bị giới hạn như `Sigmoid` `(0, 1)` hay `Tanh` `(-1, 1)`.
2. **Lan truyền ngược, Tối ưu hóa & Điều chuẩn**:
   - Hàm mất mát: `nn.MSELoss()`, bộ tối ưu `torch.optim.Adam(lr=0.005, weight_decay=0.001)`.
   - Chống quá khớp bằng 3 lớp bảo vệ: L2 (`weight_decay=0.001`), `nn.Dropout(0.05)` và `EarlyStopping(patience=15, min_delta=0.001, restore_best_weights=True)`.
3. **Nguyên tắc Chống Rò rỉ Dữ liệu (Rule 7)**:
   - Đọc trực tiếp `data/raw/boston_housing.csv` (không dùng `load_boston()`).
   - Chia `Test` (`102` mẫu) độc lập trước, chỉ `fit` `StandardScaler` trên `404` mẫu `Train`, rồi mới tách `Train_sub` (`323`) và `Validation` (`81`).
4. **Hệ thống 5 Chỉ số Đánh giá & Kiểm định Mở rộng**:
   - Đánh giá đủ 5 chỉ số: `MSE`, `RMSE`, `MAE`, `MAPE (%)` *(Slide 10 Chương 5)* và `R²`.
   - Bổ sung kiểm toán ngoại lai (`IQR & |Z| > 3`), `5-Fold Cross-Validation`, đối sánh `4` kiến trúc MLP (`Small`, `Baseline`, `Wide`, `Deep`), bảng thống kê `Model Summary` chuẩn `statsmodels` và `8/8` bài kiểm thử đơn vị (`pytest`).

## 3. Bảng Tiêu chí Chấp nhận (`AC01–AC14`)

| Mã AC | Tiêu chí Đánh giá | Minh chứng Kỹ thuật (`Run ID: 20261128_192736_8ef00b`) | Trạng thái |
| :---: | :--- | :--- | :---: |
| `AC01` | Kiến trúc Clean Architecture | Tách bạch `config.yaml`, `src/`, `data/`, `models/`, `reports/`, `docs/`, `notebooks/`, `tests/` | **PASS** |
| `AC02` | Đọc dữ liệu chuẩn Offline | Nạp trực tiếp `data/raw/boston_housing.csv` (`506 × 14`), không gọi `load_boston()` | **PASS** |
| `AC03` | Kiểm định toàn vẹn dữ liệu | Đủ 13 đặc trưng + `MEDV`, `0` missing, `0` duplicates | **PASS** |
| `AC04` | Chống rò rỉ dữ liệu (Rule 7) | `StandardScaler` chỉ fit trên `404` mẫu Train (`leakage_free_verified = True`) | **PASS** |
| `AC05` | Cô lập Test & Validation | Tách `Train_sub (323)` & `Val (81)` từ Train; khóa kín `Test (102)` | **PASS** |
| `AC06` | Kiến trúc PyTorch MLP chuẩn | `13 → 32 (ReLU) → 16 (ReLU) → 1 (Linear)` đúng `993` tham số, `Adam(lr=0.005)` | **PASS** |
| `AC07` | Hội tụ & EarlyStopping | Dừng tại Epoch 56, khôi phục Best Epoch `41` (`Val MSE = 15.8257`) | **PASS** |
| `AC08` | Đối sánh 4 mô hình | So sánh công bằng MLP với Linear Regression, Decision Tree, Random Forest | **PASS** |
| `AC09` | Đầy đủ 5 chỉ số Chương 5 | Tính và vẽ biểu đồ đầy đủ `MSE`, `RMSE`, `MAE`, `MAPE (%)`, `R²` | **PASS** |
| `AC10` | Kho biểu đồ đơn nhất | Đồng bộ `18/18` biểu đồ tại `reports/figures/` và `reports/figures/<run_id>/` | **PASS** |
| `AC11` | Thực thi tự động toàn trình | Chạy trọn vẹn qua `python run_lab04.py` và `notebooks/lab04.ipynb` (66 cells) | **PASS** |
| `AC12` | Báo cáo HTML, PDF & Markdown | Tự động sinh `LAB_04_REPORT.html`, `LAB_04_REPORT.pdf` (9 trang) & Markdown | **PASS** |
| `AC13` | Kiểm thử đơn vị tự động | `pytest tests/test_lab04.py` đạt `8/8 PASSED` | **PASS** |
| `AC14` | K-Fold CV, Outlier & Model Summary | Hoàn tất 5-Fold CV, Tuning 4 MLP, Outlier Audit và `model_summary.csv/.txt` | **PASS** |

## 4. Lệnh Thực thi Nhanh

```bash
python run_lab04.py
python -m src.model_summary
python render_report.py
pytest tests/test_lab04.py -v
```

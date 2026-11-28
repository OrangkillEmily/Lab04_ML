# Preprocessing Phase — Tiền xử lý & Chống Rò rỉ Dữ liệu (`src/preprocess.py`)

## 1. Purpose

Chuẩn bị dữ liệu đầu vào sạch, đồng nhất thang đo cho mạng nơ-ron **PyTorch MLP** và 3 mô hình học máy đối chiếu, đồng thời tuân thủ nghiêm ngặt quy tắc **Chống Rò rỉ Dữ liệu (Anti-Data-Leakage — Rule 7)**:
- Tách riêng tập `Test` (`20%`) ngay từ đầu trước khi tính bất kỳ tham số thống kê nào.
- Chỉ `fit` bộ chuẩn hóa `StandardScaler` trên tập `Train` (`404` mẫu), sau đó dùng chính `μ_train` và `σ_train` đó để `transform` cho `Train` và `Test`.
- Tách tập `Validation` (`81` mẫu) từ tập `Train` đã chuẩn hóa để giám sát `EarlyStopping` của PyTorch MLP mà tuyệt đối không chạm vào tập `Test`.

## 2. Input-Output

### Input
- `data/raw/boston_housing.csv` (`506 × 14`).
- `config.yaml`: `test_size = 0.2`, `validation_split = 0.2`, `random_state = 42`, `scaler_type = "StandardScaler"`.

### Output
- **Các phân vùng dữ liệu đã chuẩn hóa (`data/processed/`)**:
  - `X_train_scaled.pkl` `(404, 13)`, `y_train.pkl` `(404,)` — dùng để huấn luyện 3 mô hình Baseline.
  - `X_train_sub.pkl` `(323, 13)`, `y_train_sub.pkl` `(323,)` — dùng để cập nhật trọng số PyTorch MLP.
  - `X_val_scaled.pkl` `(81, 13)`, `y_val.pkl` `(81,)` — dùng để giám sát `EarlyStopping`.
  - `X_test_scaled.pkl` `(102, 13)`, `y_test.pkl` `(102,)` — khóa kín cho bước đánh giá cuối cùng.
  - `feature_names.pkl` và `scaler_statistics.json` (lưu `μ_train`, `σ_train` và kết quả kiểm toán `leakage_audit`).
- **Bộ chuẩn hóa tái sử dụng (`models/`)**:
  - `models/standard_scaler.pkl` (phục vụ suy luận thực tế ở Inference Phase).
- **Biểu đồ trực quan (`reports/figures/`)**:
  - `train_val_test_split.png`.

## 3. How to do

1. Tách ma trận đặc trưng `X` `(506, 13)` và vector mục tiêu `y = MEDV` `(506,)` bằng `extract_features_and_target()`.
2. Chia tập `Train` (`404` mẫu — `79.84%`) và `Test` (`102` mẫu — `20.16%`) với `test_size = 0.2`, `random_state = 42`.
3. Khởi tạo `StandardScaler(with_mean=True, with_std=True)`, gọi `scaler.fit(X_train)` **duy nhất trên 404 mẫu Train** theo công thức:
   `x_scaled = (x - μ_train) / σ_train`
4. Biến đổi `X_train_scaled = scaler.transform(X_train)` và `X_test_scaled = scaler.transform(X_test)`.
5. Tách tiếp `X_train_scaled` (`404` mẫu) thành `X_train_sub` (`323` mẫu — `63.83%` tổng dữ liệu) và `X_val_scaled` (`81` mẫu — `16.01%` tổng dữ liệu) với `validation_split = 0.2`, `random_state = 42`.
6. Chạy hàm kiểm toán chống rò rỉ dữ liệu (`leakage_audit`) và lưu toàn bộ artifacts xuống `data/processed/` và `models/standard_scaler.pkl`.
7. Thực thi qua `python -m src.preprocess`, bước 3 của `python run_lab04.py`, hoặc Mục 6–8 của `notebooks/lab04.ipynb`.

## 4. Evaluation metrics

Kết quả kiểm toán chống rò rỉ dữ liệu (`leakage_audit` — Run ID `20261128_192736_8ef00b`):

| Chỉ số Kiểm toán | Giá trị Thực nghiệm | Tiêu chuẩn Chấp nhận |
| :--- | :---: | :---: |
| `leakage_free_verified` | `True` | Bắt buộc `True` (AC04) |
| `scaler_samples_seen` | `404` | Đúng bằng số mẫu `Train` (không phải `506`) |
| `max_diff_scaler_mean_vs_train_raw_mean` | `0.0` | Trùng khớp tuyệt đối với `μ_train` |
| `max_abs_train_scaled_mean` | `8.52e-16` | Xấp xỉ `0.0000` (sai số dấu phẩy động) |
| `max_abs_train_scaled_std_error` | `2.22e-16` | Độ lệch chuẩn `Train_scaled` bằng `1.0000` |
| `test_scaled_mean_l2_norm` | `0.460298` | Khác `0` — bằng chứng `Test` dùng `μ_train, σ_train` |

- Phân bố biến mục tiêu `MEDV` đồng đều giữa các phân vùng (`Train_sub`, `Validation`, `Test` đều quanh `$21.49k – $22.84k`), đảm bảo đánh giá công bằng.

## 5. Used data

- **Đầu vào**: `data/raw/boston_housing.csv` (`506` mẫu × `14` cột).
- **Phân bổ đầu ra**:
  - `Train` tổng: `404` mẫu (`79.84%`) = `Train_sub` (`323` mẫu, `63.83%`) + `Validation` (`81` mẫu, `16.01%`).
  - `Test` độc lập: `102` mẫu (`20.16%`).
- **Tất cả 13 đặc trưng** đều được giữ nguyên sau chuẩn hóa Z-Score (không cắt bỏ cột).

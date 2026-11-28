# Linear Regression — Hồi quy Tuyến tính (Baseline 1)

## 1. Purpose

Đóng vai trò mô hình cơ sở tuyến tính (Baseline 1 — tương đương một nơ-ron duy nhất không có tầng ẩn phi tuyến) để định lượng lợi ích thực sự mà các tầng ẩn `ReLU` của mạng **PyTorch MLP Regression** mang lại trên bài toán dự đoán giá nhà Boston.

## 2. Input-Output

### Input
- Ma trận đặc trưng đã chuẩn hóa Z-Score: `X_train_scaled` `(404, 13)`, `y_train` `(404,)`.
- Cấu hình từ `config.yaml`: `fit_intercept = True` (`sklearn.linear_model.LinearRegression`).

### Output
- Tệp mô hình đã lưu: `models/linear_regression.pkl`.
- Hệ số chặn `intercept_ = 22.7965` và vector `13` trọng số `coef_` (`14` tham số tổng cộng):

| Đặc trưng | Trọng số (`w_i`) | Độ lớn (`|w_i|`) | Chiều tác động lên `MEDV` |
| :--- | :---: | :---: | :--- |
| `LSTAT` | `-3.6117` | `3.6117` | Nghịch mạnh nhất |
| `RM` | `+3.1452` | `3.1452` | Thuận mạnh nhất |
| `DIS` | `-3.0819` | `3.0819` | Nghịch |
| `RAD` | `+2.2514` | `2.2514` | Thuận |
| `PTRATIO` | `-2.0378` | `2.0378` | Nghịch |
| `NOX` | `-2.0223` | `2.0223` | Nghịch |
| `TAX` | `-1.7670` | `1.7670` | Nghịch |
| `B` | `+1.1296` | `1.1296` | Thuận |
| `CRIM` | `-1.0021` | `1.0021` | Nghịch |
| `CHAS` | `+0.7187` | `0.7187` | Thuận |
| `ZN` | `+0.6963` | `0.6963` | Thuận |
| `INDUS` | `+0.2781` | `0.2781` | Thuận nhẹ |
| `AGE` | `-0.1760` | `0.1760` | Nghịch nhẹ |

## 3. How to do

1. Khởi tạo `LinearRegression(fit_intercept=True)` thông qua `build_baseline_models()` trong `src/model.py`.
2. Tìm nghiệm đóng theo phương pháp Bình phương Tối thiểu Thông thường (**OLS — Ordinary Least Squares**): `ŷ = X w + b` sao cho cực tiểu hóa `∑(y_i - ŷ_i)²`.
3. Lưu mô hình vào `models/linear_regression.pkl` và đánh giá trên `X_test_scaled` (`102` mẫu) cũng như 5-Fold CV (`506` mẫu).

## 4. Evaluation metrics

- **Trên Tập Kiểm tra Độc lập (`Test Set` — 102 mẫu)**:
  - `Test MSE = 24.2911` | `Test RMSE = 4.9286` | `Test MAE = 3.1891` | `Test MAPE = 16.87%` (`16.8664%`).
  - `Test R² = 0.6688` | `Train R² = 0.7509` | `Max Error = 25.2604`.
  - Phần dư: `Mean = +0.2358`, `Std = 4.9230`, `Within ±$3k = 58.82%`.
  - Thời gian huấn luyện: `0.0021s` (nhanh nhất trong 4 mô hình) | Thời gian dự đoán: `0.000420s`.
- **Trên 5-Fold Cross-Validation (`506` mẫu)**:
  - `CV MSE = 23.4886 ± 2.0601`, `CV RMSE = 4.8428`, `CV MAE = 3.3885`, `CV MAPE = 17.01%`, `CV R² = 0.7152 ± 0.0419`.
- **Chẩn đoán `Model Summary`**:
  - `Log-Likelihood = -1194.3221`, `AIC = 2416.6443`, `BIC = 2472.6641`, `F-statistic = 90.4266`, `Durbin-Watson = 2.1141`.
- **Nhận định**: Bị giới hạn dưới khớp (*Underfitting*) do giả định tuyến tính không nắm bắt được quan hệ cong giữa `LSTAT`, `RM` và `MEDV`.

## 5. Used data

- Huấn luyện trên `X_train_scaled` (`404` mẫu), đánh giá trên `X_test_scaled` (`102` mẫu) và 5-Fold CV trên `506` mẫu từ `data/raw/boston_housing.csv`.
- Mã nguồn liên quan: `src/model.py`, `src/train.py`, `src/evaluate.py`, Cell 37 `notebooks/lab04.ipynb`.

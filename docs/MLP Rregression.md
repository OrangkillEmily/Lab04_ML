# Multilayer Perceptron Regression (`PyTorch BostonMLPNet`)

## 1. Purpose

Xây dựng mô hình trọng tâm của bài thực hành LAB04: mạng nơ-ron nhân tạo đa tầng **Multilayer Perceptron (MLP) Regression** triển khai bằng **PyTorch (`torch.nn.Module`)** để học các mối quan hệ phi tuyến phức tạp giữa 13 đặc trưng đô thị Boston và giá nhà trung vị `MEDV`.

## 2. Input-Output

### Input
- Ma trận đặc trưng đã chuẩn hóa Z-Score: `X_train_sub` `(323, 13)` cho huấn luyện, `X_val_scaled` `(81, 13)` cho kiểm định `EarlyStopping`, `X_test_scaled` `(102, 13)` cho đánh giá cuối cùng.
- Siêu tham số từ `config.yaml`: `hidden_layers = [32, 16]`, `learning_rate = 0.005`, `weight_decay = 0.001`, `dropout = 0.05`, `batch_size = 32`, `epochs = 100`, `patience = 15`.

### Output
- Trọng số mô hình tối ưu: `models/mlp_regression.pth`.
- Lịch sử hội tụ từng epoch: `models/mlp_training_history.csv` & `.json`.
- Dự đoán giá nhà liên tục `ŷ` (đơn vị `$1,000 USD`) và bảng chẩn đoán tầng trọng số trong `docs/Model_Summary.md`.

### Cấu trúc Tham số Mô hình (`993` Trainable Parameters)

| Tầng (Layer) | Kích thước (Shape) | Hàm kích hoạt | Số tham số | `W_mean` | `W_std` | `W_L2Norm` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `hidden_layer_1` (`nn.Linear`) | `13 → 32` | `ReLU` | 448 | `-0.0539` | `0.4498` | `9.2408` |
| `dropout_1` (`nn.Dropout`) | `p = 0.05` | `None` | 0 | `0.0000` | `0.0000` | `0.0000` |
| `hidden_layer_2` (`nn.Linear`) | `32 → 16` | `ReLU` | 528 | `+0.0224` | `0.2890` | `6.5591` |
| `dropout_2` (`nn.Dropout`) | `p = 0.05` | `None` | 0 | `0.0000` | `0.0000` | `0.0000` |
| `output_layer` (`nn.Linear`) | `16 → 1` | `Linear` | 17 | `+0.1482` | `0.4480` | `1.8875` |
| **Tổng cộng** | — | — | **993** | — | — | — |

## 3. How to do

1. **Lan truyền thuận (Forward Propagation)**:
   - `z^(1) = X W^(1) + b^(1)`, `a^(1) = ReLU(z^(1))` (`32` nơ-ron) → `Dropout(0.05)`.
   - `z^(2) = a^(1) W^(2) + b^(2)`, `a^(2) = ReLU(z^(2))` (`16` nơ-ron) → `Dropout(0.05)`.
   - `ŷ = z^(3) = a^(2) W^(3) + b^(3)` (tầng đầu ra `Linear` cho giá trị thực dương liên tục `MEDV ∈ [5.0, 50.0]`).
2. **Khởi tạo trọng số**: **He Normal (`kaiming_normal_`)** cho các tầng `ReLU` và **Xavier Uniform (`xavier_uniform_`)** cho tầng `Linear`.
3. **Hàm mất mát & Tối ưu hóa**: Tối thiểu hóa `MSELoss` bằng `torch.optim.Adam(lr=0.005, weight_decay=0.001)` qua `DataLoader(batch_size=32, shuffle=True)` trên thiết bị `CUDA/CPU`.
4. **Chống quá khớp (Regularization)**: Kết hợp đồng thời 3 cơ chế: L2 (`weight_decay = 0.001`), `Dropout (p = 0.05)` và `EarlyStopping (patience = 15, min_delta = 0.001)` khôi phục trọng số tại **Epoch 41/56**.

## 4. Evaluation metrics

- **Trên Tập Kiểm tra Độc lập (`Test Set` — 102 mẫu)**:
  - `Test MSE = 13.5348` (giảm **44.28%** so với `Linear Regression`).
  - `Test RMSE = 3.6790` (`~$3,679 USD`).
  - `Test MAE = 2.2902` (`~$2,290 USD`).
  - `Test MAPE = 12.09%` (`12.0913%`).
  - `Test R² = 0.8154` | `Train R² = 0.8857` | `Within ±$3k = 76.47%`.
  - Thời gian huấn luyện: `6.6665s` | Thời gian dự đoán: `0.001837s`.
- **Trên 5-Fold Cross-Validation (`506` mẫu)**:
  - **`CV MSE = 12.4888 ± 2.7870`**, **`CV R² = 0.8483 ± 0.0352`** (đứng đầu cả 4 mô hình), `CV RMSE = 3.5177`, `CV MAE = 2.4428`, `CV MAPE = 11.99%`.
- **Chẩn đoán `Model Summary`**:
  - `Log-Likelihood = -1036.9087`, `AIC = 2101.8174`, `BIC = 2157.8373`, `F-statistic = 232.5167`, `Durbin-Watson = 2.0024`, `Mean Residual = +0.0121`.
- **Mở rộng Tuning kiến trúc**: Khi thu gọn xuống `MLP_Small (13→16→8→1)` (`369` tham số), kết quả trên Test cải thiện lên `Test MSE = 12.4992`, `Test MAPE = 11.84%`, `Test R² = 0.8296`.

## 5. Used data

- `X_train_sub` (`323` mẫu) để cập nhật trọng số, `X_val_scaled` (`81` mẫu) cho `EarlyStopping`, `X_test_scaled` (`102` mẫu) cho đánh giá Hold-out và toàn bộ `506` mẫu cho 5-Fold Cross-Validation.
- Mã nguồn liên quan: `src/model.py`, `src/train.py`, `src/evaluate.py`, `src/model_summary.py`.

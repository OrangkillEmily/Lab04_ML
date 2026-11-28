# Evaluation Phase — Đánh giá 5 Chỉ số, 5-Fold CV & Tuning MLP (`src/evaluate.py`, `src/model_summary.py`)

## 1. Purpose

Đánh giá khách quan, đa chiều hiệu năng tổng quát hóa của **PyTorch MLP Regression** và 3 mô hình đối chiếu trên tập kiểm tra độc lập (`Test Set`), đồng thời mở rộng kiểm định bằng **5-Fold Cross-Validation**, khảo sát **Tuning 4 kiến trúc MLP** và chẩn đoán thống kê phần dư chuẩn **`statsmodels` (`Model Summary`)**.

## 2. Input-Output

### Input
- Các mô hình đã huấn luyện trong `models/` (`mlp_regression.pth`, `linear_regression.pkl`, `decision_tree.pkl`, `random_forest.pkl`).
- Tập dữ liệu kiểm tra `X_test_scaled` `(102, 13)`, `y_test` `(102,)` và dữ liệu gốc `data/raw/boston_housing.csv` (cho 5-Fold CV).

### Output
- **Bảng chỉ số & dự đoán (`reports/metrics/` & `reports/predictions/`)**:
  - `test_metrics_comparison.csv`, `metrics_summary.csv`, `evaluation_latest.json`.
  - `kfold_cross_validation.csv` (kết quả 5-Fold CV cho 4 mô hình).
  - `mlp_architecture_tuning.csv` (đối sánh 4 kiến trúc MLP: Small, Baseline, Wide, Deep).
  - `model_summary.csv`, `model_summary.txt` và `docs/Model_Summary.md` (chẩn đoán thống kê 7 mô hình).
  - `reports/predictions/test_predictions_latest.csv` (dự đoán, phần dư và `APE %` từng căn hộ trên Test).
- **Biểu đồ đánh giá (`reports/figures/`)**:
  - `actual_vs_predicted_mlp.png`, `actual_vs_predicted_all.png`.
  - `residual_plot_all.png`, `residual_distribution_all.png`.
  - `model_comparison_mse.png`, `model_comparison_mae.png`, `model_comparison_mape.png`, `model_comparison_r2.png`.
  - `kfold_cv_comparison.png`, `mlp_architecture_tuning.png`.

## 3. How to do

1. **Đánh giá Hold-out Test (`src/evaluate.py`)**:
   - Nạp lại 4 mô hình, dự đoán trên `X_test_scaled` (`102` mẫu) và đo thời gian suy luận (`Prediction_Time_Sec`).
   - Tính bộ 5 chỉ số hồi quy Chương 5 (`MSE`, `RMSE`, `MAE`, `MAPE %`, `R²`) cùng `Max_Error`.
   - Tính phần dư `e_i = y_i - ŷ_i`, sai số phần trăm `APE_i (%)` và tỷ lệ dự đoán nằm trong ngưỡng `±$3,000 USD`.
2. **Đánh giá 5-Fold Cross-Validation (`src/model_summary.py`)**:
   - Chia `506` mẫu thành `5` Folds độc lập; trong mỗi Fold chỉ `fit` `StandardScaler` trên 4 phần huấn luyện (`~405` mẫu) rồi mới `transform` phần kiểm định (`~101` mẫu).
   - Tổng hợp kỳ vọng và độ lệch chuẩn (`Mean ± Std`) của `MSE`, `R²` và thời gian chạy.
3. **Tuning 4 kiến trúc PyTorch MLP (`src/model_summary.py`)**:
   - Huấn luyện và so sánh `MLP_Small [16, 8]`, `MLP_Baseline [32, 16]`, `MLP_Wide [64, 32]` và `MLP_Deep [64, 32, 16]` trong cùng cấu hình tối ưu hóa.
4. **Chẩn đoán thống kê `Model Summary`**:
   - Tính `Log-Likelihood`, `AIC`, `BIC`, `HQIC`, `F-statistic`, `Durbin-Watson`, `Ljung-Box (Q)`, `Jarque-Bera (JB)` và thống kê trọng số từng tầng PyTorch.
5. Thực thi qua `python -m src.evaluate`, `python -m src.model_summary` hoặc Mục 16–21 của `notebooks/lab04.ipynb`.

## 4. Evaluation metrics

### 4.1. Kết quả trên Tập Kiểm tra Độc lập (`Test Set` — 102 mẫu)

| Mô hình | Test MSE (↓) | Test RMSE (↓) | Test MAE (↓) | Test MAPE (↓) | Test R² (↑) | Max Error | Within ±$3k |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MLP Regression** | 13.5348 | 3.6790 | 2.2902 | 12.09% | 0.8154 | 26.2101 | 76.47% |
| **Linear Regression** | 24.2911 | 4.9286 | 3.1891 | 16.87% | 0.6688 | 25.2604 | 58.82% |
| **Decision Tree** | **10.5431** | **3.2470** | 2.5192 | 13.88% | **0.8562** | **10.6500** | 68.63% |
| **Random Forest** | 11.5205 | 3.3942 | **2.0994** | **10.82%** | 0.8429 | 22.6003 | **81.37%** |

### 4.2. Kết quả 5-Fold Cross-Validation (`506` mẫu)

| Mô hình | CV MSE (Mean ± Std) | CV RMSE | CV MAE | CV MAPE | CV R² (Mean ± Std) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **MLP Regression** | **12.4888 ± 2.7870** | **3.5177** | 2.4428 | 11.99% | **0.8483 ± 0.0352** |
| **Random Forest** | 12.5518 ± 1.9864 | 3.5339 | **2.3361** | **11.68%** | 0.8459 ± 0.0395 |
| **Decision Tree** | 18.3829 ± 11.6161 | 4.1529 | 2.8782 | 14.54% | 0.7832 ± 0.1212 |
| **Linear Regression** | 23.4886 ± 2.0601 | 4.8428 | 3.3885 | 17.01% | 0.7152 ± 0.0419 |

### 4.3. Kết quả Tuning 4 Kiến trúc PyTorch MLP

| Kiến trúc | Tham số | Train MSE | Val MSE | Test MSE | Test MAPE | Test R² |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `MLP_Small (13→16→8→1)` | 369 | 8.4158 | 14.6431 | **12.4992** | **11.84%** | **0.8296** |
| `MLP_Baseline (13→32→16→1)` | 993 | 8.4487 | 15.8257 | 13.5348 | 12.09% | 0.8154 |
| `MLP_Wide (13→64→32→1)` | 3,009 | 8.3452 | 14.6707 | 13.7687 | 12.92% | 0.8122 |
| `MLP_Deep (13→64→32→16→1)` | 3,521 | 7.4476 | 12.8325 | 13.7648 | 13.26% | 0.8123 |

### 4.4. Chẩn đoán Phần dư (`MLP_Baseline`)
- `Mean Residual = +0.0121` (gần 0 nhất trong 4 mô hình), `Durbin-Watson = 2.0024` (không có tự tương quan bậc 1), `Ljung-Box Prob(Q) = 0.92`, `F-statistic = 232.5167`.

## 5. Used data

- **Đánh giá Hold-out**: `102` mẫu `Test` độc lập (`X_test_scaled`, `y_test`) và `404` mẫu `Train` (`X_train_scaled`, `y_train`).
- **Đánh giá 5-Fold Cross-Validation**: Toàn bộ `506` mẫu từ `data/raw/boston_housing.csv` chia thành 5 Fold không rò rỉ.

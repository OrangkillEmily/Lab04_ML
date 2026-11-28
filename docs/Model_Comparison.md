# Đối chiếu và Phân tích Chuyên sâu các Mô hình Hồi quy (`model_comparison.md`)

Tài liệu này tổng hợp và đối chiếu toàn diện kết quả thực nghiệm phiên bản **PyTorch Edition (`Run ID: 20261128_192736_8ef00b`)** giữa 4 mô hình chính trên tập Hold-out Test, kiểm định chéo 5-Fold Cross-Validation và thử nghiệm Tuning 4 kiến trúc PyTorch MLP.

## 1. Bảng So sánh Tổng hợp trên Tập Kiểm tra Độc lập (`Test Set` — 102 mẫu)

| Mô hình | Test MSE (↓) | Test RMSE (↓) | Test MAE (↓) | Test MAPE (↓) | Test R² (↑) | Train R² | Within ±$3k | Train Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MLP Regression (PyTorch)** | 13.5348 | 3.6790 | 2.2902 | 12.09% | 0.8154 | 0.8857 | 76.47% | 6.6665s |
| **Linear Regression (OLS)** | 24.2911 | 4.9286 | 3.1891 | 16.87% | 0.6688 | 0.7509 | 58.82% | 0.0021s |
| **Decision Tree (`depth=6`)** | **10.5431** | **3.2470** | 2.5192 | 13.88% | **0.8562** | 0.9229 | 68.63% | 0.0038s |
| **Random Forest (`100 trees`)** | 11.5205 | 3.3942 | **2.0994** | **10.82%** | 0.8429 | 0.9526 | **81.37%** | 0.1821s |

## 2. Bảng Đối chiếu 5-Fold Cross-Validation (`506` mẫu — Đánh giá Tính ổn định)

| Mô hình | CV MSE (Mean ± Std) | CV RMSE | CV MAE | CV MAPE | CV R² (Mean ± Std) | Max Err (Mean / Max) | Tổng thời gian |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MLP Regression (PyTorch)** | **12.4888 ± 2.7870** | **3.5177** | 2.4428 | 11.99% | **0.8483 ± 0.0352** | 17.68 / 24.32 | 21.6900s |
| **Random Forest** | 12.5518 ± 1.9864 | 3.5339 | **2.3361** | **11.68%** | 0.8459 ± 0.0395 | 18.12 / 26.25 | 0.8269s |
| **Decision Tree** | 18.3829 ± 11.6161 | 4.1529 | 2.8782 | 14.54% | 0.7832 ± 0.1212 | 15.87 / 30.73 | 0.0181s |
| **Linear Regression** | 23.4886 ± 2.0601 | 4.8428 | 3.3885 | 17.01% | 0.7152 ± 0.0419 | 21.79 / 27.65 | 0.0058s |

## 3. Đối chiếu Tuning 4 Kiến trúc PyTorch MLP (Bias–Variance Trade-off)

| Kiến trúc | Hidden Units | Tham số | Train MSE | Val MSE | Test MSE | Test RMSE | Test MAE | Test MAPE | Test R² |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `MLP_Small` | `[16, 8]` | 369 | 8.4158 | 14.6431 | **12.4992** | **3.5354** | **2.2884** | **11.84%** | **0.8296** |
| `MLP_Baseline` | `[32, 16]` | 993 | 8.4487 | 15.8257 | 13.5348 | 3.6790 | 2.2902 | 12.09% | 0.8154 |
| `MLP_Wide` | `[64, 32]` | 3,009 | 8.3452 | 14.6707 | 13.7687 | 3.7106 | 2.4422 | 12.92% | 0.8122 |
| `MLP_Deep` | `[64, 32, 16]` | 3,521 | 7.4476 | 12.8325 | 13.7648 | 3.7101 | 2.6371 | 13.26% | 0.8123 |

## 4. Phân tích Học thuật về Từng Mô hình

1. **PyTorch MLP Regression (`BostonMLPNet`)**:
   - Giảm **44.28% Test MSE** so với `Linear Regression` (`13.5348` vs `24.2911`) nhờ 2 tầng ẩn `ReLU` học tốt quan hệ phi tuyến.
   - Đạt **độ chính xác trung bình cao nhất trên 5-Fold Cross-Validation (`CV R² = 0.8483 ± 0.0352`, `CV MSE = 12.4888`)** và có phần dư trung bình gần `0` nhất (`+0.0121`), `Durbin-Watson = 2.0024`.
   - Khi thu gọn dung lượng xuống `MLP_Small` (`369` tham số), mô hình tổng quát hóa trên Test còn tốt hơn (`Test R² = 0.8296`, `Test MSE = 12.4992`), cho thấy trên bộ dữ liệu cỡ nhỏ (`506` mẫu), tăng dung lượng quá lớn (`MLP_Wide`, `MLP_Deep`) không mang lại cải thiện trên Test.
2. **Random Forest Regression (`100` cây)**:
   - Đạt `MAE` (`2.0994`), `MAPE` (`10.82%`) và tỷ lệ dự đoán trong `±$3k` (`81.37%`) tốt nhất trên Test, đồng thời có độ lệch chuẩn `CV MSE` thấp nhất (`± 1.9864`) với thời gian huấn luyện chỉ `0.1821s`.
3. **Decision Tree Regression (`max_depth = 6`)**:
   - Đạt `Test R² = 0.8562` và `Test MSE = 10.5431` tốt nhất trên phép chia Hold-out `random_state = 42`, nhưng khi đánh giá 5-Fold CV lại tụt xuống `CV R² = 0.7832 ± 0.1212` (`CV MSE = 18.3829 ± 11.6161`), chứng tỏ độ nhạy cao với cách chia dữ liệu.
4. **Linear Regression (OLS)**:
   - Huấn luyện nhanh nhất (`0.0021s`) và dễ giải thích trực tiếp hệ số, nhưng bị giới hạn tuyến tính (`Test R² = 0.6688`, `CV R² = 0.7152`).

## 5. Biểu đồ Trực quan Liên quan (`reports/figures/`)

- `model_comparison_mse.png`, `model_comparison_mae.png`, `model_comparison_mape.png`, `model_comparison_r2.png`.
- `actual_vs_predicted_all.png`, `residual_plot_all.png`, `residual_distribution_all.png`.
- `kfold_cv_comparison.png`, `mlp_architecture_tuning.png`, `training_time_comparison.png`.

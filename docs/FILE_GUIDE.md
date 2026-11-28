# Hướng dẫn Kiến trúc Tệp tin Toàn diện (`FILE_GUIDE.md`)

Tài liệu này mô tả vai trò và mối liên kết giữa tất cả các tệp tin trong phiên bản hiện tại của dự án **ML-04 (LAB04 — PyTorch Edition, v1.1.0)**.

## 1. Nhóm Tệp Gốc (Root Files)

| Tệp tin | Vai trò chính |
| :--- | :--- |
| `README.md` | Tổng quan dự án, cấu trúc thư mục, bảng kết quả chính thức và hướng dẫn chạy nhanh |
| `config.yaml` | Cấu hình trung tâm cho Dataset, StandardScaler, PyTorch MLP (`lr`, `weight_decay`, `dropout`, `EarlyStopping`), 3 Baseline và đường dẫn |
| `requirements.txt` | Danh sách thư viện cần thiết (`torch`, `scikit-learn`, `numpy`, `pandas`, `matplotlib`, `seaborn`, `scipy`, `pyyaml`, `joblib`, `pytest`, `jupyter`) |
| `run_lab04.py` | Điểm khởi chạy tự động toàn bộ Pipeline 6 bước bằng 1 lệnh |
| `render_report.py` | Kết xuất báo cáo HTML tương tác và PDF giao diện UTH từ số liệu thực nghiệm và 18 biểu đồ |
| `.gitignore` | Loại trừ `.venv/`, `__pycache__/`, tệp tạm và bộ nhớ đệm |

## 2. Nhóm Mã nguồn Cốt lõi (`src/`)

| Module | Trách nhiệm chính | Đầu ra tiêu biểu |
| :--- | :--- | :--- |
| `src/__init__.py` | Khai báo package `src` | — |
| `src/utils.py` | Đọc `config.yaml`, cố định seed (`random`, `numpy`, `torch`), tiện ích lưu/đọc JSON và pickle | `seed_status` |
| `src/tracking.py` | Khởi tạo `Run ID`, ghi nhật ký thực thi và cập nhật tiến độ | `logs/`, `docs/experiment_logs.csv` |
| `src/data_loader.py` | Đọc trực tiếp `data/raw/boston_housing.csv`, mô tả 14 biến và kiểm tra toàn vẹn | `df_housing (506×14)` |
| `src/eda.py` | Thống kê mô tả, ma trận tương quan Pearson, kiểm toán ngoại lai IQR/Z-Score | `eda_*.csv`, `eda_summary.json`, 4 biểu đồ EDA |
| `src/preprocess.py` | Chia `Train_sub (323)` / `Val (81)` / `Test (102)`, fit `StandardScaler` chỉ trên Train & Leakage Audit | `data/processed/*.pkl`, `models/standard_scaler.pkl` |
| `src/model.py` | Định nghĩa `BostonHousingDataset`, `BostonMLPNet(nn.Module)` (`993` params), hàm `load_mlp_model()`, `get_backend_info()` và 3 Baseline | Kiến trúc PyTorch & scikit-learn |
| `src/train.py` | Vòng lặp huấn luyện PyTorch (`DataLoader`, `Adam`, `MSELoss`, `EarlyStopping` trên CUDA/CPU) & huấn luyện 3 Baseline | `models/mlp_regression.pth`, `*.pkl`, `mlp_training_history.*` |
| `src/evaluate.py` | Tính 5 chỉ số (`MSE`, `RMSE`, `MAE`, `MAPE %`, `R²`), phần dư và `APE %` trên tập Test | `test_metrics_comparison.csv`, `test_predictions_latest.csv` |
| `src/model_summary.py` | Chạy `5-Fold Cross-Validation`, Tuning `4` kiến trúc MLP và xuất chẩn đoán `statsmodels` cho 7 mô hình | `kfold_cross_validation.csv`, `mlp_architecture_tuning.csv`, `model_summary.csv/.txt`, `docs/Model_Summary.md` |
| `src/visualize.py` | Sinh toàn bộ `18` biểu đồ chất lượng cao (`300 DPI`) lưu về `reports/figures/` | 18 tệp `.png` |
| `src/report.py` | Tổng hợp kết quả và gọi kết xuất báo cáo đồng bộ Markdown/HTML/PDF | `reports/LAB_04_REPORT.html/.pdf` |

## 3. Nhóm Kiểm thử & Notebook (`tests/`, `notebooks/`)

- `tests/test_lab04.py`: Bộ `8` bài kiểm thử đơn vị tự động chạy bằng `pytest` (xác thực dữ liệu, chống rò rỉ, Forward/Backprop PyTorch, công thức chỉ số, điều chuẩn và K-Fold).
- `notebooks/lab04.ipynb`: Báo cáo thực nghiệm tương tác gồm `21` phần (`66` cells đã chạy hoàn chỉnh) tích hợp code, bảng số liệu và biểu đồ.

## 4. Nhóm Tài liệu Kỹ thuật (`docs/`)

- **7 tài liệu theo Pha** (đều đủ 5 mục `Purpose`, `Input-Output`, `How to do`, `Evaluation metrics`, `Used data`): `Eda_Phase.md`, `Preprocessing_Phase.md`, `Feature_Engineering_Phase.md`, `Training_Phase.md`, `Evaluation_Phase.md`, `Inference_Phase.md`, `Tests_Phase.md`.
- **4 tài liệu theo Mô hình & Đối chiếu**: `MLP_Regression.md`, `LinearRegression.md`, `DecisionTreeRegression.md`, `RandomForestRegression.md`, `model_comparison.md`.
- **Tài liệu Mô tả & Hướng dẫn**: `LAB_04_DESCRIPTION.md`, `EXECUTION_GUIDE.md`, `FILE_GUIDE.md`.
- **Tài liệu Tự động Sinh bởi Pipeline**: `Model_Summary.md` và `experiment_logs.csv`.

## 5. Danh mục 18 Biểu đồ Đồng bộ (`reports/figures/`)

1. `target_distribution.png` — Phân phối biến mục tiêu `MEDV`.
2. `correlation_heatmap.png` — Ma trận tương quan Pearson 14 biến.
3. `feature_distributions.png` — Phân phối 13 đặc trưng đầu vào.
4. `feature_target_relationships.png` — Quan hệ phi tuyến 6 đặc trưng trọng yếu với `MEDV`.
5. `train_val_test_split.png` — Cấu trúc phân chia `Train_sub / Val / Test`.
6. `mlp_training_loss_curve.png` — Đường cong Training MSE Loss của PyTorch MLP.
7. `mlp_train_vs_val_loss.png` — Đối chiếu Train vs Validation MSE & MAE (Best Epoch 41).
8. `training_time_comparison.png` — So sánh thời gian huấn luyện 4 mô hình.
9. `actual_vs_predicted_mlp.png` — Giá thực tế vs dự đoán của PyTorch MLP trên Test.
10. `actual_vs_predicted_all.png` — Giá thực tế vs dự đoán của cả 4 mô hình.
11. `residual_plot_all.png` — Biểu đồ phần dư theo giá trị dự đoán.
12. `residual_distribution_all.png` — Phân phối phần dư của 4 mô hình.
13. `model_comparison_mse.png` — So sánh Test MSE.
14. `model_comparison_mae.png` — So sánh Test MAE.
15. `model_comparison_mape.png` — So sánh Test MAPE (%).
16. `model_comparison_r2.png` — So sánh Test R².
17. `kfold_cv_comparison.png` — Kết quả 5-Fold Cross-Validation (`Mean ± Std`).
18. `mlp_architecture_tuning.png` — Đối sánh 4 kiến trúc PyTorch MLP (`Small`, `Baseline`, `Wide`, `Deep`).

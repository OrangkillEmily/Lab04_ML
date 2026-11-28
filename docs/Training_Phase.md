# Training Phase — Huấn luyện PyTorch MLP & 3 Mô hình Đối chiếu (`src/model.py`, `src/train.py`)

## 1. Purpose

Xây dựng và huấn luyện đồng bộ mô hình trọng tâm **PyTorch Multilayer Perceptron (`BostonMLPNet`)** cùng 3 mô hình học máy cổ điển (**Linear Regression**, **Decision Tree**, **Random Forest**) với hạt giống ngẫu nhiên cố định (`random_state = 42` trên Python, NumPy và PyTorch), đảm bảo khả năng tái lập 100%, đo lường thời gian huấn luyện thực tế và lưu trữ toàn bộ trọng số cùng lịch sử hội tụ.

## 2. Input-Output

### Input
- Dữ liệu đã tiền xử lý từ `data/processed/`:
  - Cho **PyTorch MLP**: `X_train_sub` `(323, 13)`, `y_train_sub` `(323,)`, `X_val_scaled` `(81, 13)`, `y_val` `(81,)`.
  - Cho **3 Baseline**: `X_train_scaled` `(404, 13)`, `y_train` `(404,)`.
- Cấu hình siêu tham số trong `config.yaml`.

### Output
- **Mô hình đã huấn luyện (`models/`)**:
  - `models/mlp_regression.pth` (checkpoint PyTorch `state_dict` tối ưu tại Best Epoch).
  - `models/linear_regression.pkl`, `models/decision_tree.pkl`, `models/random_forest.pkl`.
- **Lịch sử & siêu dữ liệu huấn luyện (`models/`)**:
  - `models/mlp_training_history.csv` & `models/mlp_training_history.json` (lưu `loss`, `mae`, `mape`, `val_loss`, `val_mae`, `val_mape` qua từng epoch).
  - `models/training_metadata.json` (thời gian huấn luyện, thiết bị CUDA/CPU, `best_epoch`).
- **Biểu đồ huấn luyện (`reports/figures/`)**:
  - `mlp_training_loss_curve.png`, `mlp_train_vs_val_loss.png`, `training_time_comparison.png`.

## 3. How to do

1. **Khởi tạo môi trường tái lập**: Gọi `set_global_seeds(42)` cố định `random`, `numpy` và `torch` (`CUDA/CPU`), tự động phát hiện thiết bị (`PyTorch (torch.nn.Module | CUDA)`).
2. **Định nghĩa kiến trúc PyTorch (`src/model.py`)**:
   - Đóng gói dữ liệu vào `BostonHousingDataset(Dataset)` và `DataLoader(batch_size=32, shuffle=True)` (`11` mini-batches/epoch).
   - Khởi tạo `BostonMLPNet(nn.Module)`: `nn.Linear(13, 32) → nn.ReLU() → nn.Dropout(0.05) → nn.Linear(32, 16) → nn.ReLU() → nn.Dropout(0.05) → nn.Linear(16, 1)` với tổng `993` tham số huấn luyện.
   - Khởi tạo trọng số **He Normal (`kaiming_normal_`)** cho các tầng `ReLU` và **Xavier Uniform (`xavier_uniform_`)** cho tầng `Linear`.
3. **Vòng lặp huấn luyện PyTorch (`src/train.py`)**:
   - Hàm mất mát: `nn.MSELoss()`.
   - Bộ tối ưu: `torch.optim.Adam(lr=0.005, weight_decay=0.001)` (tích hợp điều chuẩn L2).
   - Mỗi epoch thực hiện đủ 6 bước chuẩn: chuyển batch lên device → `optimizer.zero_grad()` → `forward` → tính `loss` → `loss.backward()` → `optimizer.step()`.
   - Đánh giá trên `X_val_scaled` trong ngữ cảnh `model.eval()` + `torch.no_grad()`.
   - **EarlyStopping**: Theo dõi `val_loss` với `patience = 15`, `min_delta = 0.001`, `restore_best_weights = True`.
4. **Huấn luyện 3 Baseline (scikit-learn)** trên `X_train_scaled` (`404` mẫu):
   - `LinearRegression(fit_intercept=True)`.
   - `DecisionTreeRegressor(max_depth=6, min_samples_split=5, min_samples_leaf=2, random_state=42)`.
   - `RandomForestRegressor(n_estimators=100, max_depth=10, min_samples_split=4, min_samples_leaf=2, max_features="sqrt", random_state=42)`.
5. Thực thi qua `python -m src.train`, bước 4 của `python run_lab04.py`, hoặc Mục 9–12 của `notebooks/lab04.ipynb`.

## 4. Evaluation metrics

- **Quá trình hội tụ PyTorch MLP (`Run ID: 20261128_192736_8ef00b`)**:
  - Tổng số epoch cấu hình: `100` | Số epoch thực chạy: `56` | **Best Epoch: `41`**.
  - `Train MSE` giảm liên tục từ `511.1486` (Epoch 1) xuống `8.4487` (Epoch 41) và `8.1125` (Epoch 56).
  - Tại **Best Epoch 41**: `Train MSE = 8.4487`, `Train MAE = 2.0542`, `Train MAPE = 10.24%` | `Val MSE = 15.8257`, `Val MAE = 2.8341`, `Val MAPE = 13.85%`.
  - `Best Validation MAE` toàn quá trình: `2.7935`.
- **Hiệu năng trên tập Train tổng (`404` mẫu) & Thời gian huấn luyện**:

| Mô hình | Train MSE | Train MAPE | Train R² | Thời gian huấn luyện |
| :--- | :---: | :---: | :---: | :---: |
| **MLP Regression (PyTorch CUDA)** | 9.9278 | 10.96% | 0.8857 | 6.6665s |
| **Linear Regression** | 21.6414 | 16.57% | 0.7509 | 0.0021s |
| **Decision Tree** | 6.6944 | 9.60% | 0.9229 | 0.0038s |
| **Random Forest** | 4.1200 | 6.63% | 0.9526 | 0.1821s |

## 5. Used data

- **PyTorch MLP**: `X_train_sub` (`323` mẫu) để cập nhật trọng số và `X_val_scaled` (`81` mẫu) để giám sát `EarlyStopping`.
- **3 Baseline Models**: `X_train_scaled` (`404` mẫu).
- **Tập Test (`102` mẫu)**: Hoàn toàn không được nạp hay sử dụng trong pha Training.

# LAB04 — MULTILAYER PERCEPTRON REGRESSION: DỰ ĐOÁN GIÁ NHÀ (PYTORCH EDITION)

Dự án thực hành **Machine Learning — Practice Exercise 4 (Chapter 5: Artificial Neural Networks)** tại **Trường Đại học Giao thông Vận tải TP.HCM (UTH)**. Hệ thống xây dựng mô hình dự đoán giá nhà trung vị (`MEDV`, đơn vị `$1,000 USD`) bằng mạng nơ-ron đa tầng **PyTorch Multilayer Perceptron (`BostonMLPNet`)** và đối sánh toàn diện với 3 mô hình học máy cổ điển (**Linear Regression**, **Decision Tree Regression**, **Random Forest Regression**) trên cùng bộ dữ liệu chuẩn **Boston Housing Dataset**.

## 1. Tổng quan Dự án & Phát biểu Bài toán

- **Bài toán**: Hồi quy giám sát (*Supervised Regression*) — Dự đoán giá trị nhà trung vị `MEDV` từ 13 đặc trưng kinh tế - xã hội, quy hoạch đô thị, môi trường và cấu trúc nhà ở tại vùng đô thị Boston.
- **Phiên bản hiện tại**: `1.1.0` — **PyTorch Edition** (`torch.nn.Module | CUDA/CPU`), Run ID chuẩn đồng bộ: `20261128_192736_8ef00b` (`28/11/2026`).
- **Mục tiêu cốt lõi**:
  1. Thiết kế quy trình tiền xử lý dữ liệu chuẩn hóa Z-Score (`StandardScaler`) tuân thủ nghiêm ngặt nguyên tắc **Chống Rò rỉ Dữ liệu (Anti-Data-Leakage — Rule 7)** kèm kiểm toán tự động (`leakage_free_verified = True`).
  2. Xây dựng và huấn luyện mạng **PyTorch MLP Regression** (`BostonHousingDataset` → `DataLoader` → `BostonMLPNet(nn.Module)`: `13 → 32 (ReLU) → Dropout(0.05) → 16 (ReLU) → Dropout(0.05) → 1 (Linear)`, `993` tham số) với `nn.MSELoss`, `torch.optim.Adam(lr=0.005, weight_decay=0.001)` và `EarlyStopping`, lưu trọng số chuẩn `.pth`.
  3. Đối chiếu công bằng với 3 mô hình truyền thống (`Linear Regression`, `Decision Tree`, `Random Forest`) trên tập Hold-out `Test` (`102` mẫu) theo bộ **5 chỉ số Chương 5**: **MSE**, **RMSE**, **MAE**, **MAPE (%)** và **R-squared (R²)**.
  4. Kiểm chứng độ ổn định tổng quát bằng **5-Fold Cross-Validation** (fit `StandardScaler` độc lập trong từng Fold), khảo sát **4 kiến trúc MLP** (`Small`, `Baseline`, `Wide`, `Deep`), trích xuất chẩn đoán thống kê **`Model Summary`** chuẩn `statsmodels` cho 7 mô hình và xác thực `8/8` bài kiểm thử đơn vị (`pytest`).

## 2. Bộ dữ liệu & Chiến lược Phân chia

Dự án sử dụng **Boston Housing Dataset** (Harrison & Rubinfeld, 1978) nạp trực tiếp từ tệp cục bộ `data/raw/boston_housing.csv` (không gọi `sklearn.datasets.load_boston()` đã bị gỡ bỏ từ `scikit-learn >= 1.2`).

- **Quy mô & Chất lượng**: `506` mẫu × `14` cột (`13` đặc trưng đầu vào `X` + `1` biến mục tiêu `MEDV`), `0` giá trị thiếu, `0` bản ghi trùng lặp.
- **Thống kê biến mục tiêu `MEDV`**: Trung bình `$22.53k` (`22.5328`), Độ lệch chuẩn `$9.20k` (`9.1971`), Trung vị `$21.20k` (`21.2000`), Min `$5.00k`, Max `$50.00k`, Skewness `+1.1081`, có `16` mẫu chạm ngưỡng trần kiểm duyệt `$50,000 USD`.
- **Tương quan nổi bật với `MEDV`**: Tương quan âm mạnh nhất là `LSTAT` (`r = -0.7377`), `PTRATIO` (`r = -0.5078`), `INDUS` (`r = -0.4837`); tương quan dương mạnh nhất là `RM` (`r = +0.6954`), `ZN` (`r = +0.3604`), `B` (`r = +0.3335`).
- **Kiểm toán ngoại lai**: Thực hiện bằng phương pháp IQR và `|Z| > 3` (lưu tại `reports/metrics/eda_outlier_analysis.csv`), giữ nguyên dữ liệu gốc để không làm méo phân phối thực tế.

| Phân vùng (Split) | Số mẫu | Tỷ lệ (%) | Vai trò |
| :--- | :---: | :---: | :--- |
| **Train tổng** | 404 | 79.84% | Fit `StandardScaler` duy nhất tại đây & huấn luyện 3 Baseline |
| ├── **Train_sub** | 323 | 63.83% | Cập nhật trọng số PyTorch MLP theo từng mini-batch (`batch_size = 32`) |
| └── **Validation** | 81 | 16.01% | Theo dõi `val_loss`, `val_mae`, `val_mape` và kích hoạt `EarlyStopping` |
| **Test (Hold-out)** | 102 | 20.16% | Khóa kín cho đến bước đánh giá cuối cùng |

## 3. Kiến trúc Thư mục Dự án

```text
ML-04/
├── README.md                          # Tổng quan dự án, hướng dẫn chạy và bảng kết quả thực nghiệm
├── config.yaml                        # Cấu hình trung tâm (Dataset, Scaler, PyTorch MLP, Baselines, Paths)
├── requirements.txt                   # Danh sách thư viện Python (PyTorch, scikit-learn, pytest, ...)
├── run_lab04.py                       # Entry point chạy tự động toàn bộ Pipeline 6 bước
├── render_report.py                   # Script xuất báo cáo HTML tương tác & PDF giao diện UTH
├── .gitignore                         # Cấu hình loại trừ môi trường ảo và cache
│
├── data/
│   ├── raw/boston_housing.csv         # Bộ dữ liệu gốc 506 mẫu x 14 cột
│   └── processed/                     # Tập Train/Val/Test đã chuẩn hóa (.pkl) & scaler_statistics.json
│
├── docs/                              # Tài liệu kỹ thuật theo từng Phase, từng mô hình và hướng dẫn
│   ├── LAB_04_DESCRIPTION.md          # Mô tả đề bài, cơ sở lý thuyết Chương 5 & AC01–AC14
│   ├── EXECUTION_GUIDE.md             # Hướng dẫn cài đặt và chạy từng bước
│   ├── FILE_GUIDE.md                  # Giải thích kiến trúc toàn bộ tệp tin (5W1H)
│   ├── Eda_Phase.md                   # Pha 1: Phân tích khám phá & kiểm toán ngoại lai
│   ├── Preprocessing_Phase.md         # Pha 2: Chia tập & chuẩn hóa Z-Score chống rò rỉ
│   ├── Feature_Engineering_Phase.md   # Pha 3: Phân tích tương quan & chuẩn hóa đặc trưng
│   ├── Training_Phase.md              # Pha 4: Huấn luyện PyTorch MLP & 3 Baseline
│   ├── Evaluation_Phase.md            # Pha 5: Đánh giá 5 chỉ số, 5-Fold CV & Tuning MLP
│   ├── Inference_Phase.md             # Pha 6: Nạp lại Scaler + .pth và suy luận mẫu thực tế
│   ├── Tests_Phase.md                 # Pha 7: Kiểm thử đơn vị tự động (pytest — 8/8 PASS)
│   ├── MLP_Regression.md              # Chi tiết kiến trúc & kết quả PyTorch BostonMLPNet
│   ├── LinearRegression.md            # Chi tiết mô hình đối chứng Linear Regression (OLS)
│   ├── DecisionTreeRegression.md      # Chi tiết mô hình đối chứng Decision Tree Regressor
│   ├── RandomForestRegression.md      # Chi tiết mô hình đối chứng Random Forest Regressor
│   ├── model_comparison.md            # Đối chiếu chuyên sâu 4 mô hình & 4 kiến trúc MLP
│   ├── Model_Summary.md               # Bảng chẩn đoán thống kê chuẩn statsmodels (tự động sinh)
│   └── experiment_logs.csv            # Nhật ký lịch sử các lần chạy thực nghiệm (tự động sinh)
│
├── notebooks/
│   └── lab04.ipynb                    # Notebook thực nghiệm tương tác 21 phần (66 cells, đã chạy sẵn)
│
├── src/                               # Mã nguồn module hóa
│   ├── __init__.py
│   ├── utils.py                       # Cấu hình, seed tái lập (Python/NumPy/PyTorch), I/O
│   ├── tracking.py                    # Quản lý Run ID, log và trạng thái tiến độ
│   ├── data_loader.py                 # Nạp boston_housing.csv & kiểm tra toàn vẹn
│   ├── eda.py                         # Thống kê mô tả, tương quan Pearson & kiểm toán ngoại lai
│   ├── preprocess.py                  # Chia Train_sub/Val/Test, StandardScaler & Leakage Audit
│   ├── model.py                       # BostonHousingDataset, BostonMLPNet(nn.Module) & 3 Baselines
│   ├── train.py                       # Vòng lặp huấn luyện PyTorch (CUDA/CPU), EarlyStopping & lưu .pth
│   ├── evaluate.py                    # Tính 5 chỉ số hồi quy, phân tích phần dư & xuất predictions
│   ├── model_summary.py               # 5-Fold CV, Tuning 4 kiến trúc MLP & thống kê Model Summary
│   ├── visualize.py                   # Tạo 18 biểu đồ thực nghiệm độ phân giải 300 DPI
│   └── report.py                      # Tổng hợp báo cáo Markdown/HTML/PDF đồng bộ
│
├── tests/
│   └── test_lab04.py                  # Bộ 8 bài kiểm thử đơn vị tự động (pytest)
│
├── models/                            # Lưu mlp_regression.pth, *.pkl, standard_scaler.pkl & history
├── experiments/                       # Lưu kết quả thí nghiệm mở rộng
├── output/                            # Thư mục đầu ra phụ trợ
└── reports/
    ├── figures/                       # Kho đơn nhất chứa 18 biểu đồ (.png) & lịch sử theo Run ID
    ├── metrics/                       # Bảng kết quả Test, 5-Fold CV, Tuning & Model Summary (.csv/.json)
    ├── predictions/                   # Dự đoán từng mẫu Test kèm sai số tuyệt đối & APE (%)
    ├── LAB_04_REPORT.html             # Báo cáo HTML tương tác giao diện UTH
    └── LAB_04_REPORT.pdf              # Báo cáo PDF kỹ thuật 9 trang
```

## 4. Kiến trúc Mạng PyTorch MLP (`BostonMLPNet`)

Mạng truyền thẳng được định nghĩa bằng `torch.nn.Module` trong `src/model.py`, khởi tạo trọng số **He Normal (`kaiming_normal_`)** cho các tầng `ReLU` và **Xavier Uniform (`xavier_uniform_`)** cho tầng đầu ra `Linear`:

| Tầng (Layer) | Kích thước (Shape) | Hàm kích hoạt | Số tham số | Ghi chú |
| :--- | :---: | :---: | :---: | :--- |
| Input Layer | `(Batch, 13)` | None | 0 | 13 đặc trưng đã chuẩn hóa Z-Score |
| `hidden_layer_1` (`nn.Linear`) | `13 → 32` | `nn.ReLU()` | 448 | `13 × 32 + 32` |
| `dropout_1` (`nn.Dropout`) | `p = 0.05` | None | 0 | Chống đồng thích nghi nơ-ron |
| `hidden_layer_2` (`nn.Linear`) | `32 → 16` | `nn.ReLU()` | 528 | `32 × 16 + 16` |
| `dropout_2` (`nn.Dropout`) | `p = 0.05` | None | 0 | Chống quá khớp |
| `output_layer` (`nn.Linear`) | `16 → 1` | `Linear` | 17 | `16 × 1 + 1` (dự đoán liên tục) |
| **Tổng tham số huấn luyện** | — | — | **993** | `Adam(lr=0.005, weight_decay=0.001)` |

- **Hội tụ huấn luyện**: Cấu hình tối đa `100` epochs, `batch_size = 32` (`11` batches/epoch trên `323` mẫu `Train_sub`). `EarlyStopping (patience=15, min_delta=0.001)` dừng tại **Epoch 56** và khôi phục trọng số tốt nhất tại **Epoch 41** (`Train MSE = 8.4487`, `Val MSE = 15.8257`, `Val MAE = 2.8341`, `Val MAPE = 13.85%`; `Best Val MAE` toàn quá trình = `2.7935`).

## 5. Kết quả Thực nghiệm Chính thức (`Run ID: 20261128_192736_8ef00b`)

### 5.1. So sánh 4 Mô hình trên Tập Kiểm tra Độc lập (Test Set — 102 mẫu)

| Mô hình | Test MSE (↓) | Test RMSE (↓) | Test MAE (↓) | Test MAPE (↓) | Test R² (↑) | Train R² | Within ±$3k | Thời gian train |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MLP Regression (PyTorch)** | 13.5348 | 3.6790 | 2.2902 | 12.09% | 0.8154 | 0.8857 | 76.47% | 6.6665s |
| **Linear Regression (OLS)** | 24.2911 | 4.9286 | 3.1891 | 16.87% | 0.6688 | 0.7509 | 58.82% | 0.0021s |
| **Decision Tree (`depth=6`)** | **10.5431** | **3.2470** | 2.5192 | 13.88% | **0.8562** | 0.9229 | 68.63% | 0.0038s |
| **Random Forest (`100 trees`)** | 11.5205 | 3.3942 | **2.0994** | **10.82%** | 0.8429 | 0.9526 | **81.37%** | 0.1821s |

- **Điểm nổi bật**: PyTorch MLP giảm **44.28% Test MSE** so với `Linear Regression` (`13.5348` vs `24.2911`), đồng thời có phần dư trung bình sát `0` nhất (`+0.0121`) và đạt `MAE`, `MAPE` tốt hơn `Decision Tree`.

### 5.2. Đánh giá 5-Fold Cross-Validation (506 mẫu — Chống rò rỉ từng Fold)

| Mô hình | CV MSE (Mean ± Std) | CV RMSE | CV MAE | CV MAPE | CV R² (Mean ± Std) | Thời gian tổng (5 Folds) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **MLP Regression (PyTorch)** | **12.4888 ± 2.7870** | **3.5177** | 2.4428 | 11.99% | **0.8483 ± 0.0352** | 21.6900s |
| **Random Forest** | 12.5518 ± 1.9864 | 3.5339 | **2.3361** | **11.68%** | 0.8459 ± 0.0395 | 0.8269s |
| **Decision Tree** | 18.3829 ± 11.6161 | 4.1529 | 2.8782 | 14.54% | 0.7832 ± 0.1212 | 0.0181s |
| **Linear Regression** | 23.4886 ± 2.0601 | 4.8428 | 3.3885 | 17.01% | 0.7152 ± 0.0419 | 0.0058s |

- Trên 5-Fold Cross-Validation, **PyTorch MLP đạt độ chính xác trung bình cao nhất (`CV R² = 0.8483 ± 0.0352`, `CV MSE = 12.4888`)**, trong khi `Decision Tree` đơn lẻ bộc lộ phương sai rất lớn giữa các Fold (`Std MSE = 11.6161`).

### 5.3. Đối sánh Tuning 4 Kiến trúc PyTorch MLP

| Kiến trúc | Hidden Units | Tham số | Train MSE | Val MSE | Test MSE | Test MAE | Test MAPE | Test R² |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MLP_Small (`13→16→8→1`)** | `[16, 8]` | 369 | 8.4158 | 14.6431 | **12.4992** | **2.2884** | **11.84%** | **0.8296** |
| **MLP_Baseline (`13→32→16→1`)** | `[32, 16]` | 993 | 8.4487 | 15.8257 | 13.5348 | 2.2902 | 12.09% | 0.8154 |
| **MLP_Wide (`13→64→32→1`)** | `[64, 32]` | 3,009 | 8.3452 | 14.6707 | 13.7687 | 2.4422 | 12.92% | 0.8122 |
| **MLP_Deep (`13→64→32→16→1`)** | `[64, 32, 16]` | 3,521 | 7.4476 | 12.8325 | 13.7648 | 2.6371 | 13.26% | 0.8123 |

### 5.4. Chẩn đoán Thống kê `Model Summary` & Suy luận Mẫu

- **Model Summary (`MLP_Baseline`)**: `Log-Likelihood = -1036.9087`, `AIC = 2101.8174`, `BIC = 2157.8373`, `F-statistic = 232.5167`, `Durbin-Watson = 2.0024` (không có tự tương quan phần dư bậc 1), `Jarque-Bera = 613.8876`.
- **Suy luận thực tế trên căn hộ mẫu #0**: Nạp lại `models/standard_scaler.pkl` và `models/mlp_regression.pth`, giá thực tế `MEDV = $24.00k` (`$24,000 USD`), dự đoán PyTorch MLP = `$27.46k` (`$27,465 USD`), sai số tuyệt đối `$3.46k` (`APE = 14.44%`).

## 6. Hướng dẫn Cài đặt & Thực thi Nhanh

### 6.1. Thiết lập môi trường (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 6.2. Thực thi Pipeline, Kiểm thử & Xuất Báo cáo

```bash
# 1. Chạy toàn bộ Pipeline 6 bước (Data -> EDA -> Preprocess -> Train -> Evaluate -> Report)
python run_lab04.py

# 2. Chạy riêng phân tích mở rộng (5-Fold CV, Tuning 4 kiến trúc MLP & Model Summary)
python -m src.model_summary

# 3. Xuất báo cáo HTML & PDF giao diện UTH
python render_report.py

# 4. Chạy bộ kiểm thử đơn vị (8/8 test cases)
pytest tests/test_lab04.py -v
```

Hoặc mở `notebooks/lab04.ipynb` trong VS Code / Jupyter để xem trực tiếp toàn bộ 21 phần thực nghiệm kèm 18 biểu đồ tích hợp. Xem hướng dẫn chi tiết từng bước tại `docs/EXECUTION_GUIDE.md` và mô tả chi tiết từng tệp tin tại `docs/FILE_GUIDE.md`.

## 7. Nghiệm thu Chất lượng (`AC01–AC14`)

Hệ thống đạt trạng thái **PASS 14/14 tiêu chí chấp nhận (`AC01–AC14`)**, bao gồm: kiến trúc module hóa (`AC01`), đọc dữ liệu cục bộ không dùng `load_boston()` (`AC02–AC03`), chống rò rỉ dữ liệu (`AC04–AC05`), kiến trúc PyTorch MLP chuẩn 993 tham số và dừng sớm tại Epoch 41 (`AC06–AC07`), đối sánh 4 mô hình với đủ 5 chỉ số (`AC08–AC09`), kho 18 biểu đồ đồng bộ (`AC10`), chạy tự động toàn trình & báo cáo HTML/PDF/Markdown (`AC11–AC12`), `8/8` kiểm thử đơn vị `pytest` (`AC13`), và hoàn tất 5-Fold CV, Outlier Audit cùng `Model Summary` (`AC14`).

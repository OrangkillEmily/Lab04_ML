# EDA Phase — Phân tích Khám phá Dữ liệu & Kiểm toán Ngoại lai (`src/eda.py`)

## 1. Purpose

Phân tích toàn diện cấu trúc thống kê của bộ dữ liệu **Boston Housing (`506 × 14`)** trước khi tiến hành tiền xử lý và huấn luyện mô hình:
- Kiểm tra phân phối, độ lệch (*skewness*), ngưỡng kiểm duyệt trần (*right-censoring*) của biến mục tiêu `MEDV`.
- Xác định mối quan hệ tuyến tính và phi tuyến giữa `13` đặc trưng đầu vào (`CRIM` đến `LSTAT`) và giá nhà `MEDV` thông qua hệ số tương quan Pearson.
- Thực hiện **Kiểm toán Ngoại lai (Outlier Audit)** bằng cả hai tiêu chuẩn **IQR (1.5 × IQR)** và **Z-Score (`|Z| > 3`)**, đồng thời bảo toàn nguyên vẹn dữ liệu gốc nhằm tránh làm sai lệch phân phối thực tế của thị trường bất động sản.

## 2. Input-Output

### Input
- Tệp dữ liệu gốc: `data/raw/boston_housing.csv` (`506` dòng × `14` cột, nạp qua `src/data_loader.py`).
- Cấu hình trung tâm: `config.yaml` (danh sách `13` biến đặc trưng, biến mục tiêu `MEDV`, `figure_dpi = 300`).

### Output
- **Bảng thống kê & kiểm toán (`reports/metrics/`)**:
  - `eda_descriptive_statistics.csv`: Thống kê mô tả đầy đủ (`count`, `mean`, `std`, `min`, `25%`, `50%`, `75%`, `max`, `skewness`) cho toàn bộ 14 cột.
  - `eda_correlation_matrix.csv`: Ma trận tương quan Pearson `14 × 14`.
  - `eda_outlier_analysis.csv`: Bảng kiểm toán ngoại lai theo IQR và `|Z| > 3` cho cả 14 biến.
  - `eda_summary.json`: Tóm tắt các chỉ số EDA chính phục vụ báo cáo tự động.
- **Biểu đồ trực quan (`reports/figures/`)**:
  - `target_distribution.png` (Histogram + Boxplot của `MEDV`).
  - `correlation_heatmap.png` (Bản đồ nhiệt ma trận tương quan Pearson).
  - `feature_distributions.png` (Phân phối Histogram & KDE của 13 đặc trưng).
  - `feature_target_relationships.png` (Biểu đồ phân tán & xu hướng bậc hai của 6 đặc trưng quan trọng nhất với `MEDV`).

## 3. How to do

1. Nạp dữ liệu bằng `load_housing_dataframe(config)` và kiểm tra toàn vẹn qua `inspect_dataset()` (`src/data_loader.py`), xác nhận `0` giá trị thiếu và `0` dòng trùng lặp.
2. Tính thống kê mô tả, độ lệch phân phối (*skewness*) và đếm số mẫu chạm ngưỡng trần `MEDV = 50.0`.
3. Tính ma trận tương quan Pearson giữa từng đặc trưng với `MEDV` để xếp hạng các yếu tố tác động mạnh nhất.
4. Chạy kiểm toán ngoại lai cho từng cột theo quy tắc:
   - **IQR**: Ngoài khoảng `[Q1 - 1.5 × IQR, Q3 + 1.5 × IQR]`.
   - **Z-Score**: `|(x - μ) / σ| > 3`.
5. Xuất các tệp CSV/JSON vào `reports/metrics/` và vẽ 4 biểu đồ EDA vào `reports/figures/` (và thư mục lịch sử theo `Run ID`).
6. Thực thi độc lập bằng lệnh `python -m src.eda` hoặc nằm trong bước 2 của `python run_lab04.py` và Mục 5 của `notebooks/lab04.ipynb`.

## 4. Evaluation metrics

- **Thống kê biến mục tiêu `MEDV`**:
  - `Mean = 22.5328` (`$22,533 USD`), `Std = 9.1971` (`$9,197 USD`), `Median = 21.2000` (`$21,200 USD`).
  - `Min = 5.0000` (`> 0`, đảm bảo công thức `MAPE` không chia cho 0), `Max = 50.0000`, `Skewness = +1.1081`.
  - Có **16 mẫu** chạm ngưỡng kiểm duyệt trần `MEDV = 50.0`.
- **Top tương quan Pearson với `MEDV`**:
  - Tương quan âm mạnh nhất: `LSTAT` (`-0.7377`), `PTRATIO` (`-0.5078`), `INDUS` (`-0.4837`).
  - Tương quan dương mạnh nhất: `RM` (`+0.6954`), `ZN` (`+0.3604`), `B` (`+0.3335`).
- **Kết quả Kiểm toán Ngoại lai nổi bật (`eda_outlier_analysis.csv`)**:

| Biến | Q1 | Q3 | IQR | Số mẫu ngoài IQR | Tỷ lệ IQR (%) | Số mẫu `|Z| > 3` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `B` | 375.3775 | 396.2250 | 20.8475 | 77 | 15.22% | 25 |
| `ZN` | 0.0000 | 12.5000 | 12.5000 | 68 | 13.44% | 14 |
| `CRIM` | 0.0820 | 3.6771 | 3.5950 | 66 | 13.04% | 8 |
| `MEDV` | 17.0250 | 25.0000 | 7.9750 | 40 | 7.91% | 0 |
| `CHAS` | 0.0000 | 0.0000 | 0.0000 | 35 | 6.92% | 35 |
| `RM` | 5.8855 | 6.6235 | 0.7380 | 30 | 5.93% | 8 |
| `PTRATIO` | 17.4000 | 20.2000 | 2.8000 | 15 | 2.96% | 0 |
| `LSTAT` | 6.9500 | 16.9550 | 10.0050 | 7 | 1.38% | 5 |
| `DIS` | 2.1002 | 5.1884 | 3.0883 | 5 | 0.99% | 5 |

- Các biến có độ lệch (*skewness*) mạnh nhất gồm `CRIM (+5.22)`, `CHAS (+3.41)` và `B (-2.89)`, khẳng định sự cần thiết của bước chuẩn hóa Z-Score trước khi huấn luyện mạng MLP.

## 5. Used data

- **Tệp nguồn**: `data/raw/boston_housing.csv` (Boston Housing Dataset — Harrison & Rubinfeld, 1978).
- **Quy mô sử dụng**: Toàn bộ `506` mẫu × `14` cột (`13` biến độc lập `CRIM, ZN, INDUS, CHAS, NOX, RM, AGE, DIS, RAD, TAX, PTRATIO, B, LSTAT` và `1` biến mục tiêu `MEDV`).
- **Tính toàn vẹn**: `0` giá trị thiếu, `0` bản ghi trùng lặp; không loại bỏ ngoại lai trong pha EDA.

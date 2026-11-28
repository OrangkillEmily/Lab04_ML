# Hướng dẫn Cài đặt và Thực thi Chi tiết (`EXECUTION_GUIDE.md`)

Tài liệu này hướng dẫn từng bước để cài đặt môi trường, chạy toàn bộ pipeline **PyTorch MLP Regression**, chạy kiểm thử đơn vị và xuất báo cáo HTML/PDF cho dự án `ML-04`.

## Bước 1: Mở thư mục dự án

Mở thư mục gốc `ML-04` bằng Visual Studio Code (VS Code) hoặc Terminal, đảm bảo đang đứng tại thư mục chứa `config.yaml` và `run_lab04.py`.

## Bước 2: Tạo và kích hoạt môi trường ảo (Virtual Environment)

### Trên Windows PowerShell
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Trên macOS / Linux / Git Bash
```bash
python3 -m venv .venv
source .venv/bin/activate
```

## Bước 3: Cài đặt thư viện phụ thuộc

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

- Nếu máy có GPU NVIDIA hỗ trợ CUDA, cài đặt bản PyTorch tương thích CUDA để hệ thống tự động nhận `PyTorch (torch.nn.Module | CUDA)`; ngược lại hệ thống sẽ tự động chạy trên `CPU` mà không cần sửa mã nguồn.

## Bước 4: Kiểm tra dữ liệu đầu vào

Xác nhận tệp `data/raw/boston_housing.csv` tồn tại (`506` dòng × `14` cột). Dự án hoạt động hoàn toàn offline và không tải dữ liệu từ internet hay gọi `load_boston()`.

## Bước 5: Chạy toàn bộ Pipeline 6 bước bằng 1 lệnh

```bash
python run_lab04.py
```

Lệnh này tự động chạy tuần tự:
1. Nạp và kiểm định toàn vẹn `data/raw/boston_housing.csv` (`src/data_loader.py`).
2. Phân tích khám phá & kiểm toán ngoại lai IQR/Z-Score (`src/eda.py`).
3. Phân tách `Train_sub (323)` / `Val (81)` / `Test (102)` và chuẩn hóa Z-Score chống rò rỉ (`src/preprocess.py`).
4. Huấn luyện PyTorch MLP (`models/mlp_regression.pth`) và 3 mô hình Baseline (`src/train.py`).
5. Đánh giá 5 chỉ số (`MSE`, `RMSE`, `MAE`, `MAPE %`, `R²`), phân tích phần dư và lưu dự đoán (`src/evaluate.py`).
6. Tạo báo cáo tổng hợp (`src/report.py`).

## Bước 6: Chạy phân tích nâng cao (5-Fold CV, Tuning 4 MLP & Model Summary)

```bash
python -m src.model_summary
```

Tạo và cập nhật:
- `reports/metrics/kfold_cross_validation.csv` và `reports/figures/kfold_cv_comparison.png`.
- `reports/metrics/mlp_architecture_tuning.csv` và `reports/figures/mlp_architecture_tuning.png`.
- `reports/metrics/model_summary.csv`, `reports/metrics/model_summary.txt` và `docs/Model_Summary.md`.

## Bước 7: Chạy bộ kiểm thử đơn vị (`pytest`)

```bash
pytest tests/test_lab04.py -v
```

Kết quả mong đợi: `8 passed` (`AC13 = PASS`).

## Bước 8: Xuất báo cáo HTML tương tác & PDF giao diện UTH

```bash
python render_report.py
```

Kết quả đầu ra nằm tại `reports/LAB_04_REPORT.html` và `reports/LAB_04_REPORT.pdf` (nhúng đầy đủ `18/18` biểu đồ từ `reports/figures/`).

## Bước 9: Thực thi tương tác trên Jupyter Notebook

Mở `notebooks/lab04.ipynb` trong VS Code, chọn kernel `.venv` và chọn **Run All** để thực thi toàn bộ 21 phần (66 cells) từ nạp dữ liệu đến suy luận mẫu thực tế.

# Tests Phase — Kiểm thử Đơn vị Tự động (`tests/test_lab04.py`)

## 1. Purpose

Đảm bảo chất lượng phần mềm và tính chính xác toán học của toàn bộ pipeline LAB04 thông qua bộ kiểm thử đơn vị tự động (**Unit Tests — tiêu chí nghiệm thu AC13**). Kiểm thử giúp phát hiện sớm các lỗi nghiêm trọng như rò rỉ dữ liệu, sai kích thước tensor PyTorch, sai công thức chỉ số hồi quy hoặc lỗi khi chạy K-Fold và điều chuẩn.

## 2. Input-Output

### Input
- Bộ kịch bản kiểm thử: `tests/test_lab04.py` (`8` test cases).
- Các module mã nguồn trong `src/` (`data_loader.py`, `preprocess.py`, `model.py`, `evaluate.py`, `model_summary.py`, `utils.py`).
- Dữ liệu chuẩn `data/raw/boston_housing.csv` và tệp cấu hình `config.yaml`.

### Output
- Báo cáo kết quả kiểm thử trên dòng lệnh `pytest` (`8/8 PASSED`).
- Minh chứng nghiệm thu cho tiêu chí **AC13** trong báo cáo `LAB_04_REPORT.html` / `LAB_04_REPORT.pdf`.

## 3. How to do

1. Kích hoạt môi trường ảo `.venv` đã cài đặt `pytest` và `torch`.
2. Chạy toàn bộ bộ kiểm thử bằng lệnh:
   ```bash
   pytest tests/test_lab04.py -v
   ```
3. Các nhóm kiểm thử chính được xác thực trong `tests/test_lab04.py`:
   - **Toàn vẹn dữ liệu (`data_loader`)**: Xác nhận bộ dữ liệu có đúng `506 × 14`, đủ 13 đặc trưng + `MEDV`, `0` missing values, `0` duplicates.
   - **Chống rò rỉ dữ liệu (`preprocess`)**: Xác nhận `StandardScaler` chỉ `fit` trên `404` mẫu Train (`leakage_free_verified == True`).
   - **Kiến trúc & Lan truyền PyTorch (`model`)**: Xác nhận `BostonMLPNet` có đúng `993` tham số, kích thước đầu ra `(batch, 1)`, hoạt động đúng cả Forward Pass và Backpropagation.
   - **Điều chuẩn & K-Fold**: Xác nhận `weight_decay` (L2), `nn.Dropout(0.05)`, cơ chế `EarlyStopping` và 5-Fold Cross-Validation không rò rỉ dữ liệu.
   - **Chỉ số đánh giá (`evaluate`)**: Xác nhận công thức `MSE`, `RMSE = sqrt(MSE)`, `MAE`, `MAPE (%)` và `R²` chính xác.

## 4. Evaluation metrics

- **Tổng số bài kiểm thử**: `8` test cases.
- **Kết quả thực nghiệm**: **`8 / 8 PASSED` (100% thành công)**.
- **Trạng thái tiêu chí AC13**: **PASS** (được ghi nhận chính thức trong `LAB_04_REPORT.pdf` và `notebooks/lab04.ipynb`).

## 5. Used data

- `data/raw/boston_housing.csv` (`506 × 14`) và dữ liệu giả lập kiểm thử nội bộ (synthetic tensors/arrays) để kiểm tra độc lập các hàm toán học trong `src/`.

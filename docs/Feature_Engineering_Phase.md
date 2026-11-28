# Feature Engineering Phase — Phân tích & Chuẩn hóa Đặc trưng

## 1. Purpose

Đảm bảo tập đặc trưng đầu vào (`13` biến) phù hợp tối ưu cho quá trình lan truyền thuận/ngược của mạng **PyTorch MLP (`BostonMLPNet`)** và các mô hình đối chiếu:
- Đưa toàn bộ 13 đặc trưng vốn có biên độ chênh lệch lớn (ví dụ `CHAS` thuộc `{0, 1}` trong khi `TAX` lên đến `711` và `B` đến `396.9`) về cùng thang đo chuẩn hóa Z-Score (`mean = 0, std = 1`).
- Phân tích mức độ ảnh hưởng và tính phi tuyến của các đặc trưng trọng yếu (`LSTAT`, `RM`, `DIS`, `PTRATIO`, `NOX`) để lý giải vì sao kiến trúc mạng nơ-ron đa tầng với hàm kích hoạt `ReLU` tự động học được biểu diễn phi tuyến mà không cần tạo thủ công đặc trưng đa thức.

## 2. Input-Output

### Input
- Ma trận đặc trưng gốc `X_raw` `(506, 13)` từ `data/raw/boston_housing.csv`.
- Kết quả phân tích tương quan Pearson (`reports/metrics/eda_correlation_matrix.csv`) và kiểm toán ngoại lai (`reports/metrics/eda_outlier_analysis.csv`).

### Output
- Ma trận đặc trưng đã chuẩn hóa Z-Score: `X_train_scaled` `(404, 13)`, `X_train_sub` `(323, 13)`, `X_val_scaled` `(81, 13)`, `X_test_scaled` `(102, 13)`.
- Danh sách tên đặc trưng có thứ tự cố định: `data/processed/feature_names.pkl`.
- Bộ biến đổi lưu trữ: `models/standard_scaler.pkl` và `data/processed/scaler_statistics.json`.
- Bảng mức độ quan trọng đặc trưng học được bởi mô hình (`coef_` của Linear Regression, `feature_importances_` của Decision Tree và Random Forest).

## 3. How to do

1. **Giữ nguyên toàn bộ 13 đặc trưng chuẩn bài toán**: Không loại bỏ đặc trưng nào nhằm giữ tính đối chiếu trực tiếp với đề bài Lab 04 và bộ dữ liệu chuẩn Boston Housing.
2. **Chuẩn hóa Z-Score (`StandardScaler`)**:
   - Giải quyết vấn đề chênh lệch đơn vị đo giữa 13 biến, giúp bề mặt hàm mất mát `MSE` trở nên cân đối hơn để `Adam (lr=0.005)` hội tụ nhanh và ổn định.
   - Tránh hiện tượng gradient bùng nổ hoặc suy giảm ở tầng ẩn đầu tiên `nn.Linear(13, 32)`.
3. **Trích xuất đặc trưng phi tuyến tự động bằng 2 tầng ẩn `ReLU`**:
   - Thay vì tạo đặc trưng tương tác thủ công (`LSTAT²`, `RM × LSTAT`), mạng `BostonMLPNet` tự học `32` tổ hợp phi tuyến ở tầng ẩn 1 và `16` biểu diễn bậc cao ở tầng ẩn 2.
4. **Kiểm chứng vai trò đặc trưng hậu huấn luyện**:
   - Đối chiếu thứ hạng trọng số tuyệt đối `|w_i|` từ `Linear Regression` và `feature_importances_` từ `Decision Tree` / `Random Forest`.

## 4. Evaluation metrics

- **Thống kê chuẩn hóa Z-Score trên tập Train (`404` mẫu)**:
  - Toàn bộ 13 đặc trưng đạt `Train_Scaled_Mean = 0.0000` và `Train_Scaled_Std = 1.0000`.
  - Ví dụ tham số gốc trên Train: `CRIM (μ=3.6091, σ=8.8641)`, `RM (μ=6.3159, σ=0.7086)`, `AGE (μ=68.5564, σ=27.9603)`, `DIS (μ=3.8082, σ=2.1286)`.
- **Xếp hạng tầm quan trọng đặc trưng theo 3 góc nhìn**:

| Đặc trưng | Tương quan Pearson với `MEDV` | Trọng số `Linear Regression` (`w_i`) | Importance `Decision Tree` | Importance `Random Forest` |
| :--- | :---: | :---: | :---: | :---: |
| `RM` | `+0.6954` | `+3.1452` | `0.6278` | `0.2955` |
| `LSTAT` | `-0.7377` | `-3.6117` | `0.1957` | `0.2324` |
| `DIS` | `+0.2499` | `-3.0819` | `0.0680` | `0.0588` |
| `NOX` | `-0.4273` | `-2.0223` | `0.0058` | `0.0888` |
| `PTRATIO` | `-0.5078` | `-2.0378` | `0.0159` | `0.0673` |
| `CRIM` | `-0.3883` | `-1.0021` | `0.0574` | `0.0658` |

- Hai đặc trưng `RM` và `LSTAT` nhất quán đứng đầu trên cả phân tích tương quan lẫn các mô hình hồi quy.

## 5. Used data

- **13 đặc trưng đầu vào**: `CRIM`, `ZN`, `INDUS`, `CHAS`, `NOX`, `RM`, `AGE`, `DIS`, `RAD`, `TAX`, `PTRATIO`, `B`, `LSTAT`.
- **1 biến mục tiêu**: `MEDV` (giữ nguyên thang đo gốc `$1,000 USD`, không chuẩn hóa `y` để các chỉ số `RMSE`, `MAE` đọc trực tiếp theo đơn vị nghìn USD).
- **Quy mô**: Fit bộ biến đổi trên `404` mẫu `Train`, áp dụng trên `102` mẫu `Test`.

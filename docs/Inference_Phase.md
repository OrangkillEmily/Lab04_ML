# Inference Phase — Suy luận Thực tế từ Checkpoint PyTorch (`.pth`)

## 1. Purpose

Kiểm chứng khả năng đóng gói, nạp lại và suy luận độc lập của mô hình **PyTorch MLP (`BostonMLPNet`)** cùng bộ chuẩn hóa `StandardScaler` trên dữ liệu bất động sản mới ở thang đo gốc (*raw features*), đảm bảo quy trình dự đoán thực tế không cần huấn luyện lại mô hình và giữ nguyên tính nhất quán biến đổi đặc trưng.

## 2. Input-Output

### Input
- Bộ chuẩn hóa đã fit trên tập Train: `models/standard_scaler.pkl`.
- Trọng số mạng PyTorch MLP đã lưu: `models/mlp_regression.pth`.
- Cấu hình kiến trúc mạng: `config.yaml`.
- Vector đặc trưng đầu vào ở thang đo gốc gồm đúng `13` cột (`CRIM, ZN, INDUS, CHAS, NOX, RM, AGE, DIS, RAD, TAX, PTRATIO, B, LSTAT`).

### Output
- Giá trị dự đoán `MEDV` (đơn vị `$1,000 USD`) và quy đổi sang USD thực tế.
- Khi có nhãn thực tế đối chiếu: sai số tuyệt đối `AE = |y - ŷ|` (`$1,000 USD`) và sai số phần trăm tuyệt đối `APE = |y - ŷ| / |y| × 100%`.

## 3. How to do

1. Nạp lại `StandardScaler` bằng `load_object("models/standard_scaler.pkl")`.
2. Nạp lại mô hình PyTorch MLP bằng `load_mlp_model("models/mlp_regression.pth", config=config)` từ `src/model.py` (tự động khôi phục kiến trúc `BostonMLPNet` và chuyển sang chế độ `model.eval()`).
3. Chuẩn hóa mẫu đầu vào bằng `reloaded_scaler.transform(sample_house_raw)` (tuyệt đối không gọi `fit`).
4. Thực hiện suy luận bằng `reloaded_mlp.predict(sample_house_scaled)` trong ngữ cảnh `torch.no_grad()`.
5. Quy đổi giá trị đầu ra sang đơn vị USD (`predicted_medv × 1,000`) và so sánh với giá thực tế nếu có.
6. Ví dụ đầy đủ được triển khai trực tiếp tại **Cell 64 (Mục 21)** của `notebooks/lab04.ipynb`.

## 4. Evaluation metrics

- **Kết quả suy luận kiểm chứng trên Căn hộ mẫu #0 (`notebooks/lab04.ipynb`, Cell 64)**:
  - Đặc trưng gốc: `CRIM=0.00632`, `ZN=18.0`, `INDUS=2.31`, `CHAS=0`, `NOX=0.538`, `RM=6.575`, `AGE=65.2`, `DIS=4.09`, `RAD=1`, `TAX=296.0`, `PTRATIO=15.3`, `B=396.9`, `LSTAT=4.98`.
  - **Giá thực tế (`Actual MEDV`)**: `$24.00k` (`$24,000 USD`).
  - **Giá dự đoán (`PyTorch MLP`)**: `$27.46k` (`$27,465 USD`).
  - **Sai số tuyệt đối (`AE`)**: `$3.46k`.
  - **Sai số phần trăm (`APE`)**: `14.44%`.
- **Tốc độ suy luận trên toàn bộ tập Test (`102` mẫu)**:
  - `MLP Regression (PyTorch)`: `0.001837s` (`~0.018 ms/mẫu`).
  - `Linear Regression`: `0.000420s`.
  - `Decision Tree`: `0.000500s`.
  - `Random Forest`: `0.014553s`.

## 5. Used data

- **Artifacts nạp vào**: `models/standard_scaler.pkl` và `models/mlp_regression.pth`.
- **Dữ liệu kiểm chứng suy luận**: Bản ghi đầu tiên (`index = 0`) của `data/raw/boston_housing.csv` ở thang đo gốc và `102` mẫu tập `Test` trong `reports/predictions/test_predictions_latest.csv`.

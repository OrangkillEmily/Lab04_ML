# Random Forest Regression — Rừng Ngẫu nhiên Hồi quy (Baseline 3)

## 1. Purpose

Đại diện cho nhóm mô hình học kết hợp (**Ensemble Learning — Bagging**) trên dữ liệu dạng bảng (*tabular data*), làm chuẩn đối chiếu mạnh nhất để đánh giá năng lực tổng quát hóa, sai số phần trăm (`MAPE`) và chi phí huấn luyện của mạng **PyTorch MLP Regression**.

## 2. Input-Output

### Input
- `X_train_scaled` `(404, 13)`, `y_train` `(404,)`.
- Siêu tham số từ `config.yaml`: `n_estimators = 100`, `max_depth = 10`, `min_samples_split = 4`, `min_samples_leaf = 2`, `max_features = "sqrt"`, `random_state = 42`.

### Output
- Tệp mô hình đã lưu: `models/random_forest.pkl`.
- Mức độ quan trọng đặc trưng trung bình trên `100` cây (Top 8 từ Cell 43 `notebooks/lab04.ipynb`):

| Thứ hạng | Đặc trưng | `Feature_Importance` |
| :---: | :--- | :---: |
| 1 | `RM` | `0.2955` |
| 2 | `LSTAT` | `0.2324` |
| 3 | `NOX` | `0.0888` |
| 4 | `INDUS` | `0.0754` |
| 5 | `PTRATIO` | `0.0673` |
| 6 | `CRIM` | `0.0658` |
| 7 | `DIS` | `0.0588` |
| 8 | `TAX` | `0.0353` |

## 3. How to do

1. Khởi tạo `RandomForestRegressor` với `100` cây quyết định trong `src/model.py`.
2. Mỗi cây được huấn luyện trên một tập lấy mẫu có hoàn lại (**Bootstrap sample**) và chỉ xét ngẫu nhiên `sqrt(13)` đặc trưng tại mỗi nút phân tách (`max_features = "sqrt"`), giúp giảm tương quan giữa các cây.
3. Dự đoán cuối cùng là trung bình cộng đầu ra của toàn bộ `100` cây, giúp giảm phương sai mạnh so với `Decision Tree` đơn lẻ.
4. Lưu mô hình vào `models/random_forest.pkl` và đối chiếu trên cả tập Hold-out Test và 5-Fold Cross-Validation.

## 4. Evaluation metrics

- **Trên Tập Kiểm tra Độc lập (`Test Set` — 102 mẫu)**:
  - `Test MSE = 11.5205` | `Test RMSE = 3.3942` | `Test R² = 0.8429`.
  - **`Test MAE = 2.0994`** (thấp nhất trong 4 mô hình), **`Test MAPE = 10.82%`** (`10.8235%`, thấp nhất trong 4 mô hình), **`Within ±$3k = 81.37%`** (cao nhất).
  - `Train R² = 0.9526` | `Max Error = 22.6003` | Phần dư: `Mean = +0.2700`, `Std = 3.3834`.
  - Thời gian huấn luyện: `0.1821s` | Thời gian dự đoán: `0.014553s`.
- **Trên 5-Fold Cross-Validation (`506` mẫu)**:
  - `CV MSE = 12.5518 ± 1.9864` (độ lệch chuẩn MSE thấp nhất), `CV RMSE = 3.5339`, **`CV MAE = 2.3361`**, **`CV MAPE = 11.68%`**, `CV R² = 0.8459 ± 0.0395` (sát nút với PyTorch MLP `0.8483`).
- **Chẩn đoán `Model Summary`**:
  - `Log-Likelihood = -859.2524`, `AIC = 1746.5047`, `BIC = 1802.5245`, `F-statistic = 602.5769`, `Durbin-Watson = 2.0693`.

## 5. Used data

- Huấn luyện trên `X_train_scaled` (`404` mẫu), đánh giá trên `X_test_scaled` (`102` mẫu) và 5-Fold CV trên `506` mẫu từ `data/raw/boston_housing.csv`.
- Mã nguồn liên quan: `src/model.py`, `src/train.py`, `src/evaluate.py`, Cell 43 `notebooks/lab04.ipynb`.

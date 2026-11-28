# Decision Tree Regression — Cây Quyết định Hồi quy (Baseline 2)

## 1. Purpose

Cung cấp một mô hình phi tuyến phi tham số dựa trên phân hoạch không gian đặc trưng theo quy tắc rẽ nhánh (**CART**), giúp so sánh khả năng học quan hệ phi tuyến giữa cây quyết định đơn lẻ và mạng nơ-ron đa tầng **PyTorch MLP**.

## 2. Input-Output

### Input
- `X_train_scaled` `(404, 13)`, `y_train` `(404,)`.
- Siêu tham số trong `config.yaml`: `max_depth = 6`, `min_samples_split = 5`, `min_samples_leaf = 2`, `random_state = 42`.

### Output
- Tệp mô hình đã lưu: `models/decision_tree.pkl`.
- Mức độ quan trọng đặc trưng (`feature_importances_` — Top 8 từ Cell 40 `notebooks/lab04.ipynb`):

| Thứ hạng | Đặc trưng | `Feature_Importance` |
| :---: | :--- | :---: |
| 1 | `RM` | `0.6278` |
| 2 | `LSTAT` | `0.1957` |
| 3 | `DIS` | `0.0680` |
| 4 | `CRIM` | `0.0574` |
| 5 | `PTRATIO` | `0.0159` |
| 6 | `AGE` | `0.0109` |
| 7 | `TAX` | `0.0095` |
| 8 | `NOX` | `0.0058` |

## 3. How to do

1. Khởi tạo `DecisionTreeRegressor(max_depth=6, min_samples_split=5, min_samples_leaf=2, random_state=42)` trong `src/model.py`.
2. Phân tách đệ quy tập huấn luyện tại mỗi nút sao cho giảm tối đa phương sai (`squared_error` / MSE) ở các nút con.
3. Giới hạn độ sâu tối đa `max_depth = 6` và tối thiểu `2` mẫu tại mỗi lá để hạn chế hiện tượng học thuộc dữ liệu huấn luyện.
4. Lưu mô hình vào `models/decision_tree.pkl` và đánh giá trên cả Hold-out Test lẫn 5-Fold Cross-Validation.

## 4. Evaluation metrics

- **Trên Tập Kiểm tra Độc lập (`Test Set` — 102 mẫu)**:
  - **`Test MSE = 10.5431`** (thấp nhất trên tập Hold-out), **`Test RMSE = 3.2470`**, **`Test R² = 0.8562`** (cao nhất trên Hold-out), `Max Error = 10.6500`.
  - `Test MAE = 2.5192` | `Test MAPE = 13.88%` (`13.8809%`) — kém hơn cả `Random Forest` và `PyTorch MLP`.
  - `Train R² = 0.9229` | Phần dư: `Mean = +0.3102`, `Std = 3.2322`, `Within ±$3k = 68.63%`.
  - Thời gian huấn luyện: `0.0038s` | Thời gian dự đoán: `0.000500s`.
- **Trên 5-Fold Cross-Validation (`506` mẫu)**:
  - `CV MSE = 18.3829 ± 11.6161`, `CV RMSE = 4.1529`, `CV MAE = 2.8782`, `CV MAPE = 14.54%`, `CV R² = 0.7832 ± 0.1212`.
- **Chẩn đoán `Model Summary`**:
  - `Log-Likelihood = -957.3095`, `AIC = 1942.6189`, `BIC = 1998.6387`, `F-statistic = 359.3079`, `Durbin-Watson = 1.9605`.
- **Nhận định**: Dù đạt `R²` cao nhất trên phép chia Hold-out `random_state = 42`, `Decision Tree` đơn lẻ có **phương sai cực lớn giữa các Fold (`Std MSE = 11.6161`, `Std R² = 0.1212`)**, minh chứng rõ tính thiếu ổn định của một cây quyết định đơn lẻ so với `PyTorch MLP` và `Random Forest`.

## 5. Used data

- Huấn luyện trên `X_train_scaled` (`404` mẫu), đánh giá trên `X_test_scaled` (`102` mẫu) và 5-Fold CV trên `506` mẫu từ `data/raw/boston_housing.csv`.
- Mã nguồn liên quan: `src/model.py`, `src/train.py`, `src/evaluate.py`, Cell 40 `notebooks/lab04.ipynb`.

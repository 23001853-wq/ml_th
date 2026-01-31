import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Đọc dữ liệu từ tệp ví dụ 2 (giả sử đây là dữ liệu từ ví dụ 2 trong tài liệu)
# Vì không có thông tin cụ thể về tệp dữ liệu cho ví dụ 2, tôi sẽ sử dụng SAT_GPA.csv làm ví dụ
data = pd.read_csv('SAT_GPA.csv')

# Hiển thị thông tin về dữ liệu
print("Thông tin về dữ liệu:")
print(data.head())
print(f"Kích thước dữ liệu: {data.shape}")

# Chia dữ liệu thành tập training (40 mẫu đầu) và validation (phần còn lại)
X = data.iloc[:, :-1].values  # Tất cả các cột trừ cột cuối cùng
y = data.iloc[:, -1].values   # Cột cuối cùng

X_train = X[:40]
y_train = y[:40]
X_val = X[40:]
y_val = y[40:]

print(f"Kích thước tập training: {X_train.shape[0]} mẫu")
print(f"Kích thước tập validation: {X_val.shape[0]} mẫu")

# Xây dựng mô hình hồi quy tuyến tính
model = LinearRegression()
model.fit(X_train, y_train)

# Dự đoán trên tập training
y_train_pred = model.predict(X_train)

# Dự đoán trên tập validation
y_val_pred = model.predict(X_val)

# Tính các độ đo đánh giá cho tập training
mse_train = mean_squared_error(y_train, y_train_pred)
mae_train = mean_absolute_error(y_train, y_train_pred)
r2_train = r2_score(y_train, y_train_pred)

# Tính các độ đo đánh giá cho tập validation
mse_val = mean_squared_error(y_val, y_val_pred)
mae_val = mean_absolute_error(y_val, y_val_pred)
r2_val = r2_score(y_val, y_val_pred)

# In kết quả
print("\nKết quả đánh giá trên tập training:")
print(f"MSE (Mean Squared Error): {mse_train:.4f}")
print(f"MAE (Mean Absolute Error): {mae_train:.4f}")
print(f"R-squared: {r2_train:.4f}")

print("\nKết quả đánh giá trên tập validation:")
print(f"MSE (Mean Squared Error): {mse_val:.4f}")
print(f"MAE (Mean Absolute Error): {mae_val:.4f}")
print(f"R-squared: {r2_val:.4f}")

# Hiển thị các hệ số của mô hình
print("\nHệ số của mô hình:")
print(f"Hệ số góc (slope): {model.coef_}")
print(f"Hệ số chặn (intercept): {model.intercept_}")

# Hiển thị phương trình hồi quy
print("\nPhương trình hồi quy tuyến tính:")
print(f"y = {model.intercept_:.4f} + {model.coef_[0]:.4f}*x")
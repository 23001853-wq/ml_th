import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Đọc dữ liệu từ tệp văn bản
file_path = 'vidu4_lin_reg.txt'

# Đọc dữ liệu từ tệp văn bản
data = []
with open(file_path, 'r') as file:
    # Đọc dòng đầu tiên để lấy tên cột
    header = file.readline().strip().split()
    
    # Đọc dữ liệu từng dòng
    for line in file:
        values = line.strip().split()
        if len(values) == len(header):
            data.append(values)

# Chuyển đổi thành DataFrame
df = pd.DataFrame(data, columns=header)

# Chuyển đổi các cột dữ liệu từ chuỗi sang số
for col in df.columns:
    if col != 'ID':  # Không chuyển đổi cột ID
        df[col] = pd.to_numeric(df[col], errors='coerce')

# Hiển thị thông tin về dữ liệu
print("Thông tin về dữ liệu:")
print(df.head())
print(f"Kích thước dữ liệu: {df.shape}")

# a) Xác định các hệ số với toàn bộ 100 dữ liệu
# Chuẩn bị dữ liệu cho mô hình
X_full = df[['TUOI', 'CHOLESTEROL', 'GLUCOSE', 'HA', 'BMI']].values
y_full = df['BEDAYNTM'].values

# Xây dựng mô hình hồi quy tuyến tính với toàn bộ dữ liệu
model_full = LinearRegression()
model_full.fit(X_full, y_full)

# Hiển thị các hệ số của mô hình với toàn bộ dữ liệu
coef_names = ['β0 (intercept)', 'β1 (TUOI)', 'β2 (CHOLESTEROL)', 'β3 (GLUCOSE)', 'β4 (HA)', 'β5 (BMI)']
coef_values = [model_full.intercept_] + model_full.coef_.tolist()

print("\na) Các hệ số của mô hình với toàn bộ dữ liệu:")
for name, value in zip(coef_names, coef_values):
    print(f"{name}: {value:.6f}")

# Hiển thị phương trình hồi quy
print("\nPhương trình hồi quy tuyến tính:")
equation = f"Bề dày NTM = {model_full.intercept_:.6f}"
for i, col in enumerate(['TUOI', 'CHOLESTEROL', 'GLUCOSE', 'HA', 'BMI']):
    equation += f" + {model_full.coef_[i]:.6f}*{col}"
print(equation)

# Tính các độ đo đánh giá trên toàn bộ dữ liệu
y_pred_full = model_full.predict(X_full)
mse_full = mean_squared_error(y_full, y_pred_full)
mae_full = mean_absolute_error(y_full, y_pred_full)
r2_full = r2_score(y_full, y_pred_full)

print("\nKết quả đánh giá trên toàn bộ dữ liệu:")
print(f"MSE (Mean Squared Error): {mse_full:.6f}")
print(f"MAE (Mean Absolute Error): {mae_full:.6f}")
print(f"R-squared: {r2_full:.6f}")

# b) Chia dữ liệu thành tập training (80 dòng đầu) và testing (20 dòng sau)
X_train = X_full[:80]
y_train = y_full[:80]
X_test = X_full[80:]
y_test = y_full[80:]

print(f"\nb) Chia dữ liệu:")
print(f"Kích thước tập training: {X_train.shape[0]} mẫu")
print(f"Kích thước tập testing: {X_test.shape[0]} mẫu")

# Xây dựng mô hình hồi quy tuyến tính với dữ liệu training
model_train = LinearRegression()
model_train.fit(X_train, y_train)

# Hiển thị các hệ số của mô hình với dữ liệu training
coef_values_train = [model_train.intercept_] + model_train.coef_.tolist()

print("\nCác hệ số của mô hình với dữ liệu training (80 dòng đầu):")
for name, value in zip(coef_names, coef_values_train):
    print(f"{name}: {value:.6f}")

# Hiển thị phương trình hồi quy
print("\nPhương trình hồi quy tuyến tính (từ dữ liệu training):")
equation_train = f"Bề dày NTM = {model_train.intercept_:.6f}"
for i, col in enumerate(['TUOI', 'CHOLESTEROL', 'GLUCOSE', 'HA', 'BMI']):
    equation_train += f" + {model_train.coef_[i]:.6f}*{col}"
print(equation_train)

# Dự đoán trên tập training và testing
y_train_pred = model_train.predict(X_train)
y_test_pred = model_train.predict(X_test)

# Tính các độ đo đánh giá cho tập training
mse_train = mean_squared_error(y_train, y_train_pred)
mae_train = mean_absolute_error(y_train, y_train_pred)
r2_train = r2_score(y_train, y_train_pred)

# Tính các độ đo đánh giá cho tập testing
mse_test = mean_squared_error(y_test, y_test_pred)
mae_test = mean_absolute_error(y_test, y_test_pred)
r2_test = r2_score(y_test, y_test_pred)

# In kết quả
print("\nKết quả đánh giá trên tập training:")
print(f"MSE (Mean Squared Error): {mse_train:.6f}")
print(f"MAE (Mean Absolute Error): {mae_train:.6f}")
print(f"R-squared: {r2_train:.6f}")

print("\nKết quả đánh giá trên tập testing:")
print(f"MSE (Mean Squared Error): {mse_test:.6f}")
print(f"MAE (Mean Absolute Error): {mae_test:.6f}")
print(f"R-squared: {r2_test:.6f}")

# Tính sai số dự đoán trên tập testing
errors = y_test - y_test_pred

# Tính kỳ vọng và phương sai của sai số
error_mean = np.mean(errors)
error_var = np.var(errors)

print("\nThống kê về sai số dự đoán trên tập testing:")
print(f"Kỳ vọng của sai số: {error_mean:.6f}")
print(f"Phương sai của sai số: {error_var:.6f}")
print(f"Độ lệch chuẩn của sai số: {np.sqrt(error_var):.6f}")

# Vẽ biểu đồ để hiển thị kết quả dự đoán và dữ liệu thực tế
try:
    import matplotlib.pyplot as plt
    
    # Biểu đồ cho tập testing
    plt.figure(figsize=(10, 6))
    plt.scatter(range(len(y_test)), y_test, color='blue', label='Dữ liệu thực tế')
    plt.scatter(range(len(y_test_pred)), y_test_pred, color='red', label='Dữ liệu dự đoán')
    plt.title('So sánh dữ liệu thực tế và dự đoán trên tập testing')
    plt.xlabel('Mẫu dữ liệu')
    plt.ylabel('Bề dày NTM')
    plt.legend()
    plt.savefig('baitap_B4_testing_comparison.png')
    
    # Biểu đồ phân bố sai số
    plt.figure(figsize=(10, 6))
    plt.hist(errors, bins=10, alpha=0.7, color='green')
    plt.axvline(error_mean, color='red', linestyle='--', linewidth=2, label=f'Kỳ vọng: {error_mean:.4f}')
    plt.title('Phân bố sai số dự đoán trên tập testing')
    plt.xlabel('Sai số')
    plt.ylabel('Tần suất')
    plt.legend()
    plt.savefig('baitap_B4_error_distribution.png')
    
    print("\nĐã lưu biểu đồ kết quả vào các file: 'baitap_B4_testing_comparison.png' và 'baitap_B4_error_distribution.png'")
    
except ImportError:
    print("\nKhông thể tạo biểu đồ vì thiếu thư viện matplotlib")
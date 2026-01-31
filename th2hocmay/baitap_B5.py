import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler

# Đọc dữ liệu từ tệp csv
data = pd.read_csv('real_estate.csv')

# Hiển thị thông tin về dữ liệu
print("Thông tin về dữ liệu:")
print(data.head())
print(f"Kích thước dữ liệu: {data.shape}")

# Lấy phần năm của ngày giao dịch (chỉ lấy phần nguyên)
data['X1 transaction date'] = data['X1 transaction date'].astype(int)

# Chuẩn bị dữ liệu cho mô hình
X = data.iloc[:, 1:7].values  # Lấy các cột từ X1 transaction date đến X6 longitude
y = data.iloc[:, 7].values    # Lấy cột Y house price of unit area

# Chia dữ liệu thành tập training (350 mẫu đầu) và validation (số mẫu còn lại)
X_train = X[:350]
y_train = y[:350]
X_val = X[350:]
y_val = y[350:]

print(f"Kích thước tập training: {X_train.shape[0]} mẫu")
print(f"Kích thước tập validation: {X_val.shape[0]} mẫu")

# Chuẩn hóa dữ liệu (quan trọng cho K-NN)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)

# 1. Xây dựng mô hình hồi quy tuyến tính
lin_reg_model = LinearRegression()
lin_reg_model.fit(X_train, y_train)

# Dự đoán trên tập validation với mô hình hồi quy tuyến tính
y_val_pred_lin = lin_reg_model.predict(X_val)

# Tính tổng bình phương sai số cho mô hình hồi quy tuyến tính
mse_lin = mean_squared_error(y_val, y_val_pred_lin)
rmse_lin = np.sqrt(mse_lin)

# Hiển thị các hệ số của mô hình hồi quy tuyến tính
feature_names = ['Năm giao dịch', 'Tuổi nhà', 'Khoảng cách đến MRT', 'Số cửa hàng tiện ích', 'Kinh độ', 'Vĩ độ']
coef_dict = {name: coef for name, coef in zip(feature_names, lin_reg_model.coef_)}

print("\nHệ số của mô hình hồi quy tuyến tính:")
for name, coef in coef_dict.items():
    print(f"{name}: {coef:.6f}")
print(f"Hệ số chặn (Intercept): {lin_reg_model.intercept_:.6f}")

# Phương trình hồi quy
equation = f"Giá nhà = {lin_reg_model.intercept_:.6f}"
for name, coef in coef_dict.items():
    equation += f" + ({coef:.6f})*{name}"
print("\nPhương trình hồi quy tuyến tính:")
print(equation)

# 2. Xây dựng mô hình K-NN với K=18
knn_model = KNeighborsRegressor(n_neighbors=18)
knn_model.fit(X_train_scaled, y_train)

# Dự đoán trên tập validation với mô hình K-NN
y_val_pred_knn = knn_model.predict(X_val_scaled)

# Tính tổng bình phương sai số cho mô hình K-NN
mse_knn = mean_squared_error(y_val, y_val_pred_knn)
rmse_knn = np.sqrt(mse_knn)

# So sánh kết quả
print("\nKết quả đánh giá trên tập validation:")
print(f"Hồi quy tuyến tính - MSE: {mse_lin:.4f}, RMSE: {rmse_lin:.4f}")
print(f"K-NN (K=18) - MSE: {mse_knn:.4f}, RMSE: {rmse_knn:.4f}")

if mse_lin < mse_knn:
    print("\nMô hình hồi quy tuyến tính có hiệu suất tốt hơn mô hình K-NN.")
    improvement = (mse_knn - mse_lin) / mse_knn * 100
    print(f"Hồi quy tuyến tính giảm MSE {improvement:.2f}% so với K-NN.")
else:
    print("\nMô hình K-NN có hiệu suất tốt hơn mô hình hồi quy tuyến tính.")
    improvement = (mse_lin - mse_knn) / mse_lin * 100
    print(f"K-NN giảm MSE {improvement:.2f}% so với hồi quy tuyến tính.")

# Vẽ biểu đồ để hiển thị kết quả dự đoán và dữ liệu thực tế
try:
    import matplotlib.pyplot as plt
    
    # Biểu đồ so sánh dự đoán từ cả hai mô hình
    plt.figure(figsize=(12, 6))
    
    # Sắp xếp dữ liệu theo giá trị thực tế để dễ quan sát
    sorted_indices = np.argsort(y_val)
    y_val_sorted = y_val[sorted_indices]
    y_val_pred_lin_sorted = y_val_pred_lin[sorted_indices]
    y_val_pred_knn_sorted = y_val_pred_knn[sorted_indices]
    
    plt.plot(range(len(y_val_sorted)), y_val_sorted, 'o-', label='Dữ liệu thực tế', markersize=4)
    plt.plot(range(len(y_val_pred_lin_sorted)), y_val_pred_lin_sorted, 'x-', label='Dự đoán (Hồi quy tuyến tính)', markersize=4)
    plt.plot(range(len(y_val_pred_knn_sorted)), y_val_pred_knn_sorted, 's-', label='Dự đoán (K-NN)', markersize=4)
    
    plt.title('So sánh kết quả dự đoán giá nhà trên tập validation')
    plt.xlabel('Mẫu dữ liệu (đã sắp xếp)')
    plt.ylabel('Giá nhà')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.savefig('baitap_B5_prediction_comparison.png')
    
    # Biểu đồ phân tán để so sánh giá trị thực tế và dự đoán
    plt.figure(figsize=(12, 5))
    
    # Hồi quy tuyến tính
    plt.subplot(1, 2, 1)
    plt.scatter(y_val, y_val_pred_lin, alpha=0.5)
    plt.plot([y_val.min(), y_val.max()], [y_val.min(), y_val.max()], 'r--')
    plt.title('Hồi quy tuyến tính')
    plt.xlabel('Giá thực tế')
    plt.ylabel('Giá dự đoán')
    plt.grid(True, linestyle='--', alpha=0.7)
    
    # K-NN
    plt.subplot(1, 2, 2)
    plt.scatter(y_val, y_val_pred_knn, alpha=0.5)
    plt.plot([y_val.min(), y_val.max()], [y_val.min(), y_val.max()], 'r--')
    plt.title('K-NN (K=18)')
    plt.xlabel('Giá thực tế')
    plt.ylabel('Giá dự đoán')
    plt.grid(True, linestyle='--', alpha=0.7)
    
    plt.tight_layout()
    plt.savefig('baitap_B5_scatter_comparison.png')
    
    print("\nĐã lưu biểu đồ kết quả vào các file: 'baitap_B5_prediction_comparison.png' và 'baitap_B5_scatter_comparison.png'")
    
except ImportError:
    print("\nKhông thể tạo biểu đồ vì thiếu thư viện matplotlib")
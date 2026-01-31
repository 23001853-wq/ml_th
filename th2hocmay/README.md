# Hướng dẫn thực hành Bài 2: K-NN và Linear Regression

Đây là các bài tập thực hành về K-NN và Linear Regression. Các file Python đã được tạo để giải quyết các bài tập trong tài liệu.

## Cài đặt các thư viện cần thiết

Trước khi chạy các file code, bạn cần cài đặt các thư viện Python sau:

```
pip install numpy pandas scikit-learn matplotlib
```

## Mô tả các file

### 1. baitap_B1.py
- **Nội dung**: Huấn luyện và đánh giá mô hình với 40 mẫu dữ liệu đầu tiên từ bộ dữ liệu SAT_GPA.csv
- **Cách chạy**: 
```
python baitap_B1.py
```

### 2. baitap_B4.py
- **Nội dung**: Xây dựng mô hình hồi quy tuyến tính cho bề dày lớp nội trung mạc (NTM) dựa trên các biến số như tuổi, cholesterol, glucose, huyết áp tâm thu và BMI từ file vidu4_lin_reg.txt
- **Cách chạy**: 
```
python baitap_B4.py
```

### 3. baitap_B5.py
- **Nội dung**: Xây dựng mô hình hồi quy tuyến tính cho giá nhà từ file real_estate.csv và so sánh với phương pháp K-NN (K=18)
- **Cách chạy**: 
```
python baitap_B5.py
```

## Giải thích kết quả

Sau khi chạy các file, kết quả sẽ được hiển thị trên console và các biểu đồ sẽ được lưu dưới dạng file PNG trong cùng thư mục.

### Bài tập B.1
- Hiển thị các hệ số của mô hình hồi quy
- Tính các độ đo MSE, MAE, và R-square trên tập training và validation

### Bài tập B.4 (Bài tập 2)
- Hiển thị các hệ số của mô hình hồi quy với toàn bộ 100 dữ liệu
- Hiển thị các hệ số của mô hình hồi quy với 80 dữ liệu đầu tiên
- Tính toán kỳ vọng và phương sai của sai số trên tập test
- Lưu biểu đồ so sánh dữ liệu thực tế và dự đoán

### Bài tập B.5 (Bài tập 3)
- So sánh hiệu suất giữa mô hình hồi quy tuyến tính và K-NN (K=18)
- Hiển thị các hệ số của mô hình hồi quy
- Lưu biểu đồ so sánh kết quả dự đoán từ cả hai mô hình

## Lưu ý
- Đảm bảo các file dữ liệu (SAT_GPA.csv, vidu4_lin_reg.txt, real_estate.csv) nằm trong cùng thư mục với các file Python
- Nếu có lỗi xảy ra khi chạy code, hãy kiểm tra lại đường dẫn file và cài đặt các thư viện cần thiết
# BÀI TẬP THỰC HÀNH SVM - TỔNG HỢP KẾT QUẢ

## Sinh viên: 23001853 - Nguyễn Hữu Duy

---

## BÀI TẬP 1: Dự Đoán Phân Lớp Trên Dữ Liệu Ngẫu Nhiên

### Mô Tả
- Tạo dữ liệu ngẫu nhiên: 100 mẫu, 2 features, 2 lớp
- Chia dữ liệu: 70% train (70 mẫu), 30% test (30 mẫu)
- Huấn luyện SVM với kernel Linear, C=1000 (hard margin)

### Kết Quả
**Độ Chính Xác (Accuracy):**
- Train: 100.00%
- Test: 100.00%

**Ma Trận Nhầm Lẫn (Tập Test):**
```
[[10  0]
 [ 0 20]]
```

**Chi Tiết:**
- True Negative (TN): 10 - Dự đoán đúng lớp -1
- False Positive (FP): 0 - Dự đoán sai lớp -1 thành 1
- False Negative (FN): 0 - Dự đoán sai lớp 1 thành -1
- True Positive (TP): 20 - Dự đoán đúng lớp 1

**Trọng Số:**
- W = [1.196, -2.286]
- b (bias) = -0.801
- Số vector hỗ trợ: 3

**Nhận Xét:**
Dữ liệu tổng hợp đơn giản, lớp phân tách tốt, SVM đạt độ chính xác hoàn hảo 100%.

---

## BÀI TẬP 2: Phân Loại Ung Thư Vú Wisconsin (Breast Cancer)

### Mô Tả
- Dữ liệu từ sklearn.datasets.load_breast_cancer()
- 569 bản ghi, 30 thuộc tính, 2 lớp
- Phân bố: B (Benign) = 357 mẫu, M (Malignant) = 212 mẫu
- Chia dữ liệu: 70% train (398 mẫu), 30% test (171 mẫu)
- Huấn luyện SVM với kernel RBF, C=100, gamma='scale'

### Kết Quả
**Độ Chính Xác (Accuracy):**
- Train: 100.00%
- Test: 98.25%

**Ma Trận Nhầm Lẫn (Tập Test):**
```
[[ 61   2]
 [  1 107]]
```

**Chi Tiết:**
- True Negative (TN): 61 - Dự đoán đúng lành tính (B)
- False Positive (FP): 2 - Dự đoán sai lành tính thành ác tính
- False Negative (FN): 1 - Dự đoán sai ác tính thành lành tính
- True Positive (TP): 107 - Dự đoán đúng ác tính (M)

**Báo Cáo Phân Loại:**
- Lành tính (B): Precision=0.98, Recall=0.97, F1=0.98
- Ác tính (M): Precision=0.98, Recall=0.99, F1=0.99

**Số Vector Hỗ Trợ:** 72 (18.1% dữ liệu train)

**Nhận Xét:**
Dữ liệu phức tạp hơn, SVM với kernel RBF đạt kết quả tốt. Test accuracy 98.25% cho thấy mô hình tổng quát hóa tốt.

---

## BÀI TẬP 3: Phân Loại Dữ Liệu Sóng Thủy Âm (Sonar)

### Mô Tả
- Dữ liệu Sonar từ file sonar.all-data.csv
- 208 bản ghi, 60 thuộc tính, 2 lớp
- Nhãn: R (Rock) → -1, M (Mine) → 1
- Phân bố: Rock = 97 mẫu, Mine = 111 mẫu
- Chia dữ liệu: 70% train (145 mẫu), 30% test (63 mẫu)
- Huấn luyện SVM Hard Margin: kernel Linear, C=1000

### Kết Quả
**Độ Chính Xác (Accuracy):**
- Train: 100.00%
- Test: 71.43%

**Ma Trận Nhầm Lẫn (Tập Test):**
```
[[20 10]
 [ 8 25]]
```

**Chi Tiết:**
- True Negative (TN): 20 - Dự đoán đúng Rock (R)
- False Positive (FP): 10 - Dự đoán sai Rock thành Mine
- False Negative (FN): 8 - Dự đoán sai Mine thành Rock
- True Positive (TP): 25 - Dự đoán đúng Mine (M)

**Báo Cáo Phân Loại:**
- Rock (R): Precision=0.71, Recall=0.67, F1=0.69
- Mine (M): Precision=0.71, Recall=0.76, F1=0.74

**Số Vector Hỗ Trợ:** 46 (31.72% dữ liệu train)

**Nhận Xét:**
Dữ liệu sonar thực tế phức tạp, sự khác biệt lớn giữa train (100%) và test (71.43%) cho thấy overfitting.
Có thể cải thiện bằng cách:
- Sử dụng kernel RBF thay vì Linear
- Điều chỉnh tham số C nhỏ hơn (soft margin)
- Tăng kích thước tập train

---

## BẢNG TÓM TẮT TỔNG HỢP

| Bài Tập | Dữ Liệu | Mẫu | Features | Train Size | Test Size | Kernel | Accuracy Train | Accuracy Test |
|---------|---------|-----|----------|-----------|-----------|--------|----------------|---------------|
| Bài 1 | Ngẫu Nhiên | 100 | 2 | 70 | 30 | Linear | 100.00% | 100.00% |
| Bài 2 | Ung Thư Vú | 569 | 30 | 398 | 171 | RBF | 100.00% | 98.25% |
| Bài 3 | Sonar | 208 | 60 | 145 | 63 | Linear | 100.00% | 71.43% |

---

## KẾT LUẬN

1. **Bài 1** - Dữ liệu tổng hợp đơn giản: SVM đạt kết quả hoàn hảo (100% accuracy).

2. **Bài 2** - Dữ liệu ung thư vú: SVM với kernel RBF hiệu quả, đạt 98.25% độ chính xác trên test, cho thấy mô hình tổng quát hóa tốt.

3. **Bài 3** - Dữ liệu sonar thực tế: SVM hard margin với kernel linear cho kết quả 71.43%, cần cải thiện bằng cách:
   - Thay đổi kernel (RBF)
   - Giảm C (cho phép soft margin)
   - Feature engineering
   - Cross-validation để tuning tham số

**Các Thông Tin Học Được:**
- SVM hoạt động tốt cho cả dữ liệu tổng hợp và thực tế
- Kernel RBF hiệu quả hơn Linear cho dữ liệu phức tạp
- Cần cân bằng giữa train accuracy và test accuracy để tránh overfitting
- Vector hỗ trợ rất quan trọng cho tính hiệu quả của SVM
- Chuẩn hóa dữ liệu (StandardScaler) rất quan trọng để SVM hoạt động tốt

---

**File Notebook:** `23001853_NguyenHuuDuy_naviebayes.ipynb`

**Thư mục dữ liệu:** `d:\MachilearningT_hanh\thtuan13\`

**Ngày hoàn thành:** 15/12/2025

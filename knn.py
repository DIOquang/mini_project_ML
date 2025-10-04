import pandas as pd
import numpy as np
from collections import Counter
from sklearn.metrics import precision_score, recall_score, f1_score

# ================================================
# LỚP KNN TỰ CODE
# ================================================
class KNN:
    def __init__(self, k=5):
        self.k = k

    def fit(self, X_train, y_train):
        self.X_train = X_train
        self.y_train = y_train

    def _euclidean_distance(self, x1, x2):
        return np.sqrt(np.sum((x1 - x2)**2))

    def predict(self, X_test):
        predictions = [self._predict_sample(x) for x in X_test]
        return np.array(predictions)

    def _predict_sample(self, x):
        distances = [self._euclidean_distance(x, x_train) for x_train in self.X_train]
        k_indices = np.argsort(distances)[:self.k]
        k_nearest_labels = [self.y_train[i] for i in k_indices]
        most_common = Counter(k_nearest_labels).most_common(1)
        return most_common[0][0]

# ================================================
# HÀM ĐÁNH GIÁ
# ================================================
def accuracy(y_true, y_pred):
    return np.sum(y_true == y_pred) / len(y_true)

# ================================================
# TẢI DỮ LIỆU ĐÃ CHIA VÀ CHẠY MÔ HÌNH
# ================================================
try:
    train_df = pd.read_csv('final_train_set.csv')
    val_df = pd.read_csv('final_validation_set.csv')
    print("✅ Tải dữ liệu 'final_train_set.csv' và 'final_validation_set.csv' thành công!")
except FileNotFoundError:
    print("❌ Lỗi: Không tìm thấy file đã chia. Vui lòng chạy file split_data.py trước.")
    exit()

# ================================================
# -- PHẦN SỬA LỖI --
# Loại bỏ các cột không phải là đặc trưng trước khi huấn luyện
# ================================================
# 2. Tách X, y cho cả hai tập
# Các cột này không phải là đặc trưng dự đoán
cols_to_drop = ['Survived', 'PassengerId', 'Name', 'Ticket']

# Dùng errors='ignore' để code không báo lỗi nếu một trong các cột này không tồn tại
X_train = train_df.drop(columns=cols_to_drop, errors='ignore').to_numpy()
y_train = train_df['Survived'].to_numpy()

X_val = val_df.drop(columns=cols_to_drop, errors='ignore').to_numpy()
y_val = val_df['Survived'].to_numpy()

# Lấy tên các cột đặc trưng thực tế để in ra
feature_names = train_df.drop(columns=cols_to_drop, errors='ignore').columns.tolist()
print(f"\nSử dụng các đặc trưng sau để huấn luyện: {feature_names}")
# --- KẾT THÚC PHẦN SỬA LỖI ---


# 3. Huấn luyện mô hình
K_VALUE = 5
print(f"\n--- Bắt đầu huấn luyện KNN với K={K_VALUE} ---")
model = KNN(k=K_VALUE)
model.fit(X_train, y_train)
print("✅ Huấn luyện thành công (ghi nhớ dữ liệu)!")

# 4. Đánh giá mô hình
predictions = model.predict(X_val)
acc = accuracy(y_val, predictions)
precision = precision_score(y_val, predictions)
recall = recall_score(y_val, predictions)
f1 = f1_score(y_val, predictions)

print("\n--- KẾT QUẢ ĐÁNH GIÁ MÔ HÌNH ---")
print(f"Accuracy: {acc:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1-Score: {f1:.4f}")
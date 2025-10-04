import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, f1_score

# ================================================
# LỚP GAUSSIAN NAIVE BAYES
# ================================================
class GaussianNaiveBayes:
    def fit(self, X, y):
        n_samples, n_features = X.shape
        self._classes = np.unique(y)
        n_classes = len(self._classes)

        # Khởi tạo mean, var, priors
        self._mean = np.zeros((n_classes, n_features), dtype=np.float64)
        self._var = np.zeros((n_classes, n_features), dtype=np.float64)
        self._priors = np.zeros(n_classes, dtype=np.float64)

        for idx, c in enumerate(self._classes):
            X_c = X[y == c]
            self._mean[idx, :] = X_c.mean(axis=0)
            self._var[idx, :] = X_c.var(axis=0)
            self._priors[idx] = X_c.shape[0] / float(n_samples)

    def predict(self, X):
        y_pred = [self._predict_sample(x) for x in X]
        return np.array(y_pred)

    def _pdf(self, class_idx, x):
        """Hàm mật độ xác suất Gaussian."""
        mean = self._mean[class_idx]
        var = self._var[class_idx]
        epsilon = 1e-9  # Thêm hằng số nhỏ để tránh chia cho 0

        # Đảm bảo np.exp được gọi cho cả tử số
        exponent = np.exp(-((x - mean) ** 2) / (2 * (var + epsilon)))

        numerator = exponent
        denominator = np.sqrt(2 * np.pi * (var + epsilon))

        # Xử lý các giá trị rất nhỏ có thể gây ra lỗi log(0)
        probabilities = numerator / denominator
        return np.where(probabilities > 0, probabilities, epsilon)

    def _predict_sample(self, x):
        posteriors = []

        # Tính toán xác suất hậu nghiệm cho mỗi lớp
        for idx, c in enumerate(self._classes):
            prior = np.log(self._priors[idx])

            # Tính likelihood, đảm bảo không có lỗi log(0)
            likelihood_probs = self._pdf(idx, x)
            likelihood = np.sum(np.log(likelihood_probs))

            posterior = prior + likelihood
            posteriors.append(posterior)

        # Trả về lớp có xác suất hậu nghiệm cao nhất
        return self._classes[np.argmax(posteriors)]

# ================================================
# HÀM ĐÁNH GIÁ
# ================================================
def accuracy(y_true, y_pred):
    return np.sum(y_true == y_pred) / len(y_true)

# ================================================
# CHUẨN BỊ DỮ LIỆU VÀ CHẠY MÔ HÌNH
# ================================================
# 1. Tải dữ liệu đã làm sạch
try:
    data_df = pd.read_csv('train_cleaned.csv')
    print("✅ Tải dữ liệu 'train_cleaned.csv' thành công!")
except FileNotFoundError:
    print("❌ Lỗi: Không tìm thấy file 'train_cleaned.csv'.")
    exit()

# 2. Mã hóa và chọn đặc trưng
data_df = pd.get_dummies(data_df, columns=['Sex', 'Embarked'], drop_first=True)
features = ['Pclass', 'Age', 'SibSp', 'Parch', 'Fare', 'HasCabin', 'Sex_male', 'Embarked_Q', 'Embarked_S']
target = 'Survived'

# =================================================================
# DÒNG CODE ĐÃ SỬA LỖI
# Chuyển đổi tường minh sang kiểu float64 để NumPy xử lý chính xác
# =================================================================
X = data_df[features].to_numpy().astype(np.float64)
y = data_df[target].to_numpy()

# 3. Chia train/validation
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Huấn luyện mô hình
print("\n--- Bắt đầu huấn luyện Naive Bayes ---")
model = GaussianNaiveBayes()
model.fit(X_train, y_train)
print("✅ Huấn luyện thành công!")

# 5. Đánh giá mô hình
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
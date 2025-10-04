import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# ================================================
# LỚP LINEAR REGRESSION TỰ CODE
# ================================================
class LinearRegressionFromScratch:
    def __init__(self, learning_rate=0.01, n_iterations=1000):
        self.lr = learning_rate
        self.n_iterations = n_iterations
        self.weights = None
        self.bias = None
        self.cost_history = []

    def fit(self, X, y):
        n_samples, n_features = X.shape
        # Khởi tạo tham số weights (theta) và bias (theta_0)
        self.weights = np.zeros(n_features)
        self.bias = 0
        
        # Vòng lặp Gradient Descent
        for i in range(self.n_iterations):
            # Tính toán dự đoán: y_pred = X.w + b
            y_pred = np.dot(X, self.weights) + self.bias
            
            # Tính đạo hàm
            dw = (1 / n_samples) * np.dot(X.T, (y_pred - y))
            db = (1 / n_samples) * np.sum(y_pred - y)
            
            # Cập nhật weights và bias
            self.weights -= self.lr * dw
            self.bias -= self.lr * db
            
            # Ghi lại giá trị cost để vẽ đồ thị
            cost = self._mean_squared_error(y, y_pred)
            self.cost_history.append(cost)
            
            if i % 100 == 0:
                print(f"Iteration {i}: Cost = {cost:.4f}")

    def predict(self, X):
        return np.dot(X, self.weights) + self.bias

    def _mean_squared_error(self, y_true, y_pred):
        return np.mean((y_true - y_pred)**2)

# ================================================
# HÀM ĐÁNH GIÁ MÔ HÌNH
# ================================================
def r2_score(y_true, y_pred):
    corr_matrix = np.corrcoef(y_true, y_pred)
    corr = corr_matrix[0, 1]
    return corr**2

def root_mean_squared_error(y_true, y_pred):
    return np.sqrt(np.mean((y_true - y_pred)**2))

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

# 2. Mã hóa các biến categorical
data_df = pd.get_dummies(data_df, columns=['Sex', 'Embarked'], drop_first=True)
data_df = data_df.drop(columns=['Name', 'Ticket', 'PassengerId'])


# 3. Tách X (đặc trưng) và y (mục tiêu - Fare)
X = data_df.drop('Fare', axis=1)
y = data_df['Fare']

# 4. Chia train/validation
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# 5. Chuẩn hóa CHỈ các đặc trưng (X), không đụng đến y
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)

# 6. Huấn luyện mô hình
print("\n--- Bắt đầu huấn luyện Linear Regression ---")
model = LinearRegressionFromScratch(learning_rate=0.01, n_iterations=1000)
model.fit(X_train, y_train)
print("✅ Huấn luyện thành công!")

# 7. Đánh giá mô hình trên tập validation
predictions = model.predict(X_val)
mse = model._mean_squared_error(y_val, predictions)
rmse = root_mean_squared_error(y_val, predictions)
r2 = r2_score(y_val, predictions)

print("\n--- KẾT QUẢ ĐÁNH GIÁ MÔ HÌNH ---")
print(f"Mean Squared Error (MSE): {mse:.2f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.2f}")
print(f"R-squared (R²): {r2:.4f}")


# 8. Vẽ đồ thị cost function
plt.plot(model.cost_history)
plt.title('Cost Function per Iteration')
plt.xlabel('Iteration')
plt.ylabel('Cost (MSE)')
plt.grid(True)
plt.savefig('linear_regression_cost.png')
print("\n✅ Đã lưu đồ thị Cost Function vào file 'linear_regression_cost.png'")
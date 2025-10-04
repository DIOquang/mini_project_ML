import pandas as pd
import numpy as np
from collections import Counter

# ================================================
# LỚP NODE VÀ DECISION TREE ID3 TỰ CODE
# ================================================
class Node:
    """Lớp đại diện cho một nút trong cây quyết định."""
    def __init__(self, feature=None, threshold=None, children=None, *, value=None):
        self.feature = feature
        self.threshold = threshold  # Ngưỡng/giá trị để phân nhánh
        self.children = children if children is not None else {}
        self.value = value # Giá trị dự đoán nếu là nút lá

    def is_leaf_node(self):
        return self.value is not None

class DecisionTreeID3:
    def __init__(self, min_samples_split=2, max_depth=100):
        self.min_samples_split = min_samples_split
        self.max_depth = max_depth
        self.root = None

    def _entropy(self, y):
        hist = np.bincount(y)
        ps = hist / len(y)
        return -np.sum([p * np.log2(p) for p in ps if p > 0])

    def _information_gain(self, y, X_column):
        # Tính entropy của tập cha
        parent_entropy = self._entropy(y)
        
        # Tính entropy của các tập con
        unique_values = np.unique(X_column)
        n = len(y)
        child_entropy = 0
        for value in unique_values:
            # Lấy chỉ số của các mẫu có cùng giá trị đặc trưng
            child_indices = np.where(X_column == value)[0]
            if len(child_indices) > 0:
                child_y = y[child_indices]
                weight = len(child_y) / n
                child_entropy += weight * self._entropy(child_y)

        # Lợi ích thông tin
        ig = parent_entropy - child_entropy
        return ig

    def _find_best_split(self, X, y, features):
        best_gain = -1
        best_feature = None
        for feature_idx in features:
            X_column = X[:, feature_idx]
            gain = self._information_gain(y, X_column)
            if gain > best_gain:
                best_gain = gain
                best_feature = feature_idx
        return best_feature

    def _build_tree(self, X, y, depth=0):
        n_samples, n_features = X.shape
        n_labels = len(np.unique(y))

        # Điều kiện dừng
        if (depth >= self.max_depth or n_labels == 1 or n_samples < self.min_samples_split):
            leaf_value = self._most_common_label(y)
            return Node(value=leaf_value)

        feature_indices = np.arange(n_features)
        best_feature = self._find_best_split(X, y, feature_indices)

        if best_feature is None:
            leaf_value = self._most_common_label(y)
            return Node(value=leaf_value)
        
        # Phân nhánh
        children = {}
        unique_values = np.unique(X[:, best_feature])
        for value in unique_values:
            child_indices = np.where(X[:, best_feature] == value)[0]
            child_X, child_y = X[child_indices, :], y[child_indices]
            children[value] = self._build_tree(child_X, child_y, depth + 1)
        
        return Node(feature=best_feature, children=children)
    
    def _most_common_label(self, y):
        counter = Counter(y)
        return counter.most_common(1)[0][0]

    def fit(self, X, y):
        self.root = self._build_tree(X, y)

    def predict(self, X):
        return np.array([self._traverse_tree(x, self.root) for x in X])

    def _traverse_tree(self, x, node):
        if node.is_leaf_node():
            return node.value
        
        feature_value = x[node.feature]
        if feature_value in node.children:
            return self._traverse_tree(x, node.children[feature_value])
        else:
            # Nếu giá trị chưa thấy trong lúc train, trả về giá trị phổ biến nhất của nhánh
            # Đây là một cách xử lý đơn giản
            all_leaf_values = [child.value for child in node.children.values() if child.is_leaf_node()]
            if all_leaf_values:
                return Counter(all_leaf_values).most_common(1)[0][0]
            return 0 # Mặc định

# ================================================
# HÀM ĐÁNH GIÁ MÔ HÌNH PHÂN LOẠI
# ================================================
def accuracy(y_true, y_pred):
    return np.sum(y_true == y_pred) / len(y_true)

# ================================================
# CHUẨN BỊ DỮ LIỆU VÀ CHẠY MÔ HÌNH
# ================================================
# 1. Tải dữ liệu đã làm sạch
try:
    data_df = pd.read_csv('train_cleaned.csv')
    print("Tải dữ liệu 'train_cleaned.csv' thành công!")
except FileNotFoundError:
    print("Lỗi: Không tìm thấy file 'train_cleaned.csv'.")
    exit()

# 2. Rời rạc hóa các biến liên tục
# Chia Age và Fare thành 4 khoảng có số lượng mẫu bằng nhau
data_df['Age_cat'] = pd.qcut(data_df['Age'], 4, labels=False, duplicates='drop')
data_df['Fare_cat'] = pd.qcut(data_df['Fare'], 4, labels=False, duplicates='drop')
print("Rời rạc hóa Age và Fare thành công!")

# 3. Chọn các đặc trưng dạng hạng mục để đưa vào mô hình
features = ['Pclass', 'Sex', 'SibSp', 'Parch', 'Embarked', 'HasCabin', 'Age_cat', 'Fare_cat']
target = 'Survived'

# Mã hóa các cột chữ còn lại thành số
data_df = pd.get_dummies(data_df, columns=['Sex', 'Embarked'], drop_first=True)
# Cập nhật lại danh sách features sau khi mã hóa
features_final = ['Pclass', 'SibSp', 'Parch', 'HasCabin', 'Age_cat', 'Fare_cat', 'Sex_male', 'Embarked_Q', 'Embarked_S']


X = data_df[features_final].to_numpy()
y = data_df[target].to_numpy()

# 4. Chia train/validation
from sklearn.model_selection import train_test_split
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# 5. Huấn luyện mô hình
print("\n--- Bắt đầu huấn luyện Decision Tree ID3 ---")
model = DecisionTreeID3(max_depth=10)
model.fit(X_train, y_train)
print("Huấn luyện thành công!")

# 6. Đánh giá mô hình
from sklearn.metrics import precision_score, recall_score, f1_score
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
import pandas as pd
from sklearn.preprocessing import StandardScaler

print("--- Bắt đầu thực thi file processing.py (Mã hóa & Chuẩn hóa) ---")

# ================================================
# BƯỚC 1: TẢI DỮ LIỆU ĐÃ LÀM SẠCH
# ================================================
try:
    # Đọc dữ liệu từ file đã qua bước xử lý thiếu
    train_df = pd.read_csv('train_cleaned.csv')
    test_df = pd.read_csv('test_cleaned.csv')
    print("✅ Tải dữ liệu đã làm sạch thành công!")
except FileNotFoundError:
    print("❌ Lỗi: Không tìm thấy file train_cleaned.csv hoặc test_cleaned.csv.")
    print("Hãy chắc chắn bạn đã chạy file xử lý dữ liệu thiếu trước.")
    exit()

# ================================================
# BƯỚC 2: MÃ HÓA DỮ LIỆU DẠNG CHỮ (CATEGORICAL)
# ================================================
# Dùng pd.get_dummies để chuyển 'Sex' và 'Embarked' thành các cột số (0/1)
train_df = pd.get_dummies(train_df, columns=['Sex', 'Embarked'], drop_first=True)
test_df = pd.get_dummies(test_df, columns=['Sex', 'Embarked'], drop_first=True)
print("✅ Mã hóa dữ liệu dạng chữ thành công!")

# ================================================
# BƯỚC 3: CHUẨN HÓA DỮ LIỆU SỐ
# ================================================
# Xác định các cột số cần chuẩn hóa
numerical_features = ['Age', 'Fare', 'Pclass', 'SibSp', 'Parch', 'HasCabin']

scaler = StandardScaler()
# Fit scaler CHỈ trên dữ liệu train
scaler.fit(train_df[numerical_features])

# Transform trên cả train và test
train_df[numerical_features] = scaler.transform(train_df[numerical_features])
test_df[numerical_features] = scaler.transform(test_df[numerical_features])
print("✅ Chuẩn hóa dữ liệu số thành công!")

# ================================================
# BƯỚC 4: LƯU KẾT QUẢ ĐÃ XỬ LÝ
# ================================================
try:
    train_df.to_csv('train_processed.csv', index=False)
    test_df.to_csv('test_processed.csv', index=False)
    print("\n✅ Đã lưu kết quả vào file 'train_processed.csv' và 'test_processed.csv'.")
except Exception as e:
    print(f"❌ Lỗi khi lưu file: {e}")

print("\n--- File processing.py đã thực thi xong ---")
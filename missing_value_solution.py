import pandas as pd
import numpy as np

# --- Bước 1: Tải dữ liệu ---
# Đảm bảo các file train.csv và test.csv nằm cùng thư mục với file code
try:
    train_df = pd.read_csv('train.csv')
    test_df = pd.read_csv('test.csv')
    print("Tải dữ liệu thành công!")
except FileNotFoundError:
    print("Lỗi: Không tìm thấy file train.csv hoặc test.csv.")
    # Dừng chương trình nếu không có file
    exit()

# --- Bước 2: Thực hiện các giải pháp xử lý ---

# In ra thông tin thiếu TRƯỚC khi xử lý để đối chiếu
print("\n--- Tình trạng thiếu dữ liệu TRƯỚC KHI xử lý ---")
print("Tập Train:\n", train_df.isnull().sum()[train_df.isnull().sum() > 0])
print("\nTập Test:\n", test_df.isnull().sum()[test_df.isnull().sum() > 0])


# === Giải pháp cho cột 'Cabin' ===
# Tạo cột 'HasCabin' dựa trên việc 'Cabin' có bị thiếu hay không
train_df['HasCabin'] = train_df['Cabin'].notna().astype(int)
test_df['HasCabin'] = test_df['Cabin'].notna().astype(int)

# Xóa cột 'Cabin' gốc
train_df = train_df.drop(columns=['Cabin'])
test_df = test_df.drop(columns=['Cabin'])
print("\n[OK] Đã xử lý cột 'Cabin'.")


# === Giải pháp cho cột 'Embarked' (Tập Train) ===
# Tìm giá trị phổ biến nhất (mode) từ tập train
embarked_mode = train_df['Embarked'].mode()[0]
# Điền giá trị thiếu bằng mode
train_df['Embarked'].fillna(embarked_mode, inplace=True)
print(f"[OK] Đã xử lý cột 'Embarked', điền bằng giá trị '{embarked_mode}'.")


# === Giải pháp cho cột 'Fare' (Tập Test) ===
# Tính giá trị trung vị (median) từ tập train
fare_median = train_df['Fare'].median()
# Điền giá trị thiếu trong tập test bằng median của tập train
test_df['Fare'].fillna(fare_median, inplace=True)
print(f"[OK] Đã xử lý cột 'Fare', điền bằng giá trị '{fare_median:.4f}'.")


# === Giải pháp cho cột 'Age' ===
# Điền giá trị thiếu cho 'Age' trong TẬP TRAIN bằng median theo nhóm 'Pclass' và 'Sex'
train_df['Age'].fillna(train_df.groupby(['Pclass', 'Sex'])['Age'].transform('median'), inplace=True)

# Điền giá trị thiếu cho 'Age' trong TẬP TEST bằng median theo nhóm 'Pclass' và 'Sex'
test_df['Age'].fillna(test_df.groupby(['Pclass', 'Sex'])['Age'].transform('median'), inplace=True)

# Phòng trường hợp vẫn còn sót giá trị thiếu (do có nhóm trong test mà train không có)
# Điền nốt bằng median chung của toàn bộ tập train
if test_df['Age'].isnull().any():
    test_df['Age'].fillna(train_df['Age'].median(), inplace=True)
print("[OK] Đã xử lý cột 'Age'.")


# --- Bước 3: Kiểm tra lại kết quả ---
print("\n--- Tình trạng thiếu dữ liệu SAU KHI xử lý ---")
print("Tập Train:\n", train_df.isnull().sum()[train_df.isnull().sum() > 0])
print("\nTập Test:\n", test_df.isnull().sum()[test_df.isnull().sum() > 0])

if train_df.isnull().sum().sum() == 0 and test_df.isnull().sum().sum() == 0:
    print("\n✅ Thành công! Toàn bộ dữ liệu thiếu đã được xử lý.")
else:
    print("\n⚠️ Cảnh báo: Vẫn còn dữ liệu thiếu cần kiểm tra lại.")

# BƯỚC 4: LƯU KẾT QUẢ RA FILE MỚI
# ================================================
# Lưu các DataFrame đã được làm sạch vào các file CSV mới
# index=False để không lưu cột chỉ số không cần thiết của DataFrame
try:
    train_df.to_csv('train_cleaned.csv', index=False)
    test_df.to_csv('test_cleaned.csv', index=False)
    print("\n✅ Đã lưu kết quả xử lý vào file 'train_cleaned.csv' và 'test_cleaned.csv'.")
except Exception as e:
    print(f"\n❌ Lỗi khi lưu file: {e}")
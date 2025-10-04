import pandas as pd
from sklearn.model_selection import train_test_split

print("--- Bắt đầu file split_data.py ---")

# ================================================
# BƯỚC 1: TẢI DỮ LIỆU ĐÃ XỬ LÝ HOÀN CHỈNH
# ================================================
try:
    # Tải file CSV đã được xử lý từ các bước trước
    processed_df = pd.read_csv('train_processed.csv')
    print("✅ Tải file 'train_processed.csv' thành công!")
except FileNotFoundError:
    print("❌ Lỗi: Không tìm thấy file 'train_processed.csv'.")
    print("Vui lòng đảm bảo bạn đã chạy các bước tiền xử lý trước đó.")
    exit()

# ================================================
# BƯỚC 2: CHIA DỮ LIỆU
# ================================================
# Tách đặc trưng (X) và nhãn (y)
X = processed_df.drop('Survived', axis=1)
y = processed_df['Survived']

# Thực hiện chia dữ liệu trong bộ nhớ
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print("✅ Chia dữ liệu trong bộ nhớ thành công theo tỉ lệ 80/20.")

# ================================================
# BƯỚC 3: KẾT HỢP VÀ LƯU RA FILE MỚI
# ================================================
# Gộp lại X_train và y_train để tạo thành DataFrame huấn luyện hoàn chỉnh
final_train_df = pd.concat([X_train, y_train], axis=1)

# Gộp lại X_val và y_val để tạo thành DataFrame xác thực hoàn chỉnh
final_validation_df = pd.concat([X_val, y_val], axis=1)

try:
    # Lưu hai DataFrame mới thành hai file CSV riêng biệt
    final_train_df.to_csv('final_train_set.csv', index=False)
    final_validation_df.to_csv('final_validation_set.csv', index=False)
    
    print("\n--- KẾT QUẢ ---")
    print("✅ Đã tạo thành công 2 file mới:")
    print(f"   1. final_train_set.csv (dùng để huấn luyện): {len(final_train_df)} hàng")
    print(f"   2. final_validation_set.csv (dùng để đánh giá): {len(final_validation_df)} hàng")

except Exception as e:
    print(f"❌ Lỗi khi lưu file: {e}")

print("\n--- File split_data.py đã thực thi xong ---")
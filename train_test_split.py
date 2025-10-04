# Import các thư viện cần thiết
import pandas as pd
from sklearn.model_selection import train_test_split

print("--- Bắt đầu thực thi file train_test_split.py ---")

# ================================================
# BƯỚC 1: TẢI DỮ LIỆU ĐÃ QUA XỬ LÝ
# ================================================
try:
    # Tải file CSV đã được xử lý hoàn toàn từ các bước trước
    # !!! THAY ĐỔI 'train_processed.csv' cho đúng với tên file của bạn !!!
    processed_df = pd.read_csv('train_processed.csv')
    print("✅ Tải dữ liệu đã xử lý thành công!")
except FileNotFoundError:
    print("❌ Lỗi: Không tìm thấy file 'train_processed.csv'.")
    print("Vui lòng đảm bảo bạn đã chạy các bước tiền xử lý và lưu kết quả vào file này.")
    exit()

# ================================================
# BƯỚC 2: CHIA DỮ LIỆU
# ================================================
# Tách đặc trưng (X) và nhãn (y)
X = processed_df.drop('Survived', axis=1)
y = processed_df['Survived']

# Thực hiện chia dữ liệu theo tỉ lệ 80% huấn luyện, 20% xác thực
# stratify=y đảm bảo tỉ lệ sống/chết trong 2 tập là như nhau
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print("\n--- KẾT QUẢ CHIA DỮ LIỆU ---")
print(f"Tổng số mẫu: {len(processed_df)}")
print(f"Kích thước tập huấn luyện (X_train): {X_train.shape}")
print(f"Kích thước tập xác thực (X_val): {X_val.shape}")
print(f"Tỉ lệ dữ liệu huấn luyện: {len(X_train)/len(processed_df):.0%}")
print(f"Tỉ lệ dữ liệu xác thực: {len(X_val)/len(processed_df):.0%}")
print("\n✅ File train_test_split.py đã thực thi xong.")
print("Các biến X_train, X_val, y_train, y_val đã sẵn sàng để huấn luyện mô hình.")
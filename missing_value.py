import pandas as pd
import numpy as np


# Tải dữ liệu
try:
    train_df = pd.read_csv('train.csv')
    test_df = pd.read_csv('test.csv')
    print("Tải dữ liệu thành công!")
except FileNotFoundError:
    print("Lỗi: Vui lòng đảm bảo bạn có file train.csv và test.csv trong thư mục.")
    # Tạo DataFrame giả để code có thể chạy
    train_df = pd.DataFrame({'Age': [22, 38, np.nan], 'Cabin': ['C85', np.nan, np.nan], 'Embarked': ['S', 'C', np.nan]})
    test_df = pd.DataFrame({'Age': [np.nan, 27], 'Fare': [7.8, np.nan], 'Cabin': [np.nan, 'B45']})


# Hàm để thống kê dữ liệu thiếu
def missing_data_analysis(df, df_name=""):
    """Hàm này phân tích và in ra số lượng & tỷ lệ thiếu của mỗi cột trong DataFrame."""
    missing_count = df.isnull().sum()
    missing_percentage = (missing_count / len(df)) * 100
    
    # Tạo một DataFrame mới để hiển thị kết quả
    missing_info = pd.DataFrame({
        'Số lượng thiếu': missing_count,
        'Tỷ lệ thiếu (%)': missing_percentage
    })
    
    # Chỉ hiển thị những cột có dữ liệu thiếu
    missing_info = missing_info[missing_info['Số lượng thiếu'] > 0].sort_values(by='Tỷ lệ thiếu (%)', ascending=False)
    
    if not missing_info.empty:
        print(f"\n--- Phân tích dữ liệu thiếu cho tập {df_name} ---")
        print(missing_info)
    else:
        print(f"\n--- Tập {df_name} không có dữ liệu thiếu. ---")

# Chạy phân tích cho cả hai tập dữ liệu
missing_data_analysis(train_df, "Train")
missing_data_analysis(test_df, "Test")
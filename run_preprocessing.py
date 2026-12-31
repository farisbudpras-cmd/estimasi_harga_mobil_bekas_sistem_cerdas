import pandas as pd
import numpy as np
import datetime
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
import warnings
warnings.filterwarnings('ignore')

print("Memulai Data Pre-processing...")

# Load dataset
df = pd.read_csv('autoscout24_dataset_20251108.csv', low_memory=False)
print("Shape awal:", df.shape)

# Pilih kolom yang akan digunakan
selected_cols = [
    'make', 'model', 'fuel_category', 'transmission', 
    'mileage_km_raw', 'power_hp', 'registration_date', 'price'
]
df = df[selected_cols]

# Drop baris dengan missing values
df = df.dropna()

# Ekstrak umur mobil dari registration_date
df['registration_year'] = df['registration_date'].str[:4].astype(int)
df['age'] = 2025 - df['registration_year']

# Drop kolom registration_date dan registration_year karena sudah diwakili oleh age
df = df.drop(columns=['registration_date', 'registration_year'])

# Hapus umur negatif (misal mobil yang akan rilis)
df = df[df['age'] >= 0]

# Outlier Removal (harga, power, dan mileage)
# Kita hanya mengambil mobil dengan harga rasional (20.000 hingga 90.000 EUR)
df = df[(df['price'] >= 20000) & (df['price'] <= 90000)]

# Tenaga HP antara 50 hingga 600
df = df[(df['power_hp'] >= 50) & (df['power_hp'] <= 600)]

# Jarak tempuh antara 0 hingga 400.000 km
df = df[(df['mileage_km_raw'] >= 0) & (df['mileage_km_raw'] <= 400000)]

print("Shape setelah cleaning:", df.shape)

# Fungsi untuk mengelompokkan kategori minoritas
def group_minority(df, column, threshold=100):
    counts = df[column].value_counts()
    to_keep = counts[counts >= threshold].index
    df[column] = df[column].apply(lambda x: x if x in to_keep else 'Other')
    return df

df = group_minority(df, 'make', 100)
df = group_minority(df, 'model', 50)
df = group_minority(df, 'fuel_category', 50)
df = group_minority(df, 'transmission', 50)

X = df.drop('price', axis=1)
y = df['price'].values

# Split Categorical vs Numerical
cat_cols = ['make', 'model', 'fuel_category', 'transmission']
num_cols = ['mileage_km_raw', 'power_hp', 'age']

# Simpan encoder dan scaler
encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
X_cat = encoder.fit_transform(X[cat_cols])

scaler = StandardScaler()
X_num = scaler.fit_transform(X[num_cols])

X_processed = np.hstack((X_cat, X_num))
print("Shape X_processed:", X_processed.shape)

# Save data and models for training
np.save('X_processed.npy', X_processed)
np.save('y.npy', y)
joblib.dump(encoder, 'encoder.pkl')
joblib.dump(scaler, 'scaler.pkl')
joblib.dump({'cat_cols': cat_cols, 'num_cols': num_cols}, 'columns_info.pkl')

print("Pre-processing selesai. Data dan object encoder/scaler berhasil disimpan.")
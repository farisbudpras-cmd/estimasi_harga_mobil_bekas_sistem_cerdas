import pandas as pd
import warnings
warnings.filterwarnings('ignore')

print("Memuat dataset mentah...")
df = pd.read_csv('autoscout24_dataset_20251108.csv', low_memory=False)

selected_cols = ['make', 'model', 'fuel_category', 'transmission', 'mileage_km_raw', 'power_hp', 'registration_date', 'price']
df = df[selected_cols]
df = df.dropna()

df['registration_year'] = df['registration_date'].str[:4].astype(int)
df['age'] = 2025 - df['registration_year']
df = df.drop(columns=['registration_date', 'registration_year'])

df = df[df['age'] >= 0]
df = df[(df['price'] >= 20000) & (df['price'] <= 90000)]
df = df[(df['power_hp'] >= 50) & (df['power_hp'] <= 600)]
df = df[(df['mileage_km_raw'] >= 0) & (df['mileage_km_raw'] <= 400000)]

def group_minority(df, column, threshold=100):
    counts = df[column].value_counts()
    to_keep = counts[counts >= threshold].index
    df[column] = df[column].apply(lambda x: x if x in to_keep else 'Other')
    return df

df = group_minority(df, 'make', 100)
df = group_minority(df, 'model', 50)
df = group_minority(df, 'fuel_category', 50)
df = group_minority(df, 'transmission', 50)

print(f"Total baris dataset bersih: {df.shape[0]}")
print("Menyimpan dataset yang sudah dipilah ke autoscout24_dataset_cleaned.csv...")
df.to_csv('autoscout24_dataset_cleaned.csv', index=False)
print("Selesai! File berhasil disimpan.")

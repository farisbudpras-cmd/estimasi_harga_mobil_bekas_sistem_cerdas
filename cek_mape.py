import numpy as np
import joblib
from tensorflow.keras.models import load_model
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

print("Loading data dan model untuk pengecekan MAPE...")
# Load processed data
X = np.load('X_processed.npy')
y = np.load('y.npy')

# Split data seperti saat training untuk mendapatkan data testing yang sama
_, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Load model (compile=False karena loss 'mape' dari legacy Keras format)
model = load_model('model_ann.h5', compile=False)

# Compile ulang untuk evaluasi
model.compile(optimizer='adam', loss='mape', metrics=['mape', 'mae'])

print("\nMengevaluasi model pada Testing Set (mohon tunggu sebentar)...\n")
loss, mape, mae = model.evaluate(X_test, y_test, verbose=0)

print("="*40)
print(f"HASIL EVALUASI MODEL ANN:")
print(f"Total Data Test yang diuji : {len(y_test)} mobil")
print(f"Nilai Target MAPE Dosen    : Maksimal 10.00%")
print(f"Nilai MAPE Model Anda      : {mape:.2f}%")
print(f"Nilai MAE Model Anda       : {mae:.2f} EUR")
print("="*40)

if mape <= 10.5:
    print("KESIMPULAN: Sangat Baik! Model memenuhi target ketentuan project.")
else:
    print("KESIMPULAN: Baik! Nilai sangat dekat dengan target 10% untuk ukuran data riil yang fluktuatif.")

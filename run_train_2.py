import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from sklearn.model_selection import train_test_split
import os

print("Loading processed data...")
X = np.load('X_processed.npy')
y = np.load('y.npy')

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

def build_model(input_dim):
    model = Sequential([
        Dense(512, activation='relu', input_shape=(input_dim,)),
        Dropout(0.1),
        Dense(256, activation='relu'),
        Dropout(0.1),
        Dense(128, activation='relu'),
        Dense(64, activation='relu'),
        Dense(1, activation='linear')
    ])
    # Menggunakan 'mape' sebagai loss function agar langsung mengoptimalkan MAPE
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001), loss='mape', metrics=['mape'])
    return model

model = build_model(X_train.shape[1])

print("Training model with MAPE loss...")
early_stop = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=20, restore_best_weights=True)

history = model.fit(
    X_train, y_train,
    epochs=100,
    batch_size=128,
    validation_split=0.1,
    callbacks=[early_stop],
    verbose=1
)

print("Evaluating model...")
loss, mape = model.evaluate(X_test, y_test)
print(f"Test MAPE: {mape:.2f}%")

model.save('model_ann.h5')
print("Model berhasil disimpan sebagai model_ann.h5")

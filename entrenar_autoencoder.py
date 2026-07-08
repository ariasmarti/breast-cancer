# -*- coding: utf-8 -*-
"""
ENTRENAMIENTO DEL AUTOENCODER - BreastMNIST
Ejecutar UNA VEZ para entrenar y guardar el modelo.

Uso:
    python entrenar_autoencoder.py

Requiere: breastmnist_64.npz en la misma carpeta
(descargalo de https://medmnist.com/ si no lo tenés)
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model
import matplotlib.pyplot as plt
import json

# ============================================================
# 1. CARGA Y NORMALIZACIÓN DE DATOS
# ============================================================
print("Cargando breastmnist_64.npz...")
data = np.load('breastmnist_64.npz')

train_inputs = data['train_images']
train_labels = data['train_labels']
val_inputs   = data['val_images']
val_labels   = data['val_labels']
test_inputs  = data['test_images']
test_labels  = data['test_labels']

print("Train shape:", train_inputs.shape)
print("Val   shape:", val_inputs.shape)
print("Test  shape:", test_inputs.shape)

# Normalizar a [0,1] y agregar canal
train_inputs = train_inputs.astype("float32") / 255.0
val_inputs   = val_inputs.astype("float32") / 255.0
test_inputs  = test_inputs.astype("float32") / 255.0

train_inputs = np.expand_dims(train_inputs, axis=-1)
val_inputs   = np.expand_dims(val_inputs,   axis=-1)
test_inputs  = np.expand_dims(test_inputs,  axis=-1)

# ============================================================
# 2. DEFINICIÓN DEL MODELO
# ============================================================

class Autoencoder(Model):
    def __init__(self, latent_dim=32):
        super(Autoencoder, self).__init__()

        self.encoder = tf.keras.Sequential([
            layers.Input(shape=(64, 64, 1)),
            layers.Conv2D(32, 3, padding='same', activation='relu'),
            layers.BatchNormalization(),
            layers.MaxPooling2D(2),

            layers.Conv2D(64, 3, padding='same', activation='relu'),
            layers.BatchNormalization(),
            layers.MaxPooling2D(2),

            layers.Conv2D(128, 3, padding='same', activation='relu'),
            layers.BatchNormalization(),
            layers.MaxPooling2D(2),  # 8×8×128

            layers.Flatten(),
            layers.Dense(latent_dim, activation='relu')
        ])

        self.decoder = tf.keras.Sequential([
            layers.Dense(8 * 8 * 128, activation='relu'),
            layers.Reshape((8, 8, 128)),

            layers.Conv2DTranspose(128, 3, strides=2, padding='same', activation='relu'),
            layers.BatchNormalization(),

            layers.Conv2DTranspose(64, 3, strides=2, padding='same', activation='relu'),
            layers.BatchNormalization(),

            layers.Conv2DTranspose(32, 3, strides=2, padding='same', activation='relu'),
            layers.BatchNormalization(),

            layers.Conv2D(1, 3, padding='same', activation='sigmoid')
        ])

    def call(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded

    def get_config(self):
        return {"latent_dim": self.encoder.layers[-1].units}


# ============================================================
# 3. ENTRENAMIENTO (MEJORA: EarlyStopping + ReduceLROnPlateau)
# ============================================================

LATENT_DIM = 32
MAX_EPOCHS = 100  # con early stopping, probablemente termine antes

autoencoder = Autoencoder(LATENT_DIM)

autoencoder.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0005),
    loss="mse"
)

# MEJORA: detiene el entrenamiento si no mejora, ahorra tiempo en CPU
early_stop = tf.keras.callbacks.EarlyStopping(
    monitor='val_loss',
    patience=10,
    restore_best_weights=True,
    verbose=1
)

# MEJORA: reduce el learning rate si se estanca, ayuda a converger mejor
reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=5,
    min_lr=1e-6,
    verbose=1
)

print(f"\nEntrenando en CPU. Esto puede tardar varios minutos (hasta {MAX_EPOCHS} épocas, con early stopping)...")

history = autoencoder.fit(
    train_inputs, train_inputs,
    epochs=MAX_EPOCHS,
    batch_size=32,
    validation_data=(val_inputs, val_inputs),
    callbacks=[early_stop, reduce_lr],
    verbose=1
)

# ============================================================
# 4. CURVA DE PÉRDIDA
# ============================================================
plt.figure(figsize=(8, 5))
plt.plot(history.history['loss'], label="train")
plt.plot(history.history['val_loss'], label="val")
plt.xlabel("Épocas")
plt.ylabel("MSE")
plt.title(f"Curva de pérdida - Autoencoder (latent_dim = {LATENT_DIM})")
plt.legend()
plt.savefig("curva_perdida.png", dpi=120, bbox_inches='tight')
plt.close()
print("Guardado: curva_perdida.png")

# ============================================================
# 5. EVALUACIÓN EN TEST
# ============================================================
decoded_imgs = autoencoder.predict(test_inputs)

x_test_flat  = test_inputs.reshape(len(test_inputs), -1)
decoded_flat = decoded_imgs.reshape(len(decoded_imgs), -1)

mse_por_imagen = np.mean((x_test_flat - decoded_flat) ** 2, axis=1)
mse_test = np.mean(mse_por_imagen)

print(f"\nMSE en test: {mse_test:.6f}")

# ============================================================
# 6. GUARDAR MODELO Y ARTEFACTOS PARA LA APP
# ============================================================
print("\nGuardando modelo y artefactos...")

autoencoder.save_weights("autoencoder.weights.h5")

# Guardamos también encodings y metadata para la app
encoded_test = autoencoder.encoder.predict(test_inputs)

np.savez(
    "artefactos_app.npz",
    test_inputs=test_inputs,
    test_labels=test_labels,
    decoded_imgs=decoded_imgs,
    encoded_test=encoded_test,
    mse_por_imagen=mse_por_imagen
)

config = {"latent_dim": LATENT_DIM, "mse_test": float(mse_test)}
with open("config_modelo.json", "w") as f:
    json.dump(config, f)

print("\n✅ Listo. Artefactos generados:")
print("  - autoencoder.weights.h5  (pesos del modelo)")
print("  - artefactos_app.npz      (datos de test + reconstrucciones + latentes)")
print("  - config_modelo.json      (configuración)")
print("  - curva_perdida.png       (gráfico de entrenamiento)")
print("\nAhora podés ejecutar: streamlit run app.py")
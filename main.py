import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from matplotlib.offsetbox import OffsetImage, AnnotationBbox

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

train_inputs = train_inputs.astype("float32") / 255.0
val_inputs   = val_inputs.astype("float32") / 255.0
test_inputs  = test_inputs.astype("float32") / 255.0

train_inputs = np.expand_dims(train_inputs, axis=-1)
val_inputs   = np.expand_dims(val_inputs,   axis=-1)
test_inputs  = np.expand_dims(test_inputs,  axis=-1)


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
            layers.MaxPooling2D(2),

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


autoencoder = Autoencoder(latent_dim=32)
autoencoder.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.0005), loss="mse")

history = autoencoder.fit(
    train_inputs, train_inputs,
    epochs=100,
    batch_size=32,
    validation_data=(val_inputs, val_inputs),
    verbose=1
)

plt.plot(history.history['loss'], label="train")
plt.plot(history.history['val_loss'], label="val")
plt.xlabel("Épocas")
plt.ylabel("MSE")
plt.title("Curva de pérdida - Autoencoder (latent_dim = 32)")
plt.legend()
plt.show()

decoded_imgs = autoencoder.predict(test_inputs)

n = 8
plt.figure(figsize=(20, 4))
for i in range(n):
    ax = plt.subplot(2, n, i + 1)
    plt.imshow(test_inputs[i].reshape(64, 64), cmap='gray')
    ax.axis("off")
    ax.set_title("Original")

    ax = plt.subplot(2, n, i + 1 + n)
    plt.imshow(decoded_imgs[i].reshape(64, 64), cmap='gray')
    ax.axis("off")
    ax.set_title("Reconstruida")
plt.show()

x_test_flat  = test_inputs.reshape(len(test_inputs), -1)
decoded_flat = decoded_imgs.reshape(len(decoded_imgs), -1)

mse_por_imagen = np.mean((x_test_flat - decoded_flat) ** 2, axis=1)
print("MSE en test:", np.mean(mse_por_imagen))

encoder = autoencoder.encoder
encoded_imgs = encoder.predict(test_inputs)
print("Shape del espacio latente:", encoded_imgs.shape)


def plot_latent_dots(inputs, labels, n_points=500):
    idx = np.random.choice(len(inputs), n_points)
    coords = PCA(n_components=2).fit_transform(inputs[idx].reshape(n_points, -1))
    plt.figure(figsize=(8, 6))
    plt.scatter(coords[:, 0], coords[:, 1], c=labels[idx], cmap='viridis')
    plt.colorbar()
    plt.title("PCA del espacio de imágenes")
    plt.show()


def plot_latent_images(inputs, n_points=200):
    idx = np.random.choice(len(inputs), n_points)
    imgs = inputs[idx]
    coords = PCA(n_components=2).fit_transform(imgs.reshape(n_points, -1))
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.set_title("PCA con imágenes")
    for image, (x, y) in zip(imgs, coords):
        im = OffsetImage(image.squeeze(), zoom=0.5, cmap='gray')
        ab = AnnotationBbox(im, (x, y), frameon=False)
        ax.add_artist(ab)
    ax.update_datalim(coords)
    ax.autoscale()
    plt.show()


def plot_latent_dots_autoencoder(n_points=500):
    idx = np.random.choice(len(test_inputs), n_points)
    latents = encoder.predict(test_inputs[idx])
    coords = PCA(n_components=2).fit_transform(latents)
    plt.figure(figsize=(8, 6))
    plt.scatter(coords[:, 0], coords[:, 1], c=test_labels[idx], cmap='viridis')
    plt.title("Latentes del autoencoder (PCA 2D)")
    plt.colorbar()
    plt.show()


plot_latent_dots(test_inputs, test_labels)
plot_latent_images(test_inputs)
plot_latent_dots_autoencoder()

tsne = TSNE(n_components=2, perplexity=30, learning_rate='auto', init='random', random_state=42)
latent_tsne = tsne.fit_transform(encoded_imgs)

plt.figure(figsize=(8, 6))
plt.scatter(latent_tsne[:, 0], latent_tsne[:, 1], c=test_labels, cmap='viridis', s=5, alpha=0.6)
plt.colorbar()
plt.title("t-SNE del espacio latente (coloreado por clase)")
plt.xlabel("Dim 1")
plt.ylabel("Dim 2")
plt.show()
# app.py
# Ejecutar con: streamlit run app.py

import streamlit as st
import numpy as np
import json
import io
from PIL import Image

import tensorflow as tf
from tensorflow.keras import layers, Model

# ── Configuración de página ───────────────────────────────────────────────────
st.set_page_config(
    page_title="BreastScan AE · Autoencoder médico",
    page_icon="🔬",
    layout="wide",
)

# ── Estilos ───────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&family=Fraunces:ital,wght@0,300;1,300&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    .block-container { padding: 2rem 3rem; max-width: 1200px; }
    h1, h2, h3 { font-family: 'Fraunces', serif; font-weight: 300; }

    .hero-title { font-family:'Fraunces',serif; font-size:2.6rem; font-weight:300;
                  color:#0f172a; letter-spacing:-.02em; }
    .hero-sub { font-size:.95rem; color:#64748b; margin-bottom:1.5rem; }

    .metric-card { background:#f8fafc; border-radius:10px; padding:1rem 1.5rem;
                   border-left:4px solid #0f172a; }

    div.stButton > button {
        background:#0f172a; color:white; border:none;
        padding:.6rem 1.5rem; border-radius:8px; font-weight:600; cursor:pointer;
    }
    div.stButton > button:hover { background:#1e293b; }

    .footer { font-size:.75rem; color:#94a3b8; text-align:center; margin-top:3rem; }
</style>
""", unsafe_allow_html=True)

# ── Definición del modelo (debe coincidir con el de entrenamiento) ───────────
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
        return self.decoder(self.encoder(x))


# ── Carga de artefactos (cacheada) ────────────────────────────────────────────
@st.cache_resource
def cargar_modelo_y_datos():
    with open("config_modelo.json") as f:
        config = json.load(f)

    modelo = Autoencoder(latent_dim=config["latent_dim"])
    modelo.build(input_shape=(None, 64, 64, 1))
    modelo.load_weights("autoencoder.weights.h5")

    artefactos = np.load("artefactos_app.npz")

    return modelo, config, artefactos


try:
    modelo, config, artefactos = cargar_modelo_y_datos()
    test_inputs    = artefactos["test_inputs"]
    test_labels    = artefactos["test_labels"]
    decoded_imgs   = artefactos["decoded_imgs"]
    encoded_test   = artefactos["encoded_test"]
    mse_por_imagen = artefactos["mse_por_imagen"]
    artefactos_ok = True
except FileNotFoundError:
    artefactos_ok = False

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<span class="hero-title">🔬 BreastScan AE</span>
<p class="hero-sub">Autoencoder convolucional para reconstrucción de imágenes médicas (BreastMNIST)</p>
""", unsafe_allow_html=True)

if not artefactos_ok:
    st.error(
        "⚠️ No se encontraron los artefactos del modelo (`autoencoder.weights.h5`, `artefactos_app.npz`, `config_modelo.json`). "
        "Ejecutá primero:\n\n```\npython entrenar_autoencoder.py\n```"
    )
    st.stop()

col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Dimensión latente", config["latent_dim"])
with col2:
    st.metric("MSE en test", f"{config['mse_test']:.5f}")
with col3:
    st.metric("Imágenes de test", len(test_inputs))

tab1, tab2, tab3 = st.tabs(["🖼️ Reconstrucción", "🌐 Espacio latente", "📊 Análisis de errores"])

# ════════════════════════════════════════════════════════════════════════════
# TAB 1: RECONSTRUCCIÓN
# ════════════════════════════════════════════════════════════════════════════
with tab1:
    st.markdown("### Probá el autoencoder")

    modo = st.radio(
        "Fuente de la imagen",
        ["Elegir del set de test", "Subir mi propia imagen"],
        horizontal=True
    )

    imagen_input = None

    if modo == "Elegir del set de test":
        idx = st.slider("Índice de la imagen de test", 0, len(test_inputs) - 1, 0)
        imagen_input = test_inputs[idx]
        reconstruida = decoded_imgs[idx]
        mse_individual = mse_por_imagen[idx]
        etiqueta = "Maligno" if test_labels[idx][0] == 1 else "Benigno"
        st.caption(f"Etiqueta real: **{etiqueta}**")

    else:
        archivo = st.file_uploader("Subí una imagen en escala de grises (se redimensiona a 64×64)",
                                     type=["png", "jpg", "jpeg"])
        if archivo:
            img = Image.open(archivo).convert("L").resize((64, 64))
            imagen_input = np.array(img).astype("float32") / 255.0
            imagen_input = np.expand_dims(imagen_input, axis=-1)

            pred = modelo.predict(np.expand_dims(imagen_input, axis=0))
            reconstruida = pred[0]
            mse_individual = np.mean((imagen_input.flatten() - reconstruida.flatten()) ** 2)

    if imagen_input is not None:
        c1, c2, c3 = st.columns([1, 1, 1])
        with c1:
            st.markdown("**Original**")
            st.image(imagen_input.squeeze(), clamp=True, width=250)
        with c2:
            st.markdown("**Reconstruida**")
            st.image(reconstruida.squeeze(), clamp=True, width=250)
        with c3:
            st.markdown("**Diferencia (error)**")
            diff = np.abs(imagen_input.squeeze() - reconstruida.squeeze())
            st.image(diff, clamp=True, width=250)
            st.metric("MSE de esta imagen", f"{mse_individual:.5f}")

# ════════════════════════════════════════════════════════════════════════════
# TAB 2: ESPACIO LATENTE
# ════════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown("### Visualización del espacio latente")
    st.caption(f"Cada imagen se comprime a un vector de {config['latent_dim']} dimensiones. Acá lo reducimos a 2D/3D para visualizarlo.")

    metodo = st.selectbox("Método de reducción", ["PCA (rápido)", "t-SNE (más preciso, más lento)"])
    n_puntos = st.slider("Cantidad de puntos a graficar", 50, min(500, len(test_inputs)), 200)

    if st.button("Generar visualización del espacio latente"):
        with st.spinner("Reduciendo dimensionalidad..."):
            idx_sample = np.random.choice(len(encoded_test), n_puntos, replace=False)
            latents_sample = encoded_test[idx_sample]
            labels_sample = test_labels[idx_sample].flatten()

            if metodo.startswith("PCA"):
                from sklearn.decomposition import PCA
                coords = PCA(n_components=2).fit_transform(latents_sample)
            else:
                from sklearn.manifold import TSNE
                coords = TSNE(n_components=2, perplexity=30, learning_rate='auto',
                              init='random', random_state=42).fit_transform(latents_sample)

        import plotly.express as px
        import pandas as pd

        df_plot = pd.DataFrame({
            "x": coords[:, 0],
            "y": coords[:, 1],
            "etiqueta": ["Maligno" if l == 1 else "Benigno" for l in labels_sample]
        })

        fig = px.scatter(
            df_plot, x="x", y="y", color="etiqueta",
            color_discrete_map={"Benigno": "#16a34a", "Maligno": "#e11d48"},
            title=f"Espacio latente reducido con {metodo.split(' ')[0]}"
        )
        fig.update_layout(height=550)
        st.plotly_chart(fig, use_container_width=True)

        st.caption(
            "Si las clases (benigno/maligno) forman grupos separados, significa que el espacio "
            "latente capturó información relevante para distinguirlas — aunque el autoencoder "
            "no fue entrenado para clasificar, solo para reconstruir."
        )

# ════════════════════════════════════════════════════════════════════════════
# TAB 3: ANÁLISIS DE ERRORES
# ════════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown("### ¿Dónde falla más el autoencoder?")

    import pandas as pd
    import plotly.express as px

    df_errores = pd.DataFrame({
        "mse": mse_por_imagen,
        "etiqueta": ["Maligno" if l[0] == 1 else "Benigno" for l in test_labels]
    })

    c1, c2 = st.columns(2)
    with c1:
        fig_hist = px.histogram(
            df_errores, x="mse", color="etiqueta", nbins=40,
            color_discrete_map={"Benigno": "#16a34a", "Maligno": "#e11d48"},
            title="Distribución del error de reconstrucción"
        )
        st.plotly_chart(fig_hist, use_container_width=True)

    with c2:
        st.markdown("**Estadísticas por clase**")
        resumen = df_errores.groupby("etiqueta")["mse"].agg(["mean", "std", "min", "max"]).round(5)
        st.dataframe(resumen, use_container_width=True)

    st.markdown("---")
    st.markdown("**Peores reconstrucciones (mayor error)**")
    peores_idx = np.argsort(mse_por_imagen)[-6:][::-1]

    cols = st.columns(6)
    for col, idx in zip(cols, peores_idx):
        with col:
            st.image(test_inputs[idx].squeeze(), clamp=True, caption=f"MSE: {mse_por_imagen[idx]:.4f}")

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="footer">
    Trabajo de Laboratorio 3 · Deep Learning · Autoencoder Convolucional · BreastMNIST · 2025
</div>
""", unsafe_allow_html=True)
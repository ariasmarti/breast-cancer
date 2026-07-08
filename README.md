# BreastScan AE — Autoencoder convolucional para imágenes médicas

Implementación de un autoencoder convolucional para reconstrucción de imágenes de ultrasonido mamario (dataset BreastMNIST, 64×64 px). Incluye análisis del espacio latente con PCA y t-SNE, y una interfaz interactiva para explorar las reconstrucciones.

Desarrollado como Trabajo de Laboratorio para la materia *Inteligencia Artificial*, FCEFyN - UNC, 2025.

## Qué hace

**Autoencoder convolucional**
- Arquitectura encoder-decoder con capas Conv2D, BatchNormalization y MaxPooling
- Espacio latente de 32 dimensiones
- Entrenamiento con EarlyStopping y ReduceLROnPlateau para mayor estabilidad en CPU
- Evaluación con MSE por imagen y por clase (benigno/maligno)

**Análisis del espacio latente**
- Reducción dimensional con PCA y t-SNE
- Visualización de cómo el modelo organiza las imágenes sin supervisión
- Exploración de separabilidad de clases en el espacio comprimido

**Interfaz Streamlit**
- Reconstrucción en tiempo real de imágenes del set de test
- Posibilidad de subir imágenes propias y ver cómo las reconstruye el modelo
- Visualización de la diferencia (error) entre original y reconstruida
- Análisis de distribución de errores por clase

## Estructura

```
├── main.py                   # exploración original: entrenamiento + visualizaciones
├── entrenar_autoencoder.py   # versión modular: entrena y guarda el modelo
├── app.py                    # interfaz Streamlit
├── config_modelo.json        # configuración del modelo entrenado
├── curva_perdida.png         # curva de entrenamiento
└── requirements.txt
```

## Cómo correrlo

**1. Instalá las dependencias**
```bash
pip install -r requirements.txt
```

**2. Descargá el dataset**

El archivo `breastmnist_64.npz` no está incluido por su tamaño. Podés descargarlo desde [MedMNIST](https://medmnist.com/) o con:
```bash
pip install medmnist
python -c "import medmnist; medmnist.INFO['breastmnist']"
```

Colocá el archivo `breastmnist_64.npz` en la carpeta raíz del proyecto.

**3. Entrenás el modelo**
```bash
python entrenar_autoencoder.py
```
Esto genera `autoencoder.weights.h5` y `artefactos_app.npz`. En CPU tarda entre 10 y 30 minutos dependiendo de cuándo corte el EarlyStopping.

**4. Levantás la app**
```bash
streamlit run app.py
```

## Tecnologías

Python · TensorFlow / Keras · scikit-learn · Matplotlib · Streamlit · Plotly · Pillow
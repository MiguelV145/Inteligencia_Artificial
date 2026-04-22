# ==============================
# IMPORTACIÓN DE LIBRERÍAS
# ==============================

import pandas as pd              # Manejo de datos en tablas (DataFrame)
import numpy as np              # Operaciones matemáticas y matrices
import matplotlib.pyplot as plt # Gráficas básicas
import matplotlib as mpl        # Configuración avanzada de gráficos (no lo usas mucho aquí)
import seaborn as sns           # Visualización más avanzada y estética
import copy                     # Permite copiar objetos (para no modificar el original)
from pathlib import Path        # Manejo de rutas de archivos (más seguro que strings)

# Controla si las gráficas se muestran o solo se guardan
MOSTRAR_GRAFICAS = True


# ==============================
# FUNCIÓN PARA GUARDAR GRÁFICAS
# ==============================

def finalizar_grafica(nombre_archivo):
    plt.tight_layout()                  # Ajusta márgenes automáticamente
    plt.savefig(nombre_archivo, dpi=150) # Guarda la imagen con buena calidad
    if MOSTRAR_GRAFICAS:
        plt.show()                      # Muestra la gráfica en pantalla
    else:
        plt.close()                     # Cierra la figura para liberar memoria


# ==============================
# CARGA DEL DATASET
# ==============================

# URL directa del dataset (misma data que Kaggle)
url = "https://raw.githubusercontent.com/ageron/handson-ml/master/datasets/housing/housing.csv"

# Cargar dataset desde internet
dfOriginal = pd.read_csv(url)

# Copia del dataframe original
dataframe = copy.deepcopy(dfOriginal)


# ==============================
# RENOMBRAR COLUMNAS
# ==============================

# Cambia nombres de columnas a español (mejora comprensión)
dataframe.rename(columns={
    'longitude': 'longitud',
    'latitude': 'latitud',
    'housing_median_age': 'antigüedad_media_de_las_viviendas',
    'total_rooms': 'número_total_de_habitaciones',
    'total_bedrooms': 'número_total_de_dormitorios',
    'population': 'población',
    'households': 'hogares',
    'median_income': 'renta_media',
    'median_house_value': 'valor_medio_de_las_viviendas',
    'ocean_proximity': 'proximidad_al_mar'
}, inplace=True)


# ==============================
# EXPLORACIÓN BÁSICA
# ==============================

# Cantidad de filas y columnas
print('cantidad de observaciones (filas): ', dataframe.shape[0])
print('cantidad de variables (columnas): ', dataframe.shape[1])

# Muestra últimas filas
print(dataframe.tail())

# Información del dataset (tipos, nulos, memoria)
dataframe.info()

# Estadísticas: media, desviación, mínimos, máximos
print(dataframe.describe())


# ==============================
# VISUALIZACIÓN
# ==============================

sns.set(style="whitegrid")              # Estilo visual
plt.rcParams["figure.figsize"] = (10,6) # Tamaño estándar

# ---------- HISTOGRAMA ----------
# Muestra cómo se distribuyen los precios
sns.histplot(dataframe["valor_medio_de_las_viviendas"], bins=50)
plt.title("Distribución de precios de casas")
plt.xlabel("Precio")
plt.ylabel("Frecuencia")
finalizar_grafica("histograma_precios.png")


# ---------- MAPA GEOGRÁFICO ----------
# Visualiza ubicación, tamaño (población) y color (precio)
dataframe.plot(
    kind="scatter",
    x="longitud",
    y="latitud",
    alpha=0.4,                            # Transparencia
    s=dataframe["población"]/100,         # Tamaño proporcional a población
    label="población",
    c="valor_medio_de_las_viviendas",     # Color según precio
    cmap=plt.get_cmap("jet"),             # Escala de color
    colorbar=True                         # Muestra barra de color
)
plt.title("Mapa de precios de viviendas")
finalizar_grafica("mapa_precios.png")


# ---------- MATRIZ DE CORRELACIÓN ----------
# Mide relación entre variables numéricas
cr = dataframe.corr(numeric_only=True)

# Oculta mitad de la matriz (porque es simétrica)
mask = np.zeros_like(cr)
mask[np.triu_indices_from(mask)] = True

plt.figure(figsize=(12, 10))

sns.heatmap(
    cr,
    mask=mask,
    annot=True,      # Muestra valores
    fmt=".2f",       # Formato decimal
    cmap="YlGnBu",   # Colores
    square=True,
    linewidths=0.5,
    cbar_kws={"shrink": .8}
)

plt.title("Matriz de correlación")
finalizar_grafica("attribute_correlations.png")


# ---------- RELACIÓN ENTRE VARIABLES ----------
# Relación entre ingreso y precio
sns.regplot(
    data=dataframe.sample(3000, random_state=42),  # Muestra para mejor visualización
    x="renta_media",
    y="valor_medio_de_las_viviendas",
    scatter_kws={'alpha':0.2},
    line_kws={'color': 'red'}
)

plt.title("Relación entre ingresos y precio")
finalizar_grafica("renta_vs_valor_profesional.png")


# ---------- VARIABLES CATEGÓRICAS ----------
# Compara precios según cercanía al mar
sns.boxplot(
    x="proximidad_al_mar",
    y="valor_medio_de_las_viviendas",
    data=dataframe
)
plt.title("Valor por proximidad al mar")
finalizar_grafica("boxplot_proximidad_mar.png")


# ==============================
# MANEJO DE DATOS FALTANTES
# ==============================

# Cuenta valores nulos
print(dataframe.isnull().sum())

# Calcula mediana (robusta frente a outliers)
mediana = dataframe["número_total_de_dormitorios"].median()

# Reemplaza valores faltantes
dataframe["número_total_de_dormitorios"].fillna(mediana, inplace=True)

# Verifica que ya no hay nulos
print(dataframe.isnull().sum())


# ---------- VARIABLES CATEGÓRICAS ----------
# Convierte texto a variables numéricas (One-Hot Encoding)
dataframe1 = pd.get_dummies(dataframe, columns=["proximidad_al_mar"], dtype=int)


# ---------- GRÁFICA DE CATEGORÍAS ----------
# Cuenta cuántos registros hay por categoría
columnas_proximidad = [col for col in dataframe1.columns if col.startswith("proximidad_al_mar_")]

conteo_proximidad = dataframe1[columnas_proximidad].sum().sort_values(ascending=False)

# Gráfico de barras
conteo_proximidad.plot(kind="bar")
plt.title("Cantidad por proximidad al mar")
finalizar_grafica("barras_proximidad_mar.png")


# ==============================
# SEGMENTACIÓN Y FILTROS
# ==============================

# Filtrar casas del interior
inland = dataframe[dataframe["proximidad_al_mar"] == "INLAND"]

# Filtro múltiple
filtro = dataframe[
    (dataframe["renta_media"] > 5) &
    (dataframe["antigüedad_media_de_las_viviendas"] < 30)
]

# Crear categorías de ingreso
dataframe["income_cat"] = pd.cut(
    dataframe["renta_media"],
    bins=[0, 2, 4, 6, 8, np.inf],
    labels=[1, 2, 3, 4, 5]
)


# ==============================
# OUTLIERS
# ==============================

# Detectar outliers con boxplot
sns.boxplot(x=dataframe["valor_medio_de_las_viviendas"])
plt.title("Outliers en valor de viviendas")
finalizar_grafica("autliers_valor.png")

# Método IQR
Q1 = dataframe["valor_medio_de_las_viviendas"].quantile(0.25)
Q3 = dataframe["valor_medio_de_las_viviendas"].quantile(0.75)
IQR = Q3 - Q1

# Límites
limite_inferior = Q1 - 1.5 * IQR
limite_superior = Q3 + 1.5 * IQR

# Eliminar valores extremos
dataframe = dataframe[
    (dataframe["valor_medio_de_las_viviendas"] >= limite_inferior) &
    (dataframe["valor_medio_de_las_viviendas"] <= limite_superior)
]


# Detectar outliers en otras variables
columnas = ["renta_media", "número_total_de_habitaciones", "población"]

for col in columnas:
    sns.boxplot(x=dataframe[col])
    plt.title(f"Outliers en {col}")
    finalizar_grafica(f"outliers_{col}.png")
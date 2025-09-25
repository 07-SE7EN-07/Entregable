import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder, StandardScaler

# Datos sintéticos con columna categórica y valores nulos
datos = {
    "edad": [22, 45, 33, 27, 60, 39, 50, 29, 41, None],
    "actividad_fisica": [60, 20, 35, 50, 15, 40, 25, 55, 30, 45],
    "ingesta_calorica": [2200, 3000, 2800, 2500, 3200, 2700, 3100, 2400, None, 2600],
    "genero": ['M', 'F', 'F', 'M', 'M', 'F', 'M', 'F', 'F', 'M'],
    "sobrepeso": [0, 1, 1, 0, 1, 1, 1, 0, 1, 0]
}

# Carga y exploración
df = pd.DataFrame(datos)
print("Primeras filas del dataset:")
print(df.head())
print("\nInformación general:")
print(df.info())
print("\nValores nulos por columna:")
print(df.isnull().sum())

# Preprocesamiento
# Manejo de valores nulos: rellenar con la media en columnas numéricas
for col in ['edad', 'ingesta_calorica']:
    df[col].fillna(df[col].mean(), inplace=True)

# Codificación de variable categórica
encoder = LabelEncoder()
df['genero_encoded'] = encoder.fit_transform(df['genero'])

# Variables predictoras y objetivo
X = df[["edad", "actividad_fisica", "ingesta_calorica", "genero_encoded"]]
y = df["sobrepeso"]

# Normalización
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# División en entrenamiento y prueba
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Entrenamiento de modelo
model = DecisionTreeClassifier()
model.fit(X_train, y_train)

# Predicción
y_pred = model.predict(X_test)

print('\n---REALES---')
print(y_test.values)
print('---PREDICCIONES---')
print(y_pred)

print('---Métricas del modelo---')
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

print('---PREDICCIÓN INDIVIDUAL---')
muestra = X_test[0].reshape(1, -1)
print('Muestra seleccionada:')
print(muestra)
print('Etiqueta real de la muestra:', y_test.values[0])
muestra_predict = model.predict(muestra)
print('Predicción de la muestra:', muestra_predict)

# Álgebra lineal: operaciones con vectores y matrices
print('\n---Álgebra lineal---')
vector_a = np.array([1, 2, 3])
vector_b = np.array([4, 5, 6])
print('Suma de vectores:', vector_a + vector_b)
print('Producto punto:', np.dot(vector_a, vector_b))

matriz_a = np.array([[1, 2], [3, 4]])
matriz_b = np.array([[5, 6], [7, 8]])
print('Multiplicación de matrices:\n', np.dot(matriz_a, matriz_b))

# Análisis estadístico 
print('\n---Análisis estadístico---')
print('Media edad:', df['edad'].mean())
print('Mediana edad:', df['edad'].median())
print('Moda género:', df['genero'].mode()[0])

# Cálculo de varianza y desviación estándar
def calcular_varianza(lista):
    return np.var(lista)

def calcular_desviacion_estandar(lista):
    return np.std(lista)

print('Varianza edad:', calcular_varianza(df['edad']))
print('Desviación estándar edad:', calcular_desviacion_estandar(df['edad']))


# Gráficos para interpretación 
plt.figure(figsize=(8,4))
plt.hist(df['edad'], bins=5, color='skyblue', edgecolor='black')
plt.title('Distribución de edades')
plt.xlabel('Edad')
plt.ylabel('Frecuencia')
plt.show()
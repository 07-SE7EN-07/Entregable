import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns

datos = pd.DataFrame({
    'calificacion': [7.5, 8.2, 5.9, 9.1, 6.7],
    'materia': ['Matemáticas', 'Historia', 'Química', 'Matemáticas', 'Historia']
})

# Normalización y codificación
x_cat = datos[['materia']]
x_num = datos[['calificacion']]

encoder = OneHotEncoder(sparse_output=False)
x_encoded = encoder.fit_transform(x_cat)

scaler = StandardScaler()
x_scaled = scaler.fit_transform(x_num)

datos_normalizados = np.hstack([x_encoded, x_scaled])
print("Datos normalizados y codificados:\n", datos_normalizados)

# Creación y manipulación de vectores y matrices
vector = np.array([2, 4, 6])
matriz = np.array([[1, 3], [5, 7], [9, 11]])
print("\nProducto punto vector-matriz:", np.dot(vector, matriz))

# Norma de un vector
norma = np.linalg.norm(vector)
print("Norma del vector:", norma)

# Resolución de un sistema de ecuaciones lineales
# Ejemplo: 3x + 2y = 12, x - y = 1
A = np.array([[3, 2], [1, -1]])
b = np.array([12, 1])
solucion = np.linalg.solve(A, b)
print("Solución del sistema de ecuaciones:", solucion)

# Media y mediana
media = np.mean(datos['calificacion'])
mediana = np.median(datos['calificacion'])
print("Media de 'calificacion':", media)
print("Mediana de 'calificacion':", mediana)

# Identificación de valores atípicos usando desviación estándar
std = np.std(datos['calificacion'])
outliers = datos[np.abs(datos['calificacion'] - media) > 2 * std]
print("Valores atípicos en 'calificacion':\n", outliers)

# Histogramas y gráficos de dispersión
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.hist(datos['calificacion'], bins=5, color='skyblue', edgecolor='black')
plt.title('Histograma de calificaciones')
plt.xlabel('Calificación')
plt.ylabel('Frecuencia')

plt.subplot(1, 2, 2)
sns.scatterplot(x='calificacion', y='materia', data=datos)
plt.title('Gráfico de dispersión calificación vs materia')
plt.xlabel('Calificación')
plt.ylabel('Materia')

plt.tight_layout()
plt.show()
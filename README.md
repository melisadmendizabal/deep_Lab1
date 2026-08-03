# Laboratorio 1 - Entrenamiento de Redes Neuronales

Deep Learning y Sistemas Inteligentes
Melisa Mendizabal 23778

## Descripción

Este proyecto trabaja con el dataset de California Housing (censo de 1990) para explorar el
proceso completo de preparación de datos y entrenamiento de un MLP (red neuronal totalmente
conectada) de regresión, usando PyTorch, con el objetivo de predecir el valor medio de las
viviendas (`median_house_value`) a partir de características del bloque censal.

El trabajo incluye:

- Exploración y limpieza de datos (nulos, duplicados, outliers).
- Transformación logarítmica de variables asimétricas.
- One-hot encoding de la variable categórica `ocean_proximity`.
- Normalización de variables numéricas.
- Investigación de las capas y optimizadores de PyTorch usados para construir el MLP.
- Entrenamiento de más de 10 configuraciones distintas de hiperparámetros, comparando su
  desempeño en un set de validación.
- Evaluación final del mejor modelo sobre un set de test separado.

## Contenido del repositorio

- `redes.ipynb`: notebook principal con todo el análisis, la investigación de capas y
  optimizadores, el entrenamiento del MLP y las respuestas a las preguntas de discusión.
- `housing.csv`: dataset original de California Housing.
- `resumen_iteraciones.csv`: tabla con las configuraciones de hiperparámetros probadas y sus
  métricas de validación (MSE, MAE, RMSE).
- `curvas_perdida.png`: gráfica comparando las curvas de pérdida de entrenamiento y validación
  de algunas de las iteraciones, usada para identificar overfitting/underfitting.

## Dataset

El dataset contiene 20,640 registros con características de bloques censales de California en
1990: ubicación (longitud, latitud), antigüedad promedio de las viviendas, cantidad de
habitaciones y dormitorios, población, número de hogares, ingreso promedio, cercanía al océano,
y el valor medio de las viviendas (variable objetivo).

## Cómo correrlo

1. Instalar las dependencias necesarias:

```bash
pip install pandas numpy scikit-learn matplotlib torch
```

2. Abrir `redes.ipynb` en Jupyter y correr las celdas en orden.

## Resumen de resultados

De las configuraciones probadas, agregar `weight_decay` (regularización L2) fue el cambio que
más mejoró el desempeño en validación, mientras que reducir demasiado la arquitectura (una sola
capa de 16 neuronas) fue el cambio con peor impacto. La comparación de curvas de pérdida muestra
señales de overfitting en arquitecturas más grandes y de underfitting en arquitecturas muy
pequeñas o con dropout alto. El detalle completo del análisis está en la sección de discusión del
notebook.

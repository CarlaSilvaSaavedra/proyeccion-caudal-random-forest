# Proyección de Caudal mediante Random Forest

## Descripción

Este repositorio contiene un modelo de Machine Learning desarrollado en Python para la proyección de caudal utilizando el algoritmo Random Forest.

El análisis fue realizado a partir de series temporales mensuales e incorpora variables hidroclimáticas externas para mejorar la capacidad predictiva del modelo. Entre las variables utilizadas se encuentran:
* Precipitaciones
* Temperatura
* Nieve acumulada

Estas variables fueron utilizadas como predictores externos para la estimación del caudal.

## Fuentes de datos

Los datos de caudal fueron obtenidos desde la plataforma de la Dirección General de Aguas (DGA):
https://mapas2.mop.gob.cl

Las variables climáticas externas (precipitación, temperatura y nieve acumulada) fueron obtenidas desde:
https://arclim.mma.gob.cl

Por razones de documentación y reproducibilidad, el repositorio no incluye los archivos de datos originales utilizados durante el desarrollo del modelo.

## Metodología

El flujo general del análisis considera:

1. Carga y preparación de datos mensuales.
2. Construcción de variables rezagadas (lags).
3. Entrenamiento de un modelo Random Forest.
4. Evaluación mediante métricas de desempeño.
5. Análisis de importancia de variables.
6. Generación de proyecciones futuras de caudal.

## Contexto del proyecto

Este análisis fue desarrollado como parte de un proyecto de modelación y proyección de variables hidrológicas y de calidad de agua.

Las proyecciones de caudal obtenidas mediante este modelo fueron posteriormente utilizadas como variable de entrada para la proyección de distintos indicadores de calidad de agua, incluyendo:
* Sólidos Disueltos Totales (SDT)
* Nitratos (NO₃)
* Turbiedad

## Herramientas utilizadas

* Python
* Pandas
* NumPy
* Scikit-Learn
* Matplotlib


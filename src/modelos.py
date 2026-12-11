"""Preparación, ajuste y evaluación de la regresión logística de S3."""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .remuestreo import SEMILLA_DEFECTO, indices_bootstrap, intervalo_percentil

OBJETIVO = "RainTomorrow"


def particion_s3(datos):
    """Devuelve el último día de entrenamiento y la partición temporal 70/30 más próxima.

    En caso de empate, se elige la fecha más temprana.
    """
    fechas = pd.to_datetime(datos["Date"], errors="coerce").dt.normalize()
    elegibles = fechas.notna() & datos[OBJETIVO].isin(["No", "Yes"])
    fechas = fechas.loc[elegibles]
    if not fechas.index.is_unique:
        raise ValueError("Se requieren índices de fila únicos.")
    acumulado = fechas.value_counts().sort_index().cumsum()
    if len(acumulado) < 2:
        raise ValueError("Se requieren al menos dos fechas elegibles.")
    # Distancia entera a la meta para resolver empates sin redondeo flotante.
    corte = (10 * acumulado.iloc[:-1] - 7 * len(fechas)).abs().idxmin()
    es_entrenamiento = fechas.le(corte)
    entrenamiento = datos.loc[fechas.index[es_entrenamiento]]
    prueba = datos.loc[fechas.index[~es_entrenamiento]]
    for conjunto in (entrenamiento, prueba):
        if set(conjunto[OBJETIVO]) != {"No", "Yes"}:
            raise ValueError("Cada conjunto debe contener las dos clases de RainTomorrow.")
    return corte, entrenamiento, prueba


def ajustar_preprocesamiento(x_entrenamiento, estrategia):
    """Aprende la imputación numérica y la escala a partir de entrenamiento."""
    sin_datos = x_entrenamiento.columns[x_entrenamiento.isna().all()]
    if len(sin_datos):
        raise ValueError(f"Predictores sin datos en entrenamiento: {list(sin_datos)}")
    if estrategia == "eliminacion":
        if x_entrenamiento.isna().any().any():
            raise ValueError("La eliminación requiere predictores completos.")
        imputador = "passthrough"
    elif estrategia == "regresion":
        imputador = IterativeImputer(
            estimator=LinearRegression(), initial_strategy="median",
            random_state=SEMILLA_DEFECTO, max_iter=30,
        )
    else:
        imputador = SimpleImputer(strategy=estrategia)
    return make_pipeline(imputador, StandardScaler()).set_output(
        transform="pandas"
    ).fit(x_entrenamiento)


def ajustar_logistica(x_entrenamiento, y_entrenamiento, estrategia="median"):
    """Ajusta el preprocesamiento y el modelo con un objetivo binario 0/1."""
    preprocesamiento = ajustar_preprocesamiento(x_entrenamiento, estrategia)
    x = preprocesamiento.transform(x_entrenamiento)
    modelo = sm.GLM(
        y_entrenamiento, sm.add_constant(x, has_constant="add"),
        family=sm.families.Binomial(), missing="raise",
    ).fit()
    if not modelo.converged or not np.isfinite(modelo.params).all():
        raise ValueError("El ajuste logístico no produjo coeficientes convergentes y finitos.")
    return preprocesamiento, modelo


def evaluar_logistica(preprocesamiento, modelo, x_prueba, y_prueba, umbral=0.5):
    """Aplica los ajustes existentes a prueba y devuelve métricas binarias."""
    x = preprocesamiento.transform(x_prueba)
    probabilidades = modelo.predict(sm.add_constant(x, has_constant="add"))
    predicciones = probabilidades.ge(umbral)
    vn, fp, fn, vp = confusion_matrix(y_prueba, predicciones, labels=[0, 1]).ravel()
    return {
        "n_prueba": len(y_prueba), "umbral": umbral,
        "accuracy": accuracy_score(y_prueba, predicciones),
        "precision": precision_score(y_prueba, predicciones, zero_division=0),
        "sensibilidad": recall_score(y_prueba, predicciones, zero_division=0),
        "f1": f1_score(y_prueba, predicciones, zero_division=0),
        "roc_auc": roc_auc_score(y_prueba, probabilidades),
        "precision_promedio": average_precision_score(y_prueba, probabilidades),
        "vn": vn, "fp": fp, "fn": fn, "vp": vp,
    }


def bootstrap_coeficientes(
    x_entrenamiento, y_entrenamiento, estrategia="median", *,
    n_resamples, nivel_confianza=0.95, semilla=SEMILLA_DEFECTO,
):
    """Bootstrap pareado de filas de entrenamiento con IC percentil.

    Reajusta imputación, escala y modelo por remuestra. Devuelve coeficientes
    en unidades originales y la distribución en un DataFrame por parámetro.
    El muestreo de filas supone independencia entre observaciones.
    """
    if n_resamples < 2 or not 0 < nivel_confianza < 1:
        raise ValueError("Se requieren al menos dos remuestras y un nivel entre 0 y 1.")
    if not x_entrenamiento.index.equals(y_entrenamiento.index):
        raise ValueError("Predictores y objetivo deben tener los mismos índices y orden.")

    def coeficientes(x, y):
        preprocesamiento, modelo = ajustar_logistica(x, y, estrategia)
        escala = preprocesamiento.named_steps["standardscaler"]
        pendientes = modelo.params.iloc[1:] / escala.scale_
        intercepto = modelo.params.iloc[0] - pendientes @ escala.mean_
        return np.r_[intercepto, pendientes]

    estimacion = coeficientes(x_entrenamiento, y_entrenamiento)
    distribucion = np.stack([
        coeficientes(x_entrenamiento.iloc[idx], y_entrenamiento.iloc[idx])
        for idx in indices_bootstrap(len(x_entrenamiento), n_resamples, semilla)
    ])
    inferior, superior = intervalo_percentil(distribucion, nivel_confianza, axis=0)
    parametros = ["const", *x_entrenamiento.columns]
    resumen = pd.DataFrame({
        "estimacion": estimacion, "ee_bootstrap": distribucion.std(axis=0, ddof=1),
        "ic_inf": inferior, "ic_sup": superior,
    }, index=parametros)
    return {
        "resumen": resumen, "distribucion": pd.DataFrame(distribucion, columns=parametros),
        "n_remuestras": n_resamples, "nivel_confianza": nivel_confianza,
    }

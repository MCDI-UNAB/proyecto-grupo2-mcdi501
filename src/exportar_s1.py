"""Exporta los resultados de la Sumativa 1 que reutiliza la Sumativa 2.

Desde la raíz del repositorio:

    python -m src.exportar_s1

Repite los cálculos de `notebooks/sumativa_1.ipynb` y guarda en `data/processed/`
la proporción de lluvia, los grupos de la prueba de Welch y las correlaciones.
"""
from math import sqrt

import numpy as np
import pandas as pd
from scipy.stats import norm, t, ttest_ind

from src.calidad import RAIZ, cargar_datos

SALIDA = RAIZ / "data" / "processed"
CONFIANZA = 0.95
OBJETIVO = ["Sunshine", "Humidity3pm", "Cloud3pm"]


def proporcion_wilson(datos):
    """Proporción de RainTomorrow = Yes con su intervalo de Wilson."""
    objetivo = datos["RainTomorrow"].dropna()
    n = len(objetivo)
    k = int((objetivo == "Yes").sum())
    p = k / n
    z = norm.ppf((1 + CONFIANZA) / 2)
    denominador = 1 + z**2 / n
    centro = (p + z**2 / (2 * n)) / denominador
    margen = z * sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denominador
    return pd.DataFrame([{
        "Parámetro": "P(RainTomorrow = Yes)", "N válido": n, "N faltante": len(datos) - n,
        "Casos Yes": k, "Proporción (%)": 100 * p,
        "Error estándar (%)": 100 * sqrt(p * (1 - p) / n),
        "Límite inferior (%)": 100 * (centro - margen),
        "Límite superior (%)": 100 * (centro + margen),
        "Nivel de confianza": CONFIANZA, "Método": "Wilson bilateral",
    }])


def grupos_welch(datos):
    """Humidity3pm por grupo de RainTomorrow e intervalo de Welch de la diferencia."""
    sub = datos[["RainTomorrow", "Humidity3pm"]].dropna().astype({"RainTomorrow": "object"})
    grupos = sub.groupby("RainTomorrow")["Humidity3pm"]
    resumen = grupos.agg(
        N="size", Media="mean", **{"Desviación estándar": "std"}, Asimetría="skew"
    ).reindex(["Yes", "No"])
    si, no = grupos.get_group("Yes"), grupos.get_group("No")
    prueba = ttest_ind(si, no, equal_var=False)
    diferencia = si.mean() - no.mean()
    margen = t.ppf((1 + CONFIANZA) / 2, prueba.df) * sqrt(
        si.var(ddof=1) / si.size + no.var(ddof=1) / no.size
    )
    tabla = resumen.rename_axis("Grupo_RainTomorrow").reset_index()
    tabla.insert(0, "Variable", "Humidity3pm")
    tabla["Diferencia_Yes_menos_No"] = diferencia
    tabla["IC95_Welch_inf"] = diferencia - margen
    tabla["IC95_Welch_sup"] = diferencia + margen
    return tabla


def correlaciones(datos):
    """Cinco pares numéricos más correlacionados y tres asociaciones con RainTomorrow."""
    numericas = datos.select_dtypes("number")
    lluvia = datos["RainTomorrow"].map({"No": 0, "Yes": 1}).astype(float)
    matriz = numericas.assign(RainTomorrow=lluvia).corr(method="pearson")
    explicativas = matriz.loc[numericas.columns, numericas.columns]
    triangulo = np.triu(np.ones(explicativas.shape, dtype=bool), k=1)
    pares = (explicativas.where(triangulo).stack().dropna()
             .sort_values(key=abs, ascending=False).head(5))

    filas = [
        ("Explicativas", a, b, r, len(datos[[a, b]].dropna())) for (a, b), r in pares.items()
    ] + [
        ("Objetivo", var, "RainTomorrow", matriz.loc[var, "RainTomorrow"],
         len(datos[[var, "RainTomorrow"]].dropna()))
        for var in OBJETIVO
    ]
    return pd.DataFrame(
        filas, columns=["Tipo_par", "Variable 1", "Variable 2", "Pearson (r)", "N válido del par"]
    )


def main():
    datos = cargar_datos()
    for nombre, tabla in [
        ("s1_proporcion_raintomorrow_wilson.csv", proporcion_wilson(datos)),
        ("s1_grupos_welch_humidity3pm.csv", grupos_welch(datos)),
        ("s1_correlaciones.csv", correlaciones(datos)),
    ]:
        tabla.round(3).to_csv(SALIDA / nombre, index=False, encoding="utf-8")
        print("data/processed/" + nombre)


if __name__ == "__main__":
    main()

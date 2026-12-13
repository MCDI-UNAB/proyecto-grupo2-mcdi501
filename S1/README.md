# Sumativa 1 (`S1/`)

Índice de los entregables de la **Sumativa 1** del proyecto (*Rain in Australia*, MCDI501): análisis exploratorio e inferencial. Los archivos se mantienen en `notebooks/`, `data/processed/` e `informes/` para conservar exactamente las rutas citadas en el informe PDF de la S1; esta carpeta los reúne para que las tres sumativas queden organizadas igual (`S1/`, [`S2/`](../S2/README.md) y [`S3/`](../S3/README.md)).

## Contenido

| Archivo | Descripción |
|---|---|
| [`notebooks/sumativa_1.ipynb`](../notebooks/sumativa_1.ipynb) | Notebook entregado: carga y calidad, descriptiva, estimación e intervalos de confianza, pruebas de hipótesis e interpretación para la decisión bajo incertidumbre |
| [`notebooks/s1_*.ipynb`](../notebooks/) | Cuadernos de trabajo por análisis, base del notebook integrado (orden de ejecución en el [README principal](../README.md#cuadernos-de-trabajo-por-análisis)) |
| [`data/processed/`](../data/processed/README.md) | Resúmenes generados por la S1 y reutilizados en S2 y S3: calidad y faltantes por ubicación, correlaciones, intervalos y pruebas |
| [`informes/plantilla.tex`](../informes/plantilla.tex) | Fuente del informe de la S1; sus figuras se generan con [`informes/figuras_s1.py`](../informes/figuras_s1.py) |

## Qué usan las sumativas siguientes

- **S2:** parámetros, intervalos de confianza, pruebas y correlaciones de la S1, validados con remuestreo y simulación.
- **S3:** análisis de faltantes por variable y ubicación, matriz de correlaciones y valores extremos, como base de la imputación y de la selección de variables.

## Ejecución

Desde la raíz del repositorio, con el archivo fuente (raw) en `data/raw/`:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/sumativa_1.ipynb
python -m src.exportar_s1   # tres resúmenes adicionales que usa la S2
```

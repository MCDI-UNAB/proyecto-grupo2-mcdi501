# Sumativa 2 (`S2/`)

Carpeta dedicada a los entregables de la **Sumativa 2** del proyecto (*Rain in Australia*, MCDI501), manteniendo intactas las rutas de la Sumativa 1 (`notebooks/sumativa_1.ipynb`, `notebooks/s1_*.ipynb` y `data/processed/`) citadas en su informe PDF.

## Contenido

| Archivo | Descripción |
|---|---|
| [`sumativa_2.ipynb`](sumativa_2.ipynb) | Notebook principal reproducible de la Sumativa 2 (remuestreo *bootstrap*, pruebas de permutación, estabilidad/robustez, simulación y validación temporal/espacial) |
| [`resultados_validados.csv`](resultados_validados.csv) | Tabla consolidada de resultados validados generada por `sumativa_2.ipynb` |

## Dependencias internas

- **Carga de datos:** `cargar_datos()` desde [`src/calidad.py`](../src/calidad.py) (verifica SHA-256 de `data/raw/weatherAUS.csv`).
- **Insumos de Sumativa 1:** resúmenes agregados en [`data/processed/`](../data/processed/README.md) (`s1_estimaciones_ic95.csv`, `s1_pruebas_hipotesis.csv`, `calidad_variables.csv`).
- **Semilla fija:** `42`.

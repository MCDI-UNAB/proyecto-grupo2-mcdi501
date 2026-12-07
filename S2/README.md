# Sumativa 2 (`S2/`)

Carpeta dedicada a los entregables de la **Sumativa 2** del proyecto (*Rain in Australia*, MCDI501), manteniendo intactas las rutas de la Sumativa 1 (`notebooks/sumativa_1.ipynb`, `notebooks/s1_*.ipynb` y `data/processed/`) citadas en su informe PDF.

## Contenido

| Archivo | Descripción |
|---|---|
| [`sumativa_2.ipynb`](sumativa_2.ipynb) | Notebook principal reproducible de la Sumativa 2 (remuestreo *bootstrap*, pruebas de permutación, estabilidad/robustez, simulación y validación temporal/espacial) |
| [`resultados_validados.csv`](resultados_validados.csv) | Tabla consolidada de resultados validados generada por `sumativa_2.ipynb` |
| [`reporte_resultados_validados.md`](reporte_resultados_validados.md) | Parámetros validados, correlaciones estables, observaciones influyentes y recomendaciones para la Sumativa 3, generado por `sumativa_2.ipynb` |
| [`figuras/`](figuras/) | Figuras en PDF y PNG generadas por `sumativa_2.ipynb` para reutilizar en el informe |

## Dependencias internas

- **Carga de datos:** `cargar_datos()` desde [`src/calidad.py`](../src/calidad.py) (verifica SHA-256 de `data/raw/weatherAUS.csv`).
- **Remuestreo y simulación:** funciones compartidas en [`src/remuestreo.py`](../src/remuestreo.py) (`bootstrap_media`, `bootstrap_bloques_media`, `bootstrap_proporcion`, `bootstrap_bloques_proporcion`, `prueba_permutacion_diferencia`, `permutacion_bloques_diferencia`, `permutacion_chi2_independencia`, `estabilidad_correlacion_bootstrap`, `simular_escenarios_aviso`), con 10.000 remuestras o permutaciones por defecto.
- **Insumos de Sumativa 1:** resúmenes agregados en [`data/processed/`](../data/processed/README.md) (`s1_estimaciones_ic95.csv`, `s1_proporcion_raintomorrow_wilson.csv`, `s1_pruebas_hipotesis.csv`, `s1_grupos_welch_humidity3pm.csv`, `s1_correlaciones.csv`).
- **Semilla fija:** `42`.

## Ejecución

Desde la raíz del repositorio, con el archivo fuente (raw) en `data/raw/`:

```bash
jupyter nbconvert --to notebook --execute --inplace S2/sumativa_2.ipynb
```

# Sumativa 3 (`S3/`)

Entregables de la **Sumativa 3** del proyecto (*Rain in Australia*, MCDI501): modelamiento predictivo integrado a partir de los resultados de la Sumativa 1 y de la Sumativa 2.

## Contenido

| Archivo | Descripción |
|---|---|
| [`sumativa_3.ipynb`](sumativa_3.ipynb) | Notebook maestro: insumos de S1 y S2, imputación por regresión y comparación de tres estrategias (eliminación, mediana y regresión), tres modelos de regresión logística (M1 de dominio, M2 *stepwise* por AIC y M3 reducido), diagnóstico de supuestos, evaluación con los costos de la S2 y validación temporal, *bootstrap* del modelo final e impacto de la imputación |
| [`bootstrap_modelo_final.csv`](bootstrap_modelo_final.csv) | Coeficientes y *odds ratios* del modelo final con IC de Wald, percentil y BCa (10.000 remuestras, simple y por bloques de estación), generado por el notebook |
| [`impacto_imputacion.csv`](impacto_imputacion.csv) | Tamaño muestral, coeficientes, IC y desempeño del modelo final con cada estrategia de imputación y con y sin `Sunshine`, generado por el notebook |
| [`figuras/`](figuras/) | Figuras en PDF y PNG generadas por el notebook: matrices de confusión, curvas ROC y calibración, pesos y costos, validación temporal, *bootstrap* e impacto de la imputación |

## Decisiones principales

Registradas en [`docs/decisiones.md`](../docs/decisiones.md) y basadas en el feedback de la S2 y de la Formativa 2:

- Partición 70/30 estratificada por `RainTomorrow` (semilla 42); la partición por fecha queda como análisis adicional.
- Imputación ajustada solo con el entrenamiento; `Sunshine` se compara con y sin imputación por regresión.
- De temperaturas y presiones solo entran `MaxTemp`, `MinTemp` y `Pressure3pm`; `RainToday` y `Rainfall` nunca en el mismo modelo.
- Pesos de clase balanceados (≈ 2,23 para los días seguidos de lluvia).
- M3 es un modelo reducido: eliminación hacia atrás desde M2 mientras el AUC de entrenamiento caiga a lo más 0,01 (el *backward* por BIC llega a la misma especificación de M2).

## Dependencias internas

- **Carga de datos:** `cargar_datos()` desde [`src/calidad.py`](../src/calidad.py), que verifica el SHA-256 de `data/raw/weatherAUS.csv`.
- **Modelos:** [`src/modelos.py`](../src/modelos.py) (partición, imputación, ajuste ponderado, selección y reducción de modelos, diagnóstico, evaluación, *bootstrap* por IRLS e impacto de la imputación).
- **Figuras:** [`src/figuras.py`](../src/figuras.py) aplica coma decimal y punto de miles a ejes y textos, como en las figuras de S1 y S2.
- **Insumos de S1 y S2:** [`data/processed/`](../data/processed/README.md) y [`S2/resultados_validados.csv`](../S2/resultados_validados.csv).
- **Semilla fija:** `42`.

## Ejecución

Desde la raíz del repositorio, con el archivo fuente (raw) en `data/raw/` (tarda unos 5 minutos):

```bash
jupyter nbconvert --to notebook --execute --inplace S3/sumativa_3.ipynb
```

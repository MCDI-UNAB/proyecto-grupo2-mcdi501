# proyecto-grupo2-mcdi501

Estadística Computacional para la Toma de Decisiones (MCDI501) · Magíster en Ciencia de Datos e Inteligencia Artificial, UNAB.

**Grupo 2:** Bertgil González Olmos, Daniel Rojas Sánchez, Christian Siebert Aguilera y Oscar Salgado Sanhueza.

## Entregas

| Entrega | Plazo del grupo |
|---|---|
| Formativa 1 | 27 nov 2026 |
| Sumativa 1 | 2 dic 2026 |
| Sumativa 2 | 9 dic 2026 |
| Sumativa 3 | 13 dic 2026 |

## Datos

Dataset: **Rain in Australia** (base 1 del apunte del curso), clasificación binaria sobre si lloverá al día siguiente. El archivo fuente (raw) no se versiona: cada integrante lo descarga en `data/raw/` y comprueba su SHA-256, como explica [`data/raw/README.md`](data/raw/README.md).

## Entorno

Requiere Python 3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate            # Windows (Git Bash): source .venv/Scripts/activate
pip install -r requirements.txt
python -m ipykernel install --user --name grupo2-mcdi501 --display-name "Python (grupo2-mcdi501)"
jupyter lab
```

## Estructura

```text
data/raw/         archivo fuente (raw); solo se versiona su README
data/processed/   salidas de S1 que reutilizan las siguientes sumativas
notebooks/        notebooks de Formativa 1 y Sumativa 1 (rutas citadas en el PDF de S1)
S1/               índice de la Sumativa 1 (sus archivos siguen en notebooks/, data/processed/ e informes/)
S2/               entregables de la Sumativa 2 (sumativa_2.ipynb y resultados_validados.csv)
S3/               entregables de la Sumativa 3 (sumativa_3.ipynb, bootstrap e impacto de la imputación)
src/              funciones que usan los notebooks
docs/             decisiones del grupo y ficha descriptiva
informes/         fuentes de los informes
```

## Notebooks y trazabilidad

### Sumativa 3

[`S3/sumativa_3.ipynb`](S3/sumativa_3.ipynb) es el notebook maestro de la Sumativa 3: imputación por regresión y comparación de tres estrategias, tres modelos de regresión logística (M1 de dominio, M2 *stepwise* por AIC y M3 reducido), diagnóstico de supuestos, evaluación con los costos de la S2, *bootstrap* del modelo final e impacto de la imputación. Parte de los resultados de la S1 ([`data/processed/`](data/processed/README.md)) y de la S2 ([`S2/resultados_validados.csv`](S2/resultados_validados.csv)) y usa las funciones de [`src/modelos.py`](src/modelos.py). Detalle en [`S3/README.md`](S3/README.md).

### Sumativa 2

[`S2/sumativa_2.ipynb`](S2/sumativa_2.ipynb) es el notebook principal de la Sumativa 2 y genera [`S2/resultados_validados.csv`](S2/resultados_validados.csv). Reutiliza [`src/calidad.py`](src/calidad.py), las funciones compartidas de [`src/remuestreo.py`](src/remuestreo.py) y los resúmenes de [`data/processed/`](data/processed/README.md). Los archivos de la Sumativa 1 permanecen en `notebooks/` y `data/processed/` sin moverse para preservar exactamente las rutas citadas en el informe PDF de la S1.

### Sumativa 1

[`notebooks/sumativa_1.ipynb`](notebooks/sumativa_1.ipynb) es el notebook que se entrega: carga y calidad, análisis exploratorio, estimación e intervalos, pruebas de hipótesis e interpretación para la decisión bajo incertidumbre. Se ejecuta de principio a fin con «Restart Kernel and Run All Cells» y genera sus resúmenes en [`data/processed/`](data/processed/README.md). Los tres resúmenes adicionales que usa la Sumativa 2 se generan con `python -m src.exportar_s1`.

### Cuadernos de trabajo por análisis

Son la base del notebook integrado y se ejecutan en este orden. Las interpretaciones finales están en `sumativa_1.ipynb`.

1. [`notebooks/s1_carga_y_calidad.ipynb`](notebooks/s1_carga_y_calidad.ipynb) — Verifica el SHA-256 del archivo fuente mediante [`src/calidad.py`](src/calidad.py), tipa variables y audita faltantes, duplicados, consistencia y valores extremos. Genera `calidad_variables.csv`, `calidad_faltantes_por_ubicacion.csv` y `calidad_reglas_consistencia.csv` en [`data/processed/`](data/processed/README.md).
2. [`notebooks/s1_descriptiva_numericas.ipynb`](notebooks/s1_descriptiva_numericas.ipynb) — Tendencia central, dispersión (DE, cuartiles Q1/Q3, RIC), forma (asimetría y exceso de curtosis) y gráficos de variables cuantitativas.
3. [`notebooks/s1_frecuencias_categoricas.ipynb`](notebooks/s1_frecuencias_categoricas.ipynb) — Frecuencias absolutas, relativas y gráficos de las 6 variables categóricas.
4. [`notebooks/s1_analisis_bivariado.ipynb`](notebooks/s1_analisis_bivariado.ipynb) — Matriz de correlaciones de Pearson (incluyendo `RainTomorrow`), pares destacados y comparación por grupo de lluvia al día siguiente.
5. [`notebooks/s1_estimacion_puntual_intervalos_de_confianza.ipynb`](notebooks/s1_estimacion_puntual_intervalos_de_confianza.ipynb) — Estimación puntual e IC al 95 % (*t* de Student para medias de `MaxTemp`, `Humidity3pm`, `Pressure3pm`; Wilson para la proporción de `RainTomorrow = Yes`) y alcance para decidir bajo incertidumbre. Exporta `s1_estimaciones_ic95.csv`.
6. [`notebooks/s1_pruebas_de_hipotesis.ipynb`](notebooks/s1_pruebas_de_hipotesis.ipynb) — Prueba *t* de Welch bilateral (`Humidity3pm` según `RainTomorrow`, *d* de Cohen), $\chi^2$ sin Yates (`RainToday` × `RainTomorrow`, IC de Newcombe y *V* de Cramér) e interpretación bajo incertidumbre. Exporta `s1_pruebas_hipotesis.csv`.

### Formativa 1 y cuadernos previos

- [`notebooks/formativa_1.ipynb`](notebooks/formativa_1.ipynb): cuaderno integrado de la Formativa 1 (perfilado, clasificación, estadística descriptiva univariada, relaciones bivariadas, estimación puntual/IC y síntesis para decisión bajo incertidumbre).
- Cuadernos iniciales: `estadistica_descriptiva_y_graficos.ipynb`, `estimacion_puntual_intervalos_de_confianza.ipynb` y `pruebas_de_hipotesis.ipynb`.

### Documentación de respaldo

- [`docs/decisiones.md`](docs/decisiones.md): decisiones metodológicas del grupo (variables, pruebas, α y limitaciones).
- [`docs/ficha_descriptiva_weatherAUS.md`](docs/ficha_descriptiva_weatherAUS.md): ficha técnica del dataset, clasificación de las 23 variables, hallazgos preliminares e implicancias para la decisión bajo incertidumbre.
- [`data/processed/README.md`](data/processed/README.md): inventario de resúmenes CSV generados y notebook de origen.
- [`informes/README.md`](informes/README.md): fuentes del informe, cómo generarlo y plantillas del curso.

## Forma de trabajo

1. Antes del primer commit, configurar la identidad con el correo `noreply` propio (está en `.mailmap`):
   ```bash
   git config user.name "Nombre Apellido"
   git config user.email "ID+usuario@users.noreply.github.com"
   ```
2. Una rama por tarea (`feat-descriptiva`, `feat-intervalos`) y un pull request a `main`. Cada pull request lo revisa y aprueba una persona del grupo distinta de quien lo abre; el merge se hace después de la aprobación, con «Create a merge commit».
3. Commits con prefijo y cambio: `ADD intervalos de confianza`, `UPDATE …`, `FIX …`.
4. Cada persona escribe sus funciones en su archivo de `src/`; cada notebook lo edita una sola persona.
5. Semilla fija: 42.
6. No modificar `data/raw/` ni abrir y guardar sus CSV con Excel; las salidas van en `data/processed/`.

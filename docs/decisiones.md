# Decisiones del grupo

Cada decisión registra el problema, lo que se decidió y por qué.

## 1. Dataset: Rain in Australia

- **Decisión:** base 1 del apunte del curso (clasificación binaria: si lloverá al día siguiente). Se usa en la Formativa 1 y en las sumativas.
- **Archivo fuente (raw):** no se versiona. Las [condiciones del Bureau of Meteorology](https://www.bom.gov.au/copyright), cuando no declaran otras, permiten usar el contenido pero no entregarlo a terceros, y la fuente en Kaggle no declara una licencia que lo permita. Cada integrante lo descarga y verifica su SHA-256.
- **A considerar:** faltantes en varias variables numéricas, posible estacionalidad, diferencias entre ubicaciones y tamaño grande, según el apunte.

## 2. Datos faltantes: no se generan artificiales

La base ya tiene faltantes en variables numéricas, y el apunte indica que en ese caso no se aplica la regla de generación.

## 3. Variables para los intervalos y pruebas de hipótesis

- **Problema:** definir con qué variables y pruebas analizar las condiciones asociadas a la lluvia del día siguiente.
- **Intervalos de medias:** media e intervalo *t* al 95 % de `MaxTemp`, `Humidity3pm` y `Pressure3pm` (exportados en [`data/processed/s1_estimaciones_ic95.csv`](../data/processed/s1_estimaciones_ic95.csv)).
- **Intervalo de proporción objetivo:** proporción e intervalo de Wilson al 95 % de `RainTomorrow = Yes` (`22,418 %`; IC 95 %: `22,202 %` a `22,636 %` sobre `142.193` casos válidos).

| Variable | Por qué se elige | Media si no llueve al día siguiente | Media si llueve | Faltantes |
|---|---|---|---|---|
| `MaxTemp` (°C) | Condición térmica del día | 23,84 | 21,12 | 0,87 % |
| `Humidity3pm` (%) | Humedad de la tarde; muestra una diferencia marcada entre grupos | 46,51 | 68,80 | 3,10 % |
| `Pressure3pm` (hPa) | Condición barométrica de la tarde | 1.016,11 | 1.012,30 | 10,33 % |

- **Prueba 1, t de Welch bilateral:** `Humidity3pm` según `RainTomorrow`. H₀: las medias son iguales; H₁: difieren. Compara una variable numérica entre dos grupos sin suponer varianzas iguales. Se informa la d de Cohen y el intervalo al 95 % de la diferencia de medias.
- **Prueba 2, χ² de independencia sin corrección de Yates:** `RainToday` con `RainTomorrow`. H₀: son independientes; H₁: están asociadas. Ambas variables son categóricas. Se informa la V de Cramér.
- **Significancia:** α = 0,05, nivel convencional para un análisis exploratorio; limita a 5 % la probabilidad de rechazar una H₀ verdadera si se cumplen los supuestos. Con más de 138.000 registros por prueba, la conclusión se apoya además en el tamaño del efecto.
- **Supuestos a verificar:** en Welch, que la aproximación normal de las medias sea razonable por el tamaño de los grupos y su asimetría; en χ², frecuencias esperadas de al menos 5. En ambas, independencia entre observaciones.
- **Limitaciones:** los días consecutivos y las ubicaciones cercanas pueden estar correlacionados. Las pruebas se eligieron después de explorar estos mismos datos, por lo que se interpretan como exploratorias.

## 4. Estructura del repositorio para Sumativa 2

- **Problema:** La naturaleza del proyecto exige carpetas diferenciadas y un archivo de resultados validados, mientras que el informe PDF ya entregado de la Sumativa 1 cita rutas como `notebooks/sumativa_1.ipynb` y `data/processed/`.
- **Decisión:** mantener intactas todas las rutas de la Sumativa 1 (`notebooks/sumativa_1.ipynb`, `notebooks/s1_*.ipynb`, `data/processed/`, `src/calidad.py`) y crear la carpeta [`S2/`](../S2/README.md) en la raíz con [`S2/sumativa_2.ipynb`](../S2/sumativa_2.ipynb) y [`S2/resultados_validados.csv`](../S2/resultados_validados.csv), documentando la correspondencia en [`README.md`](../README.md).

## 5. Decisiones metodológicas de la Sumativa 2

Todas las rutinas de remuestreo y simulación se centralizan en [`src/remuestreo.py`](../src/remuestreo.py) con semilla fija `42` y `10.000` remuestras o permutaciones, procesadas por lotes o con datos agregados para limitar el uso de memoria. Los intervalos *bootstrap* se calculan por los métodos percentil y BCa.

- **(a) Parámetros del *bootstrap*:**
  - **Tasa base de `RainTomorrow = Yes` (`22,42 %` / `22,418 %`):** se valida con `10.000` remuestras, simples y por bloques, para obtener intervalos empíricos que no dependan del supuesto de independencia del intervalo de Wilson.
  - **Medias de `MaxTemp`, `Humidity3pm` y `Pressure3pm`:** se replican las mismas 3 variables continuas estimadas en S1 (mediante `bootstrap_media`, con IC percentil y BCa) para contrastar la estabilidad de sus IC al 95 % frente a *t* de Student.
- **(b) Prueba para la permutación:**
  - **Prueba principal:** diferencia de medias de `Humidity3pm` según `RainTomorrow` (`22,29` puntos porcentuales; `68,800 %` en `Yes` vs. `46,511 %` en `No`), elegida por ser el contraste continuo central de S1 (Welch $p < 0{,}001$, $d = 1{,}198$) y permitir validar su significancia sin asumir normalidad ni varianzas iguales.
  - **Contraste adicional:** permutación de la asociación `RainToday` × `RainTomorrow` ($\chi^2$ de S1), global y dentro de bloques.
  - **Esquemas:** permutación global y permutación dentro de la clave conjunta `Location` × `AnioMes` (4.685 bloques), que conserva los conteos de `Yes` y `No` de cada estación y mes.
- **(c) Correlaciones seleccionadas (5 pares):**
  - **3 asociaciones con `RainTomorrow`:** `Sunshine` ($r = -0{,}451$), `Humidity3pm` ($r = +0{,}446$) y `Cloud3pm` ($r = +0{,}382$), por ser las señales vespertinas con mayor poder asociativo respecto a la lluvia del día siguiente.
  - **2 pares explicativos colineales:** `MaxTemp`–`Temp3pm` ($r = +0{,}985$) y `Pressure9am`–`Pressure3pm` ($r = +0{,}961$), seleccionados por representar la mayor redundancia intra-día que condiciona la depuración de predictores.
- **(d) Tipo de bloque para *bootstrap* y permutación (contraste frente al simple):**
  - Dado que las observaciones diarias están correlacionadas en el espacio y en el tiempo, el *bootstrap* de las medias y de la proporción contrasta el remuestreo simple (i.i.d.) con **dos definiciones explícitas de bloque**:
    1. **Bloques por ubicación (`Location`, 49 estaciones):** captura la dependencia fija de cada estación meteorológica y su heterogeneidad climática/de instrumentación.
    2. **Bloques por fecha (`AnioMes`, meses calendario):** captura la autocorrelación temporal de corto/mediano plazo y la estacionalidad mensual compartida entre estaciones.
- **(e) Escenario de simulación Monte Carlo:**
  - Se simulan `100.000` días sintéticos parametrizados con la tasa base de S1 (`22,418 %`), las probabilidades de lluvia según `RainToday` (`46,41 %` y `15,19 %`) y las distribuciones normales de `Humidity3pm` por grupo (`Yes`: $\mu = 68{,}800$, $\sigma = 19{,}037$; `No`: $\mu = 46{,}511$, $\sigma = 18{,}489$).
  - Se comparan cuatro reglas de aviso (no avisar nunca, avisar si llovió hoy, umbral según `RainToday` y umbral según humedad) bajo razones de costo $C_O / C_F \in \{1, 2, 4, 9\}$ y umbral $p^* = C_F / (C_F + C_O)$. La convergencia se evalúa con el costo medio acumulado de la regla de humedad y su error estándar.
- **(f) Técnicas de robustez:**
  - **Jackknife por ubicación:** recalcula la diferencia de humedad excluyendo una estación por vez.
  - **Valores extremos:** compara `Rainfall` y `Evaporation` con y sin los valores sobre $Q_3 + 1{,}5\,RIC$.
  - **Welch frente a Mann–Whitney:** contrasta la diferencia de humedad con una prueba basada en rangos.
  - **Correlación por rangos (Spearman) vs. Pearson:** permite verificar si la asimetría, los valores extremos o los faltantes alteran la fuerza y el orden de las asociaciones.
  - **Bootstrap pareado:** cuantifica la estabilidad del intervalo de confianza de cada correlación.
  - **Validación temporal prospectiva y por estación:** evalúa la regla `RainToday = Yes` en fechas posteriores ($\ge 2016$ frente a $\le 2015$) y por `Location`, resguardando la generalización frente a cambios temporales y cobertura desigual.

## 6. Decisiones metodológicas de Sumativa 3

**Confirmadas e implementadas en [`S3/sumativa_3.ipynb`](../S3/sumativa_3.ipynb)**

- **Partición principal 70/30 estratificada por `RainTomorrow`, semilla 42.** Se incluyen las filas con etiqueta `Yes` o `No`, antes de tratar las predictoras. Los índices de origen asignados por `particion_s3` en [`src/modelos.py`](../src/modelos.py) se reutilizan en todas las estrategias. La estratificación conserva la tasa de lluvia de S1 (22,418 %) en ambos conjuntos. La validación prospectiva por fecha queda como análisis adicional, tomando como antecedente el contraste hasta 2015 frente a 2016 en adelante de S2. [Wilson de S1](../data/processed/s1_proporcion_raintomorrow_wilson.csv) · [Resultados validados de S2](../S2/resultados_validados.csv) · [Plantilla docente de S3](https://github.com/jpmaidana/MCDI501-202683/blob/main/04-plantillas/latex/sumativa-3-modelamiento-predictivo-integrado/plantilla.tex).
- **Faltantes.** Comparar eliminación de casos, mediana numérica/moda binaria e imputación numérica por regresión lineal múltiple. Para la regresión, elegir hasta cinco auxiliares por correlación absoluta de entrenamiento (al menos tres), ajustar con casos completos de esas columnas y usar las medianas aprendidas cuando falten auxiliares al predecir. Limitar solo las imputaciones al rango observado en entrenamiento. La imputación binaria por moda y toda la estandarización se aprenden en entrenamiento. Comparar métricas sobre la intersección evaluable en prueba e informar cobertura sobre toda la prueba. [Calidad de S1](../data/processed/calidad_variables.csv) · [Plantilla docente de S3](https://github.com/jpmaidana/MCDI501-202683/blob/main/04-plantillas/latex/sumativa-3-modelamiento-predictivo-integrado/plantilla.tex).
- **Colinealidad y extremos.** Conservar `MaxTemp`, `MinTemp` y `Pressure3pm` en el diseño candidato y comprobar los VIF de entrenamiento con intercepto. La referencia es que todos queden bajo 6,3, como indicó el docente. S1 encontró $r=0,985$ para `MaxTemp`–`Temp3pm` y $r=0,961$ para `Pressure9am`–`Pressure3pm`, asociaciones estables en S2. Usar `RainToday` en M1 y `Rainfall` como candidato en M2 y M3; nunca ambos en el mismo modelo, porque `RainToday` es `Rainfall > 1 mm`. Conservar las lluvias altas plausibles (hasta 371 mm según S1). [Correlaciones de S1](../data/processed/s1_correlaciones.csv) · [Ficha de S1](ficha_descriptiva_weatherAUS.md) · [Robustez de S2](../S2/reporte_resultados_validados.md).
- **Modelos y balanceo.** M1 contiene `Sunshine`, `Humidity3pm`, `Cloud3pm`, `RainToday`, `MaxTemp`, `MinTemp` y `Pressure3pm`. Las tres señales meteorológicas de S2 y `RainToday` de S1/S2 forman el núcleo; las tres variables térmicas/barométricas quedan porque el VIF permite conservarlas. M2 aplica stepwise bidireccional manual por AIC sobre las candidatas sin redundancias, con `MaxTemp`, `MinTemp` y `Pressure3pm` fijas. El backward por BIC desde las mismas candidatas llega a la misma especificación de M2 (con unas 99.000 filas su penalización no retira ninguna variable), así que M3 se define como modelo reducido: eliminación hacia atrás desde M2 de la variable que menos aporta a la devianza, mientras el AUC de entrenamiento caiga a lo más 0,01 (`reducir_logistica`). Los modelos que usan `Rainfall` no usan `RainToday`. Los tres ajustes usan GLM Binomial de statsmodels con $w_c=n/(2 n_c)$ (equivalente a `class_weight="balanced"`); el peso positivo de referencia es 2,23. [Wilson de S1](../data/processed/s1_proporcion_raintomorrow_wilson.csv) · [Contrastes y estabilidad de S2](../S2/resultados_validados.csv) · [Plantilla docente de S3](https://github.com/jpmaidana/MCDI501-202683/blob/main/04-plantillas/latex/sumativa-3-modelamiento-predictivo-integrado/plantilla.tex).
- **Diagnósticos de supuestos.** Para M1, M2 y M3 se calcula el VIF sobre el diseño real de entrenamiento y se contrasta con la comparación 11→3: las 11 continuas muestran redundancia (`Temp3pm` y `MaxTemp` son las más altas); la reducción a `MaxTemp`, `MinTemp` y `Pressure3pm` debe quedar bajo 6,3. La linealidad se evalúa con el logit empírico por deciles de las continuas. Cook y leverage identifican filas influyentes; `AliceSprings` se contrasta con el antecedente de S2, pero no se excluye automáticamente. Los residuos de deviance y Pearson se resumen por modelo. Si falla VIF, se retira/reemplaza la redundancia; si falla linealidad, se compara spline/transformación en la misma partición; si falla influencia, se reajusta sin la estación/filas y se compara AUC, recall, coeficientes y OR; si falla residuos, se revisa forma funcional, imputación y especificación. La decisión final cambia solo si el diagnóstico altera sustancialmente el desempeño o la interpretación. [Resultados validados de S2](../S2/resultados_validados.csv) · [Reporte de S2](../S2/reporte_resultados_validados.md).
- **Evaluación e incertidumbre.** Reportar recall y AUC. Evaluar los umbrales de costo $p^*=1/(1+C_O/C_F)$ de S2 sobre probabilidades con corrección de odds por el peso de clase. Confirmar la calibración antes de interpretar los costos como operativos. Configurar 10.000 remuestras con semilla 42 e IC percentiles al 95 % de coeficientes y odds ratios para los tres modelos. Cada remuestra reajusta los coeficientes por IRLS con los mismos pesos de clase, manteniendo fijas la imputación y la escala aprendidas en entrenamiento; la incertidumbre de la imputación no se propaga a estos IC y su efecto se analiza en la comparación de estrategias. El modelo final se evalúa además con bootstrap por bloques de estación. El balanceo cambia principalmente el intercepto y casi no las pendientes; por eso los IC de los odds ratios salen del bootstrap y no de los errores estándar clásicos del ajuste ponderado. El muestreo i.i.d. no sustituye el bootstrap por bloques. [Simulación y bloques de S2](../S2/reporte_resultados_validados.md) · [Plantilla docente de S3](https://github.com/jpmaidana/MCDI501-202683/blob/main/04-plantillas/latex/sumativa-3-modelamiento-predictivo-integrado/plantilla.tex).

**Confirmadas tras la integración**

- **Excluir `Evaporation` del diseño principal.** S1 informa 43,2 % de faltantes; 16 estaciones nunca la registran. Comparar M1 sin `Sunshine` con el mismo diseño más `Sunshine` imputada por regresión, sobre la misma prueba. `Sunshine` se asocia con el objetivo ($r=-0,451$), pero faltan mediciones en el 48,0 % de la base y 19 estaciones nunca la registran. Reportar el desempeño para estaciones sin `Sunshine` observada en entrenamiento, como sensibilidad a la falta estructural. [Faltantes por ubicación de S1](../data/processed/calidad_faltantes_por_ubicacion.csv) · [Estabilidad y validación por estación de S2](../S2/reporte_resultados_validados.md).
- **Especificación final.** El conjunto candidato de M2 y M3 añade `WindGustSpeed` y `Humidity9am` al núcleo, con `Rainfall`. El modelo final es M2 (9 predictores), por menor AIC y BIC y mejor desempeño en prueba; M3 (4 predictores) queda como alternativa parsimoniosa. La estrategia de imputación elegida es la regresión lineal múltiple ajustada en entrenamiento. [Calidad y correlaciones de S1](../data/processed/README.md) · [Escenarios de costo de S2](../S2/reporte_resultados_validados.md).

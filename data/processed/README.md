# Datos procesados

Resúmenes generados por el código que reutilizan las siguientes sumativas: calidad y faltantes, parámetros e intervalos y valores p.

Aquí solo se versionan resúmenes agregados. La base fila a fila no se guarda, porque las condiciones de los datos no permiten redistribuirla (ver `data/raw/README.md`): se obtiene con `cargar_datos()` de `src/calidad.py`.

Cada archivo se anota aquí con el notebook que lo genera.

| Archivo | Contenido | Notebook |
|---|---|---|
| `calidad_variables.csv` | Tipo, escala, completitud, rango y valores extremos de cada variable | `sumativa_1.ipynb`, `s1_carga_y_calidad.ipynb` |
| `calidad_faltantes_por_ubicacion.csv` | Porcentaje de faltantes por variable y ubicación | `sumativa_1.ipynb`, `s1_carga_y_calidad.ipynb` |
| `calidad_reglas_consistencia.csv` | Filas evaluadas y filas que incumplen cada regla | `sumativa_1.ipynb`, `s1_carga_y_calidad.ipynb` |
| `s1_estimaciones_ic95.csv` | Media muestral, error estándar e IC al 95 % (*t* de Student) de `MaxTemp`, `Humidity3pm` y `Pressure3pm` | `sumativa_1.ipynb`, `s1_estimacion_puntual_intervalos_de_confianza.ipynb` |
| `s1_pruebas_hipotesis.csv` | Estadísticos, grados de libertad, valor *p* y tamaño del efecto (*d* de Cohen y *V* de Cramér) | `sumativa_1.ipynb`, `s1_pruebas_de_hipotesis.ipynb` |

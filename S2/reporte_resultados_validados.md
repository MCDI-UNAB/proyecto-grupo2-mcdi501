# Resultados validados de la Sumativa 2

Generado por `S2/sumativa_2.ipynb`; los valores numéricos están en `S2/resultados_validados.csv`.

## Parámetros estimados con bootstrap (10.000 remuestras)

| Parámetro | Estimación | IC de la S1 | IC BCa simple | IC BCa por ubicación |
|---|---|---|---|---|
| MaxTemp | 23,221 | [23,185; 23,258] | [23,185; 23,258] | [22,151; 24,245] |
| Humidity3pm | 51,539 | [51,431; 51,648] | [51,430; 51,648] | [48,388; 54,506] |
| Pressure3pm | 1.015,256 | [1.015,218; 1.015,294] | [1.015,217; 1.015,294] | [1.014,550; 1.015,669] |
| P(RainTomorrow = Yes) (%) | 22,418 | [22,202; 22,636] | [22,202; 22,636] | [20,530; 24,179] |

Con remuestreo simple, los intervalos coinciden con los de la S1. Al remuestrear estaciones completas, el IC de `Humidity3pm` es 28 veces más ancho que el simple. Los intervalos de la S1 suponen filas independientes y, por eso, describen una incertidumbre menor que la observada al considerar la dependencia por estación.

## Diferencia de humedad (Yes menos No)

La diferencia observada, 22,289 puntos porcentuales, no fue alcanzada por ninguna de las 10.000 permutaciones, ni globales ni dentro de bloques (p ≤ 0,0001, el mínimo posible). Welch (S1) y Mann–Whitney rechazan la igualdad con p < 0,001.

## Correlaciones estables

- MaxTemp ~ Temp3pm: r = 0,985, IC BCa [0,984; 0,985].
- Pressure9am ~ Pressure3pm: r = 0,961, IC BCa [0,961; 0,962].
- Sunshine ~ RainTomorrow: r = -0,451, IC BCa [-0,457; -0,445].
- Humidity3pm ~ RainTomorrow: r = 0,446, IC BCa [0,442; 0,450].
- Cloud3pm ~ RainTomorrow: r = 0,382, IC BCa [0,376; 0,387].

## Observaciones influyentes

- Al excluir una estación, la diferencia de humedad varía entre 21,735 y 22,548 puntos; la más influyente es AliceSprings (-0,555 puntos).
- `Rainfall` tiene 25.578 valores sobre la valla de 2,0 mm y un máximo de 371 mm. Su correlación con `RainTomorrow` pasa de 0,239 a 0,161 al recortarlos, sin cambiar de signo.

## Simulación Monte Carlo

Costo medio por día simulado (en unidades de C_F) de la regla de humedad: C_O/C_F = 1: 0,187; C_O/C_F = 2: 0,309; C_O/C_F = 4: 0,456; C_O/C_F = 9: 0,617. La regla de menor costo en cada escenario es: 1: Umbral según humedad; 2: Umbral según humedad; 4: Umbral según humedad; 9: Umbral según humedad.

## Recomendaciones para la Sumativa 3

1. **Faltantes de `Sunshine`:** 48,0 % de los registros, y 19 estaciones no la registran. Tratar la ausencia por estación y comparar modelos con y sin esa variable, con la imputación ajustada solo con datos de entrenamiento.
2. **Colinealidad:** MaxTemp y Temp3pm: r = 0,985, VIF = 33,6; Pressure9am y Pressure3pm: r = 0,961, VIF = 13,1. Revisar el VIF con todas las temperaturas y presiones antes de ajustar modelos.
3. **Evaluación:** usar fechas posteriores a las de entrenamiento y, si se predicen estaciones nuevas, reservar estaciones completas; los intervalos por bloques de estación son mucho más anchos que los del remuestreo simple.
4. **Valores extremos:** conservar los valores altos de `Rainfall` y `Evaporation` (pueden ser mediciones reales) y contrastar modelos robustos.

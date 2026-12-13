"""Preparación, ajuste y evaluación de la regresión logística de S3."""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from joblib import Parallel, delayed
from scipy.stats import norm
from threadpoolctl import threadpool_limits
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    root_mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.utils.validation import check_is_fitted
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor

from .remuestreo import N_REMUESTRAS, SEMILLA_DEFECTO, indices_bootstrap, intervalo_percentil

OBJETIVO = "RainTomorrow"
PREDICTORES_M1 = (
    "MaxTemp", "MinTemp", "Pressure3pm", "Sunshine",
    "Humidity3pm", "Cloud3pm", "RainToday",
)
CANDIDATOS_S3 = (*PREDICTORES_M1[:-1], "Rainfall", "WindGustSpeed", "Humidity9am")
PREDICTORES_OBLIGATORIOS = PREDICTORES_M1[:3]
COSTOS_S2 = (1, 2, 4, 9)


def particion_s3(datos):
    """Divide las filas con objetivo válido, conservando sus índices originales."""
    validos = datos.loc[datos[OBJETIVO].isin(["No", "Yes"])]
    if not validos.index.is_unique:
        raise ValueError("Se requieren índices de fila únicos.")
    return train_test_split(
        validos, test_size=0.30, stratify=validos[OBJETIVO], random_state=SEMILLA_DEFECTO,
    )


def particion_temporal_s3(datos):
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


def predictores_s3(datos, columnas):
    """Selecciona las columnas y codifica RainToday manteniendo sus faltantes."""
    x = datos.loc[:, list(columnas)].copy()
    if "RainToday" in x:
        x["RainToday"] = x["RainToday"].map({"No": 0, "Yes": 1}).astype(float)
    return x


class ImputadorRegresion(OneToOneFeatureMixin, TransformerMixin, BaseEstimator):
    """Ajusta una regresión por variable numérica sobre casos completos de entrenamiento."""

    def __init__(self, auxiliares=None):
        self.auxiliares = auxiliares

    def fit(self, x, y=None):
        self.feature_names_in_ = x.columns.to_numpy()
        self.n_features_in_ = x.shape[1]
        self.medianas_ = x.median()
        self.limites_ = x.agg(["min", "max"])
        if OBJETIVO in x:
            raise ValueError("RainTomorrow no puede participar en la imputación.")
        correlaciones = x.corr().abs() if self.auxiliares is None else None
        variables = x.columns if self.auxiliares is None else self.auxiliares
        self.modelos_ = {}
        for variable in variables:
            auxiliares = (
                correlaciones[variable].drop(variable).dropna().nlargest(5).index.tolist()
                if self.auxiliares is None else list(self.auxiliares[variable])
            )
            if not 3 <= len(set(auxiliares)) == len(auxiliares) <= 5 or variable in auxiliares:
                raise ValueError(f"Se requieren de tres a cinco auxiliares distintos para {variable}.")
            completos = x.loc[:, [variable, *auxiliares]].dropna()
            if len(completos) <= len(auxiliares):
                raise ValueError(f"Casos completos insuficientes para imputar {variable}.")
            regresion = LinearRegression().fit(completos[auxiliares], completos[variable])
            self.modelos_[variable] = (auxiliares, regresion)
        return self

    def transform(self, x):
        if self.auxiliares is not None:
            return self.transformar_con_auditoria(x)[0]
        check_is_fitted(self, "modelos_")
        salida = x.astype(float).copy()
        auxiliares_completos = x.fillna(self.medianas_)
        for variable, (auxiliares, regresion) in self.modelos_.items():
            faltan = x[variable].isna()
            if faltan.any():
                predichos = regresion.predict(auxiliares_completos.loc[faltan, auxiliares])
                inferior, superior = self.limites_[variable]
                salida.loc[faltan, variable] = predichos.clip(inferior, superior)
        return salida

    def transformar_con_auditoria(self, x):
        """Completa primero por regresión; en la segunda pasada respalda auxiliares con medianas."""
        check_is_fitted(self, "modelos_")
        salida = x.astype(float).copy()
        conteos = {}
        for variable, (auxiliares, regresion) in self.modelos_.items():
            directas = salida[variable].isna() & salida[auxiliares].notna().all(axis=1)
            if directas.any():
                inferior, superior = self.limites_[variable]
                predichos = regresion.predict(salida.loc[directas, auxiliares])
                salida.loc[directas, variable] = predichos.clip(inferior, superior)
            conteos[variable] = {"regresión sin respaldo": int(directas.sum())}

        respaldo = salida.fillna(self.medianas_)
        for variable, (auxiliares, regresion) in self.modelos_.items():
            faltan = salida[variable].isna()
            evaluables = faltan & respaldo[auxiliares].notna().all(axis=1)
            if evaluables.any():
                inferior, superior = self.limites_[variable]
                predichos = regresion.predict(respaldo.loc[evaluables, auxiliares])
                salida.loc[evaluables, variable] = predichos.clip(inferior, superior)
            conteos[variable]["regresión con respaldo"] = int(evaluables.sum())
            conteos[variable]["sin resolver"] = int(salida[variable].isna().sum())
        return salida, pd.DataFrame.from_dict(conteos, orient="index")


def diagnosticar_imputacion(x_entrenamiento, auxiliares):
    """Valida regresiones en casos completos retenidos dentro de entrenamiento."""
    desarrollo, retenido = train_test_split(
        x_entrenamiento, test_size=0.20, random_state=SEMILLA_DEFECTO,
    )
    imputador = ImputadorRegresion(auxiliares).fit(desarrollo)
    resumen, residuos, vif = {}, {}, {}
    for variable, (columnas, modelo) in imputador.modelos_.items():
        completos = desarrollo[[variable, *columnas]].dropna()
        validos = retenido[[variable, *columnas]].dropna()
        pred = modelo.predict(validos[columnas]).clip(*imputador.limites_[variable])
        error = validos[variable].to_numpy() - pred
        residuos[variable] = pd.DataFrame({"predicción": pred, "residuo": error})
        matriz = _con_intercepto(completos[columnas]).to_numpy()
        ajustes = completos[variable] - modelo.predict(completos[columnas])
        _, p_bp, _, _ = het_breuschpagan(ajustes, matriz)
        vif[variable] = pd.Series(
            {col: variance_inflation_factor(matriz, i) for i, col in enumerate(columnas, start=1)}
        )
        resumen[variable] = {
            "N ajuste": len(completos), "N retenido": len(validos),
            "R²": r2_score(validos[variable], pred),
            "RMSE": root_mean_squared_error(validos[variable], pred),
            "residuo medio": error.mean(), "p Breusch–Pagan": p_bp,
            "VIF máximo": vif[variable].max(),
        }
    return pd.DataFrame.from_dict(resumen, orient="index"), residuos, pd.DataFrame(vif).T


def crear_imputador_simple(columnas, estrategia="median"):
    """Prepara la mediana numérica y la moda de RainToday codificada."""
    binarias = columnas.intersection(["RainToday"]).tolist()
    numericas = columnas.difference(binarias, sort=False).tolist()
    return ColumnTransformer([
        ("numericas", SimpleImputer(strategy=estrategia), numericas),
        ("binarias", SimpleImputer(strategy="most_frequent"), binarias),
    ], verbose_feature_names_out=False).set_output(transform="pandas")


def ajustar_preprocesamiento(x_entrenamiento, estrategia):
    """Aprende la imputación, cuando corresponda, y la escala con entrenamiento."""
    sin_datos = x_entrenamiento.columns[x_entrenamiento.isna().all()]
    if len(sin_datos):
        raise ValueError(f"Predictores sin datos en entrenamiento: {list(sin_datos)}")
    if estrategia == "eliminacion":
        if x_entrenamiento.isna().any().any():
            raise ValueError("La eliminación requiere predictores completos.")
        imputador = "passthrough"
    elif estrategia == "regresion":
        binarias = x_entrenamiento.columns.intersection(["RainToday"]).tolist()
        numericas = x_entrenamiento.columns.difference(binarias, sort=False).tolist()
        imputador = ColumnTransformer([
            ("numericas", ImputadorRegresion(), numericas),
            ("binarias", SimpleImputer(strategy="most_frequent"), binarias),
        ], verbose_feature_names_out=False)
    else:
        imputador = crear_imputador_simple(x_entrenamiento.columns, estrategia)
    return make_pipeline(imputador, StandardScaler()).set_output(
        transform="pandas"
    ).fit(x_entrenamiento)


def ajustar_logistica(x_entrenamiento, y_entrenamiento, estrategia="median", balancear=False):
    """Ajusta el preprocesamiento y el modelo con un objetivo binario 0/1."""
    preprocesamiento = ajustar_preprocesamiento(x_entrenamiento, estrategia)
    x = preprocesamiento.transform(x_entrenamiento)
    return preprocesamiento, ajustar_diseno_logistico(x, y_entrenamiento, balancear)


def ajustar_diseno_logistico(x, y, balancear=True):
    """Ajusta una GLM binomial en un diseño de entrenamiento ya transformado."""
    if not x.index.equals(y.index) or set(y) != {0, 1}:
        raise ValueError("El diseño y el objetivo binario 0/1 deben estar alineados.")
    pesos = pesos_balanceados(y).reindex(y).to_numpy() if balancear else None
    modelo = sm.GLM(
        y, _con_intercepto(x),
        family=sm.families.Binomial(), freq_weights=pesos, missing="raise",
    ).fit()
    if not modelo.converged or not np.isfinite(modelo.params).all():
        raise ValueError("El ajuste logístico no produjo coeficientes convergentes y finitos.")
    return modelo


def _con_intercepto(x):
    return x.assign(const=1.0).loc[:, ["const", *x.columns]]


def pesos_balanceados(y):
    """Calcula n / (2 n_clase), equivalente a class_weight='balanced'."""
    return len(y) / (2 * y.value_counts().sort_index())


def verificar_pesos_balanceados(y):
    np.testing.assert_allclose(pesos_balanceados(y).reindex(y), compute_sample_weight("balanced", y))


def diagnosticar_vif(x, intercepto=True):
    """Calcula VIF por variable sobre una matriz de entrenamiento."""
    if not isinstance(x, pd.DataFrame) or x.empty:
        raise ValueError("Se requiere una matriz no vacía.")
    matriz = _con_intercepto(x) if intercepto else x.copy()
    if not np.isfinite(matriz.to_numpy(dtype=float)).all():
        raise ValueError("La matriz de VIF contiene valores no finitos.")
    inicio = 1 if intercepto else 0
    nombres = matriz.columns[inicio:]
    valores = [
        variance_inflation_factor(matriz.to_numpy(dtype=float), i)
        for i in range(inicio, matriz.shape[1])
    ]
    tabla = pd.Series(valores, index=nombres, name="VIF")
    return tabla, float(tabla.max())


def diagnosticar_linealidad_logit(x, y, n_deciles=10):
    """Resume el logit empírico por deciles para variables continuas."""
    if not x.index.equals(y.index) or set(y) != {0, 1}:
        raise ValueError("El diseño y el objetivo binario 0/1 deben estar alineados.")
    if n_deciles < 2:
        raise ValueError("Se requieren al menos dos deciles.")
    resultados = {}
    for variable in x.columns:
        valores = x[variable]
        if valores.nunique(dropna=True) < n_deciles:
            continue
        deciles = pd.qcut(valores, q=n_deciles, duplicates="drop")
        resumen = pd.DataFrame({"x": valores, "y": y, "decil": deciles}).dropna()
        grupo = resumen.groupby("decil", observed=True)
        tabla = pd.DataFrame({
            "punto_medio": grupo["x"].mean(),
            "tasa": grupo["y"].mean(),
            "n": grupo["y"].size(),
        })
        tabla["logit"] = np.log((tabla["tasa"].clip(1e-6, 1 - 1e-6)) /
                                (1 - tabla["tasa"].clip(1e-6, 1 - 1e-6)))
        tabla["pendiente"] = np.polyfit(tabla["punto_medio"], tabla["logit"], 1)[0]
        tabla["r"] = tabla["punto_medio"].corr(tabla["logit"])
        tabla["desvio_lineal"] = abs(tabla["r"]) < 0.95
        resultados[variable] = tabla
    return resultados


def diagnosticar_influencia_residuos(modelo, ubicaciones=None):
    """Obtiene Cook, leverage y residuos de deviance/Pearson."""
    influencia = modelo.get_influence()
    indices = pd.Index(modelo.model.data.row_labels)
    resumen = pd.DataFrame({
        "cook": influencia.cooks_distance[0],
        "leverage": influencia.hat_matrix_diag,
        "residuo_deviance": modelo.resid_deviance.to_numpy(),
        "residuo_pearson": modelo.resid_pearson.to_numpy(),
    }, index=indices)
    if ubicaciones is not None:
        ubicaciones = pd.Series(ubicaciones, index=indices)
        resumen["Location"] = ubicaciones
    resumen["cook_umbral"] = resumen["cook"] > 4 / len(resumen)
    resumen["leverage_umbral"] = resumen["leverage"] > 2 * resumen["leverage"].mean()
    return resumen


def seleccionar_logistica(x, y, metodo, obligatorias=()):
    """Selecciona sobre un diseño fijo de entrenamiento mediante AIC o BIC."""
    if metodo not in {"stepwise_aic", "backward_bic"}:
        raise ValueError(f"Método desconocido: {metodo}")
    stepwise = metodo == "stepwise_aic"
    variables = tuple(x.columns)
    fijas = set(obligatorias)
    if not fijas.issubset(variables):
        raise ValueError("Las variables obligatorias deben pertenecer al diseño.")
    cache = {}

    def evaluar(subconjunto):
        if subconjunto not in cache:
            modelo = ajustar_diseno_logistico(x.loc[:, list(subconjunto)], y)
            penalizacion = 2 if stepwise else np.log(len(y))
            cache[subconjunto] = -2 * modelo.llf + penalizacion * len(modelo.params)
        return cache[subconjunto]

    actual = tuple(v for v in variables if v in fijas) if stepwise else variables
    historial = []
    while True:
        valor = evaluar(actual)
        historial.append({"predictores": ", ".join(actual), "criterio": valor})
        cambios = [v for v in (variables if stepwise else actual) if v not in fijas]
        vecinos = [
            tuple(v for v in variables if v in set(actual).symmetric_difference({cambio}))
            for cambio in cambios
        ]
        if not vecinos:
            break
        mejor = min(vecinos, key=evaluar)
        if evaluar(mejor) >= valor - 1e-8:
            break
        actual = mejor
    return list(actual), pd.DataFrame(historial)


def evaluar_logistica(preprocesamiento, modelo, x_prueba, y_prueba, umbral=0.5, *,
                      corregir_pesos=False):
    """Aplica los ajustes existentes a prueba y devuelve métricas binarias."""
    x = preprocesamiento.transform(x_prueba)
    x = x.loc[:, modelo.model.exog_names[1:]]
    probabilidades = modelo.predict(_con_intercepto(x))
    if corregir_pesos:
        pesos = modelo.model.freq_weights
        objetivo = modelo.model.endog
        razon = pesos[objetivo == 1][0] / pesos[objetivo == 0][0]
        probabilidades = probabilidades / (probabilidades + razon * (1 - probabilidades))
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
    n_resamples=N_REMUESTRAS, nivel_confianza=0.95, semilla=SEMILLA_DEFECTO,
    balancear=False, variables=None,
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

    variables_ajuste = list(x_entrenamiento.columns if variables is None else variables)
    if not variables_ajuste or not set(variables_ajuste).issubset(x_entrenamiento.columns):
        raise ValueError("Las variables del modelo deben pertenecer al diseño de entrenamiento.")

    def coeficientes(x, y):
        preprocesamiento = ajustar_preprocesamiento(x, estrategia)
        x_transformado = preprocesamiento.transform(x)
        modelo = ajustar_diseno_logistico(
            x_transformado.loc[:, variables_ajuste], y, balancear
        )
        escala = preprocesamiento.named_steps["standardscaler"]
        medias = pd.Series(escala.mean_, index=x.columns).reindex(variables_ajuste)
        desviaciones = pd.Series(escala.scale_, index=x.columns).reindex(variables_ajuste)
        estandarizados = modelo.params.reindex(["const", *variables_ajuste])
        pendientes = estandarizados.iloc[1:] / desviaciones.to_numpy()
        intercepto = estandarizados.iloc[0] - pendientes @ medias.to_numpy()
        originales = np.r_[intercepto, pendientes.to_numpy()]
        return originales, estandarizados.to_numpy()

    estimacion, estimacion_estandarizada = coeficientes(
        x_entrenamiento, y_entrenamiento
    )
    resultados = [
        coeficientes(x_entrenamiento.iloc[idx], y_entrenamiento.iloc[idx])
        for idx in indices_bootstrap(len(x_entrenamiento), n_resamples, semilla)
    ]
    distribucion, distribucion_estandarizada = map(np.stack, zip(*resultados))
    inferior, superior = intervalo_percentil(distribucion, nivel_confianza, axis=0)
    inferior_estandarizada, superior_estandarizada = intervalo_percentil(
        distribucion_estandarizada, nivel_confianza, axis=0
    )
    parametros = ["const", *variables_ajuste]
    resumen = pd.DataFrame({
        "estimacion": estimacion, "ee_bootstrap": distribucion.std(axis=0, ddof=1),
        "ic_inf": inferior, "ic_sup": superior,
    }, index=parametros)
    resumen[["odds_ratio", "or_ic_inf", "or_ic_sup"]] = np.exp(
        resumen[["estimacion", "ic_inf", "ic_sup"]].to_numpy()
    )
    resumen_estandarizado = pd.DataFrame({
        "estimacion": estimacion_estandarizada,
        "ee_bootstrap": distribucion_estandarizada.std(axis=0, ddof=1),
        "ic_inf": inferior_estandarizada,
        "ic_sup": superior_estandarizada,
    }, index=parametros)
    resumen_estandarizado[["odds_ratio", "or_ic_inf", "or_ic_sup"]] = np.exp(
        resumen_estandarizado[["estimacion", "ic_inf", "ic_sup"]].to_numpy()
    )
    return {
        "resumen": resumen, "distribucion": pd.DataFrame(distribucion, columns=parametros),
        "resumen_estandarizado": resumen_estandarizado,
        "distribucion_estandarizada": pd.DataFrame(
            distribucion_estandarizada, columns=parametros
        ),
        "n_remuestras": n_resamples, "nivel_confianza": nivel_confianza,
    }


def _ajustar_logit_irls(x, y, w, beta_init, max_iter=50, tol=1e-8):
    """Ajuste logístico ponderado exacto mediante Newton-Raphson (IRLS)."""
    beta = beta_init.copy()
    for _ in range(max_iter):
        eta = np.clip(x @ beta, -35.0, 35.0)
        p = 1.0 / (1.0 + np.exp(-eta))
        grad = x.T @ (w * (y - p))
        h = w * p * (1.0 - p)
        hess = (x * h[:, None]).T @ x
        try:
            paso = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            return None
        beta = beta + paso
        if not np.isfinite(beta).all():
            return None
        if np.max(np.abs(paso)) < tol:
            return beta
    return None


def _lote_bootstrap_irls(x, y, w_base, beta_init, n_lote, semilla_seq, inv_bloques=None, n_bloques=0):
    """Ejecuta un lote de remuestras IRLS y contabiliza eventuales no convergencias."""
    rng = np.random.default_rng(semilla_seq)
    n, p = x.shape
    salidas = np.empty((n_lote, p), dtype=float)
    no_convergidas = 0
    with threadpool_limits(limits=1):
        for i in range(n_lote):
            if inv_bloques is None:
                conteos = np.bincount(rng.integers(0, n, size=n), minlength=n)
            else:
                conteos_b = np.bincount(rng.integers(0, n_bloques, size=n_bloques), minlength=n_bloques)
                conteos = conteos_b[inv_bloques]
            beta = _ajustar_logit_irls(x, y, w_base * conteos, beta_init)
            if beta is None:
                salidas[i] = np.nan
                no_convergidas += 1
            else:
                salidas[i] = beta
    return salidas, no_convergidas


def _resumen_bca_wald(
    distribucion, estimacion, jackknife, ee_wald, parametros, nivel_confianza,
):
    """Construye tabla comparativa con IC Wald, Percentil, BCa, OR, asimetría y estabilidad."""
    alfa = (1.0 - nivel_confianza) / 2.0
    z_crit = float(norm.ppf(1.0 - alfa))
    niveles = np.array([alfa, 1.0 - alfa])

    filas = []
    for j, nombre in enumerate(parametros):
        dist_j = distribucion[:, j]
        est_j = float(estimacion[j])
        jack_j = jackknife[:, j]

        pct = np.quantile(dist_j, niveles)
        menores = 0.5 * (np.mean(dist_j < est_j) + np.mean(dist_j <= est_j))
        z0 = float(norm.ppf(np.clip(menores, 1e-12, 1.0 - 1e-12)))
        desv = jack_j.mean() - jack_j
        suma2 = float(np.sum(desv**2))
        acel = float(np.sum(desv**3) / (6.0 * suma2**1.5)) if suma2 > 0 else 0.0
        z = z0 + norm.ppf(niveles)
        denom = 1.0 - acel * z
        niveles_bca = np.where(np.abs(denom) > 1e-12, norm.cdf(z0 + z / denom), niveles)
        bca = np.quantile(dist_j, np.clip(niveles_bca, 0.0, 1.0))

        ee_w = float(ee_wald[j])
        w_inf, w_sup = est_j - z_crit * ee_w, est_j + z_crit * ee_w
        ee_b = float(np.std(dist_j, ddof=1))
        asym = float(pd.Series(dist_j).skew())
        cruza_0 = bool(bca[0] <= 0.0 <= bca[1])
        razon_ee = ee_b / ee_w if ee_w > 0 else np.nan
        razon_amp = float((bca[1] - bca[0]) / (w_sup - w_inf)) if w_sup > w_inf else np.nan

        filas.append({
            "parametro": nombre,
            "estimacion": est_j,
            "ee_wald": ee_w,
            "wald_inf": w_inf, "wald_sup": w_sup,
            "ee_bootstrap": ee_b,
            "razon_ee_wald": razon_ee,
            "pct_inf": float(pct[0]), "pct_sup": float(pct[1]),
            "bca_inf": float(bca[0]), "bca_sup": float(bca[1]),
            "razon_amp_wald": razon_amp,
            "asimetria": asym,
            "or_est": float(np.exp(est_j)),
            "or_wald_inf": float(np.exp(w_inf)), "or_wald_sup": float(np.exp(w_sup)),
            "or_pct_inf": float(np.exp(pct[0])), "or_pct_sup": float(np.exp(pct[1])),
            "or_bca_inf": float(np.exp(bca[0])), "or_bca_sup": float(np.exp(bca[1])),
            "cruza_cero_bca": cruza_0,
            "inflacion_severa": bool(razon_ee >= 2.0),
            "asimetria_marcada": bool(abs(asym) >= 0.5),
        })
    return pd.DataFrame(filas).set_index("parametro")


def bootstrap_modelo_final(
    preprocesamiento, modelo, x_entrenamiento, y_entrenamiento, *,
    bloques=None, n_resamples=N_REMUESTRAS, nivel_confianza=0.95,
    semilla=SEMILLA_DEFECTO, n_jobs=-1,
):
    """Bootstrap exacto por IRLS del modelo logístico ponderado final (simple o por bloques).

    Calcula IC 95 % percentil y BCa (para coeficientes y odds ratios en escala
    estandarizada y unidades originales), registra remuestras no convergentes y
    compara sistemáticamente frente a los IC tradicionales de Wald.
    """
    if n_resamples < 2 or not 0 < nivel_confianza < 1:
        raise ValueError("Se requieren al menos dos remuestras y un nivel entre 0 y 1.")
    if not x_entrenamiento.index.equals(y_entrenamiento.index):
        raise ValueError("Predictores y objetivo deben estar alineados.")

    variables = list(modelo.model.exog_names[1:])
    parametros = ["const", *variables]
    x_trans = preprocesamiento.transform(x_entrenamiento).loc[:, variables]
    x_mat = np.column_stack([np.ones(len(x_trans), dtype=float), x_trans.to_numpy(dtype=float)])
    y_vec = y_entrenamiento.to_numpy(dtype=float)

    w_base = (
        np.ones(len(y_vec), dtype=float)
        if modelo.model.freq_weights is None
        else np.asarray(modelo.model.freq_weights, dtype=float)
    )
    beta_hat = modelo.params.reindex(parametros).to_numpy(dtype=float)
    beta_verif = _ajustar_logit_irls(x_mat, y_vec, w_base, np.zeros_like(beta_hat))
    if beta_verif is None or not np.allclose(beta_verif, beta_hat, atol=1e-7):
        raise ValueError("El solver IRLS no coincidió con el ajuste GLM de referencia.")

    inv_bloques, n_bloques = None, 0
    if bloques is not None:
        serie_b = pd.Series(bloques, index=x_entrenamiento.index)
        if serie_b.isna().any():
            raise ValueError("Los bloques no pueden contener valores faltantes.")
        cats, inv_bloques = np.unique(serie_b.to_numpy(), return_inverse=True)
        n_bloques = len(cats)
        if n_bloques < 2:
            raise ValueError("Se requieren al menos dos bloques.")

    n_lotes = min(16, max(1, n_resamples))
    tamanos = np.array_split(np.arange(n_resamples), n_lotes)
    semillas = np.random.SeedSequence(semilla).spawn(n_lotes)
    resultados_lotes = Parallel(n_jobs=n_jobs)(
        delayed(_lote_bootstrap_irls)(
            x_mat, y_vec, w_base, beta_hat, len(t), s, inv_bloques, n_bloques
        )
        for t, s in zip(tamanos, semillas)
    )
    crudo = np.vstack([r[0] for r in resultados_lotes])
    n_no_convergidas = int(sum(r[1] for r in resultados_lotes))
    validas = np.all(np.isfinite(crudo), axis=1)
    dist_std = crudo[validas]
    if len(dist_std) < 2:
        raise ValueError("Remuestras convergentes insuficientes para construir IC.")

    # Jackknife para la aceleración BCa
    if inv_bloques is None:
        # Jackknife exacto de un paso (Pregibon) para regresión logística ponderada
        eta = np.clip(x_mat @ beta_hat, -35.0, 35.0)
        p_hat = 1.0 / (1.0 + np.exp(-eta))
        h_w = w_base * p_hat * (1.0 - p_hat)
        h_inv = np.linalg.inv((x_mat * h_w[:, None]).T @ x_mat)
        xh_inv = x_mat @ h_inv
        lev = h_w * np.sum(xh_inv * x_mat, axis=1)
        escala_score = w_base * (y_vec - p_hat) / np.maximum(1.0 - lev, 1e-8)
        jack_std = beta_hat[None, :] - xh_inv * escala_score[:, None]
    else:
        # Jackknife exacto dejando fuera una estación completa a la vez
        jack_lista = []
        for g in range(n_bloques):
            w_sin_g = np.where(inv_bloques == g, 0.0, w_base)
            b_g = _ajustar_logit_irls(x_mat, y_vec, w_sin_g, beta_hat)
            if b_g is not None:
                jack_lista.append(b_g)
        jack_std = np.vstack(jack_lista)

    # Transformación afín exacta a unidades físicas originales: beta_orig = A @ beta_std
    escala = preprocesamiento.named_steps["standardscaler"]
    cols_prep = list(x_entrenamiento.columns)
    medias = pd.Series(escala.mean_, index=cols_prep).reindex(variables).to_numpy(dtype=float)
    desvios = pd.Series(escala.scale_, index=cols_prep).reindex(variables).to_numpy(dtype=float)
    mat_a = np.eye(len(parametros), dtype=float)
    mat_a[0, 1:] = -medias / desvios
    for j in range(len(variables)):
        mat_a[j + 1, j + 1] = 1.0 / desvios[j]

    beta_orig = mat_a @ beta_hat
    dist_orig = dist_std @ mat_a.T
    jack_orig = jack_std @ mat_a.T

    cov_wald_std = modelo.cov_params().reindex(index=parametros, columns=parametros).to_numpy(dtype=float)
    ee_wald_std = np.sqrt(np.diag(cov_wald_std))
    cov_wald_orig = mat_a @ cov_wald_std @ mat_a.T
    ee_wald_orig = np.sqrt(np.diag(cov_wald_orig))

    resumen_std = _resumen_bca_wald(dist_std, beta_hat, jack_std, ee_wald_std, parametros, nivel_confianza)
    resumen_orig = _resumen_bca_wald(dist_orig, beta_orig, jack_orig, ee_wald_orig, parametros, nivel_confianza)

    return {
        "resumen_estandarizado": resumen_std,
        "resumen_original": resumen_orig,
        "distribucion_estandarizada": pd.DataFrame(dist_std, columns=parametros),
        "distribucion_original": pd.DataFrame(dist_orig, columns=parametros),
        "n_remuestras": int(n_resamples),
        "n_convergidas": int(len(dist_std)),
        "n_no_convergidas": n_no_convergidas,
        "tasa_convergencia_pct": 100.0 * len(dist_std) / n_resamples,
        "n_bloques": int(n_bloques) if inv_bloques is not None else None,
        "nivel_confianza": float(nivel_confianza),
    }

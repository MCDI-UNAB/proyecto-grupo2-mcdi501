"""Funciones compartidas de remuestreo, estabilidad y simulación para la Sumativa 2.

Todas las rutinas reciben una semilla reproducible (por defecto 42) y usan 10.000
remuestras o permutaciones. Devuelven los intervalos percentil y BCa (en el
bootstrap) y la distribución completa en la clave ``distribucion``, para graficarla.
Se procesa por lotes o con datos agregados para limitar el uso de memoria.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr

SEMILLA_DEFECTO = 42
N_REMUESTRAS = 10_000


def indices_bootstrap(n_filas, n_resamples, semilla=SEMILLA_DEFECTO):
    """Genera una remuestra de posiciones con reemplazo por iteración."""
    rng = np.random.default_rng(semilla)
    for _ in range(n_resamples):
        yield rng.integers(0, n_filas, size=n_filas)


def intervalo_percentil(distribucion, nivel_confianza, axis=None):
    """Calcula los límites del intervalo percentil del bootstrap."""
    alfa = (1.0 - nivel_confianza) / 2.0
    return np.quantile(distribucion, [alfa, 1.0 - alfa], axis=axis)


def _intervalos(
    distribucion: np.ndarray,
    estimacion: float,
    jackknife: np.ndarray,
    nivel_confianza: float,
    pesos: np.ndarray | None = None,
) -> dict:
    """IC percentil y BCa a partir de la distribución bootstrap y los valores jackknife.

    ``pesos`` indica cuántas veces se repite cada valor jackknife (por ejemplo,
    en una proporción solo hay dos valores distintos).
    """
    alfa = (1.0 - nivel_confianza) / 2.0
    niveles = np.array([alfa, 1.0 - alfa])
    percentil = intervalo_percentil(distribucion, nivel_confianza)

    menores = np.mean(distribucion < estimacion) + np.mean(distribucion <= estimacion)
    z0 = norm.ppf(menores / 2.0)
    pesos = np.ones_like(jackknife) if pesos is None else pesos
    desvios = np.average(jackknife, weights=pesos) - jackknife
    suma2 = np.sum(pesos * desvios**2)
    aceleracion = np.sum(pesos * desvios**3) / (6.0 * suma2**1.5) if suma2 > 0 else 0.0
    z = z0 + norm.ppf(niveles)
    bca = np.quantile(distribucion, norm.cdf(z0 + z / (1.0 - aceleracion * z)))

    return {
        "estimacion": float(estimacion),
        "ee_bootstrap": float(np.std(distribucion, ddof=1)),
        "ic_inf": float(percentil[0]),
        "ic_sup": float(percentil[1]),
        "bca_inf": float(bca[0]),
        "bca_sup": float(bca[1]),
        "n_remuestras": int(distribucion.size),
        "distribucion": distribucion,
    }


def bootstrap_media(
    valores: pd.Series | np.ndarray,
    n_resamples: int = N_REMUESTRAS,
    batch: int = 100,
    nivel_confianza: float = 0.95,
    semilla: int = SEMILLA_DEFECTO,
) -> dict:
    """Bootstrap simple de la media (filas independientes), con IC percentil y BCa."""
    arr = np.asarray(pd.Series(valores).dropna(), dtype=float)
    n = arr.size
    rng = np.random.default_rng(semilla)
    distribucion = np.empty(n_resamples)
    for inicio in range(0, n_resamples, batch):
        filas = min(batch, n_resamples - inicio)
        distribucion[inicio:inicio + filas] = arr[rng.integers(0, n, size=(filas, n))].mean(axis=1)
    jackknife = (arr.sum() - arr) / (n - 1)
    return {"n_valido": int(n), **_intervalos(distribucion, arr.mean(), jackknife, nivel_confianza)}


def bootstrap_proporcion(
    valores: pd.Series,
    valor_positivo: str = "Yes",
    n_resamples: int = N_REMUESTRAS,
    nivel_confianza: float = 0.95,
    semilla: int = SEMILLA_DEFECTO,
) -> dict:
    """Bootstrap simple de una proporción (%), mediante muestreo binomial."""
    validos = pd.Series(valores).dropna()
    n = len(validos)
    k = int((validos == valor_positivo).sum())
    rng = np.random.default_rng(semilla)
    distribucion = 100.0 * rng.binomial(n, k / n, size=n_resamples) / n
    jackknife = 100.0 * np.array([k - 1, k]) / (n - 1)
    pesos = np.array([k, n - k], dtype=float)
    return {
        "n_valido": n,
        **_intervalos(distribucion, 100.0 * k / n, jackknife, nivel_confianza, pesos),
    }


def bootstrap_bloques_proporcion(
    df: pd.DataFrame,
    col_objetivo: str = "RainTomorrow",
    valor_positivo: str = "Yes",
    col_bloque: str = "Location",
    n_resamples: int = N_REMUESTRAS,
    nivel_confianza: float = 0.95,
    semilla: int = SEMILLA_DEFECTO,
) -> dict:
    """Bootstrap por bloques de una proporción (%): se remuestrean bloques completos."""
    sub = df[[col_objetivo, col_bloque]].dropna().copy()
    sub["_pos"] = (sub[col_objetivo] == valor_positivo).astype(float)
    agrupado = sub.groupby(col_bloque, observed=True)["_pos"].agg(["sum", "count"]).to_numpy()
    positivos, totales = agrupado[:, 0], agrupado[:, 1]
    n_bloques = len(agrupado)
    rng = np.random.default_rng(semilla)

    idx = rng.integers(0, n_bloques, size=(n_resamples, n_bloques))
    distribucion = 100.0 * positivos[idx].sum(axis=1) / totales[idx].sum(axis=1)
    jackknife = 100.0 * (positivos.sum() - positivos) / (totales.sum() - totales)
    estimacion = 100.0 * positivos.sum() / totales.sum()
    return {
        "n_valido": int(len(sub)),
        "n_bloques": int(n_bloques),
        **_intervalos(distribucion, estimacion, jackknife, nivel_confianza),
    }


def bootstrap_bloques_media(
    df: pd.DataFrame,
    col_var: str,
    col_bloque: str = "Location",
    n_resamples: int = N_REMUESTRAS,
    nivel_confianza: float = 0.95,
    semilla: int = SEMILLA_DEFECTO,
) -> dict:
    """Bootstrap por bloques de una media: se remuestrean bloques completos."""
    sub = df[[col_var, col_bloque]].dropna()
    agrupado = sub.groupby(col_bloque, observed=True)[col_var].agg(["sum", "count"]).to_numpy(dtype=float)
    sumas, totales = agrupado[:, 0], agrupado[:, 1]
    n_bloques = len(agrupado)
    rng = np.random.default_rng(semilla)

    idx = rng.integers(0, n_bloques, size=(n_resamples, n_bloques))
    distribucion = sumas[idx].sum(axis=1) / totales[idx].sum(axis=1)
    jackknife = (sumas.sum() - sumas) / (totales.sum() - totales)
    estimacion = sumas.sum() / totales.sum()
    return {
        "n_valido": int(len(sub)),
        "n_bloques": int(n_bloques),
        **_intervalos(distribucion, estimacion, jackknife, nivel_confianza),
    }


def _p_bilateral(distribucion: np.ndarray, observado: float) -> float:
    """Valor p bilateral con corrección +1; su mínimo es 1 / (permutaciones + 1)."""
    extremos = np.sum(np.abs(distribucion) >= abs(observado))
    return float((extremos + 1) / (distribucion.size + 1))


def prueba_permutacion_diferencia(
    grupo_a: pd.Series | np.ndarray,
    grupo_b: pd.Series | np.ndarray,
    n_perm: int = N_REMUESTRAS,
    semilla: int = SEMILLA_DEFECTO,
) -> dict:
    """Prueba de permutación bilateral para la diferencia de medias."""
    a = np.asarray(pd.Series(grupo_a).dropna(), dtype=float)
    b = np.asarray(pd.Series(grupo_b).dropna(), dtype=float)
    todos = np.concatenate([a, b])
    total, n, k = todos.sum(), todos.size, a.size
    rng = np.random.default_rng(semilla)

    distribucion = np.empty(n_perm)
    for i in range(n_perm):
        suma_a = todos[rng.permutation(n)[:k]].sum()
        distribucion[i] = suma_a / k - (total - suma_a) / (n - k)

    observado = float(a.mean() - b.mean())
    return {
        "n_valido": int(n),
        "diferencia_obs": observado,
        "valor_p": _p_bilateral(distribucion, observado),
        "n_permutaciones": n_perm,
        "distribucion": distribucion,
    }


def permutacion_bloques_diferencia(
    df: pd.DataFrame,
    col_var: str = "Humidity3pm",
    col_grupo: str = "RainTomorrow",
    valor_a: str = "Yes",
    col_bloque: str = "Location",
    n_perm: int = N_REMUESTRAS,
    semilla: int = SEMILLA_DEFECTO,
) -> dict:
    """Prueba de permutación intra-bloque para la diferencia de medias."""
    sub = df[[col_var, col_grupo, col_bloque]].dropna()
    valores = sub[col_var].to_numpy(dtype=float)
    es_a = (sub[col_grupo] == valor_a).to_numpy()
    observado = float(valores[es_a].mean() - valores[~es_a].mean())
    bloques_idx = list(sub.groupby(col_bloque, observed=True).indices.values())
    total, n, k = valores.sum(), valores.size, int(es_a.sum())

    rng = np.random.default_rng(semilla)
    perm = es_a.copy()
    distribucion = np.empty(n_perm)
    for i in range(n_perm):
        for b_idx in bloques_idx:
            perm[b_idx] = rng.permutation(perm[b_idx])
        suma_a = valores[perm].sum()
        distribucion[i] = suma_a / k - (total - suma_a) / (n - k)

    return {
        "n_valido": int(n),
        "n_bloques": int(len(bloques_idx)),
        "diferencia_obs": observado,
        "valor_p": _p_bilateral(distribucion, observado),
        "n_permutaciones": n_perm,
        "distribucion": distribucion,
    }


def permutacion_chi2_independencia(
    df: pd.DataFrame,
    col_fila: str = "RainToday",
    col_col: str = "RainTomorrow",
    valor_pos: str = "Yes",
    col_bloque: str | None = None,
    n_perm: int = N_REMUESTRAS,
    semilla: int = SEMILLA_DEFECTO,
) -> dict:
    """Prueba de permutación exacta (global o intra-bloque) para chi-cuadrado 2x2 sin Yates."""
    cols = [col_fila, col_col] + ([col_bloque] if col_bloque else [])
    sub = df[cols].dropna()
    x = (sub[col_fila] == valor_pos).to_numpy()
    y = (sub[col_col] == valor_pos).to_numpy()

    n = len(sub)
    r1 = int(x.sum())
    c1 = int(y.sum())
    o11 = float(np.sum(x & y))
    nf, r1f, c1f = float(n), float(r1), float(c1)
    denom = r1f * (nf - r1f) * c1f * (nf - c1f)

    def _chi2(k_vals: np.ndarray | float) -> np.ndarray | float:
        kf = np.asarray(k_vals, dtype=float)
        det = kf * (nf - r1f - c1f + kf) - (r1f - kf) * (c1f - kf)
        return nf * (det**2) / denom

    rng = np.random.default_rng(semilla)
    if col_bloque is None:
        k_perm = rng.hypergeometric(c1, n - c1, r1, size=n_perm)
        n_bloques = None
    else:
        agrup = (
            sub.assign(_x=x, _y=y)
            .groupby(col_bloque, observed=True)[["_x", "_y"]]
            .agg(["sum", "count"])
        )
        r1_b = agrup[("_x", "sum")].to_numpy(dtype=int)
        c1_b = agrup[("_y", "sum")].to_numpy(dtype=int)
        n_b = agrup[("_x", "count")].to_numpy(dtype=int)
        n_bloques = len(agrup)
        k_perm = np.zeros(n_perm, dtype=float)
        for rb, cb, nb_i in zip(r1_b, c1_b, n_b):
            if rb == 0 or cb == 0:
                continue
            if cb == nb_i:
                k_perm += rb
            else:
                k_perm += rng.hypergeometric(cb, nb_i - cb, rb, size=n_perm)

    distribucion = np.asarray(_chi2(k_perm), dtype=float)
    chi2_obs = float(_chi2(o11))
    excedencias = int(np.sum(distribucion >= chi2_obs))
    resultado = {
        "n_valido": int(n),
        "chi2_obs": chi2_obs,
        "excedencias": excedencias,
        "valor_p": float((excedencias + 1) / (n_perm + 1)),
        "n_permutaciones": int(n_perm),
        "distribucion": distribucion,
    }
    if n_bloques is not None:
        resultado["n_bloques"] = int(n_bloques)
    return resultado


def _pearson_de_sumas(n, sx, sy, sxx, syy, sxy):
    """Correlación de Pearson a partir de sumas."""
    return (n * sxy - sx * sy) / np.sqrt((n * sxx - sx**2) * (n * syy - sy**2))


def estabilidad_correlacion_bootstrap(
    df: pd.DataFrame,
    var1: str,
    var2: str,
    codificar_binaria: str | None = None,
    n_resamples: int = N_REMUESTRAS,
    nivel_confianza: float = 0.95,
    semilla: int = SEMILLA_DEFECTO,
) -> dict:
    """Bootstrap pareado de Pearson (IC percentil y BCa) y Spearman de referencia."""
    sub = df[[var1, var2]].dropna().copy()
    if codificar_binaria and codificar_binaria in sub.columns:
        sub[codificar_binaria] = (sub[codificar_binaria] == "Yes").astype(float)

    x = sub[var1].to_numpy(dtype=float)
    y = sub[var2].to_numpy(dtype=float)
    # Centrar no cambia la correlación y evita pérdida de precisión en las sumas.
    xc, yc = x - x.mean(), y - y.mean()
    terminos = np.stack([xc, yc, xc * xc, yc * yc, xc * yc])
    n = x.size
    sumas = terminos.sum(axis=1)
    rng = np.random.default_rng(semilla)

    distribucion = np.empty(n_resamples)
    for i in range(n_resamples):
        veces = np.bincount(rng.integers(0, n, size=n), minlength=n)
        distribucion[i] = _pearson_de_sumas(n, *(terminos @ veces))

    r = _pearson_de_sumas(n, *sumas)
    jackknife = _pearson_de_sumas(n - 1, *(sumas[:, None] - terminos))
    res = _intervalos(distribucion, r, jackknife, nivel_confianza)
    return {
        "n_valido": int(n),
        "pearson_r": res["estimacion"],
        "spearman_rho": float(spearmanr(x, y).statistic),
        **res,
    }


def simular_escenarios_aviso(
    tasa_base: float,
    media_si: float,
    sd_si: float,
    media_no: float,
    sd_no: float,
    n_dias: int = 100_000,
    razones_costo: tuple[int, ...] = (1, 2, 4, 9),
    paso: int = 1_000,
    semilla: int = SEMILLA_DEFECTO,
    *,
    devolver_dias: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame] | tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Simulación Monte Carlo de decisiones de aviso bajo distintos costos C_O / C_F.

    Devuelve la tabla de resultados y la convergencia del costo medio de cada
    razón (estimador acumulado y su error estándar cada ``paso`` iteraciones).
    Con ``devolver_dias=True``, también devuelve los días usados por la regla.
    """
    rng = np.random.default_rng(semilla)
    llueve = rng.random(n_dias) < tasa_base
    humedad_bruta = np.where(
        llueve,
        rng.normal(media_si, sd_si, size=n_dias),
        rng.normal(media_no, sd_no, size=n_dias),
    )
    humedad = np.clip(humedad_bruta, 0.0, 100.0)

    # Probabilidad posterior aproximada bajo modelo normal homocedástico/heterocedástico
    log_verosim_si = -0.5 * ((humedad - media_si) / sd_si) ** 2 - np.log(sd_si)
    log_verosim_no = -0.5 * ((humedad - media_no) / sd_no) ** 2 - np.log(sd_no)
    log_odds = np.log(tasa_base / (1.0 - tasa_base)) + (log_verosim_si - log_verosim_no)
    prob_posterior = 1.0 / (1.0 + np.exp(-np.clip(log_odds, -30.0, 30.0)))

    iteraciones = np.arange(paso, n_dias + 1, paso)
    filas = []
    convergencia = []
    for razon in razones_costo:
        umbral = 1.0 / (1.0 + razon)
        avisa = prob_posterior > umbral
        vp = int(np.sum(avisa & llueve))
        fp = int(np.sum(avisa & ~llueve))
        fn = int(np.sum(~avisa & llueve))
        costos = np.where(llueve & ~avisa, razon, 0) + np.where(~llueve & avisa, 1, 0)
        suma = np.cumsum(costos, dtype=float)[iteraciones - 1]
        suma2 = np.cumsum(costos.astype(float) ** 2)[iteraciones - 1]
        media = suma / iteraciones
        varianza = (suma2 - iteraciones * media**2) / (iteraciones - 1)
        convergencia.append(pd.DataFrame({
            "C_O_entre_C_F": razon,
            "iteraciones": iteraciones,
            "costo_medio_acumulado": media,
            "error_estandar": np.sqrt(varianza / iteraciones),
        }))
        costo_esperado = (razon * fn + fp) / n_dias
        filas.append({
            "C_O_entre_C_F": razon,
            "umbral_p_star_pct": round(100.0 * umbral, 2),
            "avisos_pct": round(100.0 * np.mean(avisa), 2),
            "dias_lluviosos_anticipados_pct": round(100.0 * vp / max(vp + fn, 1), 2),
            "falsas_alarmas_pct_avisos": round(100.0 * fp / max(vp + fp, 1), 2),
            "costo_medio_relativo": round(costo_esperado, 4),
        })
    resultados = pd.DataFrame(filas)
    trayectoria = pd.concat(convergencia, ignore_index=True)
    if devolver_dias:
        dias = pd.DataFrame({
            "llueve_manana": llueve,
            "humedad_bruta": humedad_bruta,
            "humedad": humedad,
            "prob_humedad": prob_posterior,
        })
        return resultados, trayectoria, dias
    return resultados, trayectoria

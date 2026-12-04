"""Funciones compartidas de remuestreo, estabilidad y simulación para la Sumativa 2.

Todas las rutinas reciben una semilla reproducible (por defecto 42) y utilizan
procesamiento por lotes (``batch``) o agregación previa para evitar desbordar
la memoria RAM en conjuntos de ~140.000 filas.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import bootstrap, permutation_test, spearmanr

SEMILLA_DEFECTO = 42


def _media_eje(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Media vectorizada sobre el eje indicado para ``scipy.stats.bootstrap``."""
    return np.mean(x, axis=axis)


def _pearson_pareado_eje(x: np.ndarray, y: np.ndarray, axis: int = -1) -> np.ndarray:
    """Correlación de Pearson vectorizada sobre el eje indicado."""
    xc = x - np.mean(x, axis=axis, keepdims=True)
    yc = y - np.mean(y, axis=axis, keepdims=True)
    num = np.sum(xc * yc, axis=axis)
    den = np.sqrt(np.sum(xc * xc, axis=axis) * np.sum(yc * yc, axis=axis))
    return np.divide(num, den, out=np.full_like(num, np.nan, dtype=float), where=den > 0)


def bootstrap_media(
    valores: pd.Series | np.ndarray,
    n_resamples: int = 2000,
    batch: int = 100,
    nivel_confianza: float = 0.95,
    metodo: str = "percentile",
    semilla: int = SEMILLA_DEFECTO,
) -> dict[str, float]:
    """Estima la media y su IC por bootstrap usando ``batch`` para acotar RAM."""
    arr = np.asarray(pd.Series(valores).dropna(), dtype=float)
    rng = np.random.default_rng(semilla)
    res = bootstrap(
        (arr,),
        _media_eje,
        n_resamples=n_resamples,
        batch=batch,
        confidence_level=nivel_confianza,
        method=metodo,
        rng=rng,
    )
    return {
        "n_valido": int(arr.size),
        "estimacion": float(np.mean(arr)),
        "ee_bootstrap": float(res.standard_error),
        "ic_inf": float(res.confidence_interval.low),
        "ic_sup": float(res.confidence_interval.high),
    }


def bootstrap_bloques_proporcion(
    df: pd.DataFrame,
    col_objetivo: str = "RainTomorrow",
    valor_positivo: str = "Yes",
    col_bloque: str = "Location",
    n_resamples: int = 2000,
    nivel_confianza: float = 0.95,
    semilla: int = SEMILLA_DEFECTO,
) -> dict[str, float]:
    """Bootstrap por bloques para la proporción (%) de una categoría binaria."""
    sub = df[[col_objetivo, col_bloque]].dropna().copy()
    sub["_pos"] = (sub[col_objetivo] == valor_positivo).astype(float)
    agrupado = sub.groupby(col_bloque, observed=True)["_pos"].agg(["sum", "count"]).to_numpy()
    n_bloques = len(agrupado)
    rng = np.random.default_rng(semilla)

    props = np.empty(n_resamples, dtype=float)
    for i in range(n_resamples):
        idx = rng.integers(0, n_bloques, size=n_bloques)
        muestra = agrupado[idx]
        props[i] = 100.0 * muestra[:, 0].sum() / muestra[:, 1].sum()

    alfa = 1.0 - nivel_confianza
    return {
        "n_valido": int(len(sub)),
        "n_bloques": int(n_bloques),
        "estimacion": float(100.0 * agrupado[:, 0].sum() / agrupado[:, 1].sum()),
        "ee_bootstrap": float(np.std(props, ddof=1)),
        "ic_inf": float(np.percentile(props, 100.0 * alfa / 2.0)),
        "ic_sup": float(np.percentile(props, 100.0 * (1.0 - alfa / 2.0))),
    }


def prueba_permutacion_diferencia(
    grupo_a: pd.Series | np.ndarray,
    grupo_b: pd.Series | np.ndarray,
    n_resamples: int = 1000,
    batch: int = 100,
    semilla: int = SEMILLA_DEFECTO,
) -> dict[str, float]:
    """Prueba de permutación bilateral para diferencia de medias usando ``batch``."""
    a = np.asarray(pd.Series(grupo_a).dropna(), dtype=float)
    b = np.asarray(pd.Series(grupo_b).dropna(), dtype=float)
    rng = np.random.default_rng(semilla)

    def estadistico(x: np.ndarray, y: np.ndarray, axis: int = -1) -> np.ndarray:
        return np.mean(x, axis=axis) - np.mean(y, axis=axis)

    res = permutation_test(
        (a, b),
        estadistico,
        permutation_type="independent",
        vectorized=True,
        n_resamples=n_resamples,
        batch=batch,
        alternative="two-sided",
        rng=rng,
    )
    return {
        "n_valido": int(a.size + b.size),
        "diferencia_obs": float(res.statistic),
        "valor_p": float(res.pvalue),
    }


def permutacion_bloques_diferencia(
    df: pd.DataFrame,
    col_var: str = "Humidity3pm",
    col_grupo: str = "RainTomorrow",
    valor_a: str = "Yes",
    col_bloque: str = "Location",
    n_perm: int = 500,
    semilla: int = SEMILLA_DEFECTO,
) -> dict[str, float]:
    """Permutación intra-bloque en O(N) de memoria para diferencia de medias."""
    sub = df[[col_var, col_grupo, col_bloque]].dropna()
    valores = sub[col_var].to_numpy(dtype=float)
    es_a = (sub[col_grupo] == valor_a).to_numpy()
    dif_obs = float(valores[es_a].mean() - valores[~es_a].mean())
    bloques_idx = [idx.to_numpy() for idx in sub.groupby(col_bloque, observed=True).indices.values()]

    rng = np.random.default_rng(semilla)
    extremos = 0
    for _ in range(n_perm):
        perm = es_a.copy()
        for b_idx in bloques_idx:
            perm[b_idx] = rng.permutation(perm[b_idx])
        dif_p = valores[perm].mean() - valores[~perm].mean()
        if abs(dif_p) >= abs(dif_obs):
            extremos += 1

    return {
        "n_valido": int(len(sub)),
        "n_bloques": int(len(bloques_idx)),
        "diferencia_obs": dif_obs,
        "valor_p": float((extremos + 1) / (n_perm + 1)),
    }


def estabilidad_correlacion_bootstrap(
    df: pd.DataFrame,
    var1: str,
    var2: str,
    codificar_binaria: str | None = None,
    n_resamples: int = 1000,
    batch: int = 100,
    nivel_confianza: float = 0.95,
    semilla: int = SEMILLA_DEFECTO,
) -> dict[str, float]:
    """Evalúa estabilidad de Pearson (bootstrap con batch) y compara con Spearman."""
    sub = df[[var1, var2]].dropna().copy()
    if codificar_binaria and codificar_binaria in sub.columns:
        sub[codificar_binaria] = (sub[codificar_binaria] == "Yes").astype(float)

    x = sub[var1].to_numpy(dtype=float)
    y = sub[var2].to_numpy(dtype=float)
    rng = np.random.default_rng(semilla)

    r_pearson = float(_pearson_pareado_eje(x, y, axis=0))
    r_spearman = float(spearmanr(x, y).statistic)
    res = bootstrap(
        (x, y),
        _pearson_pareado_eje,
        paired=True,
        vectorized=True,
        n_resamples=n_resamples,
        batch=batch,
        confidence_level=nivel_confianza,
        method="percentile",
        rng=rng,
    )
    return {
        "n_valido": int(len(sub)),
        "pearson_r": r_pearson,
        "spearman_rho": r_spearman,
        "ee_bootstrap": float(res.standard_error),
        "ic_inf": float(res.confidence_interval.low),
        "ic_sup": float(res.confidence_interval.high),
    }


def simular_escenarios_aviso(
    tasa_base: float,
    media_si: float,
    sd_si: float,
    media_no: float,
    sd_no: float,
    n_dias: int = 100_000,
    razones_costo: tuple[int, ...] = (1, 2, 4, 9),
    semilla: int = SEMILLA_DEFECTO,
) -> pd.DataFrame:
    """Simulación Monte Carlo de decisiones de aviso bajo distintos costos C_O / C_F."""
    rng = np.random.default_rng(semilla)
    llueve = rng.random(n_dias) < tasa_base
    humedad = np.where(
        llueve,
        rng.normal(media_si, sd_si, size=n_dias),
        rng.normal(media_no, sd_no, size=n_dias),
    )
    humedad = np.clip(humedad, 0.0, 100.0)

    # Probabilidad posterior aproximada bajo modelo normal homocedástico/heterocedástico
    log_verosim_si = -0.5 * ((humedad - media_si) / sd_si) ** 2 - np.log(sd_si)
    log_verosim_no = -0.5 * ((humedad - media_no) / sd_no) ** 2 - np.log(sd_no)
    log_odds = np.log(tasa_base / (1.0 - tasa_base)) + (log_verosim_si - log_verosim_no)
    prob_posterior = 1.0 / (1.0 + np.exp(-np.clip(log_odds, -30.0, 30.0)))

    filas = []
    for razon in razones_costo:
        umbral = 1.0 / (1.0 + razon)
        avisa = prob_posterior > umbral
        vp = int(np.sum(avisa & llueve))
        fp = int(np.sum(avisa & ~llueve))
        fn = int(np.sum(~avisa & llueve))
        costo_esperado = (razon * fn + fp) / n_dias
        filas.append({
            "C_O_entre_C_F": razon,
            "umbral_p_star_pct": round(100.0 * umbral, 2),
            "avisos_pct": round(100.0 * np.mean(avisa), 2),
            "dias_lluviosos_anticipados_pct": round(100.0 * vp / max(vp + fn, 1), 2),
            "falsas_alarmas_pct_avisos": round(100.0 * fp / max(vp + fp, 1), 2),
            "costo_medio_relativo": round(costo_esperado, 4),
        })
    return pd.DataFrame(filas)

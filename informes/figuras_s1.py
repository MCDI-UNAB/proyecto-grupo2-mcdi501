"""Genera las figuras y la tabla de variables del informe de la Sumativa 1 en informes/figuras/.

Uso, desde la raíz del repositorio:

    python informes/figuras_s1.py

Usa los mismos datos y cálculos que notebooks/sumativa_1.ipynb, con un tamaño
adecuado para la página del informe.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MultipleLocator

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from src import calidad  # noqa: E402

SALIDA = RAIZ / "informes" / "figuras"
AZUL = "#2E6790"
ANCHO = 6.3  # pulgadas: ancho del texto del informe (A4 con márgenes de 2,5 cm)

plt.rcParams.update({
    "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7,
    "xtick.labelsize": 6, "ytick.labelsize": 6, "pdf.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False,
})


def coma(valor, decimales=2):
    return f"{valor:.{decimales}f}".replace(".", ",").replace("-", "−")


def miles(valor, _=None):
    return f"{valor:,.0f}".replace(",", ".")


def marca(valor, _=None):
    """Marca de eje con coma decimal y sin ceros sobrantes."""
    return f"{valor:g}".replace(".", ",").replace("-", "−")


def guardar(figura, nombre):
    figura.savefig(SALIDA / nombre, metadata={"CreationDate": None})
    plt.close(figura)
    print("informes/figuras/" + nombre)


def distribuciones(datos):
    figura, ejes = plt.subplots(1, 4, figsize=(ANCHO, 1.65), layout="constrained")
    paneles = [("Humidity3pm", "Humedad 15:00 (%)", 20), ("MaxTemp", "Temp. máxima (°C)", 25),
               ("Pressure3pm", "Presión 15:00 (hPa)", 25), ("Rainfall", "Lluvia del día (mm)", None)]
    for eje, (variable, etiqueta, barras) in zip(ejes, paneles):
        valores = datos[variable].dropna()
        if barras:
            eje.hist(valores, bins=barras, color=AZUL, edgecolor="white", linewidth=0.3)
            eje.yaxis.set_major_locator(MultipleLocator(5000))  # marcas en miles enteros
            eje.yaxis.set_major_formatter(FuncFormatter(lambda v, _: miles(v / 1000)))
        else:  # escala logarítmica para ver la cola de la lluvia
            eje.hist(valores, bins=30, color=AZUL, edgecolor="white", linewidth=0.3)
            eje.set_yscale("log")
        eje.set(title=variable, xlabel=etiqueta)
    ejes[0].set_ylabel("Miles de registros")
    ejes[3].set_ylabel("Registros (escala log.)")
    guardar(figura, "distribuciones.pdf")


def frecuencias(datos):
    figura = plt.figure(figsize=(ANCHO, 4.1), layout="constrained")
    rejilla = figura.add_gridspec(3, 2, height_ratios=[1, 1, 1.35])

    def barras(eje, variable, orden, titulo):
        conteos = datos[variable].value_counts()
        if orden is not None:
            conteos = conteos.reindex(orden)
        total = conteos.sum()
        eje.bar(conteos.index.astype(str), 100 * conteos / total, color=AZUL)
        eje.set_title(titulo)
        eje.set_ylabel("% de válidos")
        derecha = eje.secondary_yaxis("right", functions=(lambda p, t=total: p * t / 100000,
                                                         lambda n, t=total: n * 100000 / t))
        derecha.set_ylabel("Miles de registros")
        for eje_y in (eje.yaxis, derecha.yaxis):
            eje_y.set_major_formatter(FuncFormatter(marca))
        return conteos, total

    paneles = ["WindGustDir", "WindDir9am", "WindDir3pm"]
    for i, variable in enumerate(paneles):
        eje = figura.add_subplot(rejilla[i // 2, i % 2])
        barras(eje, variable, calidad.RUMBOS, variable)
        eje.tick_params(axis="x", labelrotation=90, labelsize=5.5, length=0)

    eje = figura.add_subplot(rejilla[1, 1])
    posiciones, ancho = [0, 1], 0.38
    for j, (variable, color) in enumerate([("RainToday", "#9BB8CF"), ("RainTomorrow", AZUL)]):
        conteos = datos[variable].value_counts().reindex(["No", "Yes"])
        porcentaje = 100 * conteos / conteos.sum()
        barra = eje.bar([p + (j - 0.5) * ancho for p in posiciones], porcentaje, ancho, color=color, label=variable)
        eje.bar_label(barra, labels=[f"{miles(n)}\n{coma(p)} %" for n, p in zip(conteos, porcentaje)],
                      fontsize=5, padding=1)
    eje.set_xticks(posiciones, ["No", "Yes"])
    eje.set(title="RainToday y RainTomorrow", ylabel="% de válidos", ylim=(0, 118))
    eje.legend(frameon=False, fontsize=5.5)

    eje = figura.add_subplot(rejilla[2, :])
    barras(eje, "Location", None, "Location (49 ubicaciones)")
    eje.tick_params(axis="x", labelrotation=90, labelsize=5, length=0)
    eje.margins(x=0.005)
    guardar(figura, "frecuencias.pdf")


def correlaciones(datos):
    objetivo = datos["RainTomorrow"].astype("object").map({"No": 0, "Yes": 1}).astype("float")
    matriz = datos.select_dtypes("number").assign(RainTomorrow=objetivo).corr(method="pearson")
    figura, eje = plt.subplots(figsize=(ANCHO * 0.86, 4.35), layout="constrained")
    mapa = eje.imshow(matriz, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    posiciones = range(len(matriz))
    eje.set_xticks(posiciones, matriz.columns, rotation=60, ha="right", fontsize=5.5)
    eje.set_yticks(posiciones, matriz.index, fontsize=5.5)
    eje.tick_params(length=0)
    for fila in posiciones:
        for columna in posiciones:
            r = matriz.iat[fila, columna]
            eje.text(columna, fila, coma(r), ha="center", va="center", fontsize=4.3,
                     color="white" if abs(r) > 0.6 else "black")
    for borde in (len(matriz) - 1.5,):  # separa la fila y la columna del objetivo
        eje.axhline(borde, color="black", linewidth=0.8)
        eje.axvline(borde, color="black", linewidth=0.8)
    figura.colorbar(mapa, ax=eje, label="r de Pearson", shrink=0.8,
                    format=FuncFormatter(lambda v, _: coma(v)))
    guardar(figura, "correlaciones.pdf")
    print(matriz["RainTomorrow"].drop("RainTomorrow").sort_values(key=abs, ascending=False).round(3).to_string())


def cajas(datos):
    paneles = {"Sunshine": "Horas de sol (h)", "Humidity3pm": "Humedad 15:00 (%)",
               "Cloud3pm": "Nubosidad 15:00 (oktas)", "Pressure3pm": "Presión 15:00 (hPa)"}
    figura, ejes = plt.subplots(1, 4, figsize=(ANCHO, 1.65), layout="constrained")
    for eje, (variable, etiqueta) in zip(ejes, paneles.items()):
        eje.boxplot([datos.loc[datos["RainTomorrow"] == c, variable].dropna() for c in ["No", "Yes"]],
                    flierprops={"markersize": 1.2, "markeredgewidth": 0.3}, widths=0.55)
        eje.set_xticks([1, 2], ["No", "Yes"])
        eje.set(title=variable, ylabel=etiqueta, xlabel="RainTomorrow")
    guardar(figura, "grupos.pdf")


def numero(valor, decimales):
    texto = f"{valor:,.{decimales}f}".replace(",", " ").replace(".", ",").replace(" ", ".")
    return f"${texto}$".replace(",", "{,}") if valor < 0 else texto


def tabla_variables(datos):
    """Filas LaTeX con tipo, escala, faltantes y estadísticos de las 23 variables."""
    clases = calidad.clasificacion_variables()
    cortos = {"Fecha": "Fecha", "Cualitativa nominal": "Nominal", "Cuantitativa continua": "Continua",
              "Cuantitativa discreta": "Discreta", "Cualitativa binaria": "Binaria",
              "Cualitativa binaria (objetivo)": "Objetivo"}
    filas = []
    for variable in datos.columns:
        serie = datos[variable]
        tipo, escala = clases.loc[variable, "Tipo"], clases.loc[variable, "Escala"]
        inicio = [f"\\texttt{{{variable}}}", cortos[tipo], escala.replace("Nominal circular", "Circular"),
                  numero(100 * serie.isna().mean(), 2)]
        if variable == "Date":
            resto = [f"\\multicolumn{{6}}{{l}}{{{serie.min():%d-%m-%Y} a {serie.max():%d-%m-%Y}}}"]
        elif serie.dtype.name == "category":
            conteos = serie.value_counts()
            resto = [f"\\multicolumn{{6}}{{l}}{{{serie.nunique()} categorías; moda {conteos.index[0]}: "
                     f"{numero(conteos.iloc[0], 0)} ({numero(100 * conteos.iloc[0] / conteos.sum(), 2)}\\,\\%)}}"]
        else:
            ric = serie.quantile(0.75) - serie.quantile(0.25)
            resto = [numero(serie.mean(), 2), numero(serie.median(), 1), numero(serie.std(), 2),
                     numero(ric, 1), numero(serie.skew(), 2), numero(serie.kurt(), 2)]
        filas.append(" & ".join(inicio + resto) + r" \\")
    (SALIDA / "tabla_variables.tex").write_text(
        "% Generado por informes/figuras_s1.py: no editar a mano.\n" + "\n".join(filas) + "\n", encoding="utf-8")
    print("informes/figuras/tabla_variables.tex")


if __name__ == "__main__":
    SALIDA.mkdir(parents=True, exist_ok=True)
    datos = calidad.cargar_datos()
    distribuciones(datos)
    frecuencias(datos)
    correlaciones(datos)
    cajas(datos)
    tabla_variables(datos)

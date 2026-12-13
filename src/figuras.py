"""Formato numérico de las figuras: coma decimal y punto de miles, como en S1 y S2."""

import re

from matplotlib.text import Text
from matplotlib.ticker import FuncFormatter, ScalarFormatter

# Separador de miles que el código de las figuras escribe explícitamente,
# para no confundirlo con un punto decimal al convertir el texto.
MILES = "§"

_DECIMAL = re.compile(r"(?<=\d)\.(?=\d)")


def miles(numero):
    """Entero con punto de miles marcado, por ejemplo 26141 -> '26§141'."""
    return f"{int(numero):,}".replace(",", MILES)


def texto_coma(texto):
    """Convierte el punto decimal entre dígitos en coma y restaura los miles."""
    return _DECIMAL.sub(",", texto).replace(MILES, ".")


def _marca_eje(valor, _pos=None):
    if abs(valor) >= 1000 and float(valor).is_integer():
        marca = f"{int(valor):,}".replace(",", ".")
    else:
        marca = f"{valor:g}".replace(".", ",")
    return marca.replace("-", "−")


def formato_coma(fig):
    """Aplica coma decimal a los ejes numéricos y a todos los textos de la figura."""
    for ax in fig.get_axes():
        for eje in (ax.xaxis, ax.yaxis):
            formateador = eje.get_major_formatter()
            if isinstance(formateador, ScalarFormatter):
                eje.set_major_formatter(FuncFormatter(_marca_eje))
            elif not getattr(formateador, "_coma", False):
                envuelto = FuncFormatter(
                    lambda valor, pos, f=formateador: texto_coma(str(f(valor, pos)))
                )
                envuelto._coma = True
                eje.set_major_formatter(envuelto)
    for texto in fig.findobj(Text):
        contenido = texto.get_text()
        if contenido:
            texto.set_text(texto_coma(contenido))
    return fig

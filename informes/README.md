# Informes

Fuentes de los informes del proyecto. Plantillas del curso: <https://github.com/jpmaidana/MCDI501-202683/tree/main/04-plantillas>.

## Informe de la Sumativa 1

Fuente: [`plantilla.tex`](plantilla.tex). Las figuras y la tabla de variables se generan desde los datos con [`figuras_s1.py`](figuras_s1.py). Desde la raíz del repositorio:

```bash
python informes/figuras_s1.py   # solo si cambian los datos o el script
OUT="$(mktemp -d)"
cd informes
for i in 1 2 3; do
  pdflatex -interaction=nonstopmode -halt-on-error -output-directory="$OUT" plantilla.tex || break
done
cd ..
echo "PDF en: $OUT/plantilla.pdf"
```

El PDF no debe pasar de 8 páginas. Una instalación completa de TeX ya trae lo necesario; con BasicTeX hay que agregar `tlmgr --usermode install enumitem titlesec xurl` (la primera vez, antes `tlmgr init-usertree`).

# Informes

PDF entregados en Canvas. Plantillas del curso: <https://github.com/jpmaidana/MCDI501-202683/tree/main/04-plantillas>.

| Entrega | Plazo del grupo | Estado en esta carpeta |
|---|---|---|
| Formativa 1 | 27 nov 2026 | Sin PDF archivado aquí |
| Sumativa 1 | 2 dic 2026 | Pendiente |
| Sumativa 2 | 6 dic 2026 | Pendiente |
| Sumativa 3 | 13 dic 2026 | Pendiente |

## Informe de la Sumativa 1

Fuente: [`plantilla.tex`](plantilla.tex). Las figuras y la tabla de variables se generan desde los datos con [`figuras_s1.py`](figuras_s1.py). Desde la raíz del repositorio:

```bash
python informes/figuras_s1.py
cd informes && pdflatex plantilla.tex && pdflatex plantilla.tex && pdflatex plantilla.tex
```

Son tres pasadas: con dos, el índice puede quedar con páginas incorrectas. El PDF no debe pasar de 8 páginas. Una instalación completa de TeX ya trae lo necesario; con BasicTeX hay que agregar `tlmgr --usermode install enumitem titlesec xurl` (la primera vez, antes `tlmgr init-usertree`). Los archivos auxiliares de LaTeX no se suben al repositorio.

